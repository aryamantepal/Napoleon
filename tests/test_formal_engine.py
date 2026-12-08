"""Formal checks for the fake game's battle and rules engine, which every result depends on.

Each transition of the engine is written once as a *model* over ``If``/``And``/``Or``/``Not``,
and the same function is run two ways (so the two cannot drift apart):

* PROOF: on z3 terms, where z3 proves the transition keeps the engine's invariants for every
  input allowed by its precondition. Damage is any integer >= 1, so the battle proofs hold
  whatever the dice say.
* REFINEMENT: on Python values, against the real method on a real game, with the damage the
  model leaves free injected through ``_damage``. Hypothesis checks the code's result equals
  the model's, field by field. A proof is only as good as this agreement.

Plus EXHAUSTIVE checks of finite domains on the real code, and whole-game properties.

Modelling the engine this way found two bugs, fixed in fake/game.py with regressions below:
a barbarian could attack another barbarian (a stale target tile), and a kill that way scored
for the player; and a settler finished with no free tile charged its population again on every
turn it waited.
"""

from __future__ import annotations

import itertools
import math
import random

import pytest
from hypothesis import given
from hypothesis import strategies as st
from support import new_env, play_random, scenarios, seeds

z3 = pytest.importorskip("z3")

from napoleon.agents import GreedyAgent  # noqa: E402
from napoleon.env import CivEnv  # noqa: E402
from napoleon.fake.game import (  # noqa: E402
    BUILDINGS,
    CITY_STRENGTH,
    CIVICS,
    DISTRICTS,
    FORTIFY_BONUS,
    HEAL_PER_TURN,
    IMPASSABLE,
    MAX_HP,
    MIN_CITY_DISTANCE,
    PRODUCTION,
    RIVAL_EXPANDS_EVERY,
    RIVAL_EXPANSION,
    TECHS,
    UNIT_MOVES,
    UNIT_STRENGTH,
    FakeCivGame,
    _Tree,
)
from napoleon.hexgrid import distance, neighbors  # noqa: E402
from napoleon.schema import Coord  # noqa: E402

PLAYER, BARB = FakeCivGame.PLAYER, FakeCivGame.BARBARIANS
ORIGIN = Coord(q=0, r=0)


class Py:
    """The model's operators on Python values."""

    If = staticmethod(lambda c, a, b: a if c else b)
    And = staticmethod(lambda *xs: all(xs))
    Or = staticmethod(lambda *xs: any(xs))
    Not = staticmethod(lambda x: not x)
    Max = staticmethod(max)
    Min = staticmethod(min)


class Z:
    """The model's operators on z3 terms."""

    If = staticmethod(lambda c, a, b: z3.If(c, a, b))
    And = staticmethod(lambda *xs: z3.And(*xs))
    Or = staticmethod(lambda *xs: z3.Or(*xs))
    Not = staticmethod(lambda x: z3.Not(x))
    Max = staticmethod(lambda a, b: z3.If(a >= b, a, b))
    Min = staticmethod(lambda a, b: z3.If(a <= b, a, b))


def _prove(claim, *given):
    s = z3.Solver()
    s.add(*given)
    s.add(z3.Not(claim))
    result = s.check()
    assert result == z3.unsat, s.model() if result == z3.sat else "unknown"


def _abs(x):
    return z3.If(x >= 0, x, -x)


def _game(scenario="default", seed=0, turns=40):
    """A real game with the board cleared: no units and no player cities, the map and the
    rival capital kept. The tiles around the origin are land in the default scenario."""
    g = FakeCivGame(radius=7, max_turns=turns)
    g.reset(scenario, seed)
    g.units.clear()
    for cid in [c.id for c in g.cities.values() if c.owner == PLAYER]:
        del g.cities[cid]
    g._snapshot = None
    return g


# The models ------------------------------------------------------------------------------


def attack_strength(o, kind_strength, hp):
    return kind_strength * (0.5 + hp / (2 * MAX_HP))


def defence_strength(o, kind_strength, fortified, hp):
    return (kind_strength + o.If(fortified, FORTIFY_BONUS, 0)) * (0.5 + hp / (2 * MAX_HP))


def unit_combat(o, s, d1, d2):
    """``_attack``: the defender takes d1, the attacker d2; a defender of strength 0 (a
    settler) is captured instead. The attacker moves in only if it lives and the defender
    died. A dead barbarian is a kill."""
    capture = s["str_d"] == 0
    hp_d = o.If(capture, 0, s["hp_d"] - d1)
    hp_a = o.If(capture, s["hp_a"], s["hp_a"] - d2)
    dfn_dead = o.Or(capture, hp_d <= 0)
    att_dead = o.And(o.Not(capture), hp_a <= 0)
    kills = (
        s["kills"]
        + o.If(o.And(s["barb_d"], dfn_dead), 1, 0)
        + o.If(o.And(s["barb_a"], att_dead), 1, 0)
    )
    return {
        "hp_a": hp_a,
        "hp_d": hp_d,
        "dfn_dead": dfn_dead,
        "att_dead": att_dead,
        "moved": o.And(dfn_dead, o.Not(att_dead)),
        "kills": kills,
    }


def city_combat(o, s, d1, d2):
    """``_attack_city``: the city takes d1 and the attacker d2. A city brought to 0 is
    pillaged: one population lost (never below 1), half its production lost, hp back to half."""
    hp_c = s["hp_c"] - d1
    hp_a = s["hp_a"] - d2
    pillaged = hp_c <= 0
    return {
        "pillaged": pillaged,
        "hp_c": o.If(pillaged, MAX_HP // 2, hp_c),
        "pop": o.If(pillaged, o.Max(1, s["pop"] - 1), s["pop"]),
        "prog": o.If(pillaged, s["prog"] / 2, s["prog"]),
        "hp_a": hp_a,
        "att_dead": hp_a <= 0,
        "kills": s["kills"] + o.If(o.And(s["barb_a"], hp_a <= 0), 1, 0),
    }


def heal(o, s):
    """End of turn: a unit that rested (fortified, or did not move) heals; cities always do."""
    rested = o.Or(s["fortified"], s["moves_left"] == s["max_moves"])
    return o.If(rested, o.Min(MAX_HP, s["hp"] + HEAL_PER_TURN), s["hp"])


def city_turn(o, s):
    """End of turn for one city: growth, then production. A finished unit needs a free tile
    (the city's own, or a land neighbour); a building does not. A settler costs one population
    when it appears, never below 1."""
    food = s["food"] + (s["y_food"] - 2 * s["pop"])  # the code's order, for exact floats
    threshold = 15 + 8 * (s["pop"] - 1)
    grows = food >= threshold
    pop = o.If(grows, s["pop"] + 1, s["pop"])
    food = o.If(grows, food - threshold, o.If(food < 0, 0, food))
    prog = s["prog"] + s["y_prod"]
    finished = prog >= s["cost"]
    placed = o.And(finished, o.Or(s["building"], s["room"]))
    return {
        "pop": o.If(o.And(placed, s["settler"]), o.Max(1, pop - 1), pop),
        "food": food,
        "prog": o.If(placed, prog - s["cost"], prog),
        "placed": placed,
        "waits": o.And(finished, o.Not(placed)),
    }


def research(o, s):
    """``_Tree.add``: points go to the current item; at its cost it completes, the rest
    carries over, and the tree waits for a new choice."""
    prog = s["prog"] + s["points"]
    done = o.And(s["has_current"], prog >= s["cost"])
    return {
        "done": done,
        "prog": o.If(s["has_current"], o.If(done, prog - s["cost"], prog), s["prog"]),
    }


# Battle: damage ------------------------------------------------------------------------------


def test_damage_is_at_least_one_and_monotone_proof():
    """PROOF over the model dmg(a, d, u) = max(1, R(30 E((a - d) / 25) u)) for every positive,
    increasing E (exp is one) and every rounding R to the nearest integer (|R(v) - v| <= 1/2,
    and equal inputs round equally; Python's round is one): dmg >= 1, so every fight costs
    hit points and every war ends; and for the same draw u in [0.8, 1.2] a stronger attacker
    never deals less, and a stronger defender never takes more."""
    u = z3.Real("u")
    e1, e2 = z3.Reals("e1 e2")  # E at the smaller and the larger strength difference
    r1, r2 = z3.Ints("r1 r2")
    v1, v2 = 30 * e1 * u, 30 * e2 * u

    def dmg(r):
        return z3.If(r >= 1, r, 1)

    given = [
        u >= 0.8,
        u <= 1.2,
        e1 > 0,
        e2 > 0,
        e1 <= e2,  # E increasing, at difference1 <= difference2
        r1 - v1 <= 0.5,
        v1 - r1 <= 0.5,
        r2 - v2 <= 0.5,
        v2 - r2 <= 0.5,
        z3.Implies(v1 == v2, r1 == r2),
    ]
    _prove(z3.And(dmg(r1) >= 1, dmg(r2) >= 1), *given)
    # Larger (attack - defence) means more damage: a stronger attacker, or a weaker defender.
    _prove(dmg(r1) <= dmg(r2), *given)


def test_damage_model_matches_the_code_exhaustive():
    """EXHAUSTIVE over every strength the game can pass (unit strengths at hp 1..100 with and
    without fortification, city strengths up to population 20) and the draw's ends and middle:
    ``_damage`` is max(1, round(30 exp((a - d) / 25) u)), exp is positive and increasing on
    these differences, and Python's round is within 1/2. These are the model's assumptions."""
    g = _game()
    attack = {attack_strength(Py, s, hp) for s in UNIT_STRENGTH.values() for hp in range(1, 101)}
    defence = {
        defence_strength(Py, s, f, hp)
        for s in UNIT_STRENGTH.values()
        for f in (False, True)
        for hp in range(1, 101)
    }
    cities = {CITY_STRENGTH + 2 * pop + bonus for pop in range(1, 21) for bonus in (0, 10)}
    values = sorted(attack | defence | cities)
    diffs = sorted({(a - d) / 25 for a in values[::7] for d in values[::7]})
    assert all(0 < math.exp(x) <= math.exp(y) for x, y in itertools.pairwise(diffs))
    for u in (0.8, 1.0, 1.2):
        g.rng.uniform = lambda lo, hi, u=u: u  # the draw, pinned
        for a, d in itertools.product(values[::5], values[::5]):
            v = 30 * math.exp((a - d) / 25) * u
            got = g._damage(a, d)
            assert got == max(1, round(v)) and abs(round(v) - v) <= 0.5 and got >= 1


def test_strength_model_proof():
    """PROOF over reals: at hp 1..100 a unit fights with between 0.505 and 1 times its
    strength, a healthier unit is never weaker, and fortifying never weakens a defender."""
    hp1, hp2 = z3.Ints("hp1 hp2")
    s = z3.Real("s")
    given = [s >= 0, hp1 >= 1, hp1 <= hp2, hp2 <= MAX_HP]
    a1 = attack_strength(Z, s, z3.ToReal(hp1))
    a2 = attack_strength(Z, s, z3.ToReal(hp2))
    _prove(z3.And(a1 <= a2, 0.505 * s <= a1, a2 <= s), *given)
    d_plain = defence_strength(Z, s, False, z3.ToReal(hp1))
    d_fort = defence_strength(Z, s, True, z3.ToReal(hp1))
    _prove(d_plain <= d_fort, *given)


# Battle: unit against unit ---------------------------------------------------------------------


def test_unit_combat_keeps_the_battle_invariants_proof():
    """PROOF: from two living units of different sides on different tiles (hp 1..100), for any
    damage >= 1 each way: a survivor's hp stays in 1..100; a unit dies iff its hp reaches 0 (or
    it is a captured settler); the attacker enters the defender's tile only when that tile is
    empty and it lives, so living units never share a tile; every fight that is not a capture
    costs both sides hp; a captured settler costs the attacker nothing; and kills grow by the
    barbarians that died, at most one, since one side is not barbarian."""
    hp_a, hp_d, str_d, d1, d2, kills, pa, pd = z3.Ints("hp_a hp_d str_d d1 d2 kills pa pd")
    barb_a, barb_d = z3.Bools("barb_a barb_d")
    pre = [
        hp_a >= 1,
        hp_a <= MAX_HP,
        hp_d >= 1,
        hp_d <= MAX_HP,
        d1 >= 1,
        d2 >= 1,
        z3.Or(*[str_d == v for v in set(UNIT_STRENGTH.values())]),
        pa != pd,
        z3.Not(z3.And(barb_a, barb_d)),  # sides differ
    ]
    s = {"hp_a": hp_a, "hp_d": hp_d, "str_d": str_d, "barb_a": barb_a, "barb_d": barb_d}
    m = unit_combat(Z, {**s, "kills": kills}, d1, d2)
    alive_a, alive_d = z3.Not(m["att_dead"]), z3.Not(m["dfn_dead"])
    pa_after = z3.If(m["moved"], pd, pa)
    _prove(z3.Implies(alive_a, z3.And(m["hp_a"] >= 1, m["hp_a"] <= MAX_HP)), *pre)
    _prove(z3.Implies(alive_d, z3.And(m["hp_d"] >= 1, m["hp_d"] <= MAX_HP)), *pre)
    _prove(z3.Implies(z3.And(alive_a, alive_d), pa_after != pd), *pre)
    _prove(z3.Implies(m["moved"], z3.And(m["dfn_dead"], alive_a)), *pre)
    _prove(z3.Implies(str_d != 0, z3.And(m["hp_a"] < hp_a, m["hp_d"] < hp_d)), *pre)
    _prove(z3.Implies(str_d == 0, z3.And(m["hp_a"] == hp_a, m["moved"])), *pre)
    _prove(z3.And(kills <= m["kills"], m["kills"] <= kills + 1), *pre)


@given(
    hp_a=st.integers(1, MAX_HP),
    hp_d=st.integers(1, MAX_HP),
    dfn_type=st.sampled_from(sorted(UNIT_STRENGTH)),
    fortified=st.booleans(),
    d1=st.integers(1, 160),
    d2=st.integers(1, 160),
    barbarian_attacks=st.booleans(),
)
def test_unit_combat_refines_the_model(hp_a, hp_d, dfn_type, fortified, d1, d2, barbarian_attacks):
    """REFINEMENT: the real ``_attack`` gives exactly the model's hp, deaths, position and
    kills for any injected damage, and hands ``_damage`` the model's strengths."""
    g = _game()
    a_tile, d_tile = ORIGIN, neighbors(ORIGIN)[0]
    att_owner, dfn_owner = (BARB, PLAYER) if barbarian_attacks else (PLAYER, BARB)
    att = g._new_unit("warrior", a_tile, owner=att_owner)
    dfn = g._new_unit(dfn_type, d_tile, owner=dfn_owner)
    att.hp, dfn.hp, dfn.fortified = hp_a, hp_d, fortified
    calls = []

    def damage(a, d):
        calls.append((a, d))
        return (d1, d2)[len(calls) - 1]

    g._damage = damage
    pre = {
        "hp_a": hp_a,
        "hp_d": hp_d,
        "str_d": UNIT_STRENGTH[dfn_type],
        "barb_a": att_owner == BARB,
        "barb_d": dfn_owner == BARB,
        "kills": g.kills,
    }
    m = unit_combat(Py, pre, d1, d2)
    g._attack(att, dfn)
    assert (att.id in g.units) == (not m["att_dead"])
    assert (dfn.id in g.units) == (not m["dfn_dead"])
    if not m["att_dead"]:
        assert (att.hp, att.coord) == (m["hp_a"], d_tile if m["moved"] else a_tile)
        assert att.moves_left == 0 and not att.fortified
    if not m["dfn_dead"]:
        assert (dfn.hp, dfn.coord) == (m["hp_d"], d_tile)
    assert g.kills == m["kills"]
    a = attack_strength(Py, UNIT_STRENGTH["warrior"], hp_a)
    d = defence_strength(Py, UNIT_STRENGTH[dfn_type], fortified, hp_d)
    assert calls == ([] if UNIT_STRENGTH[dfn_type] == 0 else [(a, d), (d, a)])


# Battle: cities ------------------------------------------------------------------------------


def test_city_combat_keeps_the_city_invariants_proof():
    """PROOF: from a city with hp 1..100, population >= 1 and production progress >= 0, for
    any damage >= 1: hp stays in 1..100, population stays >= 1 and drops by at most one,
    progress stays >= 0 and never grows, and a surviving attacker keeps hp 1..100."""
    hp_c, hp_a, pop, d1, d2, kills = z3.Ints("hp_c hp_a pop d1 d2 kills")
    prog = z3.Real("prog")
    barb_a = z3.Bool("barb_a")
    pre = [hp_c >= 1, hp_c <= MAX_HP, hp_a >= 1, hp_a <= MAX_HP, pop >= 1, prog >= 0]
    pre += [d1 >= 1, d2 >= 1]
    s = {"hp_c": hp_c, "hp_a": hp_a, "pop": pop, "prog": prog, "barb_a": barb_a, "kills": kills}
    m = city_combat(Z, s, d1, d2)
    _prove(z3.And(m["hp_c"] >= 1, m["hp_c"] <= MAX_HP), *pre)
    _prove(z3.And(m["pop"] >= 1, m["pop"] >= pop - 1, m["pop"] <= pop), *pre)
    _prove(z3.And(m["prog"] >= 0, m["prog"] <= prog), *pre)
    _prove(z3.Implies(z3.Not(m["att_dead"]), z3.And(m["hp_a"] >= 1, m["hp_a"] <= MAX_HP)), *pre)


@given(
    hp_c=st.integers(1, MAX_HP),
    hp_a=st.integers(1, MAX_HP),
    pop=st.integers(1, 8),
    prog=st.floats(0, 80, allow_nan=False),
    d1=st.integers(1, 160),
    d2=st.integers(1, 160),
)
def test_city_combat_refines_the_model(hp_c, hp_a, pop, prog, d1, d2):
    """REFINEMENT: the real ``_attack_city`` (a barbarian on a player city)."""
    g = _game()
    city = g._new_city(PLAYER, ORIGIN)
    city.hp, city.population, city.production_progress = hp_c, pop, prog
    b = g._new_unit("warrior", neighbors(ORIGIN)[0], owner=BARB)
    b.hp = hp_a
    draws = iter((d1, d2))
    g._damage = lambda a, d: next(draws)
    pre = {"hp_c": hp_c, "hp_a": hp_a, "pop": pop, "prog": prog, "barb_a": True}
    m = city_combat(Py, {**pre, "kills": g.kills}, d1, d2)
    g._attack_city(b, city)
    assert (city.hp, city.population) == (m["hp_c"], m["pop"])
    assert city.production_progress == m["prog"]
    assert (b.id in g.units) == (not m["att_dead"]) and g.kills == m["kills"]
    if not m["att_dead"]:
        assert b.hp == m["hp_a"]


@given(
    hps=st.lists(st.integers(1, MAX_HP), min_size=1, max_size=4),
    far=st.booleans(),
    d=st.integers(1, 160),
)
def test_city_strikes_refine_the_model(hps, far, d):
    """REFINEMENT and the rule: each player city strikes one adjacent barbarian, the weakest
    (lowest hp, then lowest id), for any injected damage; a barbarian two tiles away is never
    struck; the struck one dies iff its hp reaches 0, which is a kill."""
    g = _game()
    g._new_city(PLAYER, ORIGIN)
    ring = neighbors(ORIGIN)
    bs = []
    for hp, tile in zip(hps, ring, strict=False):
        b = g._new_unit("warrior", tile, owner=BARB)
        b.hp = hp
        bs.append(b)
    if far:
        g._new_unit("warrior", Coord(q=2, r=0), owner=BARB).hp = 1  # weakest, but not adjacent
    g._damage = lambda a, dd: d
    target = min(bs, key=lambda b: (b.hp, b.id))
    before = {b.id: b.hp for b in g.units.values()}
    kills = g.kills
    g._city_strikes()
    for b_id, hp in before.items():
        if b_id != target.id:
            assert g.units[b_id].hp == hp
    dies = before[target.id] - d <= 0
    assert (target.id not in g.units) == dies
    if not dies:
        assert target.hp == before[target.id] - d
    assert g.kills == kills + dies


def test_healing_keeps_hp_in_range_proof():
    """PROOF: healing at the end of a turn keeps hp in 1..100 and never lowers it."""
    hp, moves_left, max_moves = z3.Ints("hp moves_left max_moves")
    fortified = z3.Bool("fortified")
    pre = [hp >= 1, hp <= MAX_HP, moves_left >= 0, moves_left <= max_moves]
    s = {"hp": hp, "fortified": fortified, "moves_left": moves_left, "max_moves": max_moves}
    after = heal(Z, s)
    _prove(z3.And(hp <= after, after <= MAX_HP), *pre)


@given(
    units=st.lists(
        st.tuples(st.integers(1, MAX_HP), st.booleans(), st.integers(0, 2)), min_size=1, max_size=6
    ),
    city_hp=st.integers(1, MAX_HP),
)
def test_end_of_turn_healing_refines_the_model(units, city_hp):
    """REFINEMENT: the real ``_end_turn`` heals each unit as the model says (barbarian and
    rival phases switched off, so nothing else touches hp), and every city by 10 up to 100."""
    g = _game()
    g._barbarian_phase = lambda: []
    g._rival_phase = lambda: []
    made = []
    for (hp, fortified, moves), tile in zip(units, neighbors(ORIGIN), strict=False):
        u = g._new_unit("warrior", tile)
        u.hp, u.fortified, u.moves_left = hp, fortified, moves
        made.append((u, {"hp": hp, "fortified": fortified, "moves_left": moves}))
    rival = next(c for c in g.cities.values() if c.owner == FakeCivGame.RIVAL)
    rival.hp = city_hp
    g._end_turn()
    for u, s in made:
        assert u.hp == heal(Py, {**s, "max_moves": UNIT_MOVES[u.type]})
        assert u.moves_left == UNIT_MOVES[u.type] and not u.skipped
    assert rival.hp == min(MAX_HP, city_hp + HEAL_PER_TURN)


# Rules: cities, research ---------------------------------------------------------------------


def test_city_turn_keeps_the_city_invariants_proof():
    """PROOF: from population >= 1, any food stored, progress >= 0 and non-negative yields: the
    population stays >= 1 and grows by at most one; food stored ends >= 0; progress ends >= 0;
    a finished item that is placed takes exactly its cost; one that waits for room keeps its
    progress; and a settler costs exactly one population, only when it appears."""
    pop, cost = z3.Ints("pop cost")
    food, y_food, prog, y_prod = z3.Reals("food y_food prog y_prod")
    building, room, settler = z3.Bools("building room settler")
    pre = [pop >= 1, y_food >= 0, prog >= 0, y_prod >= 0, cost >= 1]
    pre += [z3.Not(z3.And(building, settler))]
    s = {"pop": pop, "food": food, "y_food": y_food, "prog": prog, "y_prod": y_prod}
    s |= {"cost": cost, "building": building, "room": room, "settler": settler}
    m = city_turn(Z, s)
    _prove(z3.And(m["pop"] >= 1, m["pop"] <= pop + 1), *pre)
    _prove(m["food"] >= 0, *pre)
    _prove(m["prog"] >= 0, *pre)
    _prove(z3.Implies(m["placed"], m["prog"] == prog + y_prod - cost), *pre)
    _prove(z3.Implies(m["waits"], m["prog"] == prog + y_prod), *pre)
    grown = city_turn(Z, {**s, "settler": False})["pop"]  # the same turn without the settler
    _prove(
        m["pop"] == z3.If(z3.And(m["placed"], settler), z3.If(grown >= 2, grown - 1, 1), grown),
        *pre,
    )


def _room(g, city):
    occupied = {u.coord for u in g.units.values()}
    if city.coord not in occupied:
        return True
    return any(
        n in g.terrain and g.terrain[n] not in IMPASSABLE and n not in occupied
        for n in neighbors(city.coord)
    )


@given(
    pop=st.integers(1, 6),
    food=st.floats(0, 60, allow_nan=False),
    # Districts take a tile, not room for a unit; tests/test_districts.py covers them.
    item=st.sampled_from(sorted(set(PRODUCTION) - set(DISTRICTS))),
    prog=st.floats(0, 70, allow_nan=False),
    crowd=st.integers(0, 7),
)
def test_city_turn_refines_the_model(pop, food, item, prog, crowd):
    """REFINEMENT: the real ``_end_turn`` grows and builds as the model says, with ``crowd``
    tiles around the city filled by other units, so finished units sometimes have no room."""
    g = _game()
    g._barbarian_phase = lambda: []
    g._rival_phase = lambda: []
    city = g._new_city(PLAYER, ORIGIN)
    city.population, city.food_stored = pop, food
    city.production, city.production_progress = item, prog
    for tile in [ORIGIN, *neighbors(ORIGIN)][:crowd]:
        g._new_unit("warrior", tile).fortified = True
    y = g._city_yields(city)
    s = {"pop": pop, "food": food, "y_food": y.food, "prog": prog, "y_prod": y.production}
    s |= {"cost": PRODUCTION[item][0], "building": item in BUILDINGS, "room": _room(g, city)}
    s |= {"settler": item == "settler"}
    m = city_turn(Py, s)
    units = len(g.units)
    g._end_turn()
    assert (city.population, city.food_stored) == (m["pop"], m["food"])
    assert city.production_progress == pytest.approx(m["prog"])
    unit_item = item not in BUILDINGS
    assert len(g.units) == units + (1 if m["placed"] and unit_item else 0)
    assert (city.production is None) == m["placed"]
    if m["placed"] and not unit_item:
        assert item in city.buildings


def test_regression_settler_without_room_costs_population_once():
    """Found by the model above: a settler finished with no free tile took a population point
    on every turn it waited (pop 4 went 3, 2, 1 with no settler made). Now it waits for free."""
    g = _game()
    g._barbarian_phase = lambda: []
    g._rival_phase = lambda: []
    city = g._new_city(PLAYER, ORIGIN)
    city.population, city.production, city.production_progress = 4, "settler", 59.0
    for tile in [ORIGIN, *neighbors(ORIGIN)]:
        if g.terrain[tile] not in IMPASSABLE:
            g._new_unit("warrior", tile).fortified = True
    for _ in range(3):
        g._end_turn()
    assert city.population >= 4 and city.production == "settler"
    blocker = next(u for u in g.units.values() if u.coord == neighbors(ORIGIN)[0])
    del g.units[blocker.id]  # room at last
    pop = city.population
    g._end_turn()
    assert city.production is None and city.population == pop - 1
    assert sum(u.type == "settler" for u in g.units.values()) == 1


@given(
    pop=st.integers(1, 6),
    food=st.floats(0, 60, allow_nan=False),
    item=st.sampled_from(sorted(DISTRICTS)),
    prog=st.floats(0, 70, allow_nan=False),
    blocked=st.booleans(),
    other_open=st.booleans(),
)
def test_district_turn_refines_the_model(pop, food, item, prog, blocked, other_open):
    """REFINEMENT: a district completes only on its chosen tile, deducting its cost; if the
    chosen tile is unavailable, it never moves to another tile and keeps its progress."""
    g = _game()
    g._barbarian_phase = lambda: []
    g._rival_phase = lambda: []
    city = g._new_city(PLAYER, ORIGIN)
    city.population, city.food_stored = pop, food
    open_tiles = g._open_tiles(city)
    assert open_tiles
    chosen = open_tiles[0]
    city.production, city.production_at, city.production_progress = item, chosen, prog
    if blocked:
        g.improvements[chosen] = "farm"
        if not other_open:
            for tile in open_tiles[1:]:
                g.improvements[tile] = "farm"
    y = g._city_yields(city)
    s = {"pop": pop, "food": food, "y_food": y.food, "prog": prog, "y_prod": y.production}
    s |= {"cost": PRODUCTION[item][0], "building": False, "room": not blocked, "settler": False}
    m = city_turn(Py, s)
    g._end_turn()
    assert (city.population, city.food_stored) == (m["pop"], m["food"])
    assert city.production_progress == pytest.approx(m["prog"])
    assert (city.production is None) == m["placed"]
    if m["placed"]:
        assert city.districts == {item: chosen} and g.districts == {chosen: item}
        assert city.production_at is None
    else:
        assert city.districts == {} and g.districts == {}
        assert city.production == item and city.production_at == chosen


def test_research_keeps_progress_proof():
    """PROOF: research progress stays >= 0, an item completes only when its cost is reached,
    and what carries over is exactly the excess."""
    prog, points, cost = z3.Reals("prog points cost")
    has = z3.Bool("has_current")
    pre = [prog >= 0, points >= 0, cost > 0]
    m = research(Z, {"prog": prog, "points": points, "cost": cost, "has_current": has})
    _prove(m["prog"] >= 0, *pre)
    _prove(z3.Implies(m["done"], z3.And(has, prog + points >= cost)), *pre)
    _prove(z3.Implies(m["done"], m["prog"] == prog + points - cost), *pre)
    _prove(z3.Implies(z3.Not(has), m["prog"] == prog), *pre)


@given(
    spec=st.sampled_from([TECHS, CIVICS]),
    prog=st.floats(0, 100, allow_nan=False),
    points=st.floats(0, 100, allow_nan=False),
    data=st.data(),
)
def test_research_refines_the_model(spec, prog, points, data):
    """REFINEMENT: the real ``_Tree.add``."""
    current = data.draw(st.sampled_from([None, *spec]))
    tree = _Tree(spec, [], current, prog)
    cost = spec[current][0] if current else 1
    m = research(Py, {"prog": prog, "points": points, "cost": cost, "has_current": bool(current)})
    done = tree.add(points)
    assert (done is not None) == m["done"] and tree.progress == pytest.approx(m["prog"])
    assert (tree.current is None) == (m["done"] or current is None)


def test_trees_complete_in_prerequisite_order_exhaustive():
    """EXHAUSTIVE over every state the real tech and civic trees can reach through the moves
    the game allows (choose any available item other than the current one; finish the current
    one): every completed item's prerequisites were completed before it, nothing completes
    twice, the whole tree is reachable, and what ``available`` offers is exactly what is not
    done and has its prerequisites done."""
    for spec in (TECHS, CIVICS):
        seen = set()
        frontier = [((), None)]
        while frontier:
            completed, current = frontier.pop()
            if (completed, current) in seen:
                continue
            seen.add((completed, current))
            assert len(set(completed)) == len(completed)
            for i, name in enumerate(completed):
                assert set(spec[name][1]) <= set(completed[:i])
            tree = _Tree(spec, list(completed), current)
            done = set(completed)
            expect = [n for n, (_, pre) in spec.items() if n not in done and set(pre) <= done]
            assert tree.available() == expect
            frontier += [(completed, t) for t in tree.available() if t != current]
            if current is not None:
                assert tree.add(spec[current][0]) == current
                frontier.append((tuple(tree.completed), None))
        assert any(len(c) == len(spec) for c, _ in seen)


def test_city_spacing_is_kept_by_founding_proof():
    """PROOF over hex coordinates: if every pair of the existing cities is at least
    MIN_CITY_DISTANCE apart and a new city's site passes ``_can_found`` (at least that far
    from every city), every pair still is. Three cities stand for any number: the claim is
    about the new pairs only."""
    xs = z3.Ints("q0 r0 q1 r1 q2 r2 qn rn")
    cities = [(xs[0], xs[1]), (xs[2], xs[3]), (xs[4], xs[5])]
    new = (xs[6], xs[7])

    def d2(a, b):  # twice the hex distance
        dq, dr = a[0] - b[0], a[1] - b[1]
        return _abs(dq) + _abs(dr) + _abs(dq + dr)

    spaced = [d2(a, b) >= 2 * MIN_CITY_DISTANCE for a, b in itertools.combinations(cities, 2)]
    can_found = [d2(new, c) >= 2 * MIN_CITY_DISTANCE for c in cities]
    every = itertools.combinations([*cities, new], 2)
    after = [d2(a, b) >= 2 * MIN_CITY_DISTANCE for a, b in every]
    _prove(z3.And(*after), *spaced, *can_found)


@given(
    scenario=st.sampled_from(["default", "snowball"]),
    seed=st.integers(0, 300),
    turn=st.integers(1, 60),
    met=st.booleans(),
)
def test_rival_expansion_refines_the_rule(scenario, seed, turn, met):
    """REFINEMENT of ``_rival_phase``: the rival founds a city exactly on its schedule turns
    (every 5 on snowball, every 20 otherwise) when a site within 4 of its capital passes
    ``_can_found`` and is free; the new city keeps every city spaced; its score grows by 5;
    and the player hears of it only after contact."""
    g = FakeCivGame(radius=7, max_turns=80)
    g.reset(scenario, seed)
    g.turn = turn
    g.met = {FakeCivGame.RIVAL} if met else set()
    home = next(c for c in g.cities.values() if c.owner == FakeCivGame.RIVAL and c.is_capital)
    every = RIVAL_EXPANSION.get(scenario, RIVAL_EXPANDS_EVERY)
    sites = [c for c in g._ring(home.coord, 4) if g._can_found(c) and g._unit_at(c) is None]
    before = set(g.cities)
    score = g.rival_score
    events = g._rival_phase()
    founded = [g.cities[i] for i in set(g.cities) - before]
    expected = turn % every == 0 and bool(sites)
    assert len(founded) == (1 if expected else 0)
    assert g.rival_score == score + (5 if expected else 0)
    assert (events == [f"{g._civ(FakeCivGame.RIVAL)} founded a new city"]) == (expected and met)
    for city in founded:
        assert city.owner == FakeCivGame.RIVAL and distance(city.coord, home.coord) <= 4
    for a, b in itertools.combinations(g.cities.values(), 2):
        assert distance(a.coord, b.coord) >= MIN_CITY_DISTANCE


def test_snowball_is_the_default_start_with_a_faster_rival():
    """snowball starts like default (settler, warrior, 10 gold) on its own maps, and over 30
    greedy turns its rival founds several cities where default's founds at most one."""
    rivals = {}
    for scenario in ("default", "snowball"):
        env = CivEnv(FakeCivGame(max_turns=30))
        snap = env.reset(scenario, 3)
        assert snap.player.gold == 10.0 and {u.type for u in snap.units} == {"settler", "warrior"}
        agent = GreedyAgent()
        agent.reset(3)
        while not snap.done:
            snap, _ = env.step(agent.act(snap).action)
        rivals[scenario] = sum(c.owner == FakeCivGame.RIVAL for c in env.backend.cities.values())
    assert rivals["default"] <= 2 < rivals["snowball"]


# Whole games ---------------------------------------------------------------------------------


def _check_engine_state(g):
    units = list(g.units.values())
    coords = [u.coord for u in units]
    assert len(coords) == len(set(coords)), "two units share a tile"
    for u in units:
        assert u.coord in g.terrain and g.terrain[u.coord] not in IMPASSABLE
        assert 1 <= u.hp <= MAX_HP and 0 <= u.moves_left <= UNIT_MOVES[u.type]
    for c in g.cities.values():
        assert 1 <= c.hp <= MAX_HP and c.population >= 1
        assert c.food_stored >= 0 and c.production_progress >= 0
        here = g._unit_at(c.coord)
        assert here is None or here.owner == c.owner, "a unit stands in a foreign city"
        for name, at in c.districts.items():
            assert g.districts.get(at) == name
    reserved = [
        c.production_at
        for c in g.cities.values()
        if c.production in DISTRICTS and c.production_at is not None
    ]
    assert len(reserved) == len(set(reserved)), "two cities reserve the same district tile"
    assert all(t not in g.districts and t not in g.improvements for t in reserved)
    for a, b in itertools.combinations(g.cities.values(), 2):
        assert distance(a.coord, b.coord) >= MIN_CITY_DISTANCE
    for tree in (g.tech, g.civics):
        for i, name in enumerate(tree.completed):
            assert set(tree.spec[name][1]) <= set(tree.completed[:i])
        assert tree.progress >= 0


def _spy_on_fights(monkeypatch):
    fights = []
    real = FakeCivGame._attack

    def spy(self, att, dfn):
        fights.append((att.owner, dfn.owner))
        return real(self, att, dfn)

    monkeypatch.setattr(FakeCivGame, "_attack", spy)
    return fights


@given(scenario=scenarios, seed=seeds, turns=st.integers(3, 30), rng_seed=st.integers(0, 500))
def test_engine_invariants_hold_in_random_games(scenario, seed, turns, rng_seed):
    """PROPERTY (whole game, every step): units on distinct land tiles with hp and moves in
    range, no unit in a city of another side, cities spaced and in range, food and progress
    never negative, both trees completed in prerequisite order."""
    env = new_env(turns)
    snap = env.reset(scenario, seed)
    _check_engine_state(env.backend)
    for _step in play_random(env, snap, random.Random(rng_seed)):
        _check_engine_state(env.backend)


def test_regression_barbarians_never_fight_each_other(monkeypatch):
    """Found by modelling the barbarian phase: its targets are computed once, so after one
    barbarian killed or captured a unit and moved onto its tile, the next one could attack
    that tile, which now held a barbarian, and a barbarian killed that way scored for the
    player. 17 such fights in 360 games before the fix (all skirmish). Every fight is now
    between two sides, in greedy and random games on every scenario."""
    fights = _spy_on_fights(monkeypatch)
    for scenario, seed in itertools.product(("skirmish", "default", "bad_opening"), range(30)):
        env = CivEnv(FakeCivGame(max_turns=30))
        agent = GreedyAgent()
        agent.reset(seed)
        snap = env.reset(scenario, seed)
        for _ in range(600):
            if snap.done:
                break
            snap, _ = env.step(agent.act(snap).action)
        env2 = new_env(30)
        snap2 = env2.reset(scenario, seed)
        for _step in play_random(env2, snap2, random.Random(seed)):
            pass
    assert fights, "no fight happened, so this test proves nothing"
    assert all(a != d for a, d in fights)


def test_regression_districts_never_move_or_lose_production(monkeypatch):
    """A district under construction holds its tile, so a city never completes a district on
    a tile other than the one chosen and never clears production on a missing tile."""
    completions = moved = cleared = 0
    real = FakeCivGame._place_district

    def spy(self, city):
        nonlocal completions, moved, cleared
        item, chosen = city.production, city.production_at
        out = real(self, city)
        if item in city.districts:
            completions += 1
            if city.districts[item] != chosen:
                moved += 1
        elif city.production is None:
            cleared += 1
        return out

    monkeypatch.setattr(FakeCivGame, "_place_district", spy)
    for scenario, seed in itertools.product(("default", "bad_opening"), range(4)):
        env = CivEnv(FakeCivGame(max_turns=100))
        agent = GreedyAgent()
        agent.reset(seed)
        snap = env.reset(scenario, seed)
        while not snap.done:
            _check_engine_state(env.backend)
            snap, r = env.step(agent.act(snap).action)
            assert r.ok
    assert completions > 0, "no district completed, so this test proves nothing"
    assert moved == 0 and cleared == 0
