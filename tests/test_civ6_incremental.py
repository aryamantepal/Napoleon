"""Incremental snapshot refresh against a full re-read (issue #92).

``Civ6Backend(incremental=True)`` re-reads only what an action can have changed. Every
snapshot it gives must equal (pydantic ``==``, ``legal_actions`` included) a cold full read of
the same game. ``ScriptedSource`` returns copies on every read, as civ6-mcp does, so a stale
cached read shows up as a difference.

The source runs with ``fog=True``, so a read shows what a move reveals or a used-up builder
stops seeing, and buildings, improvements and policies change city yields. What it cannot
model, so nothing here tests it: goody huts, first contact, enemy units that move, border
growth, tech boosts, strategic resources. ``test_a_surprise_widens_the_read`` fakes only the
game-visible part of a hut (gold and a new unit) to check the tripwire.
"""

import asyncio
import re
from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from napoleon.civ6 import Civ6Backend
from napoleon.civ6 import incremental as inc
from napoleon.civ6.backend import IncrementalMismatch
from napoleon.civ6.profile import ReadProfiler, summarize
from napoleon.civ6.scripted import ScriptedSource
from napoleon.schema import (
    EndTurn,
    ImproveTile,
    MakeTradeRoute,
    MoveUnit,
    Purchase,
    RemoveFeature,
    SetCivic,
    SetGovernment,
    SetPolicy,
    SetProduction,
    SetResearch,
    UnitCommand,
)

SAVES = {"default": "napoleon_default"}
GREEN = {"get_game_overview", "end_turn_blockers", "ready_unit_ids"}  # every plan reads these
TRADE = {"get_trade_routes", "get_trade_destinations"}
POLICIES = {"get_policies", "available_governments"}
TILES = {"get_map_area", "get_district_advisor"}
ALL = None  # a full read


class Scene:
    """A backend and its source in a state where every kind of action is possible."""

    def __init__(self, **backend_args) -> None:
        self.lines: list[str] = []
        self.source = ScriptedSource(fog=True)
        profiler = ReadProfiler(self.lines.append)
        self.backend = Civ6Backend(
            profiler.wrap(self.source),
            SAVES,
            max_turns=200,
            incremental=True,
            profiler=profiler,
            **backend_args,
        )
        self.backend.reset("default", 0)
        snap = self.backend.snapshot()
        settler = next(u for u in snap.units if u.type == "settler")
        assert self.backend.apply(UnitCommand(unit_id=settler.id, command="found_city")).ok
        city = self.source.cities[self.backend.snapshot().cities[0].id]
        self.city_id = city.city_id
        self.warrior = self.source.units[65538]
        self.source.gold = 500.0
        self.mine = self.source.give_builder(city.x - 1, city.y)  # a hill: a mine fits
        self.chop = self.source.give_builder(city.x - 1, city.y - 1)  # a forest
        self.trader = self.source.give_trader(city.x, city.y)
        extra = self.source.give_builder(city.x + 9, city.y)  # a second city to trade with
        extra.unit_type = "UNIT_SETTLER"
        asyncio.run(self.source.found_city(extra.unit_index))
        self.city2_id = max(self.source.cities)
        self.backend.refresh()

    def reads(self, since: int) -> list[str]:
        """Names of the reads made since ``len(self.lines)`` was ``since``."""
        found = (re.match(r"PROFILE kind=read name=(\S+)", line) for line in self.lines[since:])
        return [m[1] for m in found if m]

    def step(self, action) -> list[str]:
        """Apply an action; return the reads it caused."""
        self.backend.snapshot()  # a read the setup left pending is not the action's
        start = len(self.lines)
        assert self.backend.apply(action).ok
        return self.reads(start)

    def full_reads(self) -> Counter:
        start = len(self.lines)
        self.backend.full_read()
        return Counter(self.reads(start))

    def legal(self, kind, **fields):
        found = [
            a
            for a in self.backend.snapshot().legal_actions
            if isinstance(a, kind) and all(getattr(a, k) == v for k, v in fields.items())
        ]
        assert found, f"no legal {kind.__name__} {fields}"
        return found[0]

    def ready_to_end(self) -> None:
        for c in self.source.cities.values():
            c.currently_building = "UNIT_WARRIOR"
        self.source.research, self.source.civic = "TECHNOLOGY_POTTERY", "CIVIC_CODE_OF_LAWS"
        self.source.slots = ["POLICY_URBAN_PLANNING", "POLICY_DISCIPLINE"]
        self.source.orders = set(self.source.units)
        self.backend.refresh()


def same_as_full(scene: Scene) -> None:
    backend = scene.backend
    snap = backend.snapshot()
    full, look = backend.full_read()
    assert snap == full
    assert snap.legal_actions == full.legal_actions
    assert backend._lookup == look


def warrior_move(s: Scene):
    return s.legal(MoveUnit, unit_id=s.warrior.unit_id)


def attack(s: Scene):
    s.warrior.x, s.warrior.y = 11, 9  # beside the barbarian at (12, 9)
    s.backend.refresh()
    barbarian = next(u for u in s.backend.snapshot().units if u.owner == 63)
    return MoveUnit(unit_id=s.warrior.unit_id, to=barbarian.coord)


def government(s: Scene):
    s.source.turn = 6
    s.backend.refresh()
    return s.legal(SetGovernment, government="oligarchy")


def end_turn(s: Scene):
    s.ready_to_end()
    return EndTurn()


def found_city(s: Scene):
    settler = s.source.give_builder(15, 5)
    settler.unit_type = "UNIT_SETTLER"
    s.backend.refresh()
    return UnitCommand(unit_id=settler.unit_id, command="found_city")


# key -> (action for a scene, reads it may make; None = everything)
CASES = {
    "move": (warrior_move, GREEN | {"get_units", "get_tech_civics", "get_diplomacy"} | TILES),
    "attack": (attack, ALL),
    "found_city": (found_city, ALL),
    "fortify": (
        lambda s: UnitCommand(unit_id=s.warrior.unit_id, command="fortify"),
        GREEN | {"get_units"},
    ),
    "skip": (
        lambda s: UnitCommand(unit_id=s.warrior.unit_id, command="skip"),
        GREEN | {"get_units"},
    ),
    "set_production": (
        lambda s: SetProduction(city_id=s.city_id, item="monument"),
        GREEN | {"get_cities", "list_city_production", "get_district_advisor"},
    ),
    "set_production_at": (
        lambda s: next(
            a
            for a in s.backend.snapshot().legal_actions
            if isinstance(a, SetProduction) and a.at is not None and a.city_id == s.city_id
        ),
        GREEN | {"get_cities", "list_city_production", "get_map_area", "get_district_advisor"},
    ),
    "purchase_unit": (
        lambda s: Purchase(city_id=s.city_id, item="warrior"),
        GREEN | {"get_cities", "get_units", "list_city_production", "get_map_area"} | TRADE,
    ),
    "purchase_building": (
        lambda s: Purchase(city_id=s.city_id, item="monument"),
        GREEN | {"get_cities", "list_city_production", "get_map_area"} | POLICIES | TRADE,
    ),
    "set_research": (lambda s: SetResearch(tech="pottery"), GREEN | {"get_tech_civics"}),
    "set_civic": (lambda s: SetCivic(civic="code_of_laws"), GREEN | {"get_tech_civics"}),
    "improve_tile": (
        lambda s: ImproveTile(unit_id=s.mine.unit_id, improvement="mine"),
        GREEN | {"get_units", "get_cities", "get_map_area", "get_district_advisor"},
    ),
    "remove_feature": (
        lambda s: RemoveFeature(unit_id=s.chop.unit_id),
        GREEN | {"get_units", "get_cities", "get_map_area", "get_district_advisor"},
    ),
    "make_trade_route": (
        lambda s: MakeTradeRoute(unit_id=s.trader.unit_id, target_city_id=s.city2_id),
        GREEN
        | {"get_units", "get_cities", "get_tech_civics", "get_diplomacy", "get_map_area"}
        | TRADE
        | {"get_district_advisor"},
    ),
    "set_policy": (
        lambda s: s.legal(SetPolicy),
        GREEN
        | {"get_units", "get_cities", "get_tech_civics", "list_city_production"}
        | POLICIES
        | TRADE,
    ),
    "set_government": (government, ALL),
    "end_turn": (end_turn, ALL),
}


def test_every_plan_has_a_case():
    assert set(CASES) == set(inc.PLANS)


@pytest.mark.parametrize("key", sorted(CASES))
def test_incremental_snapshot_equals_a_full_read(key):
    scene = Scene()
    make, allowed = CASES[key]
    action = make(scene)
    assert inc.action_key(action, scene.backend._lookup) == key
    done = scene.step(action)
    same_as_full(scene)
    full = scene.full_reads()  # of the game as the action left it
    if allowed is ALL:
        assert Counter(done) == full, f"{key} should read everything"
    else:
        assert set(done) <= allowed, f"{key} read {sorted(set(done) - allowed)} outside its plan"
        assert len(done) < sum(full.values())


def test_a_move_keeps_the_map_areas_far_from_it():
    scene = Scene()
    full = scene.full_reads()["get_map_area"]
    done = scene.step(warrior_move(scene))
    assert 0 < done.count("get_map_area") < full  # the second city's area is not read again


def test_a_failed_action_is_followed_by_a_full_read():
    scene = Scene()
    scene.backend.snapshot()
    assert not scene.backend.apply(SetResearch(tech="nope")).ok  # the game refuses it
    start = len(scene.lines)
    scene.backend.snapshot()
    assert Counter(scene.reads(start)) == scene.full_reads()


def test_a_surprise_widens_the_read():
    """A goody hut pays gold and a unit: the move's plan did not read those, the tripwire does."""
    scene = Scene()
    scene.backend.log = (messages := []).append
    original = scene.source.move_unit

    async def hut(index, x, y):
        reply = await original(index, x, y)
        scene.source.gold += 25
        scene.source.give_builder(1, 1)
        return reply

    scene.source.move_unit = hut
    done = scene.step(warrior_move(scene))
    assert "list_city_production" in done and "get_policies" in done  # a full read
    assert any("overview.gold" in m and "reading everything" in m for m in messages)
    same_as_full(scene)


def test_verify_raises_on_a_wrong_plan(monkeypatch):
    scene = Scene(verify="raise")
    monkeypatch.setitem(inc.PLANS, "set_production", inc._plan())  # forgets the city's change
    with pytest.raises(IncrementalMismatch, match="cities"):
        scene.backend.apply(SetProduction(city_id=scene.city_id, item="monument"))


def test_verify_logs_and_carries_on_with_the_full_read(monkeypatch):
    scene = Scene(verify="log")
    scene.backend.log = (messages := []).append
    monkeypatch.setitem(inc.PLANS, "set_production", inc._plan())
    assert scene.backend.apply(SetProduction(city_id=scene.city_id, item="monument")).ok
    assert scene.backend.mismatches == 1 and "MISMATCH after:set_production" in messages[0]
    assert scene.backend.snapshot().cities[0].production == "monument"  # the full read won
    same_as_full(scene)


def test_verify_stays_quiet_when_the_plan_is_right():
    scene = Scene(verify="raise")
    for key in ("move", "set_production", "improve_tile", "set_research"):
        scene.step(CASES[key][0](scene))
    assert scene.backend.mismatches == 0


def test_the_default_backend_still_reads_everything_each_time():
    lines: list[str] = []
    profiler = ReadProfiler(lines.append)
    source = ScriptedSource()
    backend = Civ6Backend(profiler.wrap(source), SAVES, max_turns=12, profiler=profiler)
    backend.reset("default", 0)
    snap = backend.snapshot()
    backend.apply(UnitCommand(unit_id=snap.units[1].id, command="skip"))
    assert not any("name=incremental" in line for line in lines)
    assert all("name=full" in line for line in lines if "kind=snapshot" in line)


# Fog: what an action shows or hides far from where it happened ------------------------


def fogged(units: dict[int, tuple[int, int]], city: tuple[int, int] | None = None):
    """A checked backend (``verify="raise"``) on a fogged game with no barbarian; the given
    units (65537 the settler, 65538 the warrior) stand where asked, and a city if asked."""
    source = ScriptedSource(barbarian_at=None, fog=True)
    backend = Civ6Backend(source, SAVES, max_turns=200, verify="raise")
    backend.reset("default", 0)
    if city is not None:
        source.units[65537].x, source.units[65537].y = city
        asyncio.run(source.found_city(1))
        source.give_builder(*city).unit_type = "UNIT_SETTLER"  # the settler stand-in below
    for uid, (x, y) in units.items():
        source.units[uid].x, source.units[uid].y = x, y
    backend.refresh()
    return source, backend


def test_a_move_rereads_a_far_map_area_that_its_sight_reaches():
    """The warrior steps onto a hill (sight 3) and sees (11, 4), the corner of the map area
    around the settler at (13, 6). The two units are 7 tiles apart, past that area's radius
    plus the reach, but civ6-mcp's map areas are squares, whose corners lie further out."""
    source, backend = fogged({65538: (7, 3), 65537: (13, 6)})
    assert (11, 4) not in source.revealed
    to = coord_of(8, 3)
    assert MoveUnit(unit_id=65538, to=to) in backend.snapshot().legal_actions
    assert backend.apply(MoveUnit(unit_id=65538, to=to)).ok  # verify="raise" checks it
    assert (11, 4) in source.revealed
    assert backend.mismatches == 0


def test_a_builder_used_up_takes_its_sight_with_it():
    """A builder on a hill (sight 3) with one charge left builds a mine and is gone. (4, 7),
    which only it saw, goes back to fog in the map area around the warrior at (6, 9)."""
    source, backend = fogged({65538: (6, 9)}, city=(6, 3))
    builder = source.give_builder(6, 4)
    builder.build_charges = 1
    backend.refresh()
    tile = next(t for t in backend.snapshot().tiles if t.coord == coord_of(4, 7))
    assert tile.visible
    assert backend.apply(ImproveTile(unit_id=builder.unit_id, improvement="mine")).ok
    tile = next(t for t in backend.snapshot().tiles if t.coord == coord_of(4, 7))
    assert not tile.visible
    assert backend.mismatches == 0


# The table's own logic, where ScriptedSource has nothing to show ----------------------


def raw_with(unit_type, resource=None):
    from types import SimpleNamespace as NS

    from napoleon.civ6.translate import RawState

    return RawState(
        overview=None,
        units=[NS(unit_id=7, x=5, y=5, unit_type=unit_type)],
        cities=[],
        tech=None,
        tiles=[NS(x=5, y=5, resource=resource)],
    )


def test_improving_a_resource_rereads_every_production_list():
    from napoleon.civ6.translate import Lookup

    act = ImproveTile(unit_id=7, improvement="mine")
    plain = inc.plan_for(act, raw_with("UNIT_BUILDER"), Lookup())
    iron = inc.plan_for(act, raw_with("UNIT_BUILDER", "RESOURCE_IRON"), Lookup())
    assert inc.Read.PRODUCTION not in plain.reads
    assert inc.Read.PRODUCTION in iron.reads


def test_a_trader_acting_rereads_trade():
    from napoleon.civ6.translate import Lookup

    move = MoveUnit(unit_id=7, to=coord_of(6, 5))
    assert inc.Read.TRADE in inc.plan_for(move, raw_with("UNIT_TRADER"), Lookup()).reads
    assert inc.Read.TRADE not in inc.plan_for(move, raw_with("UNIT_WARRIOR"), Lookup()).reads


def test_an_acting_unit_the_last_read_lacks_means_a_full_read():
    from napoleon.civ6.translate import Lookup

    stranger = UnitCommand(unit_id=99, command="skip")
    assert inc.plan_for(stranger, raw_with("UNIT_WARRIOR"), Lookup()) is inc.FULL


def coord_of(x, y):
    from napoleon.civ6.coords import offset_to_axial

    return offset_to_axial(x, y)


def test_a_move_dirties_the_map_areas_it_can_have_changed_and_no_others():
    plan = inc.Plan(frozenset(), near=inc.MOVE_REACH, origin=(10, 10))
    reach = inc.MOVE_REACH
    assert inc.is_dirty(plan, None, (10, 10), 2)
    assert inc.is_dirty(plan, None, (10 + 2 + reach, 10), 2)  # areas just touch the reach
    edge = (10 + 2 + reach + 1, 10)  # one tile past the reach
    assert not inc.is_dirty(plan, None, edge, 2)
    assert inc.is_dirty(plan, (11, 10), edge, 2)  # a move of one tile reaches one tile further
    assert not inc.is_dirty(inc.Plan(frozenset()), (11, 10), (10, 10), 2)  # no near: none dirty


# Random play -----------------------------------------------------------------------


@given(st.lists(st.integers(0, 10**6), min_size=50, max_size=50))
def test_random_legal_steps_match_a_full_read_at_every_step(picks):
    """Fifty random legal actions (the turn ends one time in eight), each snapshot checked."""
    scene = Scene()
    backend = scene.backend
    for pick in picks:
        snap = backend.snapshot()
        if snap.done:
            break
        legal = list(snap.legal_actions)
        action = EndTurn() if EndTurn() in legal and pick % 8 == 0 else legal[pick % len(legal)]
        backend.apply(action)  # a refused action is allowed; the next read must still match
        same_as_full(scene)


# Profiling -------------------------------------------------------------------------


def test_profile_lines_name_each_read_and_summarize():
    scene = Scene()
    scene.step(warrior_move(scene))
    text = "\n".join(scene.lines)
    assert re.search(r"^PROFILE kind=read name=get_units ms=[\d.]+ phase=after:move$", text, re.M)
    assert re.search(r"^PROFILE kind=act name=move_unit ms=[\d.]+ phase=after:move$", text, re.M)
    assert re.search(r"^PROFILE kind=snapshot name=incremental .* reads=\d+$", text, re.M)
    table = summarize(text)
    assert "| get_map_area |" in table and "| move_unit |" in table
    assert "mean snapshot after a non-end-turn action" in table


def test_verification_reads_are_not_profiled():
    plain, checked = Scene(), Scene(verify="raise")
    plain.step(warrior_move(plain))
    checked.step(warrior_move(checked))
    a = [line for line in plain.lines if "kind=snapshot name=incremental" in line][-1]
    b = [line for line in checked.lines if "kind=snapshot name=incremental" in line][-1]
    assert re.search(r"reads=(\d+)", a)[1] == re.search(r"reads=(\d+)", b)[1]


def test_cli_flags_on_the_scripted_backend(tmp_path, capsys):
    from napoleon.cli import main

    args = ["run", "--backend", "civ6-scripted", "--agent", "greedy", "--turns", "8"]
    out = tmp_path / "run.jsonl"
    assert main([*args, "--out", str(out), "--verify-incremental", "raise", "--profile-reads"]) == 0
    err = capsys.readouterr().err
    assert "PROFILE kind=read" in err and "MISMATCH" not in err
    assert main([*args, "--out", str(tmp_path / "b.jsonl"), "--incremental"]) == 0
    assert "PROFILE" not in capsys.readouterr().err
    assert main(["run", "--agent", "greedy", "--turns", "2", "--incremental"]) == 2
