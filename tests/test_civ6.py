"""The civ6-mcp backend against a scripted stand-in for the game."""

import asyncio

import pytest

from napoleon.agents import GreedyAgent, RandomAgent
from napoleon.civ6 import Civ6Backend
from napoleon.civ6.coords import axial_to_offset, offset_to_axial
from napoleon.civ6.names import short
from napoleon.civ6.scripted import ScriptedSource
from napoleon.env import CivEnv
from napoleon.hexgrid import distance
from napoleon.recording import load_run
from napoleon.runner import run_game
from napoleon.schema import (
    ImproveTile,
    MoveUnit,
    RemoveFeature,
    SetCivic,
    SetGovernment,
    SetPolicy,
    SetProduction,
    SetResearch,
    UnitCommand,
)

SAVES = {"default": "napoleon_default"}


def make() -> tuple[CivEnv, ScriptedSource]:
    source = ScriptedSource()
    return CivEnv(Civ6Backend(source, SAVES, max_turns=12)), source


def own(snap, kind):
    return next(u for u in snap.units if u.owner == snap.player.id and u.type == kind)


@pytest.mark.parametrize("x,y", [(0, 0), (5, 3), (10, 10), (7, 8), (23, 19)])
def test_coordinates_round_trip(x, y):
    assert axial_to_offset(offset_to_axial(x, y)) == (x, y)


def test_offset_neighbors_are_one_step_apart():
    # odd-r: on an odd row, (x+1, y±1) are neighbors; on an even row, (x-1, y±1) are.
    assert distance(offset_to_axial(4, 3), offset_to_axial(5, 4)) == 1
    assert distance(offset_to_axial(4, 4), offset_to_axial(3, 5)) == 1
    assert distance(offset_to_axial(4, 4), offset_to_axial(5, 5)) == 2


def test_short_names():
    assert short("UNIT_WARRIOR") == "warrior"
    assert short("TECHNOLOGY_BRONZE_WORKING") == "bronze_working"
    assert short("TERRAIN_GRASS_HILLS") == "grass_hills"
    assert short("NONE") is None


def test_unknown_scenario_and_bad_save():
    backend = Civ6Backend(ScriptedSource(), {"default": "missing"})
    with pytest.raises(ValueError):
        backend.reset("bad_opening", 0)
    with pytest.raises(RuntimeError):
        backend.reset("default", 0)


def test_first_snapshot():
    env, _ = make()
    snap = env.reset()
    assert snap.turn == 1
    assert snap.player.civ == "France"
    assert {u.type for u in snap.units if u.owner == 0} == {"settler", "warrior"}
    barb = [u for u in snap.units if u.owner == 63]
    assert len(barb) == 1 and barb[0].id < 0
    assert {b.kind for b in snap.blockers} == {"unit_needs_orders"}
    assert snap.tech.available == ("pottery", "mining")
    assert all(
        t.terrain in ("grass", "plains", "plains_hills", "grass_mountain", "ocean")
        for t in snap.tiles
    )
    assert UnitCommand(unit_id=own(snap, "settler").id, command="found_city") in snap.legal_actions


def test_mountains_are_not_legal_moves():
    env, _ = make()
    snap = env.reset()
    mountains = {t.coord for t in snap.tiles if "mountain" in t.terrain}
    moves = {a.to for a in snap.legal_actions if isinstance(a, MoveUnit)}
    assert not mountains & moves


def test_moves_never_stack_two_units_of_one_class():
    from napoleon.civ6.translate import _formation

    env, _ = make()
    snap = env.reset()
    mine = [u for u in snap.units if u.owner == snap.player.id]
    by_id = {u.id: u for u in mine}
    held = {(_formation(u.type), u.coord) for u in mine}
    for a in snap.legal_actions:
        if isinstance(a, MoveUnit):
            kind = _formation(by_id[a.unit_id].type)
            assert kind is None or (kind, a.to) not in held


def test_actions_map_onto_civ6_mcp_calls():
    env, source = make()
    snap = env.reset()
    settler, warrior = own(snap, "settler"), own(snap, "warrior")

    _, r = env.step(UnitCommand(unit_id=settler.id, command="found_city"))
    assert r.ok and source.calls[-1] == ("found_city", 1)
    snap = env.observe()
    city = snap.cities[0]
    assert city.is_capital and city.name == "Paris"
    kinds = {b.kind for b in snap.blockers}
    assert {"city_needs_production", "research_needed", "civic_needed"} <= kinds

    # A district is offered with a tile, never without one.
    sets = [a for a in snap.legal_actions if isinstance(a, SetProduction)]
    assert {a.item for a in sets if a.at is None} == {"warrior", "settler", "builder", "monument"}
    assert {a.item for a in sets if a.at is not None} == {"campus"}
    env.step(SetProduction(city_id=city.id, item="monument"))
    assert source.calls[-1] == ("set_city_production", city.id, "BUILDING", "BUILDING_MONUMENT")
    env.step(SetResearch(tech="pottery"))
    assert source.calls[-1] == ("set_research", "TECHNOLOGY_POTTERY")
    env.step(SetCivic(civic="code_of_laws"))
    assert source.calls[-1] == ("set_civic", "CIVIC_CODE_OF_LAWS")
    snap = env.observe()
    assert snap.tech.current == "pottery"

    # A move onto the barbarian's tile is an attack. The warrior starts at plot (11, 10)
    # and the barbarian waits at (12, 9), two steps away through (11, 9).
    barb = next(u for u in snap.units if u.owner == 63)
    assert axial_to_offset(barb.coord) == (12, 9)
    _, r = env.step(MoveUnit(unit_id=warrior.id, to=offset_to_axial(11, 9)))
    assert r.ok and source.calls[-1] == ("move_unit", 2, 11, 9)
    attack = MoveUnit(unit_id=warrior.id, to=barb.coord)
    assert attack in env.observe().legal_actions
    _, r = env.step(attack)
    assert r.ok and source.calls[-1] == ("attack_unit", 2, 12, 9)
    assert not [u for u in env.observe().units if u.owner == 63]


def test_game_refusal_becomes_a_failed_step():
    env, source = make()
    snap = env.reset()
    warrior = own(snap, "warrior")
    env.step(UnitCommand(unit_id=warrior.id, command="found_city"))  # not legal for a warrior
    assert all(c[0] != "found_city" for c in source.calls)
    source.units[warrior.id].moves_remaining = 0.0  # the game changed under us
    move = next(
        a for a in snap.legal_actions if isinstance(a, MoveUnit) and a.unit_id == warrior.id
    )
    _, r = env.step(move)
    assert not r.ok and "NO_MOVES" in r.error


def test_other_blockers_do_not_stop_end_turn():
    env, _ = make()
    snap = env.reset()
    agent = GreedyAgent()
    saw_other = False
    while not snap.done and snap.turn < 5:
        saw_other |= any(b.kind == "other" for b in snap.blockers)
        snap, _ = env.step(agent.act(snap).action)
    assert saw_other
    assert snap.turn == 5


def test_runs_record_through_the_civ6_backend(tmp_path):
    env, _ = make()
    m = run_game(env, RandomAgent(), tmp_path / "c.jsonl", backend="civ6-scripted")
    run = load_run(tmp_path / "c.jsonl")
    assert run.footer is not None and run.footer.reason == "done"
    assert m.turns_played >= 10


def _connect_scripted(monkeypatch):
    """Stand in for the live connection: a scripted game that has every default save."""
    import napoleon.civ6.live as live
    from napoleon.civ6 import DEFAULT_SAVES

    seen = {}

    def connect(saves, port=4318, max_turns=None, attach=False):
        source = ScriptedSource()
        civbench = ("0A_GROUND_CONTROL", "0B_SNOWFLAKE", "0C_CRY_HAVOC")
        source.saves = {name: "default" for name in (*DEFAULT_SAVES.values(), *civbench)}
        seen["saves"], seen["source"] = dict(saves), source
        return Civ6Backend(source, saves, max_turns=max_turns, attach=attach)

    monkeypatch.setattr(live, "connect", connect)
    return seen


def test_civ6_runs_ground_control_from_the_default_save_table(monkeypatch, tmp_path):
    """#56: `--scenario ground_control` loads napoleon_ground_control (CivBench's Ground Control
    save under Napoleon's name) with no --save, and --save still overrides any entry."""
    from napoleon.cli import main

    seen = _connect_scripted(monkeypatch)
    out = tmp_path / "gc.jsonl"
    args = ["run", "--backend", "civ6", "--scenario", "ground_control", "--agent", "greedy"]
    assert main([*args, "--turns", "2", "--out", str(out)]) == 0
    assert seen["saves"]["ground_control"] == "napoleon_ground_control"
    assert ("load_game_save", "napoleon_ground_control") in seen["source"].calls
    assert (
        main(
            [*args, "--turns", "2", "--out", str(out), "--save", "ground_control=0A_GROUND_CONTROL"]
        )
        == 0
    )
    assert ("load_game_save", "0A_GROUND_CONTROL") in seen["source"].calls


@pytest.mark.parametrize(
    ("scenario", "save", "civbench_save"),
    [
        ("snowflake", "napoleon_snowflake", "0B_SNOWFLAKE"),
        ("cry_havoc", "napoleon_cry_havoc", "0C_CRY_HAVOC"),
    ],
)
def test_civ6_runs_snowflake_and_cry_havoc_from_the_default_save_table(
    monkeypatch, tmp_path, scenario, save, civbench_save
):
    """#96: CivBench's other two scenarios load like ground_control: Napoleon's name for the
    save by default, civ6-mcp's own name with --save. Scripted: no real save has loaded yet."""
    from napoleon.cli import main

    seen = _connect_scripted(monkeypatch)
    out = tmp_path / f"{scenario}.jsonl"
    args = ["run", "--backend", "civ6", "--scenario", scenario, "--agent", "greedy"]
    args += ["--turns", "2", "--out", str(out)]
    assert main(args) == 0
    assert seen["saves"][scenario] == save
    assert ("load_game_save", save) in seen["source"].calls
    assert main([*args, "--save", f"{scenario}={civbench_save}"]) == 0
    assert ("load_game_save", civbench_save) in seen["source"].calls


def _with_builder():
    """A scripted game with a city, a builder next to it, and the opening orders given."""
    env, source = make()
    snap = env.reset()
    env.step(UnitCommand(unit_id=own(snap, "settler").id, command="found_city"))
    city = env.observe().cities[0]
    env.step(SetProduction(city_id=city.id, item="builder"))
    env.step(SetResearch(tech="pottery"))
    env.step(SetCivic(civic="code_of_laws"))
    return env, source


def _builder_on(env, source, terrain=None, feature=False):
    """Put a builder on a tile the city owns: the first with this terrain, or a feature."""
    snap = env.observe()
    for t in snap.tiles:
        if t.owner != snap.player.id or t.coord == snap.cities[0].coord:
            continue
        if (terrain and t.terrain == terrain and not t.feature) or (feature and t.feature):
            x, y = axial_to_offset(t.coord)
            builder = source.give_builder(x, y)
            env.backend.refresh()
            return env.observe(), builder.unit_id
    raise AssertionError("no such tile next to the city")


def test_builder_actions_map_onto_civ6_mcp_calls():
    env, source = _with_builder()
    snap, uid = _builder_on(env, source, terrain="plains_hills")
    builder = next(u for u in snap.units if u.id == uid)
    assert builder.charges == 3
    here = [a for a in snap.legal_actions if getattr(a, "unit_id", None) == uid]
    assert ImproveTile(unit_id=uid, improvement="mine") in here
    _, r = env.step(ImproveTile(unit_id=uid, improvement="mine"))
    assert r.ok and source.calls[-1] == ("improve_tile", uid % 65536, "IMPROVEMENT_MINE")
    snap = env.observe()
    assert next(u for u in snap.units if u.id == uid).charges == 2
    assert any(t.improvement == "mine" for t in snap.tiles)


def test_builder_removes_a_feature():
    env, source = _with_builder()
    snap, uid = _builder_on(env, source, feature=True)
    assert RemoveFeature(unit_id=uid) in snap.legal_actions
    assert not any(
        isinstance(a, ImproveTile) and a.unit_id == uid for a in snap.legal_actions
    )  # the forest has to go first
    _, r = env.step(RemoveFeature(unit_id=uid))
    assert r.ok and source.calls[-1] == ("remove_feature", uid % 65536)


def test_policy_blocker_and_actions():
    env, source = _with_builder()
    snap = env.observe()
    assert any(b.kind == "policy_needed" for b in snap.blockers)
    gov = snap.government
    assert gov.current == "chiefdom" and [s.type for s in gov.slots] == ["economic", "military"]
    assert set(gov.unlocked) == {"discipline", "urban_planning", "god_king"}
    fits = {(a.slot, a.policy) for a in snap.legal_actions if isinstance(a, SetPolicy)}
    assert fits == {(0, "urban_planning"), (0, "god_king"), (1, "discipline")}
    _, r = env.step(SetPolicy(slot=0, policy="urban_planning"))
    assert r.ok and source.calls[-1] == ("set_policies", {0: "POLICY_URBAN_PLANNING"})
    env.step(SetPolicy(slot=1, policy="discipline"))
    snap = env.observe()
    assert not any(b.kind == "policy_needed" for b in snap.blockers)
    assert [s.policy for s in snap.government.slots] == ["urban_planning", "discipline"]


def test_a_slot_blocker_with_nothing_to_slot_does_not_deadlock():
    env, source = _with_builder()
    source.slots = ["POLICY_URBAN_PLANNING", "POLICY_DISCIPLINE"]
    source.considered = True
    real = source.end_turn_blockers

    async def stale():
        return [*await real(), ("ENDTURN_BLOCKING_FILL_CIVIC_SLOT", "Fill Policy Slot")]

    source.end_turn_blockers = stale
    env.backend.refresh()
    snap = env.observe()
    assert not any(b.kind == "policy_needed" for b in snap.blockers)
    assert any(b.kind == "other" and "fill_civic_slot" in b.message for b in snap.blockers)


def test_government_change_and_keep():
    env, source = _with_builder()
    source.slots = ["POLICY_URBAN_PLANNING", "POLICY_DISCIPLINE"]
    source.turn = 6
    env.backend.refresh()
    snap = env.observe()
    assert any(b.kind == "policy_needed" for b in snap.blockers)
    assert SetGovernment(government="oligarchy") in snap.legal_actions
    assert SetGovernment(government="chiefdom") in snap.legal_actions  # keep
    _, r = env.step(SetGovernment(government="chiefdom"))
    assert r.ok and source.calls[-1] == ("consider_government_change",)
    assert not any(b.kind == "policy_needed" for b in env.observe().blockers)
    assert SetGovernment(government="chiefdom") not in env.observe().legal_actions
    _, r = env.step(SetGovernment(government="oligarchy"))
    assert r.ok and source.calls[-1] == ("change_government", "GOVERNMENT_OLIGARCHY")
    snap = env.observe()
    assert snap.government.current == "oligarchy" and len(snap.government.slots) == 3


def test_a_refused_policy_is_a_failed_step():
    env, source = _with_builder()
    snap = env.observe()
    legal = SetPolicy(slot=0, policy="god_king")
    assert legal in snap.legal_actions
    source.slots[1] = "POLICY_GOD_KING"  # the game changed under us
    _, r = env.step(legal)
    assert not r.ok and "CANNOT_SLOT" in r.error


def test_greedy_plays_the_scripted_game_with_builders_and_policies():
    env, source = make()
    env.backend.max_turns = 14
    snap = env.reset()
    agent = GreedyAgent()
    steps = 0
    while not snap.done and steps < 600:
        snap, r = env.step(agent.act(snap).action)
        assert r.ok, r.error
        steps += 1
    called = {c[0] for c in source.calls}
    assert {"set_policies", "improve_tile"} <= called
    assert "change_government" in called or "consider_government_change" in called


def test_attach_plays_on_without_loading_a_save():
    source = ScriptedSource()
    asyncio.run(source.load_game_save("napoleon_default"))  # the game the user has open
    loads = []
    real = source.load_game_save

    async def spy(name):
        loads.append(name)
        return await real(name)

    source.load_game_save = spy
    backend = Civ6Backend(source, {}, attach=True)
    backend.reset("default", 0)
    assert loads == []
    assert backend.snapshot().turn >= 1


def test_a_move_that_went_nowhere_is_a_failed_step():
    from napoleon.civ6.backend import _stuck_move

    assert _stuck_move("MOVING_TO|44,24|from:43,24|now_at:43,24|BLOCKED (tile appears passable)")
    assert not _stuck_move("MOVING_TO|44,24|from:42,24|now_at:43,24|BLOCKED")
    assert not _stuck_move("MOVED|44,24")


def test_fortify_on_an_already_fortified_unit_skips_it():
    env, source = make()
    snap = env.reset()
    warrior = own(snap, "warrior")

    async def already(unit_index):
        source.calls.append(("fortify_unit", unit_index))
        return "ALREADY_FORTIFIED|Fortify turns: 2"

    source.fortify_unit = already
    _, r = env.step(UnitCommand(unit_id=warrior.id, command="fortify"))
    assert r.ok and source.calls[-1][0] == "skip_unit"


def test_moves_never_enter_foreign_borders():
    env, _ = make()
    snap = env.reset()
    tiles = {t.coord: t for t in snap.tiles}
    for a in snap.legal_actions:
        if isinstance(a, MoveUnit):
            assert tiles[a.to].owner in (None, snap.player.id)


def test_wonders_are_not_offered_without_a_tile():
    from types import SimpleNamespace as NS

    from napoleon.civ6.translate import _is_wonder

    assert _is_wonder(NS(category="BUILDING", gold_cost=-1))
    assert not _is_wonder(NS(category="BUILDING", gold_cost=120))
    assert not _is_wonder(NS(category="UNIT", gold_cost=-1))
