"""Districts: schema 0.7, the fake game's rules, greedy's choice, and civ6 wiring."""

from napoleon.agents import GreedyAgent
from napoleon.civ6 import Civ6Backend
from napoleon.civ6.coords import axial_to_offset
from napoleon.civ6.scripted import ScriptedSource
from napoleon.env import CivEnv
from napoleon.fake.game import DISTRICT_OFFERS, DISTRICT_RADIUS, PRODUCTION, FakeCivGame
from napoleon.hexgrid import distance, neighbors
from napoleon.schema import (
    SNAPSHOT_SCHEMA_VERSION,
    Coord,
    EndTurn,
    ImproveTile,
    SetCivic,
    SetProduction,
    SetResearch,
    Snapshot,
    UnitCommand,
    parse_action,
)


def one_city(techs=("pottery", "writing")):
    game = FakeCivGame(max_turns=100)
    env = CivEnv(game)
    snap = env.reset("default", 0)
    settler = next(u for u in snap.units if u.type == "settler")
    env.step(UnitCommand(unit_id=settler.id, command="found_city"))
    game.tech.completed.extend(techs)
    game._snapshot = None
    return env, game, env.observe().cities[0]


def test_schema_adds_a_tile_to_set_production_and_old_files_load():
    assert SNAPSHOT_SCHEMA_VERSION == "0.7"
    old = parse_action({"type": "set_production", "city_id": 1, "item": "library"})
    assert old == SetProduction(city_id=1, item="library") and old.at is None
    new = parse_action(
        {"type": "set_production", "city_id": 1, "item": "campus", "at": {"q": 1, "r": 2}}
    )
    assert new.at == Coord(q=1, r=2)
    city = {
        "id": 1,
        "owner": 0,
        "name": "a",
        "coord": {"q": 0, "r": 0},
        "population": 1,
        "yields": {},
    }
    snap = Snapshot.model_validate(
        {
            "turn": 1,
            "max_turns": 5,
            "player": {"id": 0, "civ": "x"},
            "schema_version": "0.6",
            "cities": [city],
            "tiles": [{"coord": {"q": 0, "r": 0}, "terrain": "plains"}],
        }
    )
    assert snap.cities[0].districts == () and snap.tiles[0].district is None


def test_districts_are_offered_with_a_few_good_tiles_and_gate_their_buildings():
    env, game, city = one_city()
    snap = env.observe()
    sets = [a for a in snap.legal_actions if isinstance(a, SetProduction)]
    campus = [a for a in sets if a.item == "campus"]
    assert 0 < len(campus) <= DISTRICT_OFFERS and all(a.at is not None for a in campus)
    assert all(distance(a.at, city.coord) <= DISTRICT_RADIUS for a in campus)
    assert not any(a.item == "commercial_hub" for a in sets)  # needs currency
    assert not any(a.item == "library" for a in sets)  # needs a campus
    assert SetProduction(city_id=city.id, item="campus") not in snap.legal_actions


def test_a_built_campus_holds_its_tile_unlocks_the_library_and_adds_science():
    env, game, city = one_city()
    before = city.yields.science
    pick = next(
        a
        for a in env.observe().legal_actions
        if isinstance(a, SetProduction) and a.item == "campus"
    )
    env.step(pick)
    game.cities[city.id].production_progress = PRODUCTION["campus"][0] - 1
    game._snapshot = None
    for b in env.observe().blockers:
        if b.kind == "unit_needs_orders":
            env.step(UnitCommand(unit_id=b.ref_id, command="skip"))
    for kind in ("research_needed", "civic_needed"):
        if any(b.kind == kind for b in env.observe().blockers):
            snap = env.observe()
            act = (
                SetResearch(tech="mining")
                if kind == "research_needed"
                else SetCivic(civic="code_of_laws")
            )
            assert act in snap.legal_actions
            env.step(act)
    snap, r = env.step(EndTurn())
    assert r.ok, r.error
    assert snap.cities[0].districts == ("campus",)
    tile = next(t for t in snap.tiles if t.coord == pick.at)
    assert tile.district == "campus"
    assert snap.cities[0].yields.science > before
    sets = [a for a in snap.legal_actions if isinstance(a, SetProduction)]
    assert "library" in {a.item for a in sets} and "campus" not in {a.item for a in sets}
    assert not any(a.at == pick.at for a in sets)


def test_greedy_builds_the_campus_first_on_its_best_adjacency_tile():
    env, game, city = one_city()
    snap = env.observe()
    d = GreedyAgent()._district(snap, city.id, "campus")
    assert d in snap.legal_actions
    offered = [a for a in snap.legal_actions if isinstance(a, SetProduction) and a.item == "campus"]
    likes = {"mountains", "rainforest", "woods"}
    tiles = {t.coord: t for t in snap.tiles}

    def adj(at):
        return sum(
            1 for n in neighbors(at) if n in tiles and likes & {tiles[n].terrain, tiles[n].feature}
        )

    assert adj(d.at) == max(adj(a.at) for a in offered)


def test_greedy_game_builds_districts():
    env = CivEnv(FakeCivGame(max_turns=100))
    agent = GreedyAgent()
    snap = env.reset("default", 0)
    while not snap.done:
        snap, r = env.step(agent.act(snap).action)
        assert r.ok
    assert any("campus" in c.districts for c in snap.cities)
    assert any(t.district for t in snap.tiles)


def _clear_blockers(env):
    for b in env.observe().blockers:
        if b.kind == "unit_needs_orders":
            env.step(UnitCommand(unit_id=b.ref_id, command="skip"))
    for kind, act in (
        ("research_needed", SetResearch(tech="mining")),
        ("civic_needed", SetCivic(civic="code_of_laws")),
    ):
        if any(b.kind == kind for b in env.observe().blockers):
            env.step(act)


def test_district_under_construction_holds_its_tile():
    env, game, city1 = one_city(techs=("pottery", "writing", "mining", "currency"))
    # Found a second city at distance 3 so both cities reach the same district tile.
    site2 = next(c for c in game.terrain if distance(c, city1.coord) == 3 and game._can_found(c))
    city2 = game._new_city(game.PLAYER, site2)
    game._snapshot = None
    pick = next(
        a
        for a in env.observe().legal_actions
        if isinstance(a, SetProduction)
        and a.city_id == city1.id
        and a.item == "campus"
        and distance(a.at, city2.coord) <= DISTRICT_RADIUS
    )
    # Ensure the tile would otherwise be improvable with a farm.
    game.terrain[pick.at] = "grassland"
    game.features.pop(pick.at, None)
    game.resources.pop(pick.at, None)
    builder = game._new_unit("builder", pick.at)
    game._snapshot = None
    assert any(
        isinstance(a, ImproveTile) and a.unit_id == builder.id for a in env.observe().legal_actions
    )
    assert pick.at in game._open_tiles(city2)

    snap, r = env.step(pick)
    assert r.ok
    assert not any(
        isinstance(a, ImproveTile) and a.unit_id == builder.id for a in snap.legal_actions
    )
    assert not any(isinstance(a, SetProduction) and a.at == pick.at for a in snap.legal_actions)
    assert pick.at not in game._open_tiles(city2)

    # Switching away releases the tile for builders and other cities.
    snap, r = env.step(SetProduction(city_id=city1.id, item="warrior"))
    assert r.ok
    assert any(isinstance(a, ImproveTile) and a.unit_id == builder.id for a in snap.legal_actions)
    assert pick.at in game._open_tiles(city2)


def test_district_whose_tile_is_gone_waits_without_moving_or_losing_production():
    env, game, city = one_city()
    pick = next(
        a
        for a in env.observe().legal_actions
        if isinstance(a, SetProduction) and a.item == "campus"
    )
    env.step(pick)
    cost = PRODUCTION["campus"][0]
    city_obj = game.cities[city.id]
    city_obj.production_progress = cost - 1

    # Case 1: chosen tile is taken, while other open tiles still exist.
    game.improvements[pick.at] = "farm"
    game._snapshot = None
    _clear_blockers(env)
    snap, r = env.step(EndTurn())
    assert r.ok, r.error
    assert city_obj.districts == {} and game.districts == {}
    assert city_obj.production == "campus" and city_obj.production_at == pick.at
    assert city_obj.production_progress >= cost

    # Case 2: no other open tiles exist either — still waits and keeps progress.
    progress_before = city_obj.production_progress
    for tile in list(game._open_tiles(city_obj)):
        game.improvements[tile] = "farm"
    game._snapshot = None
    _clear_blockers(env)
    snap, r = env.step(EndTurn())
    assert r.ok, r.error
    assert city_obj.districts == {} and game.districts == {}
    assert city_obj.production == "campus" and city_obj.production_at == pick.at
    assert city_obj.production_progress > progress_before

    # Once the chosen tile frees up, it completes on that exact tile.
    del game.improvements[pick.at]
    game._snapshot = None
    _clear_blockers(env)
    snap, r = env.step(EndTurn())
    assert r.ok, r.error
    assert city_obj.districts == {"campus": pick.at}
    assert game.districts == {pick.at: "campus"}
    assert city_obj.production is None and city_obj.production_at is None


# civ6 ---------------------------------------------------------------------------------


def scripted(advisor_error=None):
    source = ScriptedSource()
    source.advisor_error = advisor_error
    env = CivEnv(Civ6Backend(source, {"default": "napoleon_default"}, max_turns=12))
    snap = env.reset()
    settler = next(u for u in snap.units if u.type == "settler")
    env.step(UnitCommand(unit_id=settler.id, command="found_city"))
    return env, source


def test_civ6_offers_top_placements_and_sets_production_with_coordinates():
    env, source = scripted()
    snap = env.observe()
    city = snap.cities[0]
    assert city.districts == ()
    campus = [a for a in snap.legal_actions if isinstance(a, SetProduction) and a.item == "campus"]
    assert 0 < len(campus) <= 3
    read = (city.id, "DISTRICT_CAMPUS")
    assert source.advisor_calls.count(read) == 1
    env.backend.refresh()
    env.observe()
    assert source.advisor_calls.count(read) == 1  # cached for the turn
    pick = campus[0]
    x, y = axial_to_offset(pick.at)
    _, r = env.step(pick)
    assert r.ok
    assert source.calls[-1] == ("set_city_production", city.id, "DISTRICT", "DISTRICT_CAMPUS", x, y)


def test_civ6_reads_placements_only_for_idle_cities():
    env, source = scripted()
    city = env.observe().cities[0]
    env.step(SetProduction(city_id=city.id, item="monument"))
    source.advisor_calls.clear()
    snap = env.observe()
    assert snap.cities[0].production == "monument"
    assert not source.advisor_calls
    assert not any(a.at for a in snap.legal_actions if isinstance(a, SetProduction))


def test_civ6_failed_placement_read_drops_districts_not_the_snapshot():
    env, _ = scripted(advisor_error="boom")
    snap = env.observe()
    assert snap.cities
    assert not any(isinstance(a, SetProduction) and a.at for a in snap.legal_actions)


def test_civ6_built_district_shows_on_the_city_and_tile():
    env, source = scripted()
    pick = next(
        a
        for a in env.observe().legal_actions
        if isinstance(a, SetProduction) and a.item == "campus"
    )
    env.step(pick)
    env.step(SetResearch(tech="pottery"))
    env.step(SetCivic(civic="code_of_laws"))
    agent = GreedyAgent()
    for _ in range(40):  # the rest of the opening's orders, then the turn ends
        snap = env.observe()
        if snap.cities[0].districts:
            break
        env.step(agent.act(snap).action)
    snap = env.observe()
    assert snap.cities[0].districts == ("campus",)
    assert next(t for t in snap.tiles if t.coord == pick.at).district == "campus"


def test_prompts_and_tools_show_the_tile_only_for_districts():
    from napoleon.agents.prompting import GAME_RULES, action_json
    from napoleon.agents.tools import SnapshotTools

    env, game, city = one_city()
    snap = env.observe()
    plain = SetProduction(city_id=city.id, item="builder")
    assert "at" not in action_json(plain)
    campus = next(
        a for a in snap.legal_actions if isinstance(a, SetProduction) and a.item == "campus"
    )
    assert '"at":{' in action_json(campus)
    assert parse_action(action_json(campus)) == campus
    assert "campus" in GAME_RULES
    text = SnapshotTools(snap).inspect_city({"city_id": city.id})
    assert f"campus at ({campus.at.q},{campus.at.r})" in text
