"""Buying with gold: schema 0.6, the fake game's rules, greedy's spending, and civ6 wiring."""

from napoleon.agents import GreedyAgent
from napoleon.civ6 import Civ6Backend
from napoleon.civ6.scripted import PURCHASE_FACTOR, ScriptedSource
from napoleon.env import CivEnv
from napoleon.fake.game import PRODUCTION, PURCHASE_COST_FACTOR, FakeCivGame
from napoleon.schema import (
    ACTION_ADAPTER,
    SNAPSHOT_SCHEMA_VERSION,
    Purchase,
    SetProduction,
    Snapshot,
    UnitCommand,
    parse_action,
)


def one_city(gold):
    game = FakeCivGame(max_turns=100)
    env = CivEnv(game)
    snap = env.reset("default", 0)
    settler = next(u for u in snap.units if u.type == "settler")
    env.step(UnitCommand(unit_id=settler.id, command="found_city"))
    game.gold = gold
    game._snapshot = None
    return env, game, env.observe().cities[0]


def test_schema_roundtrip_and_old_run_files_load():
    assert SNAPSHOT_SCHEMA_VERSION == "0.7"
    action = parse_action({"type": "purchase", "city_id": 3, "item": "builder"})
    assert action == Purchase(city_id=3, item="builder")
    assert ACTION_ADAPTER.validate_json(action.model_dump_json()) == action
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
            "schema_version": "0.5",
            "cities": [city],
        }
    )
    assert snap.cities[0].purchase_costs == {} and snap.schema_version == "0.5"


def test_purchase_costs_twice_production_and_needs_the_gold():
    env, game, city = one_city(gold=PURCHASE_COST_FACTOR * PRODUCTION["builder"][0])
    assert city.purchase_costs["builder"] == 2 * PRODUCTION["builder"][0]
    assert "trader" not in city.purchase_costs and "settler" not in city.purchase_costs
    snap = env.observe()
    assert Purchase(city_id=city.id, item="builder") in snap.legal_actions
    assert Purchase(city_id=city.id, item="warrior") in snap.legal_actions
    assert Purchase(city_id=city.id, item="monument") not in snap.legal_actions
    _, r = env.step(Purchase(city_id=city.id, item="monument"))
    assert not r.ok and game.gold == 60


def test_purchase_spawns_the_unit_and_takes_the_gold():
    env, game, city = one_city(gold=100)
    before = len(env.observe().units)
    snap, r = env.step(Purchase(city_id=city.id, item="builder"))
    assert r.ok and game.gold == 40
    assert snap.player.gold == 40
    assert len(snap.units) == before + 1
    assert any(u.type == "builder" and u.charges > 0 for u in snap.units)


def test_purchase_buildings_and_one_per_city_per_turn():
    env, game, city = one_city(gold=500)
    snap, r = env.step(Purchase(city_id=city.id, item="monument"))
    assert r.ok and "monument" in game.cities[city.id].buildings
    assert not any(isinstance(a, Purchase) for a in snap.legal_actions)
    _, r = env.step(Purchase(city_id=city.id, item="builder"))
    assert not r.ok
    game._end_turn()
    game._snapshot = None
    snap = env.observe()
    items = [a.item for a in snap.legal_actions if isinstance(a, Purchase)]
    assert "builder" in items and "monument" not in items


def test_buying_what_the_city_builds_clears_its_queue():
    env, game, city = one_city(gold=100)
    env.step(SetProduction(city_id=city.id, item="builder"))
    snap, _ = env.step(Purchase(city_id=city.id, item="builder"))
    assert snap.cities[0].production is None
    assert any(b.kind == "city_needs_production" for b in snap.blockers)


def test_settler_purchase_needs_pop_two_and_costs_a_pop():
    env, game, city = one_city(gold=500)
    assert "settler" not in city.purchase_costs
    game.cities[city.id].population = 2
    game._snapshot = None
    snap, r = env.step(Purchase(city_id=city.id, item="settler"))
    assert r.ok and game.cities[city.id].population == 1
    assert any(u.type == "settler" for u in snap.units)


def test_greedy_spends_only_above_its_reserve():
    env, game, city = one_city(gold=40)
    assert not isinstance(GreedyAgent().act(env.observe()).action, Purchase)
    game.gold = 500
    game._snapshot = None
    snap = env.observe()
    d = GreedyAgent().act(snap)
    assert isinstance(d.action, Purchase) and d.action in snap.legal_actions


def test_greedy_game_buys_things():
    env = CivEnv(FakeCivGame(max_turns=60))
    agent = GreedyAgent()
    snap = env.reset("default", 3)
    bought = 0
    while not snap.done:
        d = agent.act(snap)
        snap, r = env.step(d.action)
        assert r.ok
        bought += isinstance(d.action, Purchase)
    assert bought > 0


def scripted(gold):
    source = ScriptedSource()
    env = CivEnv(Civ6Backend(source, {"default": "napoleon_default"}, max_turns=12))
    snap = env.reset()
    settler = next(u for u in snap.units if u.type == "settler")
    env.step(UnitCommand(unit_id=settler.id, command="found_city"))
    source.gold = gold
    env.backend.refresh()
    return env, source


def test_civ6_purchase_legal_only_when_affordable_and_calls_purchase_item():
    env, source = scripted(gold=10)
    snap = env.observe()
    city = snap.cities[0]
    assert city.purchase_costs["builder"] == PURCHASE_FACTOR * 50
    assert "campus" not in city.purchase_costs
    assert not any(isinstance(a, Purchase) for a in snap.legal_actions)
    source.gold = 300
    env.backend.refresh()
    snap = env.observe()
    buy = Purchase(city_id=city.id, item="builder")
    assert buy in snap.legal_actions
    before = len(snap.units)
    snap, r = env.step(buy)
    assert r.ok
    assert source.calls[-1] == ("purchase_item", city.id, "UNIT", "UNIT_BUILDER", "YIELD_GOLD")
    assert source.gold == 200 and len(snap.units) == before + 1


def test_civ6_purchase_of_a_building():
    env, source = scripted(gold=300)
    city = env.observe().cities[0]
    _, r = env.step(Purchase(city_id=city.id, item="monument"))
    assert r.ok
    assert source.calls[-1][2:4] == ("BUILDING", "BUILDING_MONUMENT")
