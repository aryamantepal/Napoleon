"""Trade routes through the civ6-mcp backend, against the scripted stand-in."""

import copy

from napoleon.civ6 import Civ6Backend
from napoleon.civ6.scripted import ScriptedSource
from napoleon.env import CivEnv
from napoleon.schema import (
    MakeTradeRoute,
    SetCivic,
    SetProduction,
    SetResearch,
    TradeStatus,
    UnitCommand,
)

SAVES = {"default": "napoleon_default"}


def two_cities_and_a_trader():
    """A scripted game with two cities (the second 4 tiles east) and a trader in the first."""
    source = ScriptedSource()
    env = CivEnv(Civ6Backend(source, SAVES, max_turns=12))
    snap = env.reset()
    settler = next(u for u in snap.units if u.type == "settler")
    env.step(UnitCommand(unit_id=settler.id, command="found_city"))
    city = env.observe().cities[0]
    env.step(SetProduction(city_id=city.id, item="builder"))
    env.step(SetResearch(tech="pottery"))
    env.step(SetCivic(civic="code_of_laws"))
    first = next(iter(source.cities.values()))
    second = copy.copy(first)
    second.city_id = first.city_id + 1
    second.x = first.x + 4
    source.cities[second.city_id] = second
    trader = source.give_trader(first.x, first.y)
    env.backend.refresh()
    return env, source, first, second, trader


def routes(snap):
    return [a for a in snap.legal_actions if isinstance(a, MakeTradeRoute)]


def test_trade_route_actions_map_onto_civ6_mcp_calls():
    env, source, first, second, trader = two_cities_and_a_trader()
    snap = env.observe()
    assert snap.trade == TradeStatus(capacity=1, used=0)
    assert routes(snap) == [MakeTradeRoute(unit_id=trader.unit_id, target_city_id=second.city_id)]
    assert not next(u for u in snap.units if u.id == trader.unit_id).on_route
    _, r = env.step(MakeTradeRoute(unit_id=trader.unit_id, target_city_id=second.city_id))
    assert r.ok
    assert source.calls[-1] == ("make_trade_route", trader.unit_index, second.x, second.y)
    snap = env.observe()
    assert snap.trade == TradeStatus(capacity=1, used=1)
    assert next(u for u in snap.units if u.id == trader.unit_id).on_route
    assert routes(snap) == []


def test_no_route_actions_outside_a_city_or_with_every_slot_taken():
    env, source, first, second, trader = two_cities_and_a_trader()
    trader.x += 1  # off the city tile
    env.backend.refresh()
    assert routes(env.observe()) == []
    trader.x -= 1
    source.trade_capacity = 0
    env.backend.refresh()
    snap = env.observe()
    assert snap.trade == TradeStatus(capacity=0, used=0) and routes(snap) == []
    source.trade_capacity = 1
    source.routes[99] = (second.x, second.y, 5)  # another trader already holds the slot
    env.backend.refresh()
    assert routes(env.observe()) == []


def test_a_finished_route_frees_the_trader_again():
    env, source, first, second, trader = two_cities_and_a_trader()
    env.step(MakeTradeRoute(unit_id=trader.unit_id, target_city_id=second.city_id))
    source.routes.clear()
    trader.moves_remaining = 2.0
    env.backend.refresh()
    snap = env.observe()
    assert snap.trade.used == 0 and len(routes(snap)) == 1


def test_a_refused_route_is_a_failed_step():
    env, source, first, second, trader = two_cities_and_a_trader()
    action = routes(env.observe())[0]
    source.trade_capacity = 0  # the game changed under us
    _, r = env.step(action)
    assert not r.ok and "CAPACITY_FULL" in r.error


def test_a_failed_trade_read_does_not_break_the_snapshot():
    env, source, first, second, trader = two_cities_and_a_trader()

    async def broken():
        raise RuntimeError("GetOutgoingRouteCapacity is nil")

    source.get_trade_routes = broken
    env.backend.refresh()
    snap = env.observe()
    assert snap.trade == TradeStatus() and routes(snap) == []
    assert snap.cities  # the rest of the snapshot still reads
