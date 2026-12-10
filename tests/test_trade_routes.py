"""Trade routes: schema, the fake game's rules, and the greedy agent keeping routes full."""

from napoleon.agents import GreedyAgent
from napoleon.env import CivEnv
from napoleon.fake.game import (
    CITIES_PER_EXTRA_ROUTE,
    TRADE_FOOD,
    TRADE_PRODUCTION,
    TRADE_RANGE,
    TRADE_ROUTE_TURNS,
    FakeCivGame,
)
from napoleon.hexgrid import distance
from napoleon.schema import (
    ACTION_ADAPTER,
    SNAPSHOT_SCHEMA_VERSION,
    EndTurn,
    MakeTradeRoute,
    SetProduction,
    Snapshot,
    TradeStatus,
    parse_action,
)


def _clear(game, c):
    return game.terrain[c] not in ("ocean", "mountains") and game._can_found(c)


def setup():
    """Two player cities a few tiles apart, no units, currency known."""
    game = FakeCivGame(max_turns=100)
    env = CivEnv(game)
    snap = env.reset("default", 0)
    home = next(u for u in snap.units if u.type == "settler").coord
    game.units.clear()
    capital = game._new_city(game.PLAYER, home)
    other = next(
        c
        for c in sorted(game.terrain, key=lambda c: (c.q, c.r))
        if _clear(game, c) and distance(c, home) == 3
    )
    second = game._new_city(game.PLAYER, other)
    game.tech.completed.append("currency")
    game._snapshot = None
    return env, game, capital, second


def trader_in(game, city):
    unit = game._new_unit("trader", city.coord)
    game._snapshot = None
    return unit


def away_from(game, *cities, at_least):
    """A free tile at least ``at_least`` from every given city."""
    return next(
        c
        for c in sorted(game.terrain, key=lambda c: (c.q, c.r))
        if _clear(game, c) and all(distance(c, k.coord) >= at_least for k in cities)
    )


def test_schema_version_and_old_snapshots_load():
    assert SNAPSHOT_SCHEMA_VERSION == "0.7"
    action = parse_action({"type": "make_trade_route", "unit_id": 4, "target_city_id": 9})
    assert action == MakeTradeRoute(unit_id=4, target_city_id=9)
    assert ACTION_ADAPTER.validate_json(action.model_dump_json()) == action
    snap = Snapshot.model_validate(
        {"turn": 1, "max_turns": 5, "player": {"id": 0, "civ": "x"}, "schema_version": "0.4"}
    )
    assert snap.trade == TradeStatus() and snap.schema_version == "0.4"


def test_traders_need_the_tech_and_slots_follow_cities():
    game = FakeCivGame()
    env = CivEnv(game)
    env.reset("default", 0)
    game._new_city(game.PLAYER, next(iter(game.units.values())).coord)
    game._snapshot = None
    city = env.observe().cities[0]
    assert SetProduction(city_id=city.id, item="trader") not in env.observe().legal_actions
    assert env.observe().trade == TradeStatus(capacity=0, used=0)
    game.tech.completed.append("currency")
    game._snapshot = None
    assert SetProduction(city_id=city.id, item="trader") in env.observe().legal_actions
    assert env.observe().trade.capacity == 1
    for _ in range(CITIES_PER_EXTRA_ROUTE - 1):
        game._new_city(
            game.PLAYER, next(c for c in sorted(game.terrain, key=tuple) if _clear(game, c))
        )
    game._snapshot = None
    assert env.observe().trade.capacity == 2


def test_a_trader_in_a_city_offers_routes_to_other_cities_in_range_only(monkeypatch):
    monkeypatch.setattr("napoleon.fake.game.TRADE_RANGE", 3)
    env, game, capital, second = setup()
    trader = trader_in(game, capital)
    routes = [a for a in env.observe().legal_actions if isinstance(a, MakeTradeRoute)]
    assert routes == [MakeTradeRoute(unit_id=trader.id, target_city_id=second.id)]
    far = game._new_city(game.PLAYER, away_from(game, capital, second, at_least=4))
    game._snapshot = None
    ids = {a.target_city_id for a in env.observe().legal_actions if isinstance(a, MakeTradeRoute)}
    assert far.id not in ids


def test_no_route_without_a_free_slot_or_away_from_a_city():
    env, game, capital, second = setup()
    trader = trader_in(game, capital)
    stray = game._new_unit("trader", away_from(game, capital, second, at_least=2))
    game._snapshot = None
    legal = env.observe().legal_actions
    assert not any(isinstance(a, MakeTradeRoute) and a.unit_id == stray.id for a in legal)
    env.step(MakeTradeRoute(unit_id=trader.id, target_city_id=second.id))
    trader_in(game, second)
    assert env.observe().trade == TradeStatus(capacity=1, used=1)
    assert not any(isinstance(a, MakeTradeRoute) for a in env.observe().legal_actions)


def test_a_route_pays_the_origin_then_frees_the_trader():
    env, game, capital, second = setup()
    trader = trader_in(game, capital)
    before = next(c for c in env.observe().cities if c.id == capital.id).yields
    snap, result = env.step(MakeTradeRoute(unit_id=trader.id, target_city_id=second.id))
    assert result.ok
    paid = next(c for c in snap.cities if c.id == capital.id).yields
    assert paid.food == before.food + TRADE_FOOD
    assert paid.production == before.production + TRADE_PRODUCTION
    assert paid.gold > before.gold
    me = next(u for u in snap.units if u.id == trader.id)
    assert me.on_route and me.moves_left == 0
    assert not any(isinstance(a, MakeTradeRoute) for a in snap.legal_actions)
    assert not any(b.ref_id == trader.id for b in snap.blockers)
    # The trader holds its slot for TRADE_ROUTE_TURNS turns, then slot and trader free up.
    for turn in range(TRADE_ROUTE_TURNS):
        assert env.observe().trade.used == 1, turn
        game.tech.current = game.tech.current or "pottery"
        game.civics.current = game.civics.current or "code_of_laws"
        game.apply(EndTurn())
    snap = env.observe()
    assert snap.trade.used == 0
    assert not next(u for u in snap.units if u.id == trader.id).on_route
    assert any(isinstance(a, MakeTradeRoute) and a.unit_id == trader.id for a in snap.legal_actions)


def test_greedy_sends_an_idle_trader_to_its_farthest_city():
    env, game, capital, second = setup()
    third = game._new_city(
        game.PLAYER,
        next(
            c
            for c in sorted(game.terrain, key=lambda c: (c.q, c.r))
            if _clear(game, c) and distance(c, capital.coord) <= TRADE_RANGE
        ),
    )
    trader = trader_in(game, capital)
    decision = GreedyAgent().act(env.observe())
    assert isinstance(decision.action, MakeTradeRoute)
    assert decision.action.unit_id == trader.id
    best = max((second, third), key=lambda c: (distance(c.coord, capital.coord), c.id))
    assert decision.action.target_city_id == best.id


def test_greedy_builds_traders_until_routes_are_full():
    env, game, capital, second = setup()
    agent = GreedyAgent()
    guard = game._new_unit("warrior", away_from(game, capital, second, at_least=2))
    game._snapshot = None
    assert guard.type == "warrior"
    snap = env.observe()
    assert agent._production(snap, capital.id, set(snap.legal_actions)).item == "trader"
    trader_in(game, capital)
    snap = env.observe()
    assert agent._production(snap, capital.id, set(snap.legal_actions)).item != "trader"


def test_greedy_runs_routes_over_a_whole_game():
    game = FakeCivGame(max_turns=100)
    env = CivEnv(game)
    snap = env.reset("default", 0)
    agent = GreedyAgent()
    agent.reset(0)
    started = peak = 0
    while not snap.done:
        decision = agent.act(snap)
        started += isinstance(decision.action, MakeTradeRoute)
        snap, result = env.step(decision.action)
        assert result.ok, (decision, result.error)
        peak = max(peak, snap.trade.used)
    assert started >= 2 and peak >= 1


def test_prompts_name_the_action_and_show_trade_status():
    from napoleon.agents.prompting import SYSTEM_PROMPT, render_snapshot
    from napoleon.agents.tools import TOOL_DOCS

    assert "make_trade_route" in SYSTEM_PROMPT and "trade route" in SYSTEM_PROMPT
    assert "make_trade_route" in TOOL_DOCS
    env, game, capital, second = setup()
    trader = trader_in(game, capital)
    assert "Trade routes: 0 used of 1" in render_snapshot(env.observe())
    env.step(MakeTradeRoute(unit_id=trader.id, target_city_id=second.id))
    text = render_snapshot(env.observe())
    assert "Trade routes: 1 used of 1" in text and "on a trade route" in text


def test_rl_features_ignore_the_new_action_without_changing_shape():
    import numpy as np

    from napoleon.rl.features import DIM, step_features

    env, game, capital, second = setup()
    trader_in(game, capital)
    snap = env.observe()
    assert any(isinstance(a, MakeTradeRoute) for a in snap.legal_actions)
    phi, state = step_features(snap)
    assert phi.shape == (len(snap.legal_actions), DIM) and np.isfinite(phi).all()
    row = next(i for i, a in enumerate(snap.legal_actions) if isinstance(a, MakeTradeRoute))
    assert state.shape[0] > 0 and phi[row].any()  # the global features still reach the row


def test_greedy_ignores_trade_targets_it_cannot_place():
    env, game, capital, second = setup()
    trader = trader_in(game, capital)
    snap = env.observe()
    foreign = MakeTradeRoute(unit_id=trader.id, target_city_id=-200050)  # a civ6 city-state
    snap = snap.model_copy(update={"legal_actions": (*snap.legal_actions, foreign)})
    decision = GreedyAgent().act(snap)
    assert decision.action.target_city_id == second.id
