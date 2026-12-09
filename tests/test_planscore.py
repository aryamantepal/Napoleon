"""The turn-plan scorer: cheap, deterministic, and read from the snapshot alone."""

import pytest

from napoleon.agents.greedy import GreedyAgent
from napoleon.agents.planscore import best_index, score_orders
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.schema import (
    EndTurn,
    Purchase,
    SetCivic,
    SetPolicy,
    SetProduction,
    SetResearch,
    UnitCommand,
)

BOGUS = UnitCommand(unit_id=999, command="skip")


@pytest.fixture(scope="module")
def snap():
    return CivEnv(FakeCivGame(max_turns=20)).reset(seed=0)


def _blockers(snap):
    return [UnitCommand(unit_id=b.ref_id, command="skip") for b in snap.blockers if b.ref_id]


def test_answering_every_blocker_beats_leaving_some_open(snap):
    units = _blockers(snap)
    assert len(units) >= 2
    full = score_orders(snap, [*units, SetResearch(tech="pottery"), SetCivic(civic="code_of_laws")])
    some = score_orders(snap, units[:1])
    assert full > some
    assert score_orders(snap, []) < some  # an empty plan leaves everything open


def test_illegal_duplicate_and_unparsed_orders_cost_a_point_each(snap):
    base = [*_blockers(snap), SetResearch(tech="pottery")]
    clean = score_orders(snap, base)
    assert score_orders(snap, [BOGUS, *base]) == pytest.approx(clean - 1, abs=0.5)
    assert score_orders(snap, [*base, base[0]]) < clean  # a repeat is never played twice
    assert score_orders(snap, [{"type": "teleport"}, "junk", *base]) < clean - 1.5


def test_orders_after_end_turn_are_lost(snap):
    base = [*_blockers(snap), SetResearch(tech="pottery")]
    assert score_orders(snap, [EndTurn(), *base]) < score_orders(snap, [*base, EndTurn()])


def _first(pred, turns=60):
    """The first snapshot of a greedy game that satisfies ``pred``."""
    env = CivEnv(FakeCivGame(max_turns=turns))
    snap = env.reset(seed=0)
    agent = GreedyAgent()
    while not snap.done:
        if pred(snap):
            return snap
        snap, _ = env.step(agent.act(snap).action)
    raise AssertionError("no such snapshot")


def test_research_preference_follows_greedys_order_and_cannot_outweigh_a_blocker(snap):
    units = _blockers(snap)
    # Greedy's science goal: pottery, then mining, then masonry (all open on turn 1).
    scores = [
        score_orders(snap, [*units, SetResearch(tech=t)]) for t in ("pottery", "mining", "masonry")
    ]
    assert scores[0] > scores[1] > scores[2]
    assert scores[0] - scores[2] < 0.5
    assert scores[2] > score_orders(snap, units)  # any answer to the open research beats none


def test_settling_beats_sitting_still(snap):
    settler = next(u for u in snap.units if u.type == "settler")
    found = UnitCommand(unit_id=settler.id, command="found_city")
    skip = UnitCommand(unit_id=settler.id, command="skip")
    assert found in snap.legal_actions and skip in snap.legal_actions
    assert score_orders(snap, [found]) > score_orders(snap, [skip])


def test_purchase_is_good_only_above_greedys_gold_reserve():
    snap = _first(lambda s: any(isinstance(a, Purchase) for a in s.legal_actions))
    buy = next(a for a in snap.legal_actions if isinstance(a, Purchase))
    cost = next(c for c in snap.cities if c.id == buy.city_id).purchase_costs[buy.item]
    rich = snap.model_copy(update={"player": snap.player.model_copy(update={"gold": cost + 1000})})
    poor = snap.model_copy(update={"player": snap.player.model_copy(update={"gold": cost})})
    assert score_orders(rich, [buy]) > score_orders(poor, [buy])


def test_policy_value_and_pointless_swaps():
    snap = _first(lambda s: any(isinstance(a, SetPolicy) for a in s.legal_actions))
    fills = [a for a in snap.legal_actions if isinstance(a, SetPolicy)]
    values = {a.policy: score_orders(snap, [a]) for a in fills}
    greedy = GreedyAgent()
    best = max(values, key=lambda p: (greedy._value(snap, p), p))
    assert values[best] == max(values.values())


def test_production_matching_greedys_pick_scores_highest():
    snap = _first(
        lambda s: (
            any(b.kind == "city_needs_production" for b in s.blockers)
            and sum(isinstance(a, SetProduction) for a in s.legal_actions) > 2
        )
    )
    blocker = next(b for b in snap.blockers if b.kind == "city_needs_production")
    pick = GreedyAgent()._production(snap, blocker.ref_id, set(snap.legal_actions))
    others = [
        a
        for a in snap.legal_actions
        if isinstance(a, SetProduction) and a.city_id == blocker.ref_id and a.item != pick.item
    ]
    assert others
    assert all(score_orders(snap, [pick]) > score_orders(snap, [o]) for o in others)


def test_scores_are_deterministic_and_ties_go_to_the_first(snap):
    plan = [*_blockers(snap), SetResearch(tech="pottery")]
    assert score_orders(snap, plan) == score_orders(snap, list(plan))
    assert best_index([1.0, 3.0, 3.0, 2.0]) == 1
    assert best_index([2.0]) == 0
    assert best_index([0.0, 0.0, 0.0]) == 0
