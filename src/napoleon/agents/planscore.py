"""A cheap, deterministic score for a candidate turn plan, read off the snapshot alone.

``TurnPlanPolicy --candidates K`` asks for K plans and plays the best-scoring one. The score
needs no simulation, so it works on any backend, the live game included. It counts what a plan
would cost in repair calls and how well its orders match the greedy agent's priorities:

- each blocker the plan answers (a unit that needs orders, a city that needs production,
  research, civics, an empty policy slot) is +1, and each it leaves open is -1, because an open
  blocker is repaired by another LLM call at the end of the turn;
- each order that is not in the snapshot's legal actions, or that repeats an earlier order, is
  -1, because it is repaired too;
- each order after an ``end_turn`` is -1: it will never be played;
- half the mean of the orders' preference (0 to 1) under greedy's rules: research and civics by
  greedy's goal order, policies by its policy table, production by what greedy would build in an
  idle city, purchases that stay above its gold reserve, settlers that found cities.

Preference is worth at most half a point, so it only breaks a tie between plans that cost the
same number of repairs. A tie between whole scores goes to the earlier candidate (see
``best_index``). ``Scorer`` is the type of a replacement.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pydantic import BaseModel

from napoleon.agents.greedy import (
    EXPANDING,
    GOALS,
    RESERVE_BASE,
    RESERVE_PER_CITY,
    SETTLED,
    GreedyAgent,
)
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
    Snapshot,
    UnitCommand,
)

# A scorer: the snapshot the plan was written for and its orders (``Action`` objects, or the
# dicts and strings that did not parse), to a number. Higher is better.
Scorer = Callable[[Snapshot, Sequence[object]], float]

PREFERENCE_WEIGHT = 0.5
NEUTRAL = 0.5  # an order greedy has no view on
POLICY_PEAK = max(*EXPANDING.values(), *SETTLED.values())  # the most a policy is worth

Key = tuple[str, int | None]


def _answers(order: BaseModel) -> Key | None:
    """The blocker an order resolves, as ``("unit", id)``, ``("city", id)``, ``("research",)``…"""
    if isinstance(order, UnitCommand | MoveUnit | ImproveTile | RemoveFeature | MakeTradeRoute):
        return ("unit", order.unit_id)
    if isinstance(order, SetProduction):
        return ("city", order.city_id)
    if isinstance(order, SetResearch):
        return ("research", None)
    if isinstance(order, SetCivic):
        return ("civic", None)
    if isinstance(order, SetPolicy | SetGovernment):
        return ("policy", None)
    return None


def _blockers(snap: Snapshot) -> set[Key]:
    keys: set[Key] = set()
    for b in snap.blockers:
        if b.kind == "unit_needs_orders" and b.ref_id is not None:
            keys.add(("unit", b.ref_id))
        elif b.kind == "city_needs_production" and b.ref_id is not None:
            keys.add(("city", b.ref_id))
        elif b.kind == "research_needed":
            keys.add(("research", None))
        elif b.kind == "civic_needed":
            keys.add(("civic", None))
        elif b.kind == "policy_needed":
            keys.add(("policy", None))
    return keys


def _ranked(name: str, order: tuple[str, ...]) -> float:
    return 1 - order.index(name) / len(order) if name in order else 0.0


def _preference(snap: Snapshot, greedy: GreedyAgent, order: BaseModel) -> float:
    """How well one legal order fits greedy's priorities, from 0 to 1."""
    goal = GOALS[greedy.goal]
    if isinstance(order, SetResearch):
        return _ranked(order.tech, goal["tech"])
    if isinstance(order, SetCivic):
        return _ranked(order.civic, goal["civic"])
    if isinstance(order, SetGovernment):
        return 1 / (1 + greedy._gov_rank(order.government))
    if isinstance(order, SetPolicy):
        value = greedy._value(snap, order.policy)
        held = next((s.policy for s in snap.government.slots if s.index == order.slot), None)
        if held is not None and value <= greedy._value(snap, held):
            return 0.0  # a swap that gains nothing
        return value / POLICY_PEAK
    if isinstance(order, SetProduction):
        city = next((c for c in snap.cities if c.id == order.city_id), None)
        if city is None or city.production is not None:
            return 0.0  # greedy leaves a busy city alone: a change throws progress away
        pick = greedy._production(snap, city.id, set(snap.legal_actions))
        if pick == order:
            return 1.0
        return 0.75 if pick.item == order.item else 0.0
    if isinstance(order, Purchase):
        city = next((c for c in snap.cities if c.id == order.city_id), None)
        cost = city.purchase_costs.get(order.item) if city is not None else None
        reserve = RESERVE_BASE + RESERVE_PER_CITY * len(snap.cities)
        return 1.0 if cost is not None and snap.player.gold - cost >= reserve else 0.0
    if isinstance(order, UnitCommand):
        if order.command == "found_city":
            return 1.0
        unit = next((u for u in snap.units if u.id == order.unit_id), None)
        return 0.0 if unit is not None and unit.type == "settler" else NEUTRAL
    return NEUTRAL


def score_orders(snap: Snapshot, orders: Sequence[object]) -> float:
    """The score of a plan's ``orders`` against ``snap`` (higher is better; see the module)."""
    legal = set(snap.legal_actions)
    greedy = GreedyAgent()
    seen: set[object] = set()
    answered: set[Key] = set()
    prefs: list[float] = []
    score = 0.0
    last = len(orders) - 1
    for i, order in enumerate(orders):
        if isinstance(order, EndTurn):
            score -= last - i  # everything after it is never played
            break
        if not isinstance(order, BaseModel) or order not in legal or order in seen:
            score -= 1
            continue
        seen.add(order)
        key = _answers(order)
        if key is not None:
            answered.add(key)
        prefs.append(_preference(snap, greedy, order))
    needed = _blockers(snap)
    score += len(needed & answered) - len(needed - answered)
    if prefs:
        score += PREFERENCE_WEIGHT * sum(prefs) / len(prefs)
    return score


def best_index(scores: Sequence[float]) -> int:
    """The index of the highest score; the earliest wins a tie."""
    return max(range(len(scores)), key=lambda i: (scores[i], -i))
