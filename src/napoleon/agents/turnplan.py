"""Turn-level planning: the LLM plans a whole turn in one call, and an executor plays it.

Adapted from John Ho's Clairo (https://github.com/jho925/clairo), which plans a whole turn
instead of single moves. Once a turn the model reads the snapshot and writes a goal plus an
ordered list of orders. The executor plays them in order against the current snapshot (the
runner re-reads the game after every step). An order that is not legal when its turn comes is
put back to the model for repair, and only that order: the rest of the plan stands. The plan
ends with an implied ``end_turn``; if blockers keep the turn from ending, that is repaired too.

Every turn's plan, each repair, and the turn's totals (LLM calls, tokens, illegal orders) go to
the run file as agent events: ``turn_plan``, ``plan_repair`` and ``turn_plan_turn``.

With ``candidates=K`` (``--candidates K``, default 1) the same call asks for K plans, and a cheap
scorer (``napoleon.agents.planscore``) picks the one to play from the snapshot alone, so it works
on every backend. K plans in one call keeps the LLM calls per turn where they were: only the
output grows, by about K times (a plan call's ``max_tokens`` grows with it). K independent calls
would multiply calls and input tokens by K, and at a low temperature would return near copies.
K=1 sends the same prompt and logs the same events as before. For K>1 a ``turn_plan_candidates``
event comes before ``turn_plan`` (which holds the chosen plan), and ``turn_plan_turn`` gains
``candidates`` and ``malformed``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from napoleon.agents.base import Decision
from napoleon.agents.greedy import GreedyAgent
from napoleon.agents.planscore import Scorer, best_index, score_orders
from napoleon.agents.prompting import (
    GAME_RULES,
    STRATEGY,
    action_json,
    parse_reply,
    render_snapshot,
)
from napoleon.llm import LLMClient, LLMError, extract_json, make_client
from napoleon.schema import Action, EndTurn, Snapshot, StepResult, parse_action
from napoleon.stance import stance_section
from napoleon.usage import Usage

if TYPE_CHECKING:
    from napoleon.lessons.library import LessonHook

MAX_LLM_ERRORS = 3  # failed calls in a row before the error stops the run

PLAN_FORMAT = """\
Plan your whole turn at once. Write a short goal for the turn, then every order you want to
give this turn, in the order to play them: one for each unit and city that needs one, plus
research, civics and policies when asked. Copy each order from the legal actions. Orders are
played in order, so later orders may use tiles or units that earlier orders change; an order
that is no longer legal when its turn comes will be put back to you. The turn ends after the
last order, so do not add end_turn. Reply with one JSON object and nothing else:
{"goal": "<one sentence>", "orders": [<action>, <action>, ...]}
"""

CANDIDATES_FORMAT = """\
Plan your whole turn at once, in {k} different ways. Each plan is a short goal for the turn and
every order you want to give this turn, in the order to play them: one for each unit and city
that needs one, plus research, civics and policies when asked. Copy each order from the legal
actions. Make every plan complete on its own, and make the plans differ in approach, not in
wording. Only one plan is played. Orders are played in order, so later orders may use tiles or
units that earlier orders change; an order that is no longer legal when its turn comes will be
put back to you. The turn ends after the last order, so do not add end_turn. Reply with one JSON
object and nothing else:
{{"plans": [{{"goal": "<one sentence>", "orders": [<action>, <action>, ...]}}, ...{k} plans]}}
"""

REPAIR_FORMAT = """\
You are partway through playing a turn plan, and one order is not legal now. Give one legal
action to play in its place, copied from the legal actions, that serves the turn's goal, or
null to drop the order. Reply with one JSON object and nothing else:
{"reasoning": "<one sentence>", "action": <one entry copied from the legal actions> | null}
"""


@dataclass
class TurnStats:
    turn: int
    usage: Usage = field(default_factory=Usage)
    orders: int = 0  # orders in the turn's plan
    played: int = 0  # orders played as planned
    illegal: int = 0  # orders that were not legal when their turn came
    repaired: int = 0  # illegal orders replaced by a legal repair
    dropped: int = 0  # illegal orders the repair dropped or could not fix
    fallback: int = 0  # steps greedy played once the repair budget ran out
    rejected: int = 0  # played actions the game refused anyway
    errors: int = 0  # LLM calls that failed
    k: int = 1  # plans asked for; the two counters below are logged only when it is above 1
    candidates: int = 0  # usable plans the model gave
    malformed: int = 0  # entries of its reply that were not plans

    def event(self) -> dict:
        u = self.usage
        return {
            "type": "turn_plan_turn",
            "turn": self.turn,
            "calls": u.calls,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "cost_usd": u.cost_usd,
            "orders": self.orders,
            "played": self.played,
            "illegal": self.illegal,
            "repaired": self.repaired,
            "dropped": self.dropped,
            "fallback": self.fallback,
            "rejected": self.rejected,
            "errors": self.errors,
            **({"candidates": self.candidates, "malformed": self.malformed} if self.k > 1 else {}),
        }


@dataclass(frozen=True)
class TurnPlan:
    goal: str
    orders: list[Action | dict | str]  # a dict or str is an order that did not parse


def parse_plan(text: str) -> TurnPlan | None:
    """Read ``{"goal": ..., "orders": [...]}``. ``None`` when there is no orders list."""
    obj = extract_json(text)
    return _plan_of(obj) if obj is not None else None


def _plan_of(obj: dict) -> TurnPlan | None:
    if not isinstance(obj.get("orders"), list):
        return None
    goal = obj.get("goal")
    orders: list[Action | dict | str] = []
    for raw in obj["orders"]:
        try:
            orders.append(parse_action(raw))
        except ValidationError:
            orders.append(raw if isinstance(raw, dict | str) else str(raw))
    return TurnPlan(goal if isinstance(goal, str) else "", orders)


def parse_plans(text: str, limit: int) -> tuple[list[TurnPlan], int]:
    """Read ``{"plans": [{"goal": ..., "orders": [...]}, ...]}``: the first ``limit`` usable
    plans and the number of entries dropped as malformed. A reply with one plan in the
    ``parse_plan`` shape counts as one candidate. ``([], 0)`` when there is no JSON object."""
    obj = extract_json(text)
    if obj is None:
        return [], 0
    if not isinstance(obj.get("plans"), list):
        plan = parse_plan(text)
        return ([plan], 0) if plan is not None else ([], 0)
    plans: list[TurnPlan] = []
    malformed = 0
    for raw in obj["plans"]:
        plan = _plan_of(raw) if isinstance(raw, dict) else None
        if plan is None:
            malformed += 1
        else:
            plans.append(plan)
    return plans[:limit], malformed


def _legal(order: object, legal: set[Action]) -> bool:
    return isinstance(order, BaseModel) and order in legal


def _text(order: object) -> str:
    return action_json(order) if isinstance(order, BaseModel) else str(order)[:200]


class TurnPlanPolicy:
    """Plans each turn in one LLM call and repairs only the orders that turn out illegal."""

    name = "turnplan"

    def __init__(
        self,
        client: LLMClient | None = None,
        *,
        max_retries: int = 2,
        max_tokens: int = 4096,
        max_repairs: int = 10,
        stance: str = "none",
        lessons: LessonHook | None = None,
        candidates: int = 1,
        scorer: Scorer = score_orders,
    ) -> None:
        if candidates < 1:
            raise ValueError("candidates must be at least 1")
        self._client = client
        self.hook = lessons
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.max_repairs = max_repairs
        self.stance = stance
        self.candidates = candidates
        self.scorer = scorer
        self._stance = stance_section(stance)  # rejects an unknown name
        self.greedy = GreedyAgent()
        self.reset(0)

    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = make_client()
        return self._client

    def config(self) -> dict:
        extra: dict[str, Any] = {"lessons": self.hook.config()} if self.hook is not None else {}
        if self.candidates > 1:
            extra["candidates"] = self.candidates
        return {
            **extra,
            "model": self.client.model,
            "max_retries": self.max_retries,
            "max_tokens": self.max_tokens,
            "max_repairs": self.max_repairs,
            "stance": self.stance,
        }

    def reset(self, seed: int) -> None:
        self.greedy.reset(seed)
        self.plan = TurnPlan("", [])
        self._queue: list[Action | dict | str] = []
        self._stats = TurnStats(turn=-1)
        self._repairs = 0
        self._step_usage = Usage()
        self._errors = 0
        self.lessons = ""  # lessons text in this turn's plan prompt
        self._shown: tuple[str, ...] = ()

    # Playing -------------------------------------------------------------------------------

    def act(self, snap: Snapshot) -> Decision:
        self._step_usage = Usage()
        events: list[dict] = []
        if snap.turn != self._stats.turn:
            self._begin_turn(snap, events)
        decision = self._next(snap, events)
        if isinstance(decision.action, EndTurn):
            # If the end of turn is refused, the next end_turn repeats this with new totals.
            events.append(self._stats.event())
        usage = self._step_usage if self._step_usage.calls else None
        return Decision(decision.action, decision.reasoning, usage, tuple(events))

    def observe_result(self, decision: Decision, result: StepResult, nxt: Snapshot) -> None:
        if not result.ok:
            self._stats.rejected += 1

    def _begin_turn(self, snap: Snapshot, events: list[dict]) -> None:
        self._stats = TurnStats(turn=snap.turn, k=self.candidates)
        self._repairs = 0
        if self.hook is not None:
            found = self.hook.retrieve(snap)
            self.lessons = self.hook.render(found)
            ids = tuple(lesson.id for lesson in found)
            if ids != self._shown:
                self._shown = ids
                events.append(
                    {
                        "type": "lessons",
                        "version": self.hook.version,
                        "ids": list(ids),
                        "text": self.lessons,
                    }
                )
        plans = self._make_plans(snap)
        self.plan = self._choose(snap, plans, events)
        self._queue = list(self.plan.orders)
        self._stats.orders = len(self._queue)
        events.append(
            {
                "type": "turn_plan",
                "turn": snap.turn,
                "goal": self.plan.goal,
                "orders": [_text(o) for o in self.plan.orders],
            }
        )

    def _next(self, snap: Snapshot, events: list[dict]) -> Decision:
        """The next order of the plan that is legal now, repairing illegal ones on the way."""
        legal = set(snap.legal_actions)
        while True:
            implied = not self._queue
            order = self._queue.pop(0) if self._queue else EndTurn()
            if _legal(order, legal):
                if not implied:
                    self._stats.played += 1
                return Decision(order, f"[plan] {self.plan.goal}".rstrip())
            if not implied:
                self._stats.illegal += 1
            if self._repairs >= self.max_repairs:
                if not implied:
                    self._stats.dropped += 1
                    continue
                # Blockers hold the turn open and the repair budget is spent: greedy clears them.
                self._stats.fallback += 1
                d = self.greedy.fork().act(snap)
                return Decision(d.action, f"[greedy fallback] {d.reasoning or ''}".rstrip())
            self._repairs += 1
            fix, why = self._repair(snap, order)
            event = {
                "type": "plan_repair",
                "turn": snap.turn,
                "order": _text(order),
                "implied_end_turn": implied,
                "repair": _text(fix) if fix is not None else None,
                "legal": _legal(fix, legal),
            }
            events.append(event)
            if fix is not None and _legal(fix, legal):
                if not implied:
                    self._stats.repaired += 1
                return Decision(fix, f"[repair] {why or ''}".rstrip())
            if not implied:
                self._stats.dropped += 1

    # LLM calls -----------------------------------------------------------------------------

    def _system(self, fmt: str, lessons: str | None = None) -> str:
        shown = self.lessons if lessons is None else lessons
        return GAME_RULES + "\n" + STRATEGY + "\n" + fmt + self._stance + shown

    def _plan_format(self) -> str:
        return PLAN_FORMAT if self.candidates == 1 else CANDIDATES_FORMAT.format(k=self.candidates)

    def plan_messages(self, snap: Snapshot, lessons: str | None = None) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self._system(self._plan_format(), lessons)},
            {"role": "user", "content": render_snapshot(snap)},
        ]

    def repair_messages(self, snap: Snapshot, order: object) -> list[dict[str, str]]:
        rest = "\n".join(f"- {_text(o)}" for o in self._queue) or "- (none: then the turn ends)"
        note = (
            f"\n\nYour goal this turn: {self.plan.goal or '(none given)'}\n"
            f"This order is not legal now: {_text(order)}\n"
            f"Orders still to play after it:\n{rest}"
        )
        if isinstance(order, EndTurn):
            note += "\nThe turn cannot end yet: resolve a blocker (null is not allowed here)."
        return [
            {"role": "system", "content": self._system(REPAIR_FORMAT)},
            {"role": "user", "content": render_snapshot(snap) + note},
        ]

    def _make_plans(self, snap: Snapshot) -> list[TurnPlan]:
        """The turn's candidate plans from one call (retried while none is usable)."""
        messages = self.plan_messages(snap)
        for _ in range(self.max_retries + 1):
            text = self._complete(messages, self.max_tokens * self.candidates)
            if text is None:
                break
            if self.candidates == 1:
                plan = parse_plan(text)
                plans = [plan] if plan is not None else []
            else:
                plans, malformed = parse_plans(text, self.candidates)
                self._stats.malformed += malformed
            if plans:
                self._stats.candidates = len(plans)
                return plans
            messages = [
                *messages,
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": 'That reply was rejected: no {"goal": ..., "orders": [...]} '
                    "object found. Reply again with only the JSON object."
                    if self.candidates == 1
                    else 'That reply was rejected: no {"plans": [{"goal": ..., "orders": [...]}]}'
                    " object found. Reply again with only the JSON object.",
                },
            ]
        return []  # no plan: every step of the turn goes through repair

    def _choose(self, snap: Snapshot, plans: list[TurnPlan], events: list[dict]) -> TurnPlan:
        """The plan to play: the only one, or the best-scoring of several (ties: the first)."""
        if self.candidates == 1:
            return plans[0] if plans else TurnPlan("", [])
        if not plans:
            return TurnPlan("", [])
        scores = [self.scorer(snap, p.orders) for p in plans]
        chosen = best_index(scores)
        events.append(
            {
                "type": "turn_plan_candidates",
                "turn": snap.turn,
                "candidates": [
                    {"goal": p.goal, "orders": len(p.orders), "score": round(sc, 4)}
                    for p, sc in zip(plans, scores, strict=True)
                ],
                "malformed": self._stats.malformed,
                "chosen": chosen,
            }
        )
        return plans[chosen]

    def _repair(self, snap: Snapshot, order: object) -> tuple[Action | None, str | None]:
        text = self._complete(self.repair_messages(snap, order))
        if text is None:
            return None, None
        obj = extract_json(text)
        if obj is not None and "action" in obj and obj["action"] is None:
            return None, obj.get("reasoning") if isinstance(obj.get("reasoning"), str) else None
        reply = parse_reply(text)
        return reply.action, reply.reasoning

    def _complete(
        self, messages: list[dict[str, str]], max_tokens: int | None = None
    ) -> str | None:
        """One call. A failed call returns ``None`` unless it is the ``MAX_LLM_ERRORS``-th
        failure in a row: then the server is down and the run stops."""
        try:
            reply = self.client.complete(
                messages, max_tokens=self.max_tokens if max_tokens is None else max_tokens
            )
        except LLMError:
            self._errors += 1
            self._stats.errors += 1
            if self._errors >= MAX_LLM_ERRORS:
                raise
            return None
        self._errors = 0
        self._stats.usage = self._stats.usage + reply.usage
        self._step_usage = self._step_usage + reply.usage
        return reply.text
