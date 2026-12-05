"""Mastaba: one strategic advisor over batched per-city and per-unit-group workers.

Modeled on the Mastaba agent of CivRealm (Qi et al., ICLR 2024, arXiv:2401.10568), which puts
an advisor over many small workers so that one model can run a whole empire.

- The advisor is an LLM call every ``advisor_every`` turns. It reads a compact summary of the
  empire and writes a ``Plan``: victory goal, how many cities to found, the order of the
  expand / build / defend priorities, and research, civic and build targets. The plan is kept
  until the next call.
- Workers pick actions: one per city (production and purchases) and one per unit group
  (settlers, builders, military, traders). Each decision offers, by number, the greedy agent's
  own top picks for that city or unit, at most three, its first pick marked as the default;
  only that first pick may be a move, skip or fortify, so a unit chooses between greedy's
  errand and founding, improving or trading where it stands. A city whose greedy pick is a unit (a
  guard, settler or builder it needs) is not asked; otherwise it chooses among buildings and
  districts. A city buys with gold only where greedy would: its top purchases or keeping the
  gold. Offering every legal action let a small model's changes cost a fifth of greedy's
  score. With ``batch`` on (the default) every worker of a turn shares one LLM call.
- ``GreedyAgent`` drives every step: it proposes, and when the worker for that city or unit
  changed greedy's pick the worker's pick is played instead. Greedy plays on for what the
  workers left unanswered or answered with an action not on their list, for a pick the game no
  longer allows when its turn comes, for a unit's later moves in the turn, for policies, and
  for research and civics once the plan's targets are used up. The plan steers it too: the
  plan's goal and city count become greedy's.

Cost: ``turn_tokens`` caps what a turn may spend, counting each call's prompt (at four
characters a token) plus ``max_tokens`` of reply before it is sent. A worker call that would go
over drops its lowest-priority decisions until it fits; an advisor call that does not fit waits
for a later turn. Each turn's LLM use goes into the run file as a ``mastaba_turn`` agent event on
the step that ends the turn, each new plan as a ``mastaba_plan`` event, and an advisor reply
that could not be read as a ``mastaba_plan_rejected`` event with the reply.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from pydantic import BaseModel, ConfigDict, ValidationError

from napoleon.agents.base import Decision
from napoleon.agents.greedy import (
    GOALS,
    RESERVE_BASE,
    RESERVE_PER_CITY,
    UNIT_ITEMS,
    GreedyAgent,
    hostile,
)
from napoleon.agents.prompting import STRATEGY, action_json
from napoleon.hexgrid import distance
from napoleon.llm import LLMClient, LLMError, estimate_tokens, extract_json, make_client
from napoleon.schema import (
    Action,
    Blocker,
    City,
    Coord,
    EndTurn,
    ImproveTile,
    MakeTradeRoute,
    MoveUnit,
    Purchase,
    RemoveFeature,
    SetCivic,
    SetProduction,
    SetResearch,
    Snapshot,
    StepResult,
    UnitCommand,
    parse_action,
)
from napoleon.sites import can_settle, site_value, terrain_map
from napoleon.stance import stance_section
from napoleon.usage import Usage

PRIORITIES = ("expand", "build", "defend")
MIN_CITIES, MAX_CITIES = 3, 12  # the plan's city count is clamped to this range
MAX_TARGETS = 6  # research, civic and build targets kept from a plan
MAX_OPTIONS = 10  # options shown per decision, the default always among them
TOP_PICKS = 3  # greedy's own top picks offered for a unit or a city's production
MAX_LLM_ERRORS = 3  # failed calls in a row before the error stops the run
GROUPS = {"settler": "settlers", "builder": "builders", "trader": "traders"}
# Decision kinds, in the order the token cap keeps them: the first survive a trim.
KIND_ORDER = ("production", "settlers", "purchase", "builders", "traders", "military")

ADVISOR_SYSTEM = """\
You are the strategic advisor of an empire in a turn-based, Civilization-like 4X game. Every
few turns you read a summary of the empire and write the plan its workers follow until your
next one. Workers run each city and each group of units; they pick from the moves the rules
allow, so plan what to aim for, not single moves.

Score comes from cities, population, techs, civics, buildings and districts. The summary
shows the default research and civic orders for each goal, which a strong rule-based player
follows; your research and civics lists go ahead of them. Leave a list empty to keep the
default order.

{strategy}
The plan's fields:
- goal: "science" or "culture".
- expand: how many cities to have in all, {low} to {high}.
- priorities: a list ordering "expand", "build" and "defend", most urgent first.
- research and civics: lists of names, most wanted first. An empty list keeps the default order.
- build: a list of city items to favour, named as in the cities' production lists.
- notes: one sentence for the workers.

Reply with one JSON object and nothing else, for example:
{{"goal": "science", "expand": 6, "priorities": ["expand", "build", "defend"], "research": [],
 "civics": [], "build": ["campus", "library"], "notes": "Settle the river valley first."}}
"""

WORKER_SYSTEM = """\
You run the workers of an empire in a turn-based, Civilization-like 4X game: one worker for each
city and one for each group of units (settlers, builders, military, traders). The advisor's
plan says what the empire is after. For every decision below pick one option by its number.
Option 0 is the default, what a strong rule-based player would do here; keep it unless the plan
gives a clear reason to choose another. Every option is allowed right now.
"""
WORKER_FORMAT = """\
Reply with one JSON object and nothing else:
{"choices": {"<decision key>": <option number>, ...}}
"""
WORKER_FORMAT_COT = """\
Reply with one JSON object and nothing else:
{"why": "<one sentence>", "choices": {"<decision key>": <option number>, ...}}
"""


# The plan --------------------------------------------------------------------------------


class Plan(BaseModel):
    """What the advisor wants. ``turn`` is when it was written (``None``: the opening plan)."""

    model_config = ConfigDict(frozen=True)

    goal: str = "science"
    expand: int = 6
    priorities: tuple[str, ...] = PRIORITIES
    research: tuple[str, ...] = ()
    civics: tuple[str, ...] = ()
    build: tuple[str, ...] = ()
    notes: str = ""
    turn: int | None = None

    def render(self) -> str:
        made = f"turn {self.turn}" if self.turn is not None else "opening default"
        parts = [
            f"goal {self.goal}",
            f"have {self.expand} cities",
            "priorities " + " > ".join(self.priorities),
        ]
        for label, names in (
            ("research", self.research),
            ("civics", self.civics),
            ("build", self.build),
        ):
            if names:
                parts.append(f"{label} {', '.join(names)}")
        text = f"Plan ({made}): " + "; ".join(parts) + "."
        return text + (f" Notes: {self.notes}" if self.notes else "")


def _name(value: object) -> str | None:
    """``"Bronze Working"`` -> ``"bronze_working"``, the snapshot's naming."""
    if not isinstance(value, str):
        return None
    words = value.strip().lower().replace("-", " ").replace("_", " ").split()
    return "_".join(words) or None


def _names(value: object) -> tuple[str, ...] | None:
    if isinstance(value, str):
        value = re.split(r"[,;]", value)
    if not isinstance(value, list | tuple):
        return None
    return tuple(dict.fromkeys(n for n in map(_name, value) if n))[:MAX_TARGETS]


def parse_plan(text: str, previous: Plan, turn: int) -> tuple[Plan, list[str]]:
    """Read the advisor's reply. Each field that is missing or unusable keeps ``previous``'s
    value and is named in the returned problems; a reply with no usable field at all returns
    ``previous`` unchanged."""
    obj = extract_json(text)
    problems: list[str] = []
    if obj is None:
        obj = _salvage(text)
        if not obj:
            return previous, ["the reply is not a JSON object"]
        problems.append("the reply is not valid JSON; its fields were read one by one")
    fields: dict[str, object] = {}

    goal = _name(obj.get("goal"))
    if goal in GOALS:
        fields["goal"] = goal
    else:
        problems.append(f"goal must be one of {', '.join(GOALS)}")

    try:
        cities = int(obj.get("expand"))  # type: ignore[arg-type]
        fields["expand"] = min(MAX_CITIES, max(MIN_CITIES, cities))
    except (TypeError, ValueError):
        problems.append("expand must be a number of cities")

    order = _names(obj.get("priorities"))
    known = tuple(p for p in order or () if p in PRIORITIES)
    if known:
        fields["priorities"] = known + tuple(p for p in PRIORITIES if p not in known)
    else:
        problems.append(f"priorities must order {', '.join(PRIORITIES)}")

    for key in ("research", "civics", "build"):
        names = _names(obj.get(key))
        if names is None:
            problems.append(f"{key} must be a list of names")
        else:
            fields[key] = names

    notes = obj.get("notes")
    if isinstance(notes, str):
        fields["notes"] = notes.strip()[:300]

    if not fields:
        return previous, problems
    return previous.model_copy(update={**fields, "turn": turn}), problems


def _salvage(text: str) -> dict[str, object]:
    """The plan fields of a reply that is almost JSON, read one by one. Small models drop a
    quote or a bracket now and then, which loses the whole object to a JSON parser."""
    out: dict[str, object] = {}
    for key in ("goal", "notes"):
        m = re.search(rf'"{key}"\s*:\s*"([^"]*)"', text)
        if m:
            out[key] = m[1]
    m = re.search(r'"expand"\s*:\s*"?(\d+)', text)
    if m:
        out["expand"] = m[1]
    for key in ("priorities", "research", "civics", "build"):
        m = re.search(rf'"{key}"\s*:\s*\[([^\]]*)\]', text)
        if m:
            out[key] = re.findall(r'"([^"]+)"', m[1])
    return out


# Decisions put to the workers --------------------------------------------------------------


@dataclass(frozen=True)
class Choice:
    """One decision for a worker: ``options[0]`` is greedy's pick (``None`` buys nothing)."""

    key: str  # "c3" production, "b3" purchase, "u17" a unit's orders
    kind: str  # one of KIND_ORDER
    worker: str  # "city 3", "settlers", "builders", "traders" or "military"
    title: str
    options: tuple[Action | None, ...]
    labels: tuple[str, ...]


@dataclass(frozen=True)
class Pick:
    action: Action | None
    label: str
    worker: str
    default: bool  # the worker kept greedy's pick


@dataclass
class TurnStats:
    turn: int
    usage: Usage = field(default_factory=Usage)
    advisor: bool = False
    asked: int = 0  # decisions put to workers
    answered: int = 0  # decisions a worker answered with one of its options
    changed: int = 0  # answers that differ from greedy's pick
    unusable: int = 0  # answers that were no option of the decision
    played: int = 0  # changed picks played in place of greedy's (buying nothing included)
    stale: int = 0  # changed picks the game no longer allowed when their turn came
    trimmed: int = 0  # decisions left to greedy to stay under the token cap
    greedy: int = 0  # steps greedy played
    errors: int = 0  # LLM calls that failed

    def event(self) -> dict:
        u = self.usage
        return {
            "type": "mastaba_turn",
            "turn": self.turn,
            "calls": u.calls,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "cost_usd": u.cost_usd,
            "advisor": self.advisor,
            "asked": self.asked,
            "answered": self.answered,
            "changed": self.changed,
            "unusable": self.unusable,
            "played": self.played,
            "stale": self.stale,
            "trimmed": self.trimmed,
            "greedy": self.greedy,
            "errors": self.errors,
        }


class MastabaAgent:
    name = "mastaba"

    def __init__(
        self,
        client: LLMClient | None = None,
        *,
        advisor_every: int = 5,
        turn_tokens: int = 10_000,
        max_tokens: int = 1024,
        max_retries: int = 1,
        batch: bool = True,
        cot: bool = True,
        stance: str = "none",
    ) -> None:
        if advisor_every < 1:
            raise ValueError("advisor_every must be at least 1")
        self._client = client
        self.advisor_every = advisor_every
        self.turn_tokens = turn_tokens
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.batch = batch
        self.cot = cot
        self.stance = stance
        self._stance = stance_section(stance)  # rejects an unknown name
        self.greedy = GreedyAgent()
        self.reset(0)

    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = make_client()
        return self._client

    def config(self) -> dict:
        return {
            "model": self.client.model,
            "advisor_every": self.advisor_every,
            "turn_tokens": self.turn_tokens,
            "max_tokens": self.max_tokens,
            "max_retries": self.max_retries,
            "batch": self.batch,
            "cot": self.cot,
            "stance": self.stance,
        }

    def reset(self, seed: int) -> None:
        self.greedy.reset(seed)
        self.plan = Plan()
        self._apply(self.plan)
        self._advised: int | None = None  # turn of the last advisor call
        self._stats = TurnStats(turn=-1)
        self._pending: dict[str, Pick] = {}
        self._asked: set[str] = set()
        self._declined: set[int] = set()  # cities whose worker chose to buy nothing
        self._step_usage = Usage()
        self._errors = 0

    # Playing -------------------------------------------------------------------------------

    def act(self, snap: Snapshot) -> Decision:
        self._step_usage = Usage()
        events: list[dict] = []
        if snap.turn != self._stats.turn:
            self._begin_turn(snap, events)
        self._ask_workers(snap)
        decision = self._plan_pick(snap) or self._steer(snap)
        if isinstance(decision.action, EndTurn):
            # If the end of turn is refused, the next end_turn repeats this with new totals.
            events.append(self._stats.event())
        usage = self._step_usage if self._step_usage.calls else None
        return Decision(decision.action, decision.reasoning, usage, tuple(events))

    def observe_result(self, decision: Decision, result: StepResult, nxt: Snapshot) -> None:
        self.greedy.observe_result(decision, result, nxt)

    def _begin_turn(self, snap: Snapshot, events: list[dict]) -> None:
        self._stats = TurnStats(turn=snap.turn)
        self._pending, self._asked, self._declined = {}, set(), set()
        if self._advised is None or snap.turn - self._advised >= self.advisor_every:
            plan = self._advise(snap, events)
            if plan is not None:
                self.plan = plan
                self._apply(plan)
                events.append({"type": "mastaba_plan", **plan.model_dump(mode="json")})

    def _apply(self, plan: Plan) -> None:
        self.greedy.goal = plan.goal
        self.greedy.max_cities = plan.expand

    def _plan_pick(self, snap: Snapshot) -> Decision | None:
        """Research and civics follow the plan's targets while any is on offer."""
        legal = set(snap.legal_actions)
        kinds = {b.kind for b in snap.blockers}
        if "research_needed" in kinds:
            for tech in self.plan.research:
                if SetResearch(tech=tech) in legal:
                    return Decision(SetResearch(tech=tech), f"[plan] research {tech}")
        if "civic_needed" in kinds:
            for civic in self.plan.civics:
                if SetCivic(civic=civic) in legal:
                    return Decision(SetCivic(civic=civic), f"[plan] develop {civic}")
        return None

    def _steer(self, snap: Snapshot) -> Decision:
        """Greedy proposes each step. When the worker for that city or unit changed greedy's
        pick, the worker's pick is played instead; a pick that kept the default leaves greedy's
        step alone. So a worker that always keeps the default plays exactly like greedy, and a
        changed pick is played in greedy's order, when greedy turns to that city or unit."""
        while True:
            view = self._view(snap)
            proposal = self.greedy.fork().act(view).action
            key = _key_of(proposal)
            pick = self._pending.pop(key, None) if key else None
            if pick is None or pick.default:
                if isinstance(proposal, EndTurn):
                    late = self._leftover(view)
                    if late is not None:
                        return late
                break
            if pick.action is None:  # the worker buys nothing here; ask greedy again
                assert key is not None  # the pick was filed under it
                self._declined.add(int(key[1:]))
                self._stats.played += 1
                continue
            if self._playable(pick, view):
                return self._play(pick)
            self._stats.stale += 1
            break
        self._stats.greedy += 1
        d = self.greedy.act(view)
        return Decision(d.action, f"[greedy] {d.reasoning or ''}".rstrip())

    def _leftover(self, view: Snapshot) -> Decision | None:
        """Changed picks greedy never turned to (a purchase greedy would not make), played
        before the turn ends."""
        for key, pick in list(self._pending.items()):
            del self._pending[key]
            if pick.default or pick.action is None:
                continue
            if _still_open(key, view) and self._playable(pick, view):
                return self._play(pick)
            self._stats.stale += 1
        return None

    def _play(self, pick: Pick) -> Decision:
        assert pick.action is not None  # callers skip a pick that buys nothing
        self._stats.played += 1
        return Decision(pick.action, f"[{pick.worker} worker] {pick.label}")

    def _playable(self, pick: Pick, view: Snapshot) -> bool:
        """Still legal, and a purchase still leaves greedy's gold reserve."""
        if pick.action not in view.legal_actions:
            return False
        if isinstance(pick.action, Purchase):
            city = next(c for c in view.cities if c.id == pick.action.city_id)
            cost = city.purchase_costs.get(pick.action.item, 0)
            return cost <= view.player.gold - _reserve(view)
        return True

    def _view(self, snap: Snapshot) -> Snapshot:
        """The snapshot without purchases in cities whose worker chose to buy nothing."""
        if not self._declined:
            return snap
        legal = tuple(
            a
            for a in snap.legal_actions
            if not (isinstance(a, Purchase) and a.city_id in self._declined)
        )
        return snap.model_copy(update={"legal_actions": legal})

    # The advisor ---------------------------------------------------------------------------

    def advisor_messages(self, snap: Snapshot) -> list[dict[str, str]]:
        system = ADVISOR_SYSTEM.format(strategy=STRATEGY, low=MIN_CITIES, high=MAX_CITIES)
        return [
            {"role": "system", "content": system + self._stance},
            {"role": "user", "content": empire_summary(snap, self.plan)},
        ]

    def _advise(self, snap: Snapshot, events: list[dict]) -> Plan | None:
        messages = self.advisor_messages(snap)
        for _ in range(self.max_retries + 1):
            if not self._fits(messages):
                return None  # over the turn's cap: try again next turn
            self._advised = snap.turn
            self._stats.advisor = True
            text = self._complete(messages)
            if text is None:
                return None
            plan, problems = parse_plan(text, self.plan, snap.turn)
            if plan is not self.plan:
                return plan
            events.append(
                {
                    "type": "mastaba_plan_rejected",
                    "turn": snap.turn,
                    "problems": problems,
                    "reply": text[:500],
                }
            )
            messages = [
                *messages,
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": "That reply was rejected: "
                    + "; ".join(problems)
                    + ". Reply again with only the JSON object.",
                },
            ]
        return None

    # The workers ---------------------------------------------------------------------------

    def _ask_workers(self, snap: Snapshot) -> None:
        """Put this turn's new decisions to the workers: all at the start of a turn, then any
        that come up later (a city founded mid-turn needs production)."""
        keys = [k for k in _open_keys(snap) if k not in self._asked]
        if not keys:
            return
        self._asked.update(keys)
        choices = [c for c in (self._choice(snap, k) for k in keys) if c is not None]
        choices.sort(key=lambda c: KIND_ORDER.index(c.kind))
        if not choices:
            return
        self._stats.asked += len(choices)
        calls = [choices] if self.batch else _by_worker(choices)
        for group in calls:
            self._pending.update(self._run_workers(snap, group))

    def worker_messages(self, snap: Snapshot, choices: list[Choice]) -> list[dict[str, str]]:
        fmt = WORKER_FORMAT_COT if self.cot else WORKER_FORMAT
        return [
            {"role": "system", "content": WORKER_SYSTEM + "\n" + fmt},
            {"role": "user", "content": worker_prompt(snap, self.plan, choices)},
        ]

    def _run_workers(self, snap: Snapshot, choices: list[Choice]) -> dict[str, Pick]:
        messages = self.worker_messages(snap, choices)
        while choices and not self._fits(messages):
            choices = choices[:-1]  # the lowest-priority decision goes to greedy
            self._stats.trimmed += 1
            messages = self.worker_messages(snap, choices)
        for _ in range(self.max_retries + 1):
            if not choices or not self._fits(messages):
                return {}
            text = self._complete(messages)
            if text is None:
                return {}
            picks, unusable, why = parse_choices(text, choices)
            if picks or unusable:
                self._stats.answered += len(picks)
                self._stats.changed += sum(1 for p in picks.values() if not p.default)
                self._stats.unusable += unusable
                if why:
                    picks = {
                        k: Pick(p.action, f"{p.label} ({why})", p.worker, p.default)
                        for k, p in picks.items()
                    }
                return picks
            messages = [
                *messages,
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": 'That reply was rejected: no "choices" object with option '
                    "numbers. Reply again with only the JSON object.",
                },
            ]
        return {}

    def _choice(self, snap: Snapshot, key: str) -> Choice | None:
        """The decision ``key`` with its options, greedy's pick first."""
        kind, ref = key[0], int(key[1:])
        if kind == "u":
            options = [a for a in snap.legal_actions if getattr(a, "unit_id", None) == ref]
            block = [b for b in snap.blockers if b.kind == "unit_needs_orders" and b.ref_id == ref]
            unit = next((u for u in snap.units if u.id == ref), None)
            if unit is None or not options:
                return None
            ranked = self._greedy_ranked(snap, options, block)
            if len(ranked) < 2:
                return None  # nothing to choose: greedy plays it
            group = GROUPS.get(unit.type, "military")
            title = (
                f"{unit.type} {unit.id} at ({unit.coord.q},{unit.coord.r}) "
                f"{_tile_text(snap, unit.coord)}, hp {unit.hp}, "
                f"moves {unit.moves_left}/{unit.max_moves}"
            )
            return _make(key, group, group, title, ranked, snap)
        city = next((c for c in snap.cities if c.id == ref), None)
        if city is None:
            return None
        if kind == "c":
            production = [
                a for a in snap.legal_actions if isinstance(a, SetProduction) and a.city_id == ref
            ]
            block = [
                b for b in snap.blockers if b.kind == "city_needs_production" and b.ref_id == ref
            ]
            default = self._greedy_default(snap, list(production), block)
            if not isinstance(default, SetProduction) or default.item in UNIT_ITEMS:
                return None  # a unit greedy needs now (guard, settler, builder): no choice
            buildings: list[Action] = [a for a in production if a.item not in UNIT_ITEMS]
            ranked = self._greedy_ranked(snap, buildings, block)
            if len(ranked) < 2:
                return None
            title = f"production for {_city_text(city)}; it is building nothing"
            choice = _make(key, "production", f"city {ref}", title, ranked, snap)
            planned = [
                f"{label} (in the plan)"
                if isinstance(a, SetProduction) and a.item in self.plan.build
                else label
                for a, label in zip(choice.options, choice.labels, strict=True)
            ]
            return replace(choice, labels=tuple(planned))
        # Only what the gold above greedy's reserve can pay for: dearer picks would go stale.
        spare = max(0, round(snap.player.gold - _reserve(snap)))
        options = [
            a
            for a in snap.legal_actions
            if isinstance(a, Purchase)
            and a.city_id == ref
            and city.purchase_costs.get(a.item, 0) <= spare
        ]
        # Greedy's own top purchases, or keeping the gold. Greedy buys a builder only when
        # short of them; offered every item, qwen3:8b bought the cheap builder 77 times in
        # 12 games.
        ranked = self._greedy_ranked(snap, options, [])
        if not ranked:
            return None  # greedy would keep its gold: nothing to choose
        title = f"buy with gold in {_city_text(city)}; {spare} gold to spare"
        return _make(key, "purchase", f"city {ref}", title, [*ranked, None], snap)

    def _greedy_ranked(
        self,
        snap: Snapshot,
        options: list[Action],
        blockers: list[Blocker],
    ) -> list[Action]:
        """Greedy's first ``TOP_PICKS`` choices among ``options``: its pick, then its pick
        with that one taken away, and so on; a production item goes at every tile at once.
        Only greedy's first pick may be a move, skip or fortify. As fallbacks they are
        errands without a reason (a second-best step, a builder walking off its job, a unit
        left idle), and a small model picks them often: on 12 seeds, 149 of the 222 changes
        it played sent a builder away from the improvement greedy was about to build."""
        ranked: list[Action] = []
        rest = list(options)
        while rest and len(ranked) < TOP_PICKS:
            pick = self._greedy_default(snap, rest, blockers)
            if pick is None or (ranked and not _does_something(pick)):
                break
            ranked.append(pick)
            item = getattr(pick, "item", None)
            rest = [
                a
                for a in rest
                if a != pick
                and _does_something(a)
                and (item is None or getattr(a, "item", None) != item)
            ]
        return ranked

    def _greedy_default(
        self, snap: Snapshot, options: list[Action], blockers: list[Blocker]
    ) -> Action | None:
        """What greedy would play if only ``options`` were legal, asked of a copy of it."""
        view = snap.model_copy(
            update={"legal_actions": tuple(options), "blockers": tuple(blockers)}
        )
        action = self.greedy.fork().act(view).action
        return action if action in options else None

    # LLM calls -----------------------------------------------------------------------------

    def _fits(self, messages: list[dict[str, str]]) -> bool:
        spent = self._stats.usage.input_tokens + self._stats.usage.output_tokens
        need = estimate_tokens("".join(m["content"] for m in messages)) + self.max_tokens
        return spent + need <= self.turn_tokens

    def _complete(self, messages: list[dict[str, str]]) -> str | None:
        """One call. A failed call returns ``None`` (greedy plays on) unless it is the
        ``MAX_LLM_ERRORS``-th failure in a row: then the server is down and the run stops."""
        try:
            reply = self.client.complete(messages, max_tokens=self.max_tokens)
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


# Reading worker replies ------------------------------------------------------------------


def parse_choices(text: str, choices: list[Choice]) -> tuple[dict[str, Pick], int, str]:
    """The picks in a worker reply, how many answers were no option of their decision, and
    the reply's ``why``. An answer is an option number, or an action object that must be one
    of the decision's options; a decision left out is simply not answered."""
    obj = extract_json(text)
    if obj is None:
        return {}, 0, ""
    nested = obj.get("choices")
    raw = nested if isinstance(nested, dict) else obj
    answers = {str(k).strip().strip("[]").lower(): v for k, v in raw.items()}
    said = obj.get("why")
    why = said if isinstance(said, str) else ""
    picks: dict[str, Pick] = {}
    unusable = 0
    for c in choices:
        if c.key not in answers:
            continue
        index = _option_index(answers[c.key], c)
        if index is None:
            unusable += 1
            continue
        picks[c.key] = Pick(c.options[index], c.labels[index], c.worker, index == 0)
    return picks, unusable, why.strip()[:200]


def _option_index(answer: object, c: Choice) -> int | None:
    if isinstance(answer, bool):
        return None
    if isinstance(answer, str) and answer.strip().isdigit():
        answer = int(answer.strip())
    if isinstance(answer, int):
        return answer if 0 <= answer < len(c.options) else None
    if isinstance(answer, dict):
        try:
            action = parse_action(answer)
        except ValidationError:
            return None
        return c.options.index(action) if action in c.options else None
    return None


# Prompt text -----------------------------------------------------------------------------


def empire_summary(snap: Snapshot, plan: Plan) -> str:
    """What the advisor reads: the empire in a dozen lines, no map and no move lists."""
    me = snap.player
    y = me.yields
    lines = [f"Turn {snap.turn} of {snap.max_turns}. Score {me.score}."]
    for ct in snap.contacts:
        war = "at war" if ct.at_war else "at peace"
        score = f", score {ct.score}" if ct.score is not None else ""
        lines.append(f"Rival: {ct.civ}, {war}{score}.")
    lines.append(
        f"Gold {me.gold:g} ({y.gold:+g} a turn). Science {y.science:g}, culture {y.culture:g} "
        "a turn."
    )
    cities = [c for c in snap.cities if c.owner == me.id]
    lines.append(f"Cities ({len(cities)}):" if cities else "Cities: none yet.")
    lines += [f"- {_city_text(c)}, building {c.production or 'nothing'}" for c in cities]
    mine = Counter(u.type for u in snap.units if u.owner == me.id)
    units = ", ".join(f"{n} {t}" for t, n in sorted(mine.items())) or "none"
    lines.append(f"Units: {units}.")
    if snap.trade.capacity:
        lines.append(f"Trade routes: {snap.trade.used} of {snap.trade.capacity} in use.")
    threats = [
        u
        for u in snap.units
        if hostile(u, me.id) and any(distance(u.coord, c.coord) <= 4 for c in cities)
    ]
    lines.append(f"Hostile units within 4 tiles of a city: {len(threats)}.")
    lines.append(f"Open city sites known: {_open_sites(snap)}.")
    for label, tree in (("Research", snap.tech), ("Civics", snap.civics)):
        now = tree.current or "nothing"
        lines.append(
            f"{label}: on {now}; {len(tree.completed)} done; "
            f"on offer: {', '.join(tree.available) or 'nothing'}."
        )
    for goal, order in GOALS.items():
        techs = [t for t in order["tech"] if t not in snap.tech.completed][:MAX_TARGETS]
        civics = [c for c in order["civic"] if c not in snap.civics.completed][:MAX_TARGETS]
        lines.append(
            f"Default order for {goal}: research {', '.join(techs) or 'done'}; "
            f"civics {', '.join(civics) or 'done'}."
        )
    gov = snap.government
    if gov.current:
        filled = sum(1 for s in gov.slots if s.policy)
        lines.append(
            f"Government: {gov.current}, {filled} of {len(gov.slots)} policy slots filled."
        )
    lines.append("Current " + plan.render())
    return "\n".join(lines)


def worker_prompt(snap: Snapshot, plan: Plan, choices: list[Choice]) -> str:
    me = snap.player
    lines = [
        f"Turn {snap.turn} of {snap.max_turns}. Gold {me.gold:g} ({me.yields.gold:+g} a turn), "
        f"score {me.score}, {len(snap.cities)} cities.",
        plan.render(),
    ]
    worker = None
    for c in choices:
        if c.worker != worker:
            worker = c.worker
            lines.append(f"\n## {worker} worker")
        lines.append(f"[{c.key}] {c.title}:")
        lines += [f"  {i} {label}" for i, label in enumerate(c.labels)]
    lines.append("\nAnswer every key: " + ", ".join(c.key for c in choices) + ".")
    return "\n".join(lines)


def _make(
    key: str, kind: str, worker: str, title: str, options: Sequence[Action | None], snap: Snapshot
) -> Choice:
    options = options[:MAX_OPTIONS]
    labels = [_label(a, snap) for a in options]
    labels[0] += " (default)"
    return Choice(key, kind, worker, title, tuple(options), tuple(labels))


def _label(a: Action | None, snap: Snapshot) -> str:
    match a:
        case None:
            return "buy nothing"
        case MoveUnit(to=to):
            foe = next((u for u in snap.units if u.coord == to and u.owner != snap.player.id), None)
            if foe is not None:
                return f"attack the {foe.type} at ({to.q},{to.r})"
            return f"move to ({to.q},{to.r}) {_tile_text(snap, to)}"
        case UnitCommand(command="found_city", unit_id=uid):
            unit = next(u for u in snap.units if u.id == uid)
            value = site_value(terrain_map(snap), unit.coord)
            return f"found a city here (land value {value:.1f} of 4)"
        case UnitCommand(command="skip"):
            return "skip this turn"
        case UnitCommand(command=cmd):
            return cmd
        case ImproveTile(improvement=name):
            return f"build a {name} here"
        case RemoveFeature():
            return "chop the feature here for production"
        case MakeTradeRoute(target_city_id=target):
            city = next((c for c in snap.cities if c.id == target), None)
            return f"trade route to {city.name if city else f'city {target}'}"
        case SetProduction(item=item, at=at):
            return item + (f" at ({at.q},{at.r})" if at is not None else "")
        case Purchase(city_id=cid, item=item):
            city = next(c for c in snap.cities if c.id == cid)
            return f"buy {item} for {city.purchase_costs.get(item, '?')} gold"
    return action_json(a)


def _tile_text(snap: Snapshot, at: Coord) -> str:
    tile = next((t for t in snap.tiles if t.coord == at), None)
    if tile is None:
        return "(unknown land)"
    return tile.terrain + (f" {tile.feature}" if tile.feature else "")


def _city_text(c: City) -> str:
    extra = (", capital" if c.is_capital else "") + (
        f", districts {', '.join(c.districts)}" if c.districts else ""
    )
    return f"city {c.id} {c.name} (pop {c.population}{extra})"


def _open_sites(snap: Snapshot) -> int:
    return sum(
        1
        for t in snap.tiles
        if can_settle(t.terrain)
        and t.owner is None
        and all(distance(t.coord, c.coord) >= 4 for c in snap.cities)
    )


def _reserve(snap: Snapshot) -> float:
    return RESERVE_BASE + RESERVE_PER_CITY * len(snap.cities)


def _open_keys(snap: Snapshot) -> list[str]:
    """Decisions the workers own right now: idle cities, units waiting for orders, and cities
    that could buy something with gold above greedy's reserve."""
    keys = []
    for b in snap.blockers:
        if b.ref_id is None:
            continue
        if b.kind == "city_needs_production":
            keys.append(f"c{b.ref_id}")
        elif b.kind == "unit_needs_orders":
            keys.append(f"u{b.ref_id}")
    spare = snap.player.gold - _reserve(snap)
    for c in snap.cities:
        if any(
            isinstance(a, Purchase)
            and a.city_id == c.id
            and c.purchase_costs.get(a.item, 0) <= spare
            for a in snap.legal_actions
        ):
            keys.append(f"b{c.id}")
    return keys


def _key_of(action: object) -> str | None:
    """The worker decision an action belongs to."""
    if isinstance(action, SetProduction):
        return f"c{action.city_id}"
    if isinstance(action, Purchase):
        return f"b{action.city_id}"
    unit = getattr(action, "unit_id", None)
    return None if unit is None else f"u{unit}"


def _still_open(key: str, snap: Snapshot) -> bool:
    kind, ref = key[0], int(key[1:])
    if kind == "b":
        return True
    wanted = "city_needs_production" if kind == "c" else "unit_needs_orders"
    return any(b.kind == wanted and b.ref_id == ref for b in snap.blockers)


def _does_something(a: Action) -> bool:
    """Not a move, skip or fortify: what a unit may be offered beside greedy's pick."""
    if isinstance(a, UnitCommand):
        return a.command not in ("skip", "fortify")
    return not isinstance(a, MoveUnit)


def _by_worker(choices: list[Choice]) -> list[list[Choice]]:
    groups: dict[str, list[Choice]] = {}
    for c in choices:
        groups.setdefault(c.worker, []).append(c)
    return list(groups.values())
