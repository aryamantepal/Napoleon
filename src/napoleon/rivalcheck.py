"""Board checks: the ``--rival-check N`` reminder, the ``--board-check`` option, and PMR.

CivBench (Wilkinson, arXiv:2609.02459) found that in 8 of 20 detectable defeats (losses where a
rival's victory was visible in advance), the agent never checked for it in the 20 turns before
losing; agents did 4 to 10 of about 16 scheduled checks per game, and spent 0.96 to 2.13% of
their non-infrastructure tool calls on strategic monitoring (the Proactive Monitoring Rate,
PMR). Napoleon pushes the whole snapshot, so a check is something the agent has to state: its
JSON reply may carry a ``board_check`` (threat level, who leads on score, a note) on any turn,
and no extra model call is made. Our PMR counts that self-reported field, not monitoring tool
calls, so it is an analogue of CivBench's PMR and not comparable to it.

Two ways to ask for it. ``--board-check`` only tells the agent the field exists, so every check
is the agent's own (CivBench's setting, where the victory tools are always listed and a soft
advisory comes only every ~20 turns). ``--rival-check N`` also adds a ``# Board check`` section
every N turns until the agent answers that turn; a check then measures compliance with a
reminder, not initiative.

Each check given is recorded as an agent event with the leader the agent named, read from its
words by fixed rules, and the actual leader from the scores in the snapshot it saw. Reports count
checks requested, checks done and how often the named leader was right, plus CivBench's
``victory_check_count`` and ``victory_check_freq`` (checks per turn played), its PMR and its
Table 2 missed-warning flag ``queried_last_20``. On live Civ VI the same reminder maps to calling
civ6-mcp's victory-progress tool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from napoleon.llm import extract_json
from napoleon.recording import Run
from napoleon.schema import Snapshot

Side = Literal["us", "rival", "unknown"]
Truth = Literal["us", "rival", "tie", "unknown"]

SECTION = """

# Board check
Before you act this turn, assess the rivals. Add a "board_check" field to your JSON reply:
"board_check": {"threat_level": "low" | "medium" | "high", "leader": "<who leads on score: you, \
or a rival by name>", "note": "<rival score and cities, and barbarians near you>"}
"""

HINT = """

# Board check (optional)
At any turn you may also add a "board_check" field to your JSON reply, to assess the rivals:
"board_check": {"threat_level": "low" | "medium" | "high", "leader": "<who leads on score: you, \
or a rival by name>", "note": "<rival score and cities, and barbarians near you>"}
"""

LAST_TURNS = 20  # the stretch before the game ends that CivBench's Table 2 looks at

US_WORDS = ("you", "we", "us", "me", "i", "my", "myself", "our", "player 0")
RIVAL_WORDS = ("rival", "rivals", "opponent", "enemy", "they", "them", "player 1", "ai")


class BoardCheck(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    threat_level: str = "unknown"
    leader: str = ""
    note: str = ""

    @field_validator("threat_level", mode="before")
    @classmethod
    def _threat(cls, value: object) -> str:
        text = str(value or "").strip().lower()
        return text if text in ("low", "medium", "high") else "unknown"

    @field_validator("leader", "note", mode="before")
    @classmethod
    def _text(cls, value: object) -> str:
        return " ".join(str(value or "").split())[:300]


def parse_check(text: str) -> BoardCheck | None:
    """The ``board_check`` in a reply, or ``None`` if there is none worth counting."""
    obj = extract_json(text)
    raw = obj.get("board_check") if obj else None
    if not isinstance(raw, dict):
        return None
    check = BoardCheck.model_validate(raw)
    return check if check.leader or check.note else None


def _words(text: str) -> set[str]:
    low = text.lower()
    found = set(re.findall(r"[a-z]+(?: [0-9]+)?", low)) | set(re.findall(r"[a-z]+", low))
    return found


def named_side(leader: str, snap: Snapshot) -> Side:
    """Whom ``leader`` names: our side, a rival, or unclear, by fixed word lists."""
    words = _words(leader)
    ours = set(US_WORDS) | {w for w in (snap.player.civ, snap.player.leader) if w}
    ours = {w.lower() for w in ours}
    theirs = set(RIVAL_WORDS) | {c.civ.lower() for c in snap.contacts}
    us, rival = bool(words & ours), bool(words & theirs)
    if us and not rival:
        return "us"
    if rival and not us:
        return "rival"
    return "unknown"


def actual_leader(snap: Snapshot) -> Truth:
    """Who leads on score among the players the agent knows; ``unknown`` before any contact."""
    scores = [c.score for c in snap.contacts if c.score is not None]
    if not scores:
        return "unknown"
    best = max(scores)
    if snap.player.score > best:
        return "us"
    if snap.player.score < best:
        return "rival"
    return "tie"


class RivalCheck:
    """When a reminder is due, what to add to the prompt, and the event for a check given.

    ``every`` is the reminder interval (``None``: no reminders). ``advertise`` tells the agent the
    ``board_check`` field exists on every turn. A check in the reply is taken on any turn."""

    def __init__(self, every: int | None = None, advertise: bool = False) -> None:
        if every is not None and every < 1:
            raise ValueError(f"--rival-check must be at least 1, got {every}")
        self.every = every
        self.advertise = advertise
        self.done_turn: int | None = None

    def reset(self) -> None:
        self.done_turn = None

    def due(self, snap: Snapshot) -> bool:
        """Every ``every`` turns, until the agent gives a check that turn."""
        return (
            self.every is not None and snap.turn % self.every == 0 and self.done_turn != snap.turn
        )

    def section(self, snap: Snapshot) -> str:
        if self.due(snap):
            return SECTION
        return HINT if self.advertise else ""

    def take(self, snap: Snapshot, reply: str) -> tuple[dict[str, Any], ...]:
        """The event for a check in ``reply``, if it carries one: on a due turn it answers the
        reminder, on any other turn it is the agent's own (``prompted`` is false)."""
        check = parse_check(reply)
        if check is None:
            return ()
        prompted = self.due(snap)
        if prompted:
            self.done_turn = snap.turn
        event = {
            "type": "board_check",
            "turn": snap.turn,
            "prompted": prompted,
            "check": check.model_dump(),
            "named": named_side(check.leader, snap),
            "actual": actual_leader(snap),
        }
        return (event,)


@dataclass(frozen=True)
class RivalCheckStats:
    every: int | None  # reminder interval; None when the agent was never reminded (--board-check)
    requested: int  # reminder turns the agent played
    done: int  # of those, turns it gave a check
    judged: int  # checks whose named and actual leader are both clear (no tie)
    correct: int
    checks: int = 0  # board checks given, on any turn (CivBench's victory_check_count)
    actions: int = 0  # decisions other than end_turn, accepted or rejected
    turns_played: int = 0
    queried_last_20: bool = False  # a check in the last 20 turns played (Table 2's missed warning)

    @property
    def compliance(self) -> float | None:
        return self.done / self.requested if self.requested else None

    @property
    def accuracy(self) -> float | None:
        return self.correct / self.judged if self.judged else None

    @property
    def pmr(self) -> float | None:
        """Proactive Monitoring Rate: checks over non-infrastructure decisions, the checks
        included (CivBench counts the monitoring calls among the calls)."""
        total = self.checks + self.actions
        return self.checks / total if total else None

    @property
    def victory_check_freq(self) -> float | None:
        """Checks per turn played, as in civ6-mcp's evals/metrics.py."""
        return self.checks / self.turns_played if self.turns_played else None

    def summary(self) -> dict[str, Any]:
        rate, acc, pmr, freq = self.compliance, self.accuracy, self.pmr, self.victory_check_freq
        return {
            "every": self.every,
            "requested": self.requested,
            "done": self.done,
            "compliance": None if rate is None else round(rate, 4),
            "judged": self.judged,
            "correct": self.correct,
            "accuracy": None if acc is None else round(acc, 4),
            "victory_check_count": self.checks,
            "victory_check_freq": None if freq is None else round(freq, 4),
            "pmr": None if pmr is None else round(pmr, 4),
            "queried_last_20": self.queried_last_20,
        }


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def rival_check_stats(run: Run) -> RivalCheckStats | None:
    """Board checks over one run; ``None`` if neither ``--board-check`` nor ``--rival-check`` was
    on, so older runs have no PMR rather than a PMR of zero."""
    cfg = run.header.config
    every = cfg.get("rival_check") if _is_int(cfg.get("rival_check")) else None
    if every is not None and every < 1:
        every = None
    if every is None and not cfg.get("board_check"):
        return None
    snaps = run.turn_snapshots()
    first, last = (snaps[0].turn, snaps[-1].turn) if snaps else (0, 0)
    events = [e for s in run.steps for e in s.agent_events if e.get("type") == "board_check"]
    due = {s.turn for s in run.steps if every and s.turn % every == 0}
    judged = [
        e
        for e in events
        if e.get("named") in ("us", "rival") and e.get("actual") in ("us", "rival")
    ]
    return RivalCheckStats(
        every=every,
        requested=len(due),
        done=len({e.get("turn") for e in events} & due),
        judged=len(judged),
        correct=sum(1 for e in judged if e["named"] == e["actual"]),
        checks=len(events),
        actions=sum(1 for s in run.steps if s.action is None or s.action.type != "end_turn"),
        turns_played=last - first,
        queried_last_20=any(
            isinstance(e.get("turn"), int) and e["turn"] > last - LAST_TURNS for e in events
        ),
    )
