"""A periodic rival check (the ``--rival-check N`` prompting condition).

CivBench (Wilkinson, arXiv:2609.02459) found that in 7 of 20 losses where a rival's victory was
visible in advance, the agent never checked for it in the 20 turns before losing; agents did 4
to 10 of about 16 scheduled checks per game. Napoleon pushes the whole snapshot, so a check is
something the agent has to state: every N turns the prompt gains a ``# Board check`` section,
and the agent's JSON reply may carry a ``board_check`` (threat level, who leads on score, a
note). No extra model call is made.

Each check given is recorded as an agent event with the leader the agent named, read from its
words by fixed rules, and the actual leader from the scores in the snapshot it saw. Reports count
checks requested, checks done, and how often the named leader was right. On live Civ VI the same
reminder maps to calling civ6-mcp's victory-progress tool.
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
    """When a check is due, what to add to the prompt, and the event for a check given."""

    def __init__(self, every: int) -> None:
        if every < 1:
            raise ValueError(f"--rival-check must be at least 1, got {every}")
        self.every = every
        self.done_turn: int | None = None

    def reset(self) -> None:
        self.done_turn = None

    def due(self, snap: Snapshot) -> bool:
        """Every ``every`` turns, until the agent gives a check that turn."""
        return snap.turn % self.every == 0 and self.done_turn != snap.turn

    def section(self, snap: Snapshot) -> str:
        return SECTION if self.due(snap) else ""

    def take(self, snap: Snapshot, reply: str) -> tuple[dict[str, Any], ...]:
        """The event for a check in ``reply`` if one was due and given, else ``()``."""
        if not self.due(snap):
            return ()
        check = parse_check(reply)
        if check is None:
            return ()
        self.done_turn = snap.turn
        event = {
            "type": "board_check",
            "turn": snap.turn,
            "check": check.model_dump(),
            "named": named_side(check.leader, snap),
            "actual": actual_leader(snap),
        }
        return (event,)


@dataclass(frozen=True)
class RivalCheckStats:
    every: int
    requested: int  # check turns the agent played
    done: int  # of those, turns it gave a check
    judged: int  # checks whose named and actual leader are both clear (no tie)
    correct: int

    @property
    def compliance(self) -> float | None:
        return self.done / self.requested if self.requested else None

    @property
    def accuracy(self) -> float | None:
        return self.correct / self.judged if self.judged else None

    def summary(self) -> dict[str, Any]:
        rate = self.compliance
        acc = self.accuracy
        return {
            "every": self.every,
            "requested": self.requested,
            "done": self.done,
            "compliance": None if rate is None else round(rate, 4),
            "judged": self.judged,
            "correct": self.correct,
            "accuracy": None if acc is None else round(acc, 4),
        }


def rival_check_stats(run: Run) -> RivalCheckStats | None:
    """Checks requested, given and right over one run; ``None`` if the condition was off."""
    every = run.header.config.get("rival_check")
    if not isinstance(every, int) or isinstance(every, bool) or every < 1:
        return None
    due = {s.turn for s in run.steps if s.turn % every == 0}
    events = [e for s in run.steps for e in s.agent_events if e.get("type") == "board_check"]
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
    )
