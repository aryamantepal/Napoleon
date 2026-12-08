"""Plan follow-through and the Reflection-Action Gap (RAG@K).

CivBench (Wilkinson, arXiv:2609.02459) measures how many of the concrete next moves an agent
states in its planning reflection it then makes within K turns: ``RAG@K = (Y + 0.5 P) / total``,
where Y commitments were executed, P partly executed, and the rest not. CivBench labels each
commitment with an LLM rubric. Here the commitments are the typed ``intents`` in the agent's
diary entries (``napoleon.diary``), so extraction and labelling are exact: no free text is
parsed and no model judges anything.

An intent stated in the entry for turn ``t`` is **fulfilled** (Y) when an accepted action of the
same type on the same target is taken in turns ``t+1 .. t+K`` (``K = window``, default 10); its
delay is the action's turn minus ``t``. Same target means: a unit id (or, for ``move_unit``, the
destination tile), a city id or item name for production, and the tech or civic name. A
``unit_command`` intent that names a command needs that command. An intent whose window passed
without a match is **expired**. It is **partial** (P) if an action of its type was taken on
another target meanwhile, and not executed otherwise. So ``RAG@K = (fulfilled + 0.5 partial) /
(fulfilled + expired)``.

Every statement is its own commitment: an agent that restates a plan each turn is judged on each
restatement, and one action fulfils every open restatement of it. (Merging restatements into one
open intent would let a longer window lower the score, because a restatement could no longer
open a fresh window.) Our choice, not the paper's: an intent whose window runs past the end of
the game is **censored**, since there was not time to judge it, and is left out of the
denominator. Runs with no diary have no follow-through (``None``), not zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median
from typing import Any

from pydantic import ValidationError

from napoleon.diary import Intent
from napoleon.recording import Run
from napoleon.schema import (
    Action,
    Coord,
    MoveUnit,
    SetCivic,
    SetProduction,
    SetResearch,
    UnitCommand,
)

DEFAULT_WINDOW = 10


@dataclass(frozen=True)
class FollowThrough:
    window: int
    stated: int = 0
    fulfilled: int = 0
    expired: int = 0
    censored: int = 0
    partial: int = 0  # expired intents whose action type was taken on another target
    on_time: int = 0  # fulfilled by the intent's own by_turn
    delays: tuple[int, ...] = field(default=())

    @property
    def resolved(self) -> int:
        return self.fulfilled + self.expired

    @property
    def rate(self) -> float | None:
        return self.fulfilled / self.resolved if self.resolved else None

    @property
    def rag(self) -> float | None:
        """RAG@K, ``(Y + 0.5 P) / judged``; ``None`` when nothing could be judged."""
        return (self.fulfilled + 0.5 * self.partial) / self.resolved if self.resolved else None

    @property
    def median_delay(self) -> float | None:
        return float(median(self.delays)) if self.delays else None

    def summary(self) -> dict[str, Any]:
        rag = self.rag
        return {
            "window": self.window,
            "rag_k": self.window,
            "rag_at_k": None if rag is None else round(rag, 4),
            "intents": self.stated,
            "fulfilled": self.fulfilled,
            "expired": self.expired,
            "censored": self.censored,
            "partial": self.partial,
            "on_time": self.on_time,
            "rate": None if self.rate is None else round(self.rate, 4),
            "median_delay": self.median_delay,
        }


def same_type(i: Intent, a: Action) -> bool:
    return a.type == i.type


def matches(i: Intent, a: Action) -> bool:
    """Whether action ``a`` carries out intent ``i`` (same type, same target)."""
    t = i.target
    if isinstance(a, MoveUnit) and i.type == "move_unit":
        return a.to == t if isinstance(t, Coord) else a.unit_id == t
    if isinstance(a, UnitCommand) and i.type == "unit_command":
        return a.unit_id == t and (i.command is None or a.command == i.command)
    if isinstance(a, SetProduction) and i.type == "set_production":
        return a.city_id == t if isinstance(t, int) else a.item == t
    if isinstance(a, SetResearch) and i.type == "set_research":
        return a.tech == t
    if isinstance(a, SetCivic) and i.type == "set_civic":
        return a.civic == t
    return False


@dataclass
class _Open:
    intent: Intent
    stated: int  # the turn the entry was about
    partial: bool = False


def _intents(event: dict[str, Any]) -> tuple[int, list[Intent]] | None:
    """The turn and intents of a diary event, or ``None`` if it is not a written entry."""
    entry = event.get("entry") if event.get("type") == "diary" else None
    if not isinstance(entry, dict) or not isinstance(entry.get("turn"), int):
        return None
    out = []
    for raw in entry.get("intents") or []:
        try:
            out.append(Intent.model_validate(raw))
        except ValidationError:
            continue
    return entry["turn"], out


def follow_through(run: Run, window: int = DEFAULT_WINDOW) -> FollowThrough | None:
    """Follow-through over one run, or ``None`` if the agent kept no diary."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    diary = False
    pending: list[_Open] = []
    stated = fulfilled = expired = partial = on_time = 0
    delays: list[int] = []

    def expire(o: _Open) -> None:
        nonlocal expired, partial
        expired += 1
        partial += o.partial

    for s in run.steps:
        for event in s.agent_events:
            if event.get("type") == "diary":
                diary = True
            found = _intents(event)
            if found is None:
                continue
            turn, intents = found
            pending += [_Open(i, turn) for i in intents]
            stated += len(intents)
        still = []
        for o in pending:
            if s.turn > o.stated + window:
                expire(o)
            else:
                still.append(o)
        pending = still
        if s.action is None or not s.result.ok:
            continue
        still = []
        for o in pending:
            if matches(o.intent, s.action):
                fulfilled += 1
                delays.append(s.turn - o.stated)
                on_time += s.turn <= o.intent.by_turn
                continue
            if same_type(o.intent, s.action):
                o.partial = True
            still.append(o)
        pending = still
    if not diary:
        return None
    last = (
        run.footer.final_snapshot.turn if run.footer else (run.steps[-1].turn if run.steps else 0)
    )
    censored = 0
    for o in pending:
        if last > o.stated + window:  # the whole window was played
            expire(o)
        else:
            censored += 1
    return FollowThrough(
        window=window,
        stated=stated,
        fulfilled=fulfilled,
        expired=expired,
        censored=censored,
        partial=partial,
        on_time=on_time,
        delays=tuple(delays),
    )


def pooled(parts: list[FollowThrough | None], window: int = DEFAULT_WINDOW) -> FollowThrough | None:
    """Several runs' follow-through added up, or ``None`` if none kept a diary."""
    got = [p for p in parts if p is not None]
    if not got:
        return None
    return FollowThrough(
        window=got[0].window if got else window,
        stated=sum(p.stated for p in got),
        fulfilled=sum(p.fulfilled for p in got),
        expired=sum(p.expired for p in got),
        censored=sum(p.censored for p in got),
        partial=sum(p.partial for p in got),
        on_time=sum(p.on_time for p in got),
        delays=tuple(d for p in got for d in p.delays),
    )
