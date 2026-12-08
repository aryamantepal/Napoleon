"""A per-turn diary for stateless LLM agents (the ``--diary`` prompting condition).

CivBench (Wilkinson, arXiv:2609.02459) found that external memory decides whether a game
finishes: without a per-turn on-disk diary only 21% of its games reached an ending. Its diary
has five fields, kept here with the meanings of its AGENTS.md: tactical (what happened: specific
units, tiles, outcomes), strategic (standings vs rivals: yields, city count, victory path
viability with numbers), tooling (tool issues observed, or "No issues"), planning (concrete
actions for the next 5-10 turns with turn estimates) and hypothesis (specific predictions:
attack timing, milestone turns, biggest risks). Each entry
can also list up to three typed ``intents``, concrete actions the agent commits to by a turn,
which ``napoleon.followthrough`` checks against what it then did.

After a turn ends, the agent's next decision first asks the model for that turn's entry (one
extra call per turn, its tokens counted on that step). The last ``window`` entries go into
every later prompt under ``# Diary``. Entries are recorded as agent events on the step, so a
replay shows them. A reply that is not a usable entry is recorded as an error and skipped:
the turn still plays.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from napoleon.llm import LLMClient, clean_reply, extract_json
from napoleon.schema import Coord, Snapshot, UnitCommandName
from napoleon.usage import Usage

FIELDS = ("tactical", "strategic", "tooling", "planning", "hypothesis")
FIELD_CHARS = 300  # each field is cut to this many characters
MAX_INTENTS = 3
DEFAULT_WINDOW = 5

IntentType = Literal["move_unit", "unit_command", "set_production", "set_research", "set_civic"]


class Intent(BaseModel):
    """A concrete action the agent commits to taking by ``by_turn``.

    ``target`` is what the action is about: a unit id (``move_unit``, ``unit_command``), a city
    id or an item name (``set_production``), a tech or civic name, or a destination tile for
    ``move_unit``. ``command`` narrows a ``unit_command`` (``found_city``, ``fortify``,
    ``skip``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: IntentType
    target: int | Coord | str
    by_turn: int
    command: UnitCommandName | None = None


class DiaryEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    turn: int
    tactical: str = ""
    strategic: str = ""
    tooling: str = ""
    planning: str = ""
    hypothesis: str = ""
    intents: tuple[Intent, ...] = Field(default=(), max_length=MAX_INTENTS)

    @field_validator(*FIELDS, mode="before")
    @classmethod
    def _text(cls, value: object) -> str:
        if value is None:
            return ""
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        return " ".join(text.split())[:FIELD_CHARS]


DIARY_FORMAT = """\
You keep a diary: after every turn you write one entry about the turn that just ended.
Reply with one JSON object and nothing else:
{"tactical": "<what happened: specific units, tiles and outcomes>",
 "strategic": "<standings vs rivals: yields, city count, victory path viability, with numbers>",
 "tooling": "<tool or action issues you observed, or 'No issues'>",
 "planning": "<concrete actions for the next 5-10 turns, with turn estimates>",
 "hypothesis": "<specific predictions: attack timing, milestone turns, biggest risks>",
 "intents": [{"type": "<action type>", "target": <id, {"q":..,"r":..} or name>, "by_turn": <turn>}]}
Keep each field to one or two sentences. "intents" lists up to three of the concrete actions in
your planning, each by the turn you will have taken it; "type" is one of move_unit,
unit_command, set_production, set_research, set_civic, and a unit_command intent may add
"command".
"""


def parse_entry(text: str, turn: int) -> tuple[DiaryEntry | None, str | None]:
    """An entry from a model reply, or ``(None, why)``. Bad intents are dropped, not fatal."""
    obj = extract_json(text)
    if obj is None:
        return None, "no JSON object found in the reply"
    fields = {k: obj.get(k) for k in FIELDS}
    if not any(isinstance(v, str) and v.strip() for v in fields.values()):
        return None, "none of the five diary fields was filled"
    intents = []
    raw = obj.get("intents")
    for item in raw if isinstance(raw, list) else []:
        try:
            intents.append(Intent.model_validate(item))
        except ValidationError:
            continue
    try:
        return DiaryEntry(turn=turn, **fields, intents=tuple(intents[:MAX_INTENTS])), None
    except ValidationError as exc:
        return None, f"invalid entry ({exc.errors()[0]['msg']})"


def _intent_text(i: Intent) -> str:
    target = f"({i.target.q},{i.target.r})" if isinstance(i.target, Coord) else str(i.target)
    command = f" {i.command}" if i.command else ""
    return f"{i.type}{command} {target} by turn {i.by_turn}"


def render_entries(entries: list[DiaryEntry], window: int) -> str:
    """The ``# Diary`` prompt section: the last ``window`` entries, oldest first. A window of 0
    shows nothing (the agent writes entries it never reads back)."""
    if window <= 0:
        return ""
    shown = entries[-window:]
    if not shown:
        return "\n\n# Diary\nNo entries yet."
    lines = [f"\n\n# Diary (your last {len(shown)} entries, oldest first)"]
    for e in shown:
        lines.append(f"Turn {e.turn}:")
        lines += [f"  {k}: {getattr(e, k)}" for k in FIELDS if getattr(e, k)]
        if e.intents:
            lines.append("  intents: " + "; ".join(_intent_text(i) for i in e.intents))
    return "\n".join(lines)


class Diary:
    """The diary one agent keeps: what it did this turn, and the entries written so far."""

    def __init__(self, window: int = DEFAULT_WINDOW, max_tokens: int = 1024) -> None:
        if window < 0:
            raise ValueError(f"diary window must be >= 0, got {window}")
        self.window = window
        self.max_tokens = max_tokens
        self.entries: list[DiaryEntry] = []
        self.turn: int | None = None
        self.actions: list[str] = []

    def reset(self) -> None:
        self.entries, self.turn, self.actions = [], None, []

    def note(self, snap: Snapshot, action: object) -> None:
        """Record an action the agent chose; actions are kept for the turn they were chosen in."""
        from napoleon.agents.prompting import action_json  # lazily: the schema needs no agents

        if snap.turn != self.turn:
            self.turn, self.actions = snap.turn, []
        text = action_json(action) if isinstance(action, BaseModel) else str(action)[:200]
        self.actions.append(text)

    def render(self) -> str:
        return render_entries(self.entries, self.window)

    def messages(self, snap: Snapshot) -> list[dict[str, str]]:
        """The request for the entry about ``self.turn``, which has just ended."""
        from napoleon.agents.prompting import GAME_RULES, render_snapshot

        done = "\n".join(f"- {a}" for a in self.actions) or "- none"
        prompt = (
            render_snapshot(snap, legal=False)
            + f"\n\nTurn {self.turn} has ended. Your actions in turn {self.turn}:\n{done}"
            + self.render()
            + f"\n\nWrite your diary entry for turn {self.turn}."
        )
        return [
            {"role": "system", "content": GAME_RULES + "\n" + DIARY_FORMAT},
            {"role": "user", "content": prompt},
        ]

    def update(
        self, snap: Snapshot, client: LLMClient
    ) -> tuple[Usage | None, tuple[dict[str, Any], ...]]:
        """If a turn ended since the last action, write its entry. Returns the call's usage and
        the agent event to record (``()`` when nothing was written)."""
        if self.turn is None or snap.turn == self.turn:
            return None, ()
        reply = client.complete(self.messages(snap), max_tokens=self.max_tokens)
        ended = self.turn
        entry, error = parse_entry(reply.text, ended)
        self.turn, self.actions = snap.turn, []
        event: dict[str, Any] = {"type": "diary", "turn": ended}
        if entry is None:
            event |= {"error": error, "raw": clean_reply(reply.text)[:300]}
        else:
            self.entries.append(entry)
            event["entry"] = entry.model_dump(mode="json")
        return reply.usage, (event,)
