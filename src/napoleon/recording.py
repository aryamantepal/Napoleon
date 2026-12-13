"""Step-by-step run recording as JSONL, and a reader for replay and metrics.

A run file holds one ``header`` line, then one ``step`` line per ``CivEnv.step`` call,
then an optional ``footer``. Each step stores the action, the agent's reasoning, the
result and timing. The snapshot a step's agent saw is stored on the first step of every
turn (and of the run) in full, and on every other step as a delta against the previous
step's snapshot (``napoleon.snapdelta``). ``Run.step_snapshots`` rebuilds all of them.
Files written before deltas have a full snapshot on turn-first steps only; their other
steps have no snapshot, only its hash.

The header (and each ``continue`` line) records the ``SCHEMA_VERSION`` it was written with, and
a reader refuses a file from a newer schema with a message to upgrade Napoleon.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from napoleon import __version__, snapdelta
from napoleon.schema import SCHEMA_VERSION, Action, Snapshot, StepResult
from napoleon.usage import Usage


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunHeader(_Model):
    kind: Literal["header"] = "header"
    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    backend: str
    scenario: str
    seed: int
    agent: str
    started_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    schema_version: str = SCHEMA_VERSION
    napoleon_version: str = __version__
    config: dict[str, Any] = Field(default_factory=dict)


class StepRecord(_Model):
    kind: Literal["step"] = "step"
    step: int
    turn: int
    snapshot_hash: str
    snapshot: Snapshot | None = None  # in full, on the first step of each turn
    delta: snapdelta.Delta | None = None  # on the other steps: changes since the step before
    action: Action | None = None
    raw_action: Any = None
    reasoning: str | None = None
    result: StepResult
    elapsed_ms: float = 0.0
    usage: Usage | None = None
    agent_events: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def has_snapshot(self) -> bool:
        """True when the snapshot this step saw can be rebuilt (see ``Run.step_snapshots``)."""
        return self.snapshot is not None or self.delta is not None


class RunFooter(_Model):
    kind: Literal["footer"] = "footer"
    ended_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    final_snapshot: Snapshot
    steps: int
    reason: str = "done"
    overhead_usage: Usage | None = None  # LLM use outside any step, such as a reflection
    # How a game that ended on its own ended, when the backend says (``CivEnv.outcome``):
    # "defeat: eliminated", "victory: ...", "turn_limit". Left out of the file when unknown.
    outcome: str | None = None


class ContinueRecord(_Model):
    """Appended when a run resumes into an existing file via ``--continue``."""

    kind: Literal["continue"] = "continue"
    continued_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    commit: str | None = None
    schema_version: str = SCHEMA_VERSION
    napoleon_version: str = __version__
    agent: str
    config: dict[str, Any] = Field(default_factory=dict)
    cold_restart: bool = False
    from_step: int = 0
    turn: int | None = None


class GapRecord(_Model):
    """Marks turns that passed outside Napoleon between a stop/crash and ``--continue``."""

    kind: Literal["gap"] = "gap"
    from_turn: int
    to_turn: int
    recorded_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


Record = RunHeader | StepRecord | ContinueRecord | GapRecord | RunFooter


@dataclass(frozen=True)
class ResumeState:
    """Where an existing run file left off, for ``--continue``."""

    header: RunHeader
    steps: list[StepRecord]
    next_step: int
    last_turn: int | None  # turn of the last StepRecord (drives full-snapshot-per-turn)
    last_state: snapdelta.Dump | None  # the last step's snapshot, if it can be rebuilt
    expected_turn: int | None  # turn the live game is expected to be at now
    done: bool


def snapshot_hash(snap: Snapshot) -> str:
    return hashlib.sha256(snap.model_dump_json().encode()).hexdigest()[:16]


def step_states(steps: Iterable[StepRecord]) -> Iterator[snapdelta.Dump | None]:
    """The snapshot dump each step saw, or ``None`` where the file did not store it."""
    state: snapdelta.Dump | None = None
    for step in steps:
        if step.snapshot is not None:
            state = step.snapshot.model_dump(mode="json")
        elif step.delta is not None and (state is not None or snapdelta.FULL in step.delta):
            state = snapdelta.apply(state or {}, step.delta)
        else:
            state = None
        yield state


def inspect_resume(path: str | Path) -> ResumeState:
    """Inspect ``path`` for continuation.

    Raises ``FileNotFoundError`` if the file is missing, or ``ValueError`` if it has no
    header or already finished with footer reason ``done``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p}: run file does not exist")
    header: RunHeader | None = None
    steps: list[StepRecord] = []
    next_step = 0
    last_turn: int | None = None
    expected_turn: int | None = None
    done = False
    for rec in iter_records(p):
        if isinstance(rec, RunHeader):
            header = rec
            done = False
        elif isinstance(rec, StepRecord):
            steps.append(rec)
            next_step = max(next_step, rec.step + 1)
            last_turn = rec.turn
            expected_turn = rec.turn + 1 if rec.result.turn_ended else rec.turn
            done = False
        elif isinstance(rec, ContinueRecord):
            done = False
        elif isinstance(rec, GapRecord):
            expected_turn = rec.to_turn
        else:
            expected_turn = rec.final_snapshot.turn
            done = rec.reason == "done"
    if header is None:
        raise ValueError(f"{p}: no header line")
    if done:
        raise ValueError(f"{p}: run is already done (footer reason 'done')")
    tail = deque(step_states(steps), maxlen=1)
    return ResumeState(
        header=header,
        steps=steps,
        next_step=next_step,
        last_turn=last_turn,
        last_state=tail[0] if tail else None,
        expected_turn=expected_turn,
        done=done,
    )


class Recorder:
    """Appends a run to a JSONL file. Use as a context manager or call ``close``."""

    def __init__(self, path: str | Path, header: RunHeader) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header = header
        self._fh = self.path.open("w", encoding="utf-8")
        self._write(header)
        self._step = 0
        self._last_turn: int | None = None
        self._last_state: snapdelta.Dump | None = None  # the snapshot of the step before

    @classmethod
    def resume(
        cls,
        path: str | Path,
        cont: ContinueRecord,
        *,
        gap: GapRecord | None = None,
    ) -> Recorder:
        """Open an existing unfinished run file for append and write a ``continue`` record."""
        state = inspect_resume(path)
        rec = cls.__new__(cls)
        rec.path = Path(path)
        rec.header = state.header
        needs_newline = False
        if rec.path.stat().st_size > 0:
            with rec.path.open("rb") as rf:
                rf.seek(-1, 2)
                needs_newline = rf.read(1) != b"\n"
        rec._fh = rec.path.open("a", encoding="utf-8")
        if needs_newline:
            rec._fh.write("\n")
        rec._write(cont)
        if gap is not None:
            rec._write(gap)
        rec._step = state.next_step
        rec._last_turn = state.last_turn
        rec._last_state = state.last_state
        return rec

    @property
    def steps(self) -> int:
        return self._step

    def record(
        self,
        seen: Snapshot,
        action: Action | dict | str | None,
        result: StepResult,
        reasoning: str | None = None,
        elapsed_ms: float = 0.0,
        usage: Usage | None = None,
        agent_events: Sequence[dict[str, Any]] = (),
    ) -> StepRecord:
        """Record one step. ``seen`` is the snapshot the agent acted on."""
        state = seen.model_dump(mode="json")
        full: Snapshot | None = None
        delta: snapdelta.Delta | None = None
        if seen.turn != self._last_turn:
            full = seen
        elif self._last_state is not None:
            delta = snapdelta.diff(self._last_state, state)
        else:  # resumed mid-turn from a file that did not store the step before
            delta = {snapdelta.FULL: state}
        self._last_turn = seen.turn
        self._last_state = state
        typed = action if isinstance(action, BaseModel) else None
        rec = StepRecord(
            step=self._step,
            turn=seen.turn,
            snapshot_hash=snapshot_hash(seen),
            snapshot=full,
            delta=delta,
            action=typed,
            raw_action=None if typed is not None else action,
            reasoning=reasoning,
            result=result,
            elapsed_ms=elapsed_ms,
            usage=usage,
            agent_events=list(agent_events),
        )
        self._write(rec)
        self._step += 1
        return rec

    def close(
        self,
        final: Snapshot,
        reason: str = "done",
        overhead_usage: Usage | None = None,
        outcome: str | None = None,
    ) -> None:
        if self._fh.closed:
            return
        self._write(
            RunFooter(
                final_snapshot=final,
                steps=self._step,
                reason=reason,
                overhead_usage=overhead_usage,
                outcome=outcome,
            )
        )
        self._fh.close()

    def __enter__(self) -> Recorder:
        return self

    def __exit__(self, *exc: object) -> None:
        if not self._fh.closed:
            self._fh.close()

    def _write(self, model: BaseModel) -> None:
        # A step without a delta leaves the key out, as files before deltas did.
        # A footer without an outcome leaves the key out too, so older readers still load it.
        skip: set[str] | None = None
        if isinstance(model, StepRecord) and model.delta is None:
            skip = {"delta"}
        elif isinstance(model, RunFooter) and model.outcome is None:
            skip = {"outcome"}
        self._fh.write(model.model_dump_json(exclude=skip) + "\n")
        self._fh.flush()


class Run(_Model):
    header: RunHeader
    steps: list[StepRecord]
    footer: RunFooter | None = None
    continues: list[ContinueRecord] = Field(default_factory=list)
    gaps: list[GapRecord] = Field(default_factory=list)

    def step_snapshots(self) -> Iterator[Snapshot | None]:
        """The snapshot each step's agent saw, one per step in order; ``None`` for a step of
        an older file that did not store it."""
        for step, state in zip(self.steps, step_states(self.steps), strict=True):
            if step.snapshot is not None:
                yield step.snapshot
            else:
                yield Snapshot.model_validate(state) if state is not None else None

    def snapshot_at(self, step: int) -> Snapshot | None:
        """The snapshot the agent saw at ``self.steps[step]`` (see ``step_snapshots``)."""
        if not 0 <= step < len(self.steps):
            raise IndexError(f"step {step} out of range for {len(self.steps)} steps")
        return next(islice(self.step_snapshots(), step, None))

    def turn_snapshots(self) -> list[Snapshot]:
        """The snapshot at the start of each turn, in order, plus the final one."""
        snaps = [s.snapshot for s in self.steps if s.snapshot is not None]
        if self.footer is not None:
            snaps.append(self.footer.final_snapshot)
        return snaps


class NewerSchemaError(ValueError):
    """A run file written with a newer schema than this Napoleon reads."""


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def _check_schema(data: dict[str, Any], where: str) -> None:
    """Refuse a header or ``continue`` line written with a newer schema than this one's."""
    theirs = data.get("schema_version")
    if theirs is None:
        return
    try:
        newer = _version(str(theirs)) > _version(SCHEMA_VERSION)
    except ValueError:
        newer = True
    if newer:
        by = data.get("napoleon_version", "?")
        raise NewerSchemaError(
            f"{where}: written with schema {theirs} (napoleon {by}), but this napoleon "
            f"({__version__}) reads schema {SCHEMA_VERSION} and older; upgrade napoleon"
        )


def iter_records(path: str | Path) -> Iterator[Record]:
    kinds: dict[str, type[Record]] = {
        "header": RunHeader,
        "step": StepRecord,
        "continue": ContinueRecord,
        "gap": GapRecord,
        "footer": RunFooter,
    }
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            data = json.loads(line)
            if data.get("kind") in ("header", "continue"):
                _check_schema(data, f"{path}:{n}")
            try:
                yield kinds[data["kind"]].model_validate(data)
            except KeyError as exc:
                raise ValueError(f"{path}:{n}: unknown record kind") from exc


def load_run(path: str | Path) -> Run:
    """Read a run file. A run cut off before its footer still loads, with ``footer=None``."""
    header: RunHeader | None = None
    steps: list[StepRecord] = []
    continues: list[ContinueRecord] = []
    gaps: list[GapRecord] = []
    footer: RunFooter | None = None
    for rec in iter_records(path):
        if isinstance(rec, RunHeader):
            header = rec
        elif isinstance(rec, StepRecord):
            steps.append(rec)
            footer = None
        elif isinstance(rec, ContinueRecord):
            continues.append(rec)
            footer = None
        elif isinstance(rec, GapRecord):
            gaps.append(rec)
        else:
            footer = rec
    if header is None:
        raise ValueError(f"{path}: no header line")
    return Run(header=header, steps=steps, footer=footer, continues=continues, gaps=gaps)
