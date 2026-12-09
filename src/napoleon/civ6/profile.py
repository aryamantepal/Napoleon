"""Per-read timing for live runs (issue #92).

``--profile-reads`` (or ``NAPOLEON_PROFILE_READS=1``) wraps the source ``Civ6Backend`` reads
through, so every read and every action prints one line to stderr, which ``scripts/live-run.sh``
tees into the run's ``.log``::

    PROFILE kind=read name=get_units ms=412.3 phase=after:move
    PROFILE kind=act name=move_unit ms=830.1 phase=after:move
    PROFILE kind=snapshot name=incremental ms=1900.2 phase=after:move reads=8

``python -m napoleon.civ6.profile RUN.log`` turns those lines into the tables in
``docs/civ6-live-setup.md``.
"""

from __future__ import annotations

import argparse
import functools
import re
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

PREFIX = "PROFILE"

READS = frozenset(
    {
        "get_game_overview",
        "get_units",
        "get_cities",
        "get_tech_civics",
        "get_diplomacy",
        "get_map_area",
        "list_city_production",
        "check_game_over",
        "get_trade_routes",
        "get_trade_destinations",
        "get_district_advisor",
        "get_policies",
        "end_turn_blockers",
        "ready_unit_ids",
        "available_governments",
    }
)
ACTIONS = frozenset(
    {
        "move_unit",
        "attack_unit",
        "found_city",
        "fortify_unit",
        "skip_unit",
        "set_city_production",
        "set_research",
        "set_civic",
        "improve_tile",
        "remove_feature",
        "set_policies",
        "change_government",
        "consider_government_change",
        "make_trade_route",
        "purchase_item",
        "end_turn",
    }
)


def _stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


class ReadProfiler:
    """Times the reads and actions that go through a wrapped source, one line each."""

    def __init__(self, emit: Callable[[str], None] = _stderr) -> None:
        self.emit = emit
        self.phase = "start"  # what the next reads belong to, set by the backend
        self.reads = 0
        self._started = 0.0
        self._paused_at: float | None = None
        self._excluded = 0.0  # seconds spent paused during this snapshot

    def wrap(self, source: Any) -> ProfiledSource:
        return ProfiledSource(source, self)

    def begin(self, phase: str) -> None:
        """A snapshot read starts. ``phase`` is ``first``, ``refresh`` or ``after:<action>``."""
        self.phase = phase
        self.reads = 0
        self._excluded = 0.0
        self._started = time.perf_counter()

    def pause(self) -> None:
        """Stop timing: reads are not written and the time does not count (verification)."""
        self._paused_at = time.perf_counter()

    def resume(self) -> None:
        if self._paused_at is not None:
            self._excluded += time.perf_counter() - self._paused_at
            self._paused_at = None

    def end(self, mode: str) -> None:
        """The snapshot read ended: ``full``, ``incremental`` or ``escalated``."""
        ms = (time.perf_counter() - self._started - self._excluded) * 1000
        self.emit(
            f"{PREFIX} kind=snapshot name={mode} ms={ms:.1f} phase={self.phase} reads={self.reads}"
        )

    def record(self, kind: str, name: str, ms: float) -> None:
        if self._paused_at is not None:
            return
        if kind == "read":
            self.reads += 1
        self.emit(f"{PREFIX} kind={kind} name={name} ms={ms:.1f} phase={self.phase}")


class ProfiledSource:
    """A ``Civ6Source`` that times the reads and actions of the source it wraps.

    Everything else (``run_lua``, ``dismiss_advisor``, attributes) passes straight through.
    """

    def __init__(self, source: Any, profiler: ReadProfiler) -> None:
        self._source = source
        self._profiler = profiler

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._source, name)
        kind = "read" if name in READS else "act" if name in ACTIONS else None
        if kind is None or not callable(attr):
            return attr

        @functools.wraps(attr)
        async def timed(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return await attr(*args, **kwargs)
            finally:
                self._profiler.record(kind, name, (time.perf_counter() - start) * 1000)

        return timed


# Reading the log back ---------------------------------------------------------------

_LINE = re.compile(
    rf"^{PREFIX} kind=(\w+) name=(\S+) ms=([\d.]+) phase=(\S+)(?: reads=(\d+))?\s*$",
    re.MULTILINE,
)


def summarize(text: str) -> str:
    """Markdown tables from the ``PROFILE`` lines in a run log."""
    reads: dict[str, list[float]] = defaultdict(list)
    acts: dict[str, list[float]] = defaultdict(list)
    snaps: dict[tuple[str, str], list[tuple[float, int]]] = defaultdict(list)
    for kind, name, ms, phase, n in _LINE.findall(text):
        if kind == "read":
            reads[name].append(float(ms))
        elif kind == "act":
            acts[name].append(float(ms))
        elif kind == "snapshot":
            snaps[(name, phase)].append((float(ms), int(n or 0)))
    if not reads and not snaps:
        return "no PROFILE lines found (run with --profile-reads)"

    total = sum(sum(v) for v in reads.values()) or 1.0
    out = ["| read | calls | mean ms | total s | share |", "|---|---:|---:|---:|---:|"]
    for name, v in sorted(reads.items(), key=lambda kv: -sum(kv[1])):
        out.append(
            f"| {name} | {len(v)} | {statistics.fmean(v):.0f} | {sum(v) / 1000:.1f} "
            f"| {100 * sum(v) / total:.0f}% |"
        )
    if acts:
        out += ["", "| action | calls | mean ms |", "|---|---:|---:|"]
        out += [
            f"| {name} | {len(v)} | {statistics.fmean(v):.0f} |" for name, v in sorted(acts.items())
        ]
    if snaps:
        out += [
            "",
            "| snapshot | after | n | mean ms | mean reads |",
            "|---|---|---:|---:|---:|",
        ]
        for (mode, phase), rows in sorted(snaps.items()):
            out.append(
                f"| {mode} | {phase} | {len(rows)} | {statistics.fmean(ms for ms, _ in rows):.0f} "
                f"| {statistics.fmean(n for _, n in rows):.1f} |"
            )
        other = [
            ms
            for (_, phase), rows in snaps.items()
            if phase.startswith("after:") and phase != "after:end_turn"
            for ms, _ in rows
        ]
        if other:
            mean = statistics.fmean(other)
            out += ["", f"mean snapshot after a non-end-turn action: {mean:.0f} ms"]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m napoleon.civ6.profile", description="Summarise PROFILE lines in a run log."
    )
    parser.add_argument("log", type=Path)
    args = parser.parse_args(argv)
    print(summarize(args.log.read_text(encoding="utf-8", errors="replace")))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
