"""The behaviour gate: what a pull request must show before it changes how an agent plays.

``sprt/fingerprints.json`` locks every probe's behaviour (``napoleon.probes``). The gate
compares the lock on the base branch with the pull request's and requires:

- **Changed probes.** For every agent with a changed probe, one SPRT report on one of its
  changed probes, new code against the base code (``napoleon sprt --base-ref``), of kind
  ``gainer`` or ``non-regression``, that accepted H1.
- **Added probes.** For every new probe, one SPRT report of kind ``ablation`` against a probe
  of the same agent with a strict subset of its flags, both at the new code, that reached a
  decision (H0 or H1). An opt-in condition must be measured; it need not win, because the
  default behaviour it sits beside is unchanged (its fingerprint did not move). A new agent's
  flagless probe has no such probe to stand against, so it is measured against a probe of an
  agent the base branch already has (a new agent is opt-in too: ``--agent`` picks it).
- **Engine changes.** When the ``engine`` probe moves, the game itself changed, and agent
  fingerprints may move with it without any agent changing. Such a pull request may not change
  any other code under ``src/`` or ``models/`` (an engine change comes alone, so every agent
  change is measured on one game), and then needs no SPRT: the engine is gated by its formal
  checks instead (``tests/test_formal_engine.py``).
- **Waivers.** A new game mechanic changes the game and the agents that use it together, so
  it cannot come alone. The maintainer may then record a waiver (``sprt/waivers/``) for that
  exact change: every probe's fingerprint at the base and at the head. The gate accepts the
  change it names, says it was waived, and stops accepting it once any fingerprint moves. A
  waiver covers only an engine change; an agent change on an unchanged game needs its SPRT.

A report counts only if its fingerprints are the ones in the locks (so it tested this code),
it replays consistently (``sprt.replay_report``), its test is no looser than ``MAX_WIDTH``
Elo between the hypotheses and ``MAX_ERROR`` for alpha and beta, no game in it stopped at
the step cap, and the runner ended no more than ``MAX_FORCED_SHARE`` of its turns (both
sides, every game) because an agent used a turn's step budget. Removed probes need nothing.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from napoleon.probes import ENGINE, LOCK_PATH, fingerprints, parse_lock
from napoleon.sprt import SPRTReport, replay_report

REPORTS_DIR = Path("sprt/reports")
WAIVERS_DIR = Path("sprt/waivers")
MAX_WIDTH = 200.0  # Elo between H0 and H1
MAX_ERROR = 0.1  # alpha and beta
MAX_FORCED_SHARE = 0.1  # of a report's turns, ended by the runner when a step budget ran out
# Files an engine change may touch under src/ and models/.
ENGINE_PATHS = ("src/napoleon/fake/", "src/napoleon/hexgrid.py")

Lock = dict[str, dict[str, object]]


class Waiver(BaseModel):
    """The maintainer's acceptance, without an SPRT, of one engine change made together with
    other code: the change from every probe's ``base`` fingerprint to its ``head`` one."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    created_at: str
    reason: str = Field(min_length=1)
    base: dict[str, str]
    head: dict[str, str]


def _prints(lock: Lock) -> dict[str, str]:
    return {name: str(entry.get("fingerprint")) for name, entry in lock.items()}


def flags_of(entry: dict[str, object]) -> frozenset[str]:
    args = entry.get("args") or []
    assert isinstance(args, list)
    return frozenset(str(a)[2:].replace("-", "_") for a in args if str(a).startswith("--"))


def policy_problems(report: SPRTReport) -> list[str]:
    t = report.test
    out = []
    if t.alpha > MAX_ERROR or t.beta > MAX_ERROR:
        out.append(f"alpha and beta must be at most {MAX_ERROR} (got {t.alpha}, {t.beta})")
    if t.elo1 - t.elo0 > MAX_WIDTH:
        out.append(f"elo1 - elo0 must be at most {MAX_WIDTH:g} (got {t.elo1 - t.elo0:g})")
    if t.kind == "gainer" and t.elo0 < 0:
        out.append("a gainer test needs elo0 >= 0")
    if t.kind == "non-regression" and not t.elo0 < 0 <= t.elo1:
        out.append("a non-regression test needs elo0 < 0 <= elo1")
    return out


@dataclass
class Verdict:
    ok: bool = True
    lines: list[str] = field(default_factory=list)

    def fail(self, line: str) -> None:
        self.ok = False
        self.lines.append(f"- FAIL {line}")

    def note(self, line: str) -> None:
        self.lines.append(f"- {line}")


def _fp(lock: Lock, name: str) -> str | None:
    entry = lock.get(name)
    return None if entry is None else str(entry.get("fingerprint"))


def step_cap_problems(report: SPRTReport) -> list[str]:
    """Games a side stopped at the step cap. Such a game is scored before it ends, so it
    measures how many turns an agent fits into its steps, not how well it plays."""
    cap = report.games.get("max_steps")
    out = []
    for row in report.results:
        for side, ended, turns in (
            ("new", row.new_ended, row.new_turns),
            ("base", row.base_ended, row.base_turns),
        ):
            if ended == "step_limit":
                after = "" if turns is None else f" after {turns} turns"
                out.append(
                    f"game {row.game}: the {side} side stopped at the step cap ({cap} steps)"
                    f"{after}, so the game was scored before it ended; rerun with a larger "
                    "--max-steps"
                )
    return out


def forced_turn_problems(report: SPRTReport) -> list[str]:
    """The runner ended more than ``MAX_FORCED_SHARE`` of the report's turns (both sides, every
    game) because the agent used a turn's step budget. Such games were mostly looping, so the
    report measures the step budget, not the agents. Sides from older reports, which do not
    count forced ends, are left out."""
    forced = turns = 0
    for row in report.results:
        for f, t in ((row.new_forced, row.new_turns), (row.base_forced, row.base_turns)):
            if f is not None and t is not None:
                forced, turns = forced + f, turns + t
    if not turns or forced / turns <= MAX_FORCED_SHARE:
        return []
    return [
        f"the runner ended {forced} of the report's {turns} turns ({forced / turns:.0%}) "
        f"because an agent used the turn's step budget, over the {MAX_FORCED_SHARE:.0%} "
        "limit; the games were mostly looping, so the report measures the budget, not the agents"
    ]


def _usable(path: Path, report: SPRTReport) -> list[str]:
    problems = (
        replay_report(report)
        + policy_problems(report)
        + step_cap_problems(report)
        + forced_turn_problems(report)
    )
    return [f"{path}: {p}" for p in problems]


def check(
    base: Lock | None,
    head: Lock,
    reports: list[tuple[Path, SPRTReport]],
    changed_files: list[str] | None = None,
    waivers: Sequence[tuple[Path, Waiver]] = (),
) -> Verdict:
    """Decide whether the change from ``base`` to ``head`` is backed by ``reports``.

    ``changed_files`` (paths relative to the repository) is needed only for an engine change,
    and ``waivers`` count only there."""
    v = Verdict()
    if base is None:
        v.note("the base branch has no fingerprint lock, so there is nothing to compare")
        return v
    if ENGINE in base and ENGINE in head and _fp(base, ENGINE) != _fp(head, ENGINE):
        return _engine_change(v, base, head, changed_files, waivers)
    changed = sorted(n for n in head if n in base and _fp(head, n) != _fp(base, n))
    added = sorted(n for n in head if n not in base)
    removed = sorted(n for n in base if n not in head)
    if not (changed or added or removed):
        v.note("no probe's behaviour changed; no SPRT needed")
        return v
    for n in removed:
        v.note(f"probe `{n}` was removed")

    by_agent: dict[str, list[str]] = {}
    for n in changed:
        by_agent.setdefault(str(head[n]["agent"]), []).append(n)
    for agent, names in sorted(by_agent.items()):
        problems: list[str] = []
        hit = None
        for path, r in reports:
            t = r.test
            if r.new.probe not in names or t.kind not in ("gainer", "non-regression"):
                continue
            if r.new.fingerprint != _fp(head, r.new.probe):
                problems.append(f"{path}: new side is not the current code")
                continue
            if r.base.probe != r.new.probe or r.base.fingerprint != _fp(base, r.base.probe):
                problems.append(f"{path}: base side is not `{r.new.probe}` at the base code")
                continue
            bad = _usable(path, r)
            if bad:
                problems += bad
                continue
            if r.summary.decision != "H1":
                problems.append(f"{path}: the test did not accept H1 ({r.summary.decision})")
                continue
            hit = path
            break
        what = f"agent `{agent}` changed behaviour ({', '.join(f'`{n}`' for n in names)})"
        if hit is None:
            v.fail(f"{what} with no passing SPRT against the base code")
            v.lines += [f"  - {p}" for p in problems]
        else:
            v.note(f"{what}: passed, see {hit}")

    known = {str(e.get("agent")) for e in base.values()} - {ENGINE}
    for n in added:
        problems = []
        found: tuple[Path, SPRTReport] | None = None
        agent = str(head[n].get("agent"))
        first = agent not in known and not flags_of(head[n])  # a new agent's flagless probe
        for path, r in reports:
            if r.new.probe != n or r.test.kind != "ablation":
                continue
            if r.new.fingerprint != _fp(head, n):
                problems.append(f"{path}: new side is not the current code")
                continue
            parent = head.get(r.base.probe)
            if parent is None or r.base.fingerprint != _fp(head, r.base.probe):
                problems.append(f"{path}: base side is not a current probe")
                continue
            other = str(parent.get("agent"))
            if first and other not in known:
                problems.append(
                    f"{path}: base side must be a probe of an agent the base branch has "
                    f"(`{agent}` is a new agent)"
                )
                continue
            if not first and (other != agent or not flags_of(parent) < flags_of(head[n])):
                problems.append(
                    f"{path}: base side must be a current probe of the same agent with fewer flags"
                )
                continue
            bad = _usable(path, r)
            if bad:
                problems += bad
                continue
            if r.summary.decision is None:
                problems.append(f"{path}: the test reached no decision")
                continue
            found = (path, r)
            break
        if found is None:
            v.fail(f"new probe `{n}` has no conclusive ablation SPRT")
            v.lines += [f"  - {p}" for p in problems]
        else:
            path, r = found
            s = r.summary
            what = f"new agent `{agent}`'s probe `{n}`" if first else f"new probe `{n}`"
            v.note(
                f"{what} against `{r.base.probe}`: {s.decision} after {s.games} games "
                f"(+{s.wins} ={s.draws} -{s.losses}), see {path}"
            )
    return v


def _engine_change(
    v: Verdict,
    base: Lock,
    head: Lock,
    changed_files: list[str] | None,
    waivers: Sequence[tuple[Path, Waiver]] = (),
) -> Verdict:
    moved = sorted(n for n in head if n != ENGINE and n in base and _fp(head, n) != _fp(base, n))
    if changed_files is None:
        v.fail("the engine changed, but the changed files are unknown")
        return v
    other = sorted(
        f
        for f in changed_files
        if f.startswith(("src/", "models/")) and not f.startswith(ENGINE_PATHS)
    )
    added = sorted(n for n in head if n not in base)
    if other or added:
        what = ", ".join(f"`{f}`" for f in other + added)
        hit = next(
            (
                (path, w)
                for path, w in waivers
                if w.base == _prints(base) and w.head == _prints(head)
            ),
            None,
        )
        if hit is not None:
            path, w = hit
            v.note(
                f"WAIVED, not measured by an SPRT: the engine changed together with other code "
                f"({what}). Reason: {w.reason} (see {path})"
            )
            return v
        v.fail(
            f"the engine changed together with other code ({what}); an engine change comes "
            "alone, so each agent change is measured on one game. If it cannot be split, the "
            "maintainer may waive it: `napoleon gate --waive REASON` (docs/sprt.md)"
        )
        return v
    v.note(
        "the engine changed (gated by its formal checks, tests/test_formal_engine.py); agent "
        "fingerprints that moved with it need no SPRT: "
        + (", ".join(f"`{n}`" for n in moved) or "none")
    )
    return v


def changed_paths(base_ref: str) -> list[str]:
    """Files changed on this branch since it left ``base_ref``."""
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff {base_ref}...HEAD: {proc.stderr.strip()}")
    return [line for line in proc.stdout.splitlines() if line]


def load_reports(root: Path = REPORTS_DIR) -> tuple[list[tuple[Path, SPRTReport]], list[str]]:
    reports, errors = [], []
    for path in sorted(root.glob("*.json")) if root.exists() else []:
        try:
            reports.append((path, SPRTReport.model_validate_json(path.read_text("utf-8"))))
        except (ValidationError, ValueError) as exc:
            errors.append(f"{path}: not a valid SPRT report ({str(exc).splitlines()[0]})")
    return reports, errors


def load_waivers(root: Path = WAIVERS_DIR) -> tuple[list[tuple[Path, Waiver]], list[str]]:
    waivers, errors = [], []
    for path in sorted(root.glob("*.json")) if root.exists() else []:
        try:
            waivers.append((path, Waiver.model_validate_json(path.read_text("utf-8"))))
        except (ValidationError, ValueError) as exc:
            errors.append(f"{path}: not a valid waiver ({str(exc).splitlines()[0]})")
    return waivers, errors


def write_waiver(base_ref: str, reason: str, root: Path = WAIVERS_DIR) -> Path:
    """Record the maintainer's waiver for this branch's engine change against ``base_ref``."""
    base = base_lock(base_ref)
    if base is None:
        raise ValueError(f"{base_ref} has no fingerprint lock, so there is nothing to waive")
    head = parse_lock(LOCK_PATH.read_text("utf-8")) if LOCK_PATH.exists() else {}
    actual = fingerprints()
    if any(actual.get(n) != _fp(head, n) for n in set(actual) | set(head)):
        raise ValueError(
            "sprt/fingerprints.json is not current: run `napoleon fingerprint --write`"
        )
    if _fp(base, ENGINE) == _fp(head, ENGINE):
        raise ValueError("the engine did not change: an agent change needs an SPRT, not a waiver")
    waiver = Waiver(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        reason=reason,
        base=_prints(base),
        head=_prints(head),
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"engine-{_fp(head, ENGINE)}.json"
    path.write_text(waiver.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def base_lock(ref: str) -> Lock | None:
    """The lock at ``ref``, or ``None`` if that commit has none."""
    proc = subprocess.run(
        ["git", "show", f"{ref}:{LOCK_PATH.as_posix()}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        if "exists on disk, but not in" in proc.stderr or "does not exist" in proc.stderr:
            return None
        raise RuntimeError(f"git show {ref}: {proc.stderr.strip()}")
    return parse_lock(proc.stdout)


def run_gate(base_ref: str) -> Verdict:
    """The whole gate as CI runs it: the lock is current, then ``check``."""
    v = Verdict()
    head = parse_lock(LOCK_PATH.read_text("utf-8")) if LOCK_PATH.exists() else {}
    actual = fingerprints()
    stale = sorted(n for n in set(actual) | set(head) if actual.get(n) != _fp(head, n))
    if stale:
        v.fail(
            "sprt/fingerprints.json is not current for "
            + ", ".join(f"`{n}`" for n in stale)
            + ": run `napoleon fingerprint --write` and commit it"
        )
        return v
    reports, errors = load_reports()
    waivers, waiver_errors = load_waivers()
    for e in errors + waiver_errors:
        v.fail(e)
    result = check(base_lock(base_ref), head, reports, changed_paths(base_ref), waivers)
    v.ok = v.ok and result.ok
    v.lines += result.lines
    return v


def render(v: Verdict, base_ref: str) -> str:
    head = "passed" if v.ok else "FAILED"
    return "\n".join([f"## Behaviour gate against `{base_ref}`: {head}", "", *v.lines]) + "\n"


def dump(v: Verdict) -> str:
    return json.dumps({"ok": v.ok, "lines": v.lines}, indent=2)
