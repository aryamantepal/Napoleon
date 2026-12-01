"""The behaviour gate: what a pull request must show before it changes how an agent plays.

``sprt/fingerprints.json`` locks every probe's behaviour (``napoleon.probes``). The gate
compares the lock on the base branch with the pull request's and requires:

- **Changed probes.** For every agent with a changed probe, one SPRT report on one of its
  changed probes, new code against the base code (``napoleon sprt --base-ref``), of kind
  ``gainer`` or ``non-regression``, that accepted H1.
- **Added probes.** For every new probe, one SPRT report of kind ``ablation`` against a probe
  of the same agent with a strict subset of its flags, both at the new code, that reached a
  decision (H0 or H1). An opt-in condition must be measured; it need not win, because the
  default behaviour it sits beside is unchanged (its fingerprint did not move).
- **Engine changes.** When the ``engine`` probe moves, the game itself changed, and agent
  fingerprints may move with it without any agent changing. Such a pull request may not change
  any other code under ``src/`` or ``models/`` (an engine change comes alone, so every agent
  change is measured on one game), and then needs no SPRT: the engine is gated by its formal
  checks instead (``tests/test_formal_engine.py``).

A report counts only if its fingerprints are the ones in the locks (so it tested this code),
it replays consistently (``sprt.replay_report``), and its test is no looser than ``MAX_WIDTH``
Elo between the hypotheses and ``MAX_ERROR`` for alpha and beta. Removed probes need nothing.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from napoleon.probes import ENGINE, LOCK_PATH, fingerprints, parse_lock
from napoleon.sprt import SPRTReport, replay_report

REPORTS_DIR = Path("sprt/reports")
MAX_WIDTH = 200.0  # Elo between H0 and H1
MAX_ERROR = 0.1  # alpha and beta
# Files an engine change may touch under src/ and models/.
ENGINE_PATHS = ("src/napoleon/fake/", "src/napoleon/hexgrid.py")

Lock = dict[str, dict[str, object]]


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


def _usable(path: Path, report: SPRTReport) -> list[str]:
    return [f"{path}: {p}" for p in replay_report(report) + policy_problems(report)]


def check(
    base: Lock | None,
    head: Lock,
    reports: list[tuple[Path, SPRTReport]],
    changed_files: list[str] | None = None,
) -> Verdict:
    """Decide whether the change from ``base`` to ``head`` is backed by ``reports``.

    ``changed_files`` (paths relative to the repository) is needed only for an engine change."""
    v = Verdict()
    if base is None:
        v.note("the base branch has no fingerprint lock, so there is nothing to compare")
        return v
    if ENGINE in base and ENGINE in head and _fp(base, ENGINE) != _fp(head, ENGINE):
        return _engine_change(v, base, head, changed_files)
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

    for n in added:
        problems = []
        found: tuple[Path, SPRTReport] | None = None
        for path, r in reports:
            if r.new.probe != n or r.test.kind != "ablation":
                continue
            if r.new.fingerprint != _fp(head, n):
                problems.append(f"{path}: new side is not the current code")
                continue
            parent = head.get(r.base.probe)
            if (
                parent is None
                or parent.get("agent") != head[n].get("agent")
                or not flags_of(parent) < flags_of(head[n])
                or r.base.fingerprint != _fp(head, r.base.probe)
            ):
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
            v.note(
                f"new probe `{n}` against `{r.base.probe}`: {s.decision} after {s.games} games "
                f"(+{s.wins} ={s.draws} -{s.losses}), see {path}"
            )
    return v


def _engine_change(v: Verdict, base: Lock, head: Lock, changed_files: list[str] | None) -> Verdict:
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
        v.fail(
            "the engine changed together with other code ("
            + ", ".join(f"`{f}`" for f in other + added)
            + "); an engine change comes alone, so each agent change is measured on one game"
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
    for e in errors:
        v.fail(e)
    result = check(base_lock(base_ref), head, reports, changed_paths(base_ref))
    v.ok = v.ok and result.ok
    v.lines += result.lines
    return v


def render(v: Verdict, base_ref: str) -> str:
    head = "passed" if v.ok else "FAILED"
    return "\n".join([f"## Behaviour gate against `{base_ref}`: {head}", "", *v.lines]) + "\n"


def dump(v: Verdict) -> str:
    return json.dumps({"ok": v.ok, "lines": v.lines}, indent=2)
