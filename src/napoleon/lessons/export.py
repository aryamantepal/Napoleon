"""Export logged games as (snapshot, action or plan, outcome) records for later fine-tuning.

Nothing here trains. A raw record carries the snapshot the agent saw, what it did (with its
reasoning and whether the game took it), the lessons text shown at that decision (``lessons``,
when the run logged it), and the outcome (score at the start of the turn, ``horizon`` turns
later, and at the end). An agent that sends one action per call (direct, react and the like)
gets one record per step, because a run file lets the reader rebuild the snapshot of every
step. The turnplan agent decides once per turn, so it gets one record per turn. A step of an
older run file that did not store its snapshot (only the first step of each turn did) is left
out. Formats:

- ``raw``: the record as is, for any later pipeline.
- ``sft``: chat messages for supervised fine-tuning. A turn played by the turnplan agent is one
  example: the turn-plan prompt and the model's plan (goal and orders) as the reply. For any
  other agent the prompt asks for one action, so an example pairs the prompt for a step's own
  snapshot with that step's action. Each example carries the lessons text shown at the
  decision in its prompt and in ``lessons``.
- ``kto``: the same prompt and reply, labelled desirable when the turn's score gain over the
  horizon beats the median gain of the records in the same 25-turn bucket of the export
  (``BUCKET``). Every step of a turn shares the turn's gain, so a turn with many steps counts
  for more in the median. Gain rises with game phase, so a global median would only separate
  early from late turns. Experimental: the gain is the turn's, not the single action's, and
  the median of a small bucket is noisy. Games never repeat a state, so true preference pairs
  are rare; unpaired labels suit KTO-style tuning.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from statistics import median
from typing import Any, Literal

from napoleon.agents.prompting import direct_messages
from napoleon.agents.turnplan import TurnPlanPolicy
from napoleon.recording import Run, load_run
from napoleon.schema import Snapshot
from napoleon.stance import stance_section

Format = Literal["raw", "sft", "kto"]
FORMATS: tuple[str, ...] = ("raw", "sft", "kto")
BUCKET = 25  # turns per bucket for the KTO label's median


def _plan_step(step: Any) -> dict[str, Any]:
    return {
        "action": step.action.model_dump(mode="json")
        if step.action is not None
        else step.raw_action,
        "reasoning": step.reasoning,
        "ok": step.result.ok,
        "error": step.result.error,
    }


def records(run: Run, horizon: int = 10, *, snapshots: bool = True) -> Iterator[dict[str, Any]]:
    """The records of ``run``, oldest first: one per step, or one per turn for the turnplan
    agent. ``snapshot`` is the ``Snapshot`` the agent saw (``None`` with ``snapshots=False``,
    which skips rebuilding it)."""
    turn_snaps = run.turn_snapshots()
    if not turn_snaps:
        return
    score = {s.turn: s.player.score for s in turn_snaps}
    turns = sorted(score)
    final = turn_snaps[-1]
    lessons = run.header.config.get("lessons")
    version = lessons.get("version") if isinstance(lessons, dict) else None
    per_turn = run.header.agent == "turnplan"
    base = {
        "run_id": run.header.run_id,
        "backend": run.header.backend,
        "scenario": run.header.scenario,
        "agent": run.header.agent,
        "lessons_version": version,
        "config": run.header.config,
    }

    def outcome(turn: int) -> dict[str, Any]:
        now = score[turn]
        after = score[[t for t in turns if t <= turn + horizon][-1]]
        return {
            "score": now,
            "horizon": horizon,
            "score_after": after,
            "gain": after - now,
            "final_turn": final.turn,
            "final_score": final.player.score,
            "end_reason": run.footer.reason if run.footer is not None else "cut off",
        }

    by_turn: dict[int, list[Any]] = {}
    start: dict[int, tuple[int, Snapshot | None]] = {}  # turn -> (step, snapshot) of its first
    shown: dict[int, str] = {}  # lessons text at the turn's first decision
    plans: dict[int, dict[str, Any]] = {}  # the turnplan agent's plan for the turn
    current = ""
    seen = run.step_snapshots() if snapshots else itertools.repeat(None)
    for step, snap in zip(run.steps, seen, strict=False):
        for e in step.agent_events:
            if e.get("type") == "lessons":
                current = e.get("text") or ""
            elif e.get("type") == "turn_plan":
                plans.setdefault(step.turn, e)
        by_turn.setdefault(step.turn, []).append(step)
        if not step.has_snapshot or step.turn not in score:
            continue
        if per_turn:
            if step.turn not in start:
                start[step.turn] = (step.step, snap)
                shown[step.turn] = current
        else:
            yield base | {
                "step": step.step,
                "turn": step.turn,
                "snapshot": snap,
                "plan": [_plan_step(step)],
                "lessons": current,
                "turn_plan": None,
                "outcome": outcome(step.turn),
            }
    for turn in sorted(start):
        n, snap = start[turn]
        plan = plans.get(turn)
        yield base | {
            "step": n,
            "turn": turn,
            "snapshot": snap,
            "plan": [_plan_step(s) for s in by_turn[turn]],
            "lessons": shown.get(turn, ""),
            "turn_plan": {"goal": plan.get("goal", ""), "orders": plan["orders"]}
            if plan is not None
            else None,
            "outcome": outcome(turn),
        }


def _order(text: Any) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def _usable(rec: dict[str, Any]) -> bool:
    """Whether the record has a reply to pair with its prompt."""
    if rec["agent"] == "turnplan":
        return rec["turn_plan"] is not None
    first = rec["plan"][0]  # the step the record's snapshot belongs to
    return bool(first["ok"]) and first["action"] is not None


def _example(rec: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    """The prompt and reply that go together in a usable record."""
    snap = rec["snapshot"]
    cfg = rec["config"]
    lessons = rec["lessons"]
    if rec["agent"] == "turnplan":
        plan = rec["turn_plan"]
        policy = TurnPlanPolicy(stance=cfg.get("stance", "none"))
        reply = {"goal": plan["goal"], "orders": [_order(o) for o in plan["orders"]]}
        return policy.plan_messages(snap, lessons), json.dumps(reply, separators=(",", ":"))
    first = rec["plan"][0]
    body = {"reasoning": first["reasoning"], "action": first["action"]}
    stance = stance_section(cfg.get("stance", "none"))
    messages = direct_messages(snap, cfg.get("cot", True), lessons + stance)
    return messages, json.dumps(body, separators=(",", ":"))


def _bucket_medians(gains: list[tuple[int, float]]) -> dict[int, float]:
    by_bucket: dict[int, list[float]] = {}
    for turn, gain in gains:
        by_bucket.setdefault(turn // BUCKET, []).append(gain)
    return {b: median(g) for b, g in by_bucket.items()}


def export(
    paths: Iterable[str | Path], out: str | Path, fmt: Format = "raw", horizon: int = 10
) -> dict[str, Any]:
    """Write ``fmt`` records from the run files in ``paths`` to ``out`` (JSONL)."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; choose from {FORMATS}")
    paths = list(paths)

    def kept(snapshots: bool) -> Iterator[dict[str, Any]]:
        for p in paths:  # a record with no usable reply has nothing to learn from
            for r in records(load_run(p), horizon, snapshots=snapshots):
                if fmt == "raw" or _usable(r):
                    yield r

    # Medians come from a first pass that skips rebuilding snapshots, so memory stays flat
    # however many steps the runs hold.
    cuts = _bucket_medians([(r["turn"], r["outcome"]["gain"]) for r in kept(False)])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    count, run_ids = 0, set()
    with out.open("w", encoding="utf-8") as fh:
        for r in kept(True):
            meta = {k: r[k] for k in ("run_id", "step", "turn", "lessons_version", "lessons")} | {
                "outcome": r["outcome"]
            }
            if fmt == "raw":
                row = {k: v for k, v in r.items() if k != "config"}
                row["snapshot"] = r["snapshot"].model_dump(mode="json")
            else:
                prompt, reply = _example(r)
                if fmt == "sft":
                    row = {
                        "messages": [*prompt, {"role": "assistant", "content": reply}],
                        "meta": meta,
                    }
                else:
                    row = {
                        "prompt": prompt,
                        "completion": [{"role": "assistant", "content": reply}],
                        "label": r["outcome"]["gain"] > cuts[r["turn"] // BUCKET],
                        "meta": meta,
                    }
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
            count += 1
            run_ids.add(r["run_id"])
    return {
        "records": count,
        "runs": len(run_ids),
        "format": fmt,
        "out": str(out),
        "bucket_medians": {
            f"T{b * BUCKET}-{(b + 1) * BUCKET - 1}": m for b, m in sorted(cuts.items())
        },
    }
