"""Export logged games as (snapshot, plan, outcome) records for later fine-tuning.

Nothing here trains. One raw record is one turn: the snapshot the agent saw at the start of
the turn, the plan it carried out (every order of the turn, with its reasoning and whether the
game took it), the lessons text shown at the turn's first decision (``lessons``, when the run
logged it), and the outcome (score now, ``horizon`` turns later, and at the end). Formats:

- ``raw``: the record as is, for any later pipeline.
- ``sft``: chat messages for supervised fine-tuning. A turn played by the turnplan agent is one
  example: the turn-plan prompt and the model's plan (goal and orders) as the reply. For any
  other agent the prompt asks for one action, so an example pairs the prompt for a step's own
  snapshot with that step's action. A run file stores a full snapshot only on the first step
  of each turn, so only that step is exported; later steps would need a state we do not have.
  Each example carries the lessons text shown at the decision in its prompt and in ``lessons``.
- ``kto``: the same prompt and reply, labelled desirable when the turn's score gain over the
  horizon beats the median gain of the turns in the same 25-turn bucket of the export
  (``BUCKET``). Gain rises with game phase, so a global median would only separate early from
  late turns. Experimental: the gain is the turn's, not the single action's, and the median
  of a small bucket is noisy. Games never repeat a state, so true preference pairs are rare;
  unpaired labels suit KTO-style tuning.
"""

from __future__ import annotations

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


def turn_records(run: Run, horizon: int = 10) -> Iterator[dict[str, Any]]:
    """One record per recorded turn of ``run``, oldest first."""
    snaps = run.turn_snapshots()
    if not snaps:
        return
    score = {s.turn: s.player.score for s in snaps}
    turns = sorted(score)
    final = snaps[-1]
    lessons = run.header.config.get("lessons")
    version = lessons.get("version") if isinstance(lessons, dict) else None
    by_turn: dict[int, list[Any]] = {}
    start: dict[int, Snapshot] = {}
    shown: dict[int, str] = {}  # lessons text at the turn's first decision
    plans: dict[int, dict[str, Any]] = {}  # the turnplan agent's plan for the turn
    current = ""
    for step in run.steps:
        for e in step.agent_events:
            if e.get("type") == "lessons":
                current = e.get("text") or ""
            elif e.get("type") == "turn_plan":
                plans.setdefault(step.turn, e)
        by_turn.setdefault(step.turn, []).append(step)
        if step.snapshot is not None:
            start.setdefault(step.turn, step.snapshot)
            shown.setdefault(step.turn, current)
    for turn in sorted(start):
        later = [t for t in turns if t <= turn + horizon]
        after = score[later[-1]]
        yield {
            "run_id": run.header.run_id,
            "backend": run.header.backend,
            "scenario": run.header.scenario,
            "agent": run.header.agent,
            "lessons_version": version,
            "turn": turn,
            "snapshot": start[turn].model_dump(mode="json"),
            "plan": [_plan_step(s) for s in by_turn[turn]],
            "lessons": shown.get(turn, ""),
            "turn_plan": {"goal": plans[turn].get("goal", ""), "orders": plans[turn]["orders"]}
            if turn in plans
            else None,
            "config": run.header.config,
            "outcome": {
                "score": score.get(turn, start[turn].player.score),
                "horizon": horizon,
                "score_after": after,
                "gain": after - start[turn].player.score,
                "final_turn": final.turn,
                "final_score": final.player.score,
                "end_reason": run.footer.reason if run.footer is not None else "cut off",
            },
        }


def _order(text: Any) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def _example(rec: dict[str, Any]) -> tuple[list[dict[str, str]], str] | None:
    """The prompt and reply that go together for a turn's record, or ``None``."""
    snap = Snapshot.model_validate(rec["snapshot"])
    cfg = rec["config"]
    lessons = rec["lessons"]
    if rec["agent"] == "turnplan":
        plan = rec["turn_plan"]
        if plan is None:
            return None
        policy = TurnPlanPolicy(stance=cfg.get("stance", "none"))
        reply = {"goal": plan["goal"], "orders": [_order(o) for o in plan["orders"]]}
        return policy.plan_messages(snap, lessons), json.dumps(reply, separators=(",", ":"))
    first = rec["plan"][0]  # the step the stored snapshot belongs to
    if not first["ok"] or first["action"] is None:
        return None
    body = {"reasoning": first["reasoning"], "action": first["action"]}
    stance = stance_section(cfg.get("stance", "none"))
    messages = direct_messages(snap, cfg.get("cot", True), lessons + stance)
    return messages, json.dumps(body, separators=(",", ":"))


def _bucket_medians(records: list[dict[str, Any]]) -> dict[int, float]:
    gains: dict[int, list[float]] = {}
    for r in records:
        gains.setdefault(r["turn"] // BUCKET, []).append(r["outcome"]["gain"])
    return {b: median(g) for b, g in gains.items()}


def export(
    paths: Iterable[str | Path], out: str | Path, fmt: Format = "raw", horizon: int = 10
) -> dict[str, Any]:
    """Write ``fmt`` records from the run files in ``paths`` to ``out`` (JSONL)."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; choose from {FORMATS}")
    records = [r for p in paths for r in turn_records(load_run(p), horizon)]
    examples: dict[int, tuple[list[dict[str, str]], str]] = {}
    if fmt != "raw":  # a turn with no usable action has nothing to learn from
        for i, r in enumerate(records):
            if (ex := _example(r)) is not None:
                examples[i] = ex
        records = [r for i, r in enumerate(records) if i in examples]
        examples = dict(enumerate(examples.values()))
    cuts = _bucket_medians(records)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(records):
            meta = {k: r[k] for k in ("run_id", "turn", "lessons_version", "lessons")} | {
                "outcome": r["outcome"]
            }
            if fmt == "raw":
                row = {k: v for k, v in r.items() if k != "config"}
            else:
                prompt, reply = examples[i]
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
    return {
        "records": len(records),
        "runs": len({r["run_id"] for r in records}),
        "format": fmt,
        "out": str(out),
        "bucket_medians": {
            f"T{b * BUCKET}-{(b + 1) * BUCKET - 1}": m for b, m in sorted(cuts.items())
        },
    }
