"""Export logged games as (snapshot, plan, outcome) records for later fine-tuning.

Nothing here trains. One record is one turn: the snapshot the agent saw at the start of the
turn, the plan it carried out (every order of the turn, with its reasoning and whether the
game took it), and the outcome (score now, ``horizon`` turns later, and at the end). Three
formats:

- ``raw``: the record as is, for any later pipeline.
- ``sft``: chat messages (the direct agent's system and user messages for the snapshot, and
  the plan as the assistant reply), for supervised fine-tuning.
- ``kto``: the same prompt and reply, labelled desirable when the turn's score gain over the
  horizon is above the median of the export. Games never repeat a state, so true preference
  pairs (two plans from one snapshot) are rare; unpaired labels suit KTO-style tuning.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from statistics import median
from typing import Any, Literal

from napoleon.agents.prompting import direct_messages
from napoleon.recording import Run, load_run
from napoleon.schema import Snapshot

Format = Literal["raw", "sft", "kto"]
FORMATS: tuple[str, ...] = ("raw", "sft", "kto")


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
    for step in run.steps:
        by_turn.setdefault(step.turn, []).append(step)
        if step.snapshot is not None:
            start.setdefault(step.turn, step.snapshot)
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


def _reply(rec: dict[str, Any]) -> str:
    taken = [p for p in rec["plan"] if p["ok"]]
    body = {
        "reasoning": next((p["reasoning"] for p in taken if p["reasoning"]), None),
        "plan": [p["action"] for p in taken],
    }
    return json.dumps(body, separators=(",", ":"))


def _messages(rec: dict[str, Any]) -> list[dict[str, str]]:
    return direct_messages(Snapshot.model_validate(rec["snapshot"]))


def export(
    paths: Iterable[str | Path], out: str | Path, fmt: Format = "raw", horizon: int = 10
) -> dict[str, Any]:
    """Write ``fmt`` records from the run files in ``paths`` to ``out`` (JSONL)."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; choose from {FORMATS}")
    records = [r for p in paths for r in turn_records(load_run(p), horizon)]
    if fmt != "raw":  # a turn where the game took no order has nothing to learn from
        records = [r for r in records if any(p["ok"] for p in r["plan"])]
    cut = median(r["outcome"]["gain"] for r in records) if records else 0
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in records:
            meta = {k: r[k] for k in ("run_id", "turn", "lessons_version")} | {
                "outcome": r["outcome"]
            }
            if fmt == "raw":
                row = r
            elif fmt == "sft":
                row = {
                    "messages": [*_messages(r), {"role": "assistant", "content": _reply(r)}],
                    "meta": meta,
                }
            else:
                row = {
                    "prompt": _messages(r),
                    "completion": [{"role": "assistant", "content": _reply(r)}],
                    "label": r["outcome"]["gain"] > cut,
                    "meta": meta,
                }
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    return {
        "records": len(records),
        "runs": len({r["run_id"] for r in records}),
        "format": fmt,
        "out": str(out),
        "median_gain": cut,
    }
