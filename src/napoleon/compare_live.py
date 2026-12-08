"""Sim-vs-live comparison: one live run against fake-game runs of the same agent.

Series are aligned by game turn. Score, cities and gold are the player's score, city count
and gold balance at the turn; science and culture are the per-turn yields the snapshot
reports. Several fake runs are averaged turn by turn into one ``fake`` curve.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import Any

from napoleon.recording import Run, load_run

METRICS: tuple[tuple[str, str], ...] = (
    ("score", "Score"),
    ("cities", "Cities"),
    ("science", "Science"),
    ("culture", "Culture"),
    ("gold", "Gold"),
)
DIVERGENCE = 0.25

Series = dict[int, float]


def run_series(run: Run) -> dict[str, Series]:
    """Per-turn values for each metric. The last snapshot of a turn wins."""
    snaps = {s.turn: s for s in run.turn_snapshots()}
    if not snaps:
        raise ValueError("run has no snapshots")
    out: dict[str, Series] = {k: {} for k, _ in METRICS}
    for t, s in sorted(snaps.items()):
        out["score"][t] = float(s.player.score)
        out["cities"][t] = float(len(s.cities))
        out["science"][t] = s.player.yields.science
        out["culture"][t] = s.player.yields.culture
        out["gold"][t] = s.player.gold
    return out


def mean_series(all_series: Sequence[Series]) -> Series:
    turns = sorted({t for s in all_series for t in s})
    return {t: sum(v) / len(v) for t in turns if (v := [s[t] for s in all_series if t in s])}


def gap_summary(live: Series, fake: Series, threshold: float = DIVERGENCE) -> dict[str, Any]:
    """How far live is from fake over the turns both have. Ratio is live / fake."""
    common = sorted(set(live) & set(fake))
    ratios = [live[t] / fake[t] for t in common if fake[t] != 0]
    first = None
    for t in common:
        f, v = fake[t], live[t]
        if (f == 0 and v != 0) or (f != 0 and abs(v / f - 1) > threshold):
            first = t
            break
    return {
        "turns_compared": len(common),
        "mean_ratio": sum(ratios) / len(ratios) if ratios else None,
        "final_live": live[common[-1]] if common else None,
        "final_fake": fake[common[-1]] if common else None,
        "first_divergence_turn": first,
    }


def build_comparison(live: tuple[str, Run], fakes: Sequence[tuple[str, Run]]) -> dict[str, Any]:
    live_s = run_series(live[1])
    fake_s = [run_series(r) for _, r in fakes]
    metrics: dict[str, Any] = {}
    for key, label in METRICS:
        mean = mean_series([s[key] for s in fake_s])
        metrics[key] = {
            "label": label,
            "live": live_s[key],
            "fakes": [s[key] for s in fake_s],
            "fake_mean": mean,
            "gap": gap_summary(live_s[key], mean),
        }
    return {
        "format": "napoleon-compare-live",
        "version": 1,
        "live": live[0],
        "fakes": [name for name, _ in fakes],
        "threshold": DIVERGENCE,
        "turns": sorted({t for m in metrics.values() for t in m["live"] | m["fake_mean"]}),
        "metrics": metrics,
    }


def _num(v: float | None) -> str:
    if v is None:
        return ""
    return str(int(v)) if float(v).is_integer() else f"{v:.2f}"


def render_csv(data: dict[str, Any]) -> str:
    """One row per turn: live, each fake run and the fake mean, for every metric."""
    header = ["turn"]
    for key in data["metrics"]:
        header += [f"{key}_live", *(f"{key}_fake{i + 1}" for i in range(len(data["fakes"])))]
        header.append(f"{key}_fake_mean")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for t in data["turns"]:
        row: list[str] = [str(t)]
        for m in data["metrics"].values():
            row.append(_num(m["live"].get(t)))
            row += [_num(f.get(t)) for f in m["fakes"]]
            row.append(_num(m["fake_mean"].get(t)))
        w.writerow(row)
    return buf.getvalue()


def render_text(data: dict[str, Any]) -> str:
    """A side-by-side table (live / fake mean per metric) and the gap summary."""
    metrics = data["metrics"]
    head = ["turn"] + [f"{k} live/fake" for k in metrics]
    rows = [head]
    for t in data["turns"]:
        row = [str(t)]
        for m in metrics.values():
            row.append(f"{_num(m['live'].get(t)) or '-'} / {_num(m['fake_mean'].get(t)) or '-'}")
        rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    lines = [f"live: {data['live']}", *(f"fake: {n}" for n in data["fakes"]), ""]
    lines += ["  ".join(c.rjust(w) for c, w in zip(r, widths, strict=True)) for r in rows]
    if not any(m["gap"]["turns_compared"] for m in metrics.values()):
        lines += ["", "warning: the live and fake runs share no game turns, so nothing is compared"]
    lines += ["", f"gap summary (ratio = live / fake mean; diverges at >{data['threshold']:.0%})"]
    for key, m in metrics.items():
        g = m["gap"]
        ratio = "n/a" if g["mean_ratio"] is None else f"{g['mean_ratio']:.2f}"
        first = g["first_divergence_turn"]
        lines.append(
            f"  {key:<8} turns {g['turns_compared']:>3}  mean ratio {ratio:>6}  "
            f"first divergence {'never' if first is None else 'turn ' + str(first)}"
        )
    return "\n".join(lines) + "\n"


def render_html(data: dict[str, Any]) -> str:
    template = resources.files("napoleon").joinpath("compare_live_page.html").read_text("utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("/*COMPARE_LIVE_DATA*/null", payload)


def write_compare_live(
    live_path: str | Path,
    fake_paths: Sequence[str | Path],
    csv_path: str | Path | None = None,
    html_path: str | Path | None = None,
) -> dict[str, Any]:
    if not fake_paths:
        raise ValueError("give at least one fake run file")
    live = load_run(live_path)
    fakes = [(Path(p).name, load_run(p)) for p in fake_paths]
    data = build_comparison((Path(live_path).name, live), fakes)
    if csv_path is not None:
        Path(csv_path).write_text(render_csv(data), encoding="utf-8")
    if html_path is not None:
        Path(html_path).write_text(render_html(data), encoding="utf-8")
    return data
