import csv
import json

from napoleon.agents import GreedyAgent
from napoleon.cli import main
from napoleon.compare_live import gap_summary, mean_series
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.runner import run_game


def make_run(tmp_path, name, turns):
    path = tmp_path / name
    run_game(CivEnv(FakeCivGame(max_turns=turns)), GreedyAgent(), path, backend="fake")
    return path


def test_gap_summary_ratio_and_first_divergence():
    live = {1: 10.0, 2: 12.0, 3: 20.0, 4: 40.0}
    fake = {1: 10.0, 2: 10.0, 3: 10.0, 5: 99.0}
    g = gap_summary(live, fake)
    assert g["turns_compared"] == 3  # aligned by turn: turns 4 and 5 are not shared
    assert g["mean_ratio"] == (1 + 1.2 + 2) / 3
    assert g["first_divergence_turn"] == 3  # 12 vs 10 is within 25%, 20 vs 10 is not
    assert g["final_live"] == 20.0 and g["final_fake"] == 10.0


def test_gap_summary_zero_fake_and_no_overlap():
    assert gap_summary({1: 0.0, 2: 3.0}, {1: 0.0, 2: 0.0})["first_divergence_turn"] == 2
    none = gap_summary({1: 1.0}, {2: 1.0})
    assert none["mean_ratio"] is None and none["first_divergence_turn"] is None


def test_mean_series_averages_over_runs_that_have_the_turn():
    assert mean_series([{1: 2.0, 2: 4.0}, {1: 4.0}]) == {1: 3.0, 2: 4.0}


def test_cli_writes_table_csv_and_html(tmp_path, capsys):
    live = make_run(tmp_path, "live.jsonl", 8)
    fakes = [make_run(tmp_path, f"f{i}.jsonl", 6 + i) for i in range(2)]
    csv_path, html = tmp_path / "c.csv", tmp_path / "c.html"
    args = [
        "compare-live",
        str(live),
        *map(str, fakes),
        "--csv",
        str(csv_path),
        "--html",
        str(html),
    ]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "gap summary" in out and "science" in out
    rows = list(csv.reader(csv_path.read_text().splitlines()))
    assert rows[0][0] == "turn" and "gold_fake_mean" in rows[0] and "score_fake2" in rows[0]
    assert all(len(r) == len(rows[0]) for r in rows)
    turns = [int(r[0]) for r in rows[1:]]
    assert turns == sorted(set(turns)) and max(turns) >= 8
    page = html.read_text()
    assert '"format":"napoleon-compare-live"' in page and "/*COMPARE_LIVE_DATA*/" not in page
    payload = page.split("const DATA = ")[1].split(";\nconst NS")[0]
    assert set(json.loads(payload)["metrics"]) == {"score", "cities", "science", "culture", "gold"}


def test_cli_rejects_a_file_with_no_snapshots(tmp_path, capsys):
    live = make_run(tmp_path, "live.jsonl", 4)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert main(["compare-live", str(live), str(empty)]) == 2
    assert "napoleon:" in capsys.readouterr().err
