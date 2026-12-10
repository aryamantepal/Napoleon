"""Paired matches: the schedule, the runner (same code, an LLM probe through a stub server,
and the base side at a git ref), resuming, and the `napoleon sprt` command."""

import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from stubs import PickLegal, chat_server

from napoleon.cli import build_parser, main
from napoleon.gate import forced_turn_problems
from napoleon.match import (
    STEPS_PER_TURN,
    GameSettings,
    LocalSide,
    RefSide,
    client_flags,
    default_report_path,
    game_settings,
    run_match,
    schedule,
)
from napoleon.probes import get_probe
from napoleon.recording import load_run
from napoleon.sprt import SPRT, replay_report

ROOT = Path(__file__).resolve().parents[1]
GAME = GameSettings(turns=10, max_steps=200)


@given(
    st.lists(
        st.sampled_from(["default", "bad_opening", "skirmish"]), min_size=1, max_size=3, unique=True
    ),
    st.integers(0, 1000),
    st.integers(0, 60),
)
def test_schedule_cycles_scenarios_on_each_seed(scenarios, seed, n):
    plan = schedule(scenarios, seed, n)
    assert len(plan) == n == len(set(plan))
    for i, (sc, sd) in enumerate(plan):
        assert sc == scenarios[i % len(scenarios)] and sd == seed + i // len(scenarios)


def test_client_flags_round_trip_through_the_run_parser():
    args = build_parser().parse_args(
        ["sprt", "--new", "direct", "--base", "direct", "--kind", "ablation",
         "--model", "m", "--base-url", "http://x/v1", "--no-think", "--temperature", "0.5"]
    )  # fmt: skip
    flags = client_flags(args)
    run = build_parser().parse_args(["run", "--agent", "direct", *flags])
    assert (run.model, run.base_url, run.no_think, run.temperature) == (
        "m",
        "http://x/v1",
        True,
        0.5,
    )


def _match(new, base, tmp_path, test=None, **kw):
    return run_match(
        new,
        base,
        test or SPRT(0, 200, 0.1, 0.1),
        kind=kw.pop("kind", "gainer"),
        scenarios=("default", "bad_opening"),
        seed=0,
        game=kw.pop("game", GAME),
        max_games=kw.pop("max_games", 40),
        runs_dir=tmp_path / "runs",
        report_path=tmp_path / "report.json",
        repo=ROOT,
        **kw,
    )


def test_greedy_beats_random_and_the_report_replays(tmp_path):
    r = _match(LocalSide(get_probe("greedy"), []), LocalSide(get_probe("random"), []), tmp_path)
    assert r.summary.decision == "H1" and r.summary.finished
    assert replay_report(r) == []
    on_disk = json.loads((tmp_path / "report.json").read_text())
    assert on_disk["summary"]["decision"] == "H1"
    assert r.new.fingerprint and r.base.fingerprint


def test_each_game_records_how_it_ended_and_the_turns_it_played(tmp_path, monkeypatch):
    monkeypatch.setattr(LocalSide, "fingerprint", lambda self: "fp")  # not under test here
    sides = (LocalSide(get_probe("greedy"), []), LocalSide(get_probe("random"), []))
    r = _match(*sides, tmp_path, max_games=2)
    assert all(
        (row.new_ended, row.base_ended, row.new_turns, row.base_turns)
        == ("turn_limit", "turn_limit", GAME.turns, GAME.turns)
        for row in r.results
    )
    capped = _match(*sides, tmp_path / "capped", max_games=2, game=GameSettings(10, 5))
    assert all(
        row.new_ended == "step_limit" and row.new_turns is not None and row.new_turns < 10
        for row in capped.results
    )


def test_games_default_to_the_longer_probe_with_room_for_every_turn():
    greedy, random = get_probe("greedy"), get_probe("random")
    assert greedy.game_turns > random.game_turns
    assert game_settings(random, greedy) == GameSettings(
        greedy.game_turns, STEPS_PER_TURN * greedy.game_turns
    )
    assert game_settings(greedy, random, 12) == GameSettings(12, STEPS_PER_TURN * 12)
    assert game_settings(greedy, random, 12, 7) == GameSettings(12, 7)
    assert game_settings(greedy, random, 12, None, 5) == GameSettings(12, 60, 5)


def test_resume_reuses_finished_games(tmp_path, monkeypatch):
    first = _match(LocalSide(get_probe("greedy"), []), LocalSide(get_probe("random"), []), tmp_path)
    played = []
    real = LocalSide.play

    def counting(self, *a, **k):
        played.append(a)
        return real(self, *a, **k)

    monkeypatch.setattr(LocalSide, "play", counting)
    again = _match(
        LocalSide(get_probe("greedy"), []),
        LocalSide(get_probe("random"), []),
        tmp_path,
        resume=True,
    )
    assert played == [] and again.results == first.results


def test_resume_refuses_games_from_other_code(tmp_path):
    _match(LocalSide(get_probe("greedy"), []), LocalSide(get_probe("random"), []), tmp_path)
    with pytest.raises(ValueError, match="other code or settings"):
        _match(
            LocalSide(get_probe("random"), []),
            LocalSide(get_probe("greedy"), []),
            tmp_path,
            resume=True,
        )


def test_an_llm_probe_plays_through_a_model_server(tmp_path):
    """direct+turn_log against direct, both talking to a stub OpenAI-compatible server."""
    with chat_server(PickLegal()) as (url, seen):
        flags = ["--base-url", url, "--model", "stub"]
        r = _match(
            LocalSide(get_probe("direct+turn_log"), flags),
            LocalSide(get_probe("direct"), flags),
            tmp_path,
            kind="ablation",
            max_games=4,
        )
    assert seen and len(r.results) >= 1
    assert replay_report(r) == []


def loop_on_one_refused_action(messages: list[dict]) -> str:
    """A stand-in model stuck on one order the game refuses, as qwen3:8b gets stuck on
    set_research."""
    action = {"type": "set_research", "tech": "no_such_tech"}
    return json.dumps({"reasoning": "stub loop", "action": action})


def test_a_looping_model_reaches_the_turn_limit_with_every_turn_forced(tmp_path, monkeypatch):
    monkeypatch.setattr(LocalSide, "fingerprint", lambda self: "fp")  # not under test here
    game = GameSettings(turns=4, max_steps=4 * 5, steps_per_turn=5)
    with chat_server(loop_on_one_refused_action) as (url, seen):
        side = LocalSide(get_probe("direct"), ["--base-url", url, "--model", "stub"])
        r = _match(side, side, tmp_path, kind="ablation", max_games=1, game=game)
    row = r.results[0]
    assert (row.new_ended, row.new_turns, row.new_forced) == ("turn_limit", 4, 4)
    assert (row.base_ended, row.base_turns, row.base_forced) == ("turn_limit", 4, 4)
    assert len(seen) == 2 * 4 * 4  # each side, each turn: 4 refused orders, then the runner's end
    run = load_run(tmp_path / "runs" / "new" / "default-seed0.jsonl")
    assert [s.result.ok for s in run.steps] == ([False] * 4 + [True]) * 4
    forced = [s for s in run.steps if s.agent_events]
    assert [s.agent_events for s in forced] == [[{"type": "forced_end_turn", "steps": 5}]] * 4
    assert all(s.result.turn_ended and s.action.type == "end_turn" for s in forced)
    assert r.games["steps_per_turn"] == 5 and replay_report(r) == []
    assert forced_turn_problems(r)  # every turn forced


def test_the_base_side_can_run_at_a_git_ref(tmp_path):
    """Greedy against itself at HEAD: identical play, so a non-regression test passes on
    draws alone."""
    base = RefSide(get_probe("greedy"), [], "HEAD", ROOT)
    try:
        r = _match(
            LocalSide(get_probe("greedy"), []),
            base,
            tmp_path,
            test=SPRT(-200, 0, 0.1, 0.1),
            kind="non-regression",
        )
    finally:
        base.close()
    assert not base.tree.exists()
    assert r.summary.decision == "H1" and r.summary.losses == r.summary.wins == 0
    assert r.base.ref == "HEAD" and r.base.commit


def test_sprt_command_writes_a_report(tmp_path, capsys):
    out = tmp_path / "r.json"
    code = main(
        ["sprt", "--new", "greedy", "--base", "random", "--kind", "gainer", "--turns", "10",
         "--max-games", "30", "--runs", str(tmp_path / "runs"), "--out", str(out)]
    )  # fmt: skip
    assert code == 0 and json.loads(out.read_text())["summary"]["finished"]
    assert json.loads(capsys.readouterr().out)["report"] == str(out)


def test_sprt_command_plays_the_probe_length_by_default(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(LocalSide, "fingerprint", lambda self: "fp")  # not under test here
    out = tmp_path / "r.json"
    code = main(
        ["sprt", "--new", "greedy", "--base", "random", "--kind", "gainer", "--max-games", "1",
         "--runs", str(tmp_path / "runs"), "--out", str(out)]
    )  # fmt: skip
    report = json.loads(out.read_text())
    turns = get_probe("greedy").game_turns
    assert code == 0 and report["games"]["turns"] == turns
    assert report["games"]["max_steps"] == STEPS_PER_TURN * turns
    assert report["games"]["steps_per_turn"] == STEPS_PER_TURN
    row = report["results"][0]
    assert (row["base_ended"], row["base_turns"]) == ("turn_limit", turns)  # random
    assert row["new_forced"] == 0 and row["base_forced"] < turns // 10  # random can loop a turn
    assert row["new_ended"] == "victory" and row["new_turns"] < turns  # greedy finished the tree


def test_sprt_command_refuses_unknown_probes_and_bad_bounds(capsys):
    assert main(["sprt", "--new", "nope", "--base", "random", "--kind", "gainer"]) == 2
    assert main(
        ["sprt", "--new", "greedy", "--base", "random", "--kind", "gainer", "--elo0", "5",
         "--elo1", "5"]
    ) == 2  # fmt: skip


def test_default_report_path_is_a_safe_file_name():
    p = default_report_path("direct+diary", "direct", "origin/main")
    assert p.parent == Path("sprt/reports") and "/" not in p.name and p.suffix == ".json"
