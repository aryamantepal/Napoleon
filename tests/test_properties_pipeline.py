"""Properties for metrics, recording, replay, sweep aggregation, the llm client's reply parsing,
the civ6-check report, CLI/factory plumbing, and regressions from past PRs (issue #41)."""

import csv
import json
import random
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from stubs import PickLegal
from support import new_env, scenarios, seeds, small_games
from test_properties_env import junk_json

from napoleon.agents import GreedyAgent, RandomAgent, ReActAgent
from napoleon.agents.factory import OPTIONS, make_agent
from napoleon.agents.prompting import (
    NO_COT_NOTE,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_NO_COT,
    TurnLog,
    direct_messages,
)
from napoleon.civ6.check import (
    FAIL,
    PASS,
    SKIP,
    CheckResult,
    Options,
    _layouts,
    coordinate_pairs,
    even_r_to_axial,
    exit_code,
    to_markdown,
    write_report,
)
from napoleon.civ6.coords import offset_to_axial
from napoleon.finetune.mlx import ADAPTER_FILE, resolve_adapter
from napoleon.hexgrid import distance
from napoleon.llm import LLMError, LLMResponse, OpenAICompatClient, ScriptedClient
from napoleon.metrics import median_trajectory, recovery_turn
from napoleon.recording import (
    Recorder,
    RunHeader,
    iter_records,
    load_run,
    snapshot_hash,
)
from napoleon.replay import build_compare, build_replay, render_html, write_compare
from napoleon.rl.policy import Policy
from napoleon.runner import run_game
from napoleon.schema import EndTurn, StepResult
from napoleon.sites import GOOD_SITE, site_value, terrain_map
from napoleon.stance import STANCE_NAMES, STANCES, stance_section
from napoleon.sweep import Cell, collect_runs, parse_seeds, summarize
from napoleon.sweep import write_report as sweep_report


def play_to_file(path, scenario="default", seed=0, turns=8, agent=None):
    return run_game(
        new_env(turns),
        agent or RandomAgent(),
        path,
        backend="fake",
        scenario=scenario,
        seed=seed,
        max_steps=500,
    )


# Metrics ------------------------------------------------------------------------------------


@settings(max_examples=12)
@given(game=small_games, p=st.floats(0.05, 0.95))
def test_run_metrics_stay_in_bounds(game, p, tmp_path_factory):
    scenario, seed, turns = game
    path = tmp_path_factory.mktemp("m") / "r.jsonl"
    m = play_to_file(path, scenario, seed, turns, RandomAgent(end_turn_prob=p))
    assert 0.0 <= m.illegal_action_rate <= 1.0 and 0 <= m.failed_steps <= m.steps
    assert m.turns_played >= 0 and m.final_score >= 0
    assert m.actions_per_turn >= 0 and m.calls_per_turn >= 0 and m.cost_usd >= 0
    turns_axis = [t for t, _ in m.score_by_turn]
    assert turns_axis == sorted(set(turns_axis))
    assert [t for t, _ in m.techs_by_turn] == turns_axis == [t for t, _ in m.cities_by_turn]
    techs = [v for _, v in m.techs_by_turn]
    assert techs == sorted(techs)  # techs are never lost
    assert all(0.0 <= v <= 1.0 for v in m.final_victory_progress.values())


series_strat = st.lists(
    st.dictionaries(st.integers(1, 12), st.integers(0, 100), min_size=1, max_size=8).map(
        lambda d: sorted(d.items())
    ),
    min_size=1,
    max_size=5,
)


@given(series=series_strat)
def test_median_trajectory_lies_between_the_runs(series):
    out = median_trajectory(series)
    common = set.intersection(*[{t for t, _ in s} for s in series])
    assert [t for t, _ in out] == sorted(common)
    for t, v in out:
        vals = [dict(s)[t] for s in series]
        assert min(vals) <= v <= max(vals)
    assert median_trajectory([]) == []


@given(
    a=st.dictionaries(st.integers(1, 12), st.integers(0, 50), max_size=10).map(
        lambda d: sorted(d.items())
    ),
    b=st.dictionaries(st.integers(1, 12), st.integers(0, 50), max_size=10).map(
        lambda d: sorted(d.items())
    ),
)
def test_recovery_turn_means_at_or_above_reference_from_then_on(a, b):
    t = recovery_turn(a, b)
    ref = dict(b)
    shared = [(x, v) for x, v in a if x in ref]
    if t is None:
        assert not shared or shared[-1][1] < ref[shared[-1][0]]
    else:
        assert all(v >= ref[x] for x, v in shared if x >= t)
        assert t in {x for x, _ in shared}
    assert recovery_turn([], b) is None  # an empty series never reads as recovered


# Recording ----------------------------------------------------------------------------------


@settings(max_examples=25)
@given(
    raw=st.one_of(junk_json, st.floats()),
    reasoning=st.none() | st.text(max_size=100),
    events=st.lists(st.dictionaries(st.text(max_size=5), st.integers(), max_size=3), max_size=3),
    err=st.none() | st.text(max_size=60),
)
def test_recording_round_trips_any_raw_action_and_text(
    raw, reasoning, events, err, tmp_path_factory
):
    path = tmp_path_factory.mktemp("rec") / "r.jsonl"
    snap = new_env().reset("default", 0)
    with Recorder(path, RunHeader(backend="fake", scenario="default", seed=0, agent="x")) as rec:
        a = rec.record(snap, raw, StepResult(ok=False, error=err), reasoning, 1.5, None, events)
        b = rec.record(snap, EndTurn(), StepResult(ok=True, turn_ended=True))
        rec.close(snap)
    run = load_run(path)
    assert [s.step for s in run.steps] == [0, 1]
    assert run.steps[0].snapshot == snap and run.steps[1].snapshot is None  # one full per turn
    assert run.steps[0].reasoning == reasoning and run.steps[0].result.error == err
    assert run.steps[1].action == EndTurn() and run.steps[1].snapshot_hash == snapshot_hash(snap)
    assert run.steps[0].agent_events == events and a.step == 0 and b.step == 1
    assert run.footer is not None and run.footer.final_snapshot == snap


@given(cut=st.integers(1, 6))
def test_a_cut_off_run_file_still_loads(cut, tmp_path_factory):
    path = tmp_path_factory.mktemp("cut") / "r.jsonl"
    play_to_file(path)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:cut]) + "\n")
    run = load_run(path)
    assert run.footer is None and len(run.steps) == cut - 1


def test_regression_pr26_runs_with_no_snapshots_are_skipped_in_reports(tmp_path):
    """A header-only run file must not crash collect_runs/report (commit 9d847e9)."""
    (tmp_path / "greedy").mkdir()
    play_to_file(tmp_path / "greedy" / "good.jsonl", agent=GreedyAgent())
    header = RunHeader(backend="fake", scenario="default", seed=0, agent="greedy")
    (tmp_path / "greedy" / "empty.jsonl").write_text(header.model_dump_json() + "\n")
    (tmp_path / "greedy" / "junk.jsonl").write_text('{"kind": "nope"}\n')
    rows = collect_runs(tmp_path)
    assert [r.path.name for r in rows] == ["good.jsonl"]


# Replay and compare -----------------------------------------------------------------------


@settings(max_examples=8)
@given(game=small_games, why=st.text(max_size=40))
def test_replay_json_is_complete_serialisable_and_html_safe(game, why, tmp_path_factory):
    scenario, seed, turns = game
    path = tmp_path_factory.mktemp("rp") / "r.jsonl"
    play_to_file(path, scenario, seed, turns)
    run = load_run(path)
    evil = "</script><script>alert(1)</script>" + why
    run.steps[0] = run.steps[0].model_copy(update={"reasoning": evil})
    replay = build_replay(run)
    json.dumps(replay)  # serialisable
    turns_in_frames = [f["turn"] for f in replay["frames"]]
    assert turns_in_frames == sorted(set(turns_in_frames))
    assert len(replay["steps"]) == len(run.steps)
    assert [t for t, _ in replay["series"]["score"]] == [t for t, _ in replay["series"]["cost"]]
    costs = [c for _, c in replay["series"]["cost"]]
    assert costs == sorted(costs)
    page = render_html(replay)
    assert "</script><script>alert" not in page and "/*REPLAY_DATA*/" not in page


@settings(max_examples=5)
@given(seed=st.integers(0, 50))
def test_compare_page_has_one_entry_per_run_and_escapes_markup(seed, tmp_path_factory):
    d = tmp_path_factory.mktemp("cmp")
    paths = []
    for i, scenario in enumerate(("default", "bad_opening")):
        play_to_file(d / f"{i}.jsonl", scenario, seed, 6)
        paths.append(d / f"{i}.jsonl")
    data = write_compare(paths, d / "c.html")
    assert len(data["runs"]) == 2
    assert all(r["cities"] >= 0 and r["techs"] >= 0 for r in data["runs"])
    assert "/*COMPARE_DATA*/" not in (d / "c.html").read_text()
    json.dumps(build_compare([("a", load_run(paths[0]))]))


# Sweep aggregation ----------------------------------------------------------------------------


@given(ranges=st.lists(st.tuples(st.integers(0, 30), st.integers(0, 6)), min_size=1, max_size=5))
def test_parse_seeds_expands_inclusive_ranges(ranges):
    tokens = [f"{lo}-{lo + n}" if n else str(lo) for lo, n in ranges]
    expected = [s for lo, n in ranges for s in range(lo, lo + n + 1)]
    assert parse_seeds(tokens) == expected


@given(
    a=st.builds(
        Cell,
        st.sampled_from(["a", "b"]),
        scenarios,
        seeds,
        st.integers(0, 3),
        st.sampled_from(STANCE_NAMES),
    ),
    b=st.builds(
        Cell,
        st.sampled_from(["a", "b"]),
        scenarios,
        seeds,
        st.integers(0, 3),
        st.sampled_from(STANCE_NAMES),
    ),
)
def test_cell_stems_identify_cells_within_an_agent(a, b):
    """Two cells of one agent share a file stem only if they are the same cell (so a sweep
    never overwrites another condition's run)."""
    if a.agent == b.agent:
        assert (a.stem == b.stem) == (a == b)
    assert Cell("x", "default", 3).stem == "default-seed3"  # old sweeps still resume


@settings(max_examples=5)
@given(seed_list=st.lists(st.integers(0, 20), min_size=1, max_size=3, unique=True))
def test_summary_rows_are_consistent_with_their_runs(seed_list, tmp_path_factory):
    root = tmp_path_factory.mktemp("sw")
    for agent_cls in (RandomAgent, GreedyAgent):
        for scenario in ("default", "bad_opening"):
            for s in seed_list:
                p = root / agent_cls.name
                p.mkdir(exist_ok=True)
                play_to_file(p / f"{scenario}-seed{s}.jsonl", scenario, s, 8, agent_cls())
    rows = collect_runs(root)
    assert len(rows) == 4 * len(seed_list)
    summary = summarize(rows)
    for row in summary:
        mine = [r.metrics for r in rows if (r.agent, r.scenario) == (row["agent"], row["scenario"])]
        scores = [m.final_score for m in mine]
        assert row["runs"] == len(mine)
        assert min(scores) <= row["score_mean"] <= max(scores) or row[
            "score_mean"
        ] == pytest.approx(min(scores), abs=0.01)
        assert row["score_sd"] >= 0 and 0 <= row["illegal_rate"] <= 1
        assert row["unfinished"] == 0
        if row["scenario"] == "bad_opening":
            assert (row["recovery_turn"] is None) == (row["recovered"] is False)
        else:
            assert row["recovery_ratio"] is None
    out = root / "out"
    summ, out_dir = sweep_report(root, out)
    assert len(list(csv.DictReader((out_dir / "summary.csv").open()))) == len(summ)
    assert len(list(csv.reader((out_dir / "runs.csv").open()))) == 1 + len(rows)
    assert (out_dir / "summary.md").read_text().startswith("## Results")


# LLM client reply parsing ---------------------------------------------------------------------

MSGS = [{"role": "user", "content": "hi"}]


@given(data=junk_json)
def test_client_parse_returns_a_response_or_llm_error_only(data):
    client = OpenAICompatClient("m", "http://unused")
    try:
        out = client._parse(data, MSGS)
    except LLMError:
        return
    assert isinstance(out, LLMResponse) and isinstance(out.text, str) and out.usage.calls == 1


@given(
    content=st.none() | st.text(max_size=30),
    reasoning=st.none() | st.text(max_size=30),
    key=st.sampled_from(["reasoning", "reasoning_content"]),
)
def test_regression_pr28_answer_left_in_reasoning_is_used_only_when_content_is_blank(
    content, reasoning, key
):
    """qwen3 on Ollama can leave the answer in ``reasoning``; real content always wins."""
    msg = {"content": content, key: reasoning}
    out = OpenAICompatClient("m", "http://unused")._parse({"choices": [{"message": msg}]}, MSGS)
    if content and content.strip():
        assert out.text == content
    else:
        assert out.text == (reasoning or "")


@given(
    pt=st.none() | st.integers(0, 10**6),
    ct=st.none() | st.integers(0, 10**6),
    text=st.text(min_size=1, max_size=40),
)
def test_client_usage_falls_back_to_estimates_and_is_nonnegative(pt, ct, text):
    data = {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct},
    }
    out = OpenAICompatClient("m", "http://unused")._parse(data, MSGS)
    assert out.usage.input_tokens == (pt if pt is not None else out.usage.input_tokens) >= 0
    assert out.usage.output_tokens >= 0 and out.usage.cost_usd == 0.0


# civ6-check report ------------------------------------------------------------------------------

results_strat = st.lists(
    st.builds(
        CheckResult,
        st.text(alphabet="abcdefgh_", min_size=1, max_size=10),
        st.sampled_from([PASS, FAIL, SKIP]),
        st.text(max_size=60),
        st.dictionaries(st.text(max_size=5), junk_json, max_size=3),
    ),
    max_size=8,
)


@given(results=results_strat, o=st.builds(Options, st.booleans(), st.integers(0, 9), st.booleans()))
def test_check_report_counts_add_up_and_exit_code_matches(results, o, tmp_path_factory):
    md = to_markdown(results, o)
    n = {s: sum(r.status == s for r in results) for s in (PASS, FAIL, SKIP)}
    assert f"{n[PASS]} passed, {n[FAIL]} failed, {n[SKIP]} skipped." in md
    assert sum(n.values()) == len(results)
    assert exit_code(results) == (1 if n[FAIL] else 0)
    out = tmp_path_factory.mktemp("chk")
    write_report(results, o, out)
    data = json.loads((out / "report.json").read_text())
    assert [r["name"] for r in data["results"]] == [r.name for r in results]


@given(cx=st.integers(2, 40), cy=st.integers(2, 40))
def test_coordinate_pairs_can_tell_odd_r_from_even_r(cx, cy):
    """The live check is only informative if some pair has different odd-r and even-r distances."""
    pairs = coordinate_pairs(cx, cy)
    assert pairs and len(pairs) <= 12
    assert any(_layouts((a, b), (c, d))[0] != _layouts((a, b), (c, d))[1] for a, b, c, d in pairs)


def test_even_r_and_odd_r_agree_on_same_row_distances_exhaustively():
    """EXHAUSTIVE (x,x' in 0..20, same row): the layouts agree on a row, so only cross-row pairs
    can discriminate between them."""
    for y in range(0, 6):
        for x1 in range(0, 21):
            for x2 in range(0, 21):
                assert distance(offset_to_axial(x1, y), offset_to_axial(x2, y)) == abs(x1 - x2)
                assert distance(even_r_to_axial(x1, y), even_r_to_axial(x2, y)) == abs(x1 - x2)


# CLI / factory plumbing and prompting-condition regressions ----------------------------------

LLM_NAMES = ["direct", "react", "reflexion", "voyager", "continual"]


@pytest.mark.parametrize("name", LLM_NAMES)
@given(
    stance=st.sampled_from(STANCE_NAMES),
    cot=st.booleans(),
    shots=st.integers(0, 2),
    junk=st.dictionaries(st.text(min_size=1, max_size=6), junk_json, max_size=3),
)
@settings(max_examples=8)
def test_regression_pr29_pr38_condition_options_reach_the_agent_and_its_config(
    name, stance, cot, shots, junk, tmp_path_factory
):
    """stance, cot and shots passed through make_agent are recorded in config() (what a sweep
    groups by); None means default; options an agent does not know are ignored, not errors."""
    extra = {}
    if name == "voyager":
        extra["skills_path"] = tmp_path_factory.mktemp("v") / "s.json"
    if name == "reflexion":
        extra["memory_path"] = tmp_path_factory.mktemp("r") / "m.jsonl"
    if name == "continual":
        extra["harness_dir"] = tmp_path_factory.mktemp("c")
    junk = {k: v for k, v in junk.items() if k not in OPTIONS[name]}
    agent = make_agent(
        name,
        ScriptedClient("{}"),
        stance=stance,
        cot=cot,
        shots=shots,
        max_retries=None,
        **extra,
        **junk,
    )
    cfg = agent.config()
    assert cfg["stance"] == stance and cfg["cot"] == cot and cfg["shots"] == shots


def test_unknown_stance_and_agent_are_rejected_by_name():
    with pytest.raises(ValueError):
        stance_section("pacifist")
    with pytest.raises(ValueError):
        make_agent("nope")
    for name in LLM_NAMES:
        with pytest.raises(ValueError):
            make_agent(name, ScriptedClient("{}"), stance="pacifist", skills_path=None)


@given(stance=st.sampled_from(STANCE_NAMES))
def test_regression_pr38_stance_sections_are_exact(stance):
    sec = stance_section(stance)
    assert (sec == "") == (stance == "none")
    assert sec == "" or sec.endswith(STANCES[stance])
    snap = new_env().reset("default", 0)
    msgs = direct_messages(snap, True, sec)
    assert msgs[0]["content"] == SYSTEM_PROMPT + sec


@given(cot=st.booleans())
def test_regression_pr29_no_cot_removes_the_reasoning_field_from_every_prompt(cot):
    snap = new_env().reset("default", 0)
    system = direct_messages(snap, cot)[0]["content"]
    assert (system == SYSTEM_PROMPT) == cot and (system == SYSTEM_PROMPT_NO_COT) == (not cot)
    assert ('"reasoning"' in system) == cot
    agent = ReActAgent(ScriptedClient('{"action": {"type": "end_turn"}}'), cot=cot)
    agent.act(snap)
    assert (NO_COT_NOTE in agent.client.calls[0][0]["content"]) == (not cot)


@given(n=st.integers(0, 60), limit=st.integers(1, 25), turn_change=st.booleans())
def test_regression_pr32_turn_log_shows_this_turns_actions_and_clears_on_a_new_turn(
    n, limit, turn_change
):
    snaps = new_env().reset("default", 0)
    log = TurnLog(limit=limit)
    assert "none" in log.render(snaps)
    for i in range(n):
        log.note(snaps, {"type": "set_research", "tech": f"t{i}"})
    shown = log.render(snaps)
    assert shown.count("\n- ") == min(n, limit)
    if n:
        assert f"t{n - 1}" in shown and (n <= limit or "t0" not in shown or limit >= n)
    later = snaps.model_copy(update={"turn": snaps.turn + 1})
    assert "none" in log.render(later)
    if turn_change:
        log.note(later, {"type": "end_turn"})
        assert log.actions == ['{"type": "end_turn"}'] or len(log.actions) == 1


def test_regression_pr32_direct_agent_sees_its_earlier_moves_in_the_prompt():
    from napoleon.agents import DirectAgent

    env = new_env(6)
    snap = env.reset("default", 0)
    client = ScriptedClient(PickLegal())
    agent = DirectAgent(client, turn_log=True)
    seen = []
    for _ in range(3):
        d = agent.act(snap)
        seen.append(client.calls[-1][-1]["content"])
        snap, _ = env.step(d.action)
    logged = [t.split("Your actions so far this turn")[1] for t in seen]
    assert "none" in logged[0] and logged[1].count("\n- ") == 1 and logged[2].count("\n- ") == 2


@given(
    has_file_at_top=st.booleans(),
    has_file_nested=st.booleans(),
)
def test_regression_pr33_resolve_adapter_prefers_the_folder_that_holds_the_adapter(
    has_file_at_top, has_file_nested, tmp_path_factory
):
    """DAgger keeps the LoRA adapter in <work>/adapters; --adapter accepts either folder."""
    top = tmp_path_factory.mktemp("adapter")
    (top / "adapters").mkdir()
    if has_file_at_top:
        (top / ADAPTER_FILE).write_bytes(b"x")
    if has_file_nested:
        (top / "adapters" / ADAPTER_FILE).write_bytes(b"x")
    got = resolve_adapter(top)
    assert got == (top / "adapters" if has_file_nested and not has_file_at_top else top)
    assert resolve_adapter(None) is None and resolve_adapter(str(top)) == got


@settings(max_examples=25)
@given(seed=st.integers(0, 400))
def test_regression_pr36_greedy_never_settles_the_bad_opening_desert(seed):
    """Greedy on bad_opening walks off the starting desert and founds its first city on good
    land (site value >= GOOD_SITE), for every seed, not just the few the unit test samples."""
    env = new_env(12)
    snap, agent = env.reset("bad_opening", seed), GreedyAgent()
    agent.reset(seed)
    city = None
    while not snap.done and city is None:
        snap, _ = env.step(agent.act(snap).action)
        city = next(iter(snap.cities), None)
    assert city is not None and snap.turn <= 6
    assert site_value(terrain_map(snap), city.coord) >= GOOD_SITE


def test_regression_pr30_old_feature_version_checkpoints_are_refused(tmp_path):
    from napoleon.rl import features as F

    path = tmp_path / "old.npz"
    Policy(hidden=0).save(path, {"kind": "ppo"})
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta"]))
    meta["feature_version"] = F.VERSION - 1
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        Policy.load(path)


@given(
    reply=st.sampled_from(
        [
            '{"tool": "list_options", "args": null}',
            '{"tool": "inspect_unit"}',
            '{"tool": "inspect_unit", "args": {"unit_id": null}}',
            '{"tool": "inspect_tile", "args": [1, 2]}',
            '{"tool": "nope", "args": "x"}',
        ]
    )
)
def test_regression_react_null_and_odd_tool_arguments_are_survivable(reply):
    """ReAct treats null/odd lookup arguments as absent (commit b9cc9d2), then still commits."""
    env = new_env()
    snap = env.reset("default", 0)
    client = ScriptedClient([reply, '{"action": {"type": "end_turn"}}'])
    d = ReActAgent(client, max_inner_steps=2).act(snap)
    assert d.action is not None and client.calls


def test_play_to_file_helper_matches_run_game_contract(tmp_path):
    p = Path(tmp_path) / "x.jsonl"
    play_to_file(p)
    kinds = [type(r).__name__ for r in iter_records(p)]
    assert kinds[0] == "RunHeader" and kinds[-1] == "RunFooter"
    assert random.Random(0) is not None and EndTurn() == EndTurn()
