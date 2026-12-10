"""Review → lesson → library → retrieval → score log → export, on fake-game runs with a stub LLM."""

import json

import pytest
from stubs import PickLegal, chat_server

from napoleon.agents.direct import DirectAgent
from napoleon.agents.greedy import GreedyAgent
from napoleon.agents.turnplan import TurnPlanPolicy
from napoleon.cli import main
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.lessons import scores
from napoleon.lessons.export import export, records
from napoleon.lessons.library import (
    EMPTY,
    LessonAgent,
    LessonHook,
    LessonLibrary,
    LibraryError,
    rank,
    snapshot_query,
)
from napoleon.lessons.review import (
    Lesson,
    ReviewError,
    digest_run,
    parse_lessons,
    render_digest,
    review_run,
)
from napoleon.llm import ScriptedClient
from napoleon.recording import load_run
from napoleon.runner import run_game

REPLY = json.dumps(
    {
        "lessons": [
            {
                "text": "Settle the second city before turn 15; build a settler first.",
                "tags": ["expansion", "settler", "early"],
                "turns": [1, 20],
                "evidence": "one city until the end",
            },
            {
                "text": "Never leave a warrior idle when a barbarian is near a city.",
                "tags": ["barbarian", "warrior", "defend"],
                "evidence": "score fell on turn 9",
            },
            {"text": "short"},  # too short: dropped
        ]
    }
)


def play(tmp_path, name="g.jsonl", seed=0, turns=12, agent=None):
    out = tmp_path / name
    run_game(
        CivEnv(FakeCivGame(max_turns=turns)),
        agent or GreedyAgent(),
        out,
        backend="fake",
        seed=seed,
        max_steps=2000,
    )
    return out


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("runs")
    return [play(d, f"g{s}.jsonl", seed=s) for s in range(3)]


def lesson(run_id="abc", n=1, text="Build a settler before turn ten.", **kw):
    return Lesson(id=f"{run_id}-{n}", run_id=run_id, text=text, **kw)


# Review -----------------------------------------------------------------------------


def test_digest_reads_the_score_curve_refusals_and_plans(runs):
    run = load_run(runs[0])
    d = digest_run(run)
    assert d.run_id == run.header.run_id and d.agent == "greedy"
    assert d.first_turn == 1 and d.last_turn == 13
    assert set(d.score_at) == {10}
    assert d.end_reason == "done"
    assert d.plans and all(isinstance(p, str) for _, p in d.plans)
    text = render_digest(d)
    assert "T10" in text and d.run_id in text


def test_review_turns_a_run_into_lessons_tagged_with_its_run(runs):
    run = load_run(runs[0])
    client = ScriptedClient(REPLY)
    review = review_run(run, client)
    assert len(review.lessons) == 2  # the short one is dropped
    assert all(lesson.run_id == run.header.run_id for lesson in review.lessons)
    first = review.lessons[0]
    assert (first.turn_from, first.turn_to) == (1, 20)
    assert first.tags == ("expansion", "settler", "early")
    assert "Score (cities)" in client.calls[0][1]["content"]


def test_review_retries_once_then_gives_up(runs):
    run = load_run(runs[0])
    review = review_run(run, ScriptedClient(["not json", REPLY]))
    assert len(review.lessons) == 2 and len(review.raw) == 2
    with pytest.raises(ReviewError):
        review_run(run, ScriptedClient("still not json"))


def test_parse_lessons_caps_at_three():
    many = json.dumps({"lessons": [{"text": f"Lesson number {i} is concrete."} for i in range(5)]})
    found, _ = parse_lessons(many, "r1")
    assert [x.id for x in found] == ["r1-1", "r1-2", "r1-3"]


# Library ----------------------------------------------------------------------------


def test_versions_add_and_roll_back(tmp_path):
    lib = LessonLibrary(tmp_path / "skills")
    assert lib.current == EMPTY and lib.lessons() == []
    v1 = lib.add([lesson("r1", 1), lesson("r1", 2, "Research pottery first, then writing.")])
    assert (v1.version, v1.parent, v1.run_id) == ("v0001", EMPTY, "r1")
    v2 = lib.add([lesson("r2", 1, "Keep two warriors near the capital.")])
    assert v2.lessons == ("r1-1", "r1-2", "r2-1") and lib.current == "v0002"
    assert {x.run_id for x in lib.lessons()} == {"r1", "r2"}
    with pytest.raises(LibraryError, match="already"):
        lib.add([lesson("r2", 1, "Keep two warriors near the capital.")])
    with pytest.raises(LibraryError, match="one run"):
        lib.add([lesson("r3", 1), lesson("r4", 1)])
    v3 = lib.rollback("v0002", "hurt the score")
    assert (v3.version, v3.reverts, v3.lessons) == ("v0003", "v0002", v1.lessons)
    assert lib.current == "v0003"
    assert [v.version for v in lib.versions()] == [EMPTY, "v0001", "v0002", "v0003"]
    # Every lesson file stays, linked to its game.
    files = sorted(p.name for p in (tmp_path / "skills" / "lessons").iterdir())
    assert files == ["r1-1.json", "r1-2.json", "r2-1.json"]


def test_library_caps_its_size(tmp_path):
    lib = LessonLibrary(tmp_path, max_lessons=2)
    lib.add([lesson("a", 1), lesson("a", 2)])
    with pytest.raises(LibraryError, match="more than 2"):
        lib.add([lesson("b", 1)])


def test_retrieval_respects_turn_windows_and_relevance(tmp_path):
    snap = CivEnv(FakeCivGame(max_turns=50)).reset("default", 0)
    lib = LessonLibrary(tmp_path)
    lib.add(
        [
            lesson("r", 1, "Found the capital on turn one with the settler.", tags=("settler",)),
            lesson("r", 2, "Late game: buy libraries with spare gold.", turn_from=30),
            lesson("r", 3, "Trade routes pay off once you have a market.", tags=("trade",)),
        ]
    )
    hook = LessonHook(lib, k=2)
    found = hook.retrieve(snap)
    assert [x.id for x in found][0] == "r-1"
    assert "r-2" not in [x.id for x in found]  # turn 1 is outside its window
    text = hook(snap)
    assert text.startswith("\n\n# Lessons from your past games\n- Found the capital")
    assert "settler" in snapshot_query(snap)
    assert rank([], "x", 3) == []
    assert LessonHook(LessonLibrary(tmp_path / "empty"))(snap) == ""


# The hook in a game -----------------------------------------------------------------


def test_lesson_agent_puts_lessons_in_the_prompt_and_records_the_version(tmp_path):
    lib = LessonLibrary(tmp_path / "skills")
    lib.add([lesson("r", 1, "Found the capital on turn one with the settler.")])
    client = ScriptedClient(PickLegal())
    agent = LessonAgent(DirectAgent(client), LessonHook(lib))
    out = play(tmp_path, agent=agent, turns=4)
    assert "Found the capital on turn one" in client.calls[0][0]["content"]
    run = load_run(out)
    assert run.header.config["lessons"]["version"] == "v0001"
    assert run.header.agent == "direct"
    events = [e for s in run.steps for e in s.agent_events if e["type"] == "lessons"]
    assert events and events[0]["ids"] == ["r-1"]
    assert scores.run_version(run) == "v0001"


def test_lesson_agent_refuses_agents_without_a_prompt_slot(tmp_path):
    with pytest.raises(LibraryError, match="no prompt slot"):
        LessonAgent(GreedyAgent(), LessonHook(LessonLibrary(tmp_path)))


# Score log and keep-or-revert -------------------------------------------------------


def _entry(lib, run_id, version, score, turn=10, backend="fake"):
    path = lib.root / "scores.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    e = scores.ScoreEntry(
        run_id=run_id,
        version=version,
        run_file=f"{run_id}.jsonl",
        backend=backend,
        scenario="default",
        agent="direct",
        first_turn=1,
        final_turn=turn,
        final_score=score,
        end_reason="done",
        score_at={turn: score},
    )
    with path.open("a") as fh:
        fh.write(e.model_dump_json() + "\n")


def test_log_run_uses_the_header_version_and_refuses_duplicates(tmp_path, runs):
    lib = LessonLibrary(tmp_path)
    run = load_run(runs[0])
    with pytest.raises(LibraryError, match="no library version"):
        scores.log_run(lib, run, runs[0])
    e = scores.log_run(lib, run, runs[0], version=EMPTY)
    assert e.version == EMPTY and 10 in e.score_at
    with pytest.raises(LibraryError, match="already"):
        scores.log_run(lib, run, runs[0], version=EMPTY)
    with pytest.raises(LibraryError, match="no version"):
        scores.log_run(lib, load_run(runs[1]), runs[1], version="v0009")


def test_judge_keeps_reverts_or_waits(tmp_path):
    lib = LessonLibrary(tmp_path)
    lib.add([lesson("a", 1)])
    for i, s in enumerate([100, 104, 98]):
        _entry(lib, f"b{i}", EMPTY, s)
    j = scores.judge(lib, "v0001", turn=10)
    assert j.verdict == "undecided" and "have 0 vs 3" in j.reason
    for i, s in enumerate([60, 64, 58]):
        _entry(lib, f"w{i}", "v0001", s)
    j = scores.judge(lib, "v0001", turn=10)
    assert j.verdict == "revert" and j.diff == pytest.approx(-40)
    lib.rollback("v0001")
    for i, s in enumerate([101, 99, 103]):
        _entry(lib, f"r{i}", "v0002", s)
    assert scores.judge(lib, "v0002", turn=10).verdict == "keep"  # better than what it undid
    assert scores.judge(lib, EMPTY, turn=10).verdict == "keep"
    data = scores.status(lib, turn=10)
    rows = {r["version"]: r for r in data["versions"]}
    assert rows["v0001"]["verdict"] == "revert" and len(rows["v0001"]["runs"]) == 3
    assert rows["v0002"]["current"]
    text = scores.render_status(data)
    assert "noisy" in text and "w0" in text


def test_scores_are_compared_within_one_backend(tmp_path):
    lib = LessonLibrary(tmp_path)
    lib.add([lesson("a", 1)])
    for i, s in enumerate([100, 104, 98]):
        _entry(lib, f"fb{i}", EMPTY, s)
        _entry(lib, f"fn{i}", "v0001", s)
    for i, s in enumerate([20, 24, 18]):  # live games, far lower, logged last
        _entry(lib, f"lb{i}", EMPTY, s, backend="civ6")
    for i, s in enumerate([22, 21, 25]):
        _entry(lib, f"ln{i}", "v0001", s, backend="civ6")
    j = scores.judge(lib, "v0001", turn=10)  # the latest games are live
    assert j.verdict == "keep" and j.this.n == 3 and j.this.mean == pytest.approx(22.67, abs=0.01)
    assert scores.judge(lib, "v0001", turn=10, backend="fake").this.mean == pytest.approx(
        100.67, abs=0.01
    )
    assert scores.judge(lib, "v0001", turn=10, backend="all").this.n == 6
    data = scores.status(lib, turn=10)
    assert data["backend"] == "civ6" and "backend civ6" in scores.render_status(data)
    assert all(g["backend"] == "civ6" for r in data["versions"] for g in r["runs"])


def test_judge_keeps_a_small_dip_inside_the_noise(tmp_path):
    lib = LessonLibrary(tmp_path)
    lib.add([lesson("a", 1)])
    for i, s in enumerate([80, 120, 100]):
        _entry(lib, f"b{i}", EMPTY, s)
    for i, s in enumerate([70, 125, 95]):
        _entry(lib, f"n{i}", "v0001", s)
    assert scores.judge(lib, "v0001", turn=10).verdict == "keep"


# Export -----------------------------------------------------------------------------


def test_records_pair_snapshot_plan_and_outcome(runs):
    run = load_run(runs[0])
    recs = list(records(run, horizon=3))
    assert [r["step"] for r in recs] == list(range(len(run.steps)))  # one per step
    assert sorted({r["turn"] for r in recs}) == list(range(1, 13))
    r = recs[0]
    assert r["snapshot"].turn == 1 and len(r["plan"]) == 1
    first = {r["turn"]: r for r in reversed(recs)}  # each turn's first step
    assert r["outcome"]["score_after"] == first[4]["outcome"]["score"]
    assert r["outcome"]["gain"] == r["outcome"]["score_after"] - r["outcome"]["score"]


@pytest.mark.parametrize("fmt", ["raw", "sft", "kto"])
def test_export_formats(tmp_path, runs, fmt):
    out = tmp_path / f"{fmt}.jsonl"
    info = export(runs, out, fmt)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert info["records"] == len(rows) > 0 and info["runs"] == 3
    assert len(rows) == sum(len(load_run(p).steps) for p in runs)  # greedy: every step is ok
    if fmt == "raw":
        assert {"snapshot", "plan", "outcome"} <= set(rows[0])
    elif fmt == "sft":
        roles = [m["role"] for m in rows[0]["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert json.loads(rows[0]["messages"][-1]["content"])["action"]
    else:
        assert {type(r["label"]) for r in rows} == {bool}
        assert rows[0]["completion"][0]["role"] == "assistant"


# The CLI end to end -----------------------------------------------------------------


def test_cli_review_log_status_run_and_export(tmp_path, runs, capsys):
    skills = tmp_path / "skills"
    with chat_server(lambda _: REPLY) as (url, _):
        assert (
            main(["lessons", "review", str(runs[0]), "--dir", str(skills), "--base-url", url]) == 0
        )
    out = json.loads(capsys.readouterr().out)
    assert out["version"] == "v0001" and len(out["lessons"]) == 2
    assert (
        main(
            ["lessons", "log", str(runs[1]), str(runs[2]), "--dir", str(skills), "--version", EMPTY]
        )
        == 0
    )
    capsys.readouterr()

    game = tmp_path / "with-lessons.jsonl"
    with chat_server(PickLegal()) as (url, seen):
        argv = ["run", "--agent", "direct", "--turns", "3", "--out", str(game)]
        assert main([*argv, "--lessons", str(skills), "--base-url", url]) == 0
    assert "Settle the second city" in seen[0]["messages"][0]["content"]
    capsys.readouterr()
    assert main(["lessons", "log", str(game), "--dir", str(skills)]) == 0
    assert json.loads(capsys.readouterr().out)["version"] == "v0001"

    assert main(["lessons", "status", "--dir", str(skills), "--turn", "3", "--json"]) == 0
    rows = {r["version"]: r for r in json.loads(capsys.readouterr().out)["versions"]}
    assert rows[EMPTY]["games"] == 2 and rows["v0001"]["games"] == 1
    assert main(["lessons", "show", "--dir", str(skills)]) == 0
    assert len(json.loads(capsys.readouterr().out)["texts"]) == 2
    assert main(["lessons", "rollback", "v0001", "--dir", str(skills)]) == 0
    assert json.loads(capsys.readouterr().out)["reverts"] == "v0001"

    data = tmp_path / "sft.jsonl"
    assert main(["lessons", "export", str(game), "--out", str(data), "--format", "sft"]) == 0
    assert json.loads(capsys.readouterr().out)["records"] > 0


def test_cli_lessons_refuses_a_non_llm_agent(tmp_path, capsys):
    argv = ["run", "--agent", "greedy", "--turns", "2", "--out", str(tmp_path / "x.jsonl")]
    assert main([*argv, "--lessons", str(tmp_path)]) == 2
    assert "needs an LLM agent" in capsys.readouterr().err


def test_turnplan_takes_lessons_and_exports_its_own_prompt(tmp_path):
    lib = LessonLibrary(tmp_path / "skills")
    lib.add([lesson("r", 1, "Found the capital on turn one with the settler.")])
    plan = json.dumps({"goal": "grow", "orders": [{"type": "end_turn"}]})
    client = ScriptedClient(lambda m: plan if "whole turn" in m[0]["content"] else REPLY)
    agent = TurnPlanPolicy(client, lessons=LessonHook(lib))
    out = play(tmp_path, agent=agent, turns=4)
    assert "Found the capital on turn one" in client.calls[0][0]["content"]
    run = load_run(out)
    assert run.header.config["lessons"]["version"] == "v0001"
    events = [e for s in run.steps for e in s.agent_events if e["type"] == "lessons"]
    assert events and events[0]["ids"] == ["r-1"] and "Found the capital" in events[0]["text"]
    turn_recs = list(records(run))
    assert [r["turn"] for r in turn_recs] == list(range(1, 5))  # the turnplan agent: per turn
    rec = turn_recs[0]
    assert "Found the capital" in rec["lessons"] and rec["turn_plan"]["goal"] == "grow"
    sft = tmp_path / "tp.jsonl"
    export([out], sft, "sft")
    row = json.loads(sft.read_text().splitlines()[0])
    system = row["messages"][0]["content"]
    assert "Plan your whole turn" in system and "Found the capital" in system
    assert json.loads(row["messages"][-1]["content"]) == {
        "goal": "grow",
        "orders": [{"type": "end_turn"}],
    }
    assert row["meta"]["lessons"] == rec["lessons"]


def test_kto_label_compares_within_a_turn_bucket(tmp_path, runs):
    out = tmp_path / "k.jsonl"
    info = export(runs, out, "kto")
    assert info["bucket_medians"]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["label"] for r in rows} == {True, False}
