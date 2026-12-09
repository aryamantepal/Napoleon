"""--rival-check (issue #55): the schedule, parsing a board check, reading the named leader,
the ground truth, recording and reporting compliance and accuracy, and the sweep plumbing."""

import json
import random
import re

import pytest
from hypothesis import given
from hypothesis import strategies as st
from stubs import PickLegal
from support import new_env

from napoleon.agents.direct import DirectAgent
from napoleon.agents.voyager import VoyagerAgent
from napoleon.cli import _agent_options, build_parser
from napoleon.llm import ScriptedClient
from napoleon.recording import load_run
from napoleon.rivalcheck import (
    BoardCheck,
    RivalCheck,
    actual_leader,
    named_side,
    parse_check,
    rival_check_stats,
)
from napoleon.runner import run_game
from napoleon.schema import Contact, Player, Snapshot


def snap(turn=5, score=10, rival=None, civ="France", leader="Napoleon"):
    contacts = () if rival is None else (Contact(player_id=1, civ="Carthage", score=rival),)
    return Snapshot(
        turn=turn,
        max_turns=40,
        player=Player(id=0, civ=civ, leader=leader, score=score),
        contacts=contacts,
    )


def test_parse_check():
    reply = {"action": {"type": "end_turn"}}
    good = reply | {
        "board_check": {"threat_level": "HIGH", "leader": "Carthage", "note": "3 cities"}
    }
    check = parse_check(json.dumps(good))
    assert check == BoardCheck(threat_level="high", leader="Carthage", note="3 cities")
    assert parse_check(json.dumps(reply)) is None
    assert parse_check(json.dumps(reply | {"board_check": "fine"})) is None
    assert parse_check(json.dumps(reply | {"board_check": {"threat_level": "low"}})) is None
    odd = parse_check(json.dumps(reply | {"board_check": {"threat_level": 7, "leader": "us"}}))
    assert odd is not None and odd.threat_level == "unknown"


@given(st.text(max_size=300))
def test_parse_check_never_raises(text):
    assert parse_check(text) is None or isinstance(parse_check(text), BoardCheck)


@pytest.mark.parametrize(
    "leader,side",
    [
        ("You (France) lead", "us"),
        ("France", "us"),
        ("Napoleon is ahead", "us"),
        ("I am leading", "us"),
        ("Carthage", "rival"),
        ("the rival leads", "rival"),
        ("Carthage leads you", "unknown"),
        ("nobody", "unknown"),
        ("", "unknown"),
    ],
)
def test_named_side(leader, side):
    assert named_side(leader, snap(rival=8)) == side


@given(st.text(max_size=200), st.integers(0, 50), st.one_of(st.none(), st.integers(0, 50)))
def test_named_side_and_truth_are_total(text, score, rival):
    s = snap(score=score, rival=rival)
    assert named_side(text, s) in ("us", "rival", "unknown")
    truth = actual_leader(s)
    if rival is None:
        assert truth == "unknown"
    else:
        assert truth == ("us" if score > rival else "rival" if score < rival else "tie")


@given(st.integers(1, 12), st.integers(1, 60))
def test_a_reminder_is_due_every_n_turns_until_answered(every, turn):
    rc = RivalCheck(every)
    s = snap(turn=turn)
    due = turn % every == 0
    assert rc.due(s) == due and bool(rc.section(s)) == due
    given_reply = json.dumps({"board_check": {"threat_level": "low", "leader": "France"}})
    (event,) = rc.take(s, given_reply)  # a check is taken on any turn
    assert event["prompted"] is due
    assert not rc.due(s)  # answered (or never due) this turn
    (again,) = rc.take(s, given_reply)
    assert again["prompted"] is False
    rc.reset()
    assert rc.due(s) == due


def test_bad_intervals_are_refused():
    with pytest.raises(ValueError):
        RivalCheck(0)


def test_without_a_reminder_the_hint_is_the_only_prompt():
    plain, hinted = RivalCheck(None), RivalCheck(None, advertise=True)
    s = snap(turn=10)
    assert not plain.due(s) and plain.section(s) == ""
    assert not hinted.due(s) and "board_check" in hinted.section(s)
    assert "Before you act" not in hinted.section(s)


def _checker(leader):
    """A stand-in model: plays like PickLegal and answers every board check with ``leader``."""
    pick = PickLegal()

    def reply(messages):
        out = json.loads(pick(messages))
        if "# Board check" in messages[-1]["content"]:
            out["board_check"] = {"threat_level": "medium", "leader": leader, "note": "watching"}
        return json.dumps(out)

    return reply


def _play(agent, tmp_path, scenario="default", seed=0, turns=12):
    out = tmp_path / f"{agent.name}-{scenario}-{seed}.jsonl"
    env = new_env(turns)
    run_game(env, agent, out, backend="fake", scenario=scenario, seed=seed, max_steps=600)
    return load_run(out)


@pytest.mark.parametrize("cls", [DirectAgent, VoyagerAgent])
def test_checks_are_requested_recorded_and_counted(cls, tmp_path):
    kwargs = {"skills_path": tmp_path / "skills.json"} if cls is VoyagerAgent else {}
    agent = cls(ScriptedClient(_checker("France")), turn_log=True, rival_check=3, **kwargs)
    run = _play(agent, tmp_path)
    events = [e for s in run.steps for e in s.agent_events if e["type"] == "board_check"]
    assert [e["turn"] for e in events] == [3, 6, 9, 12]
    stats = rival_check_stats(run)
    assert (stats.every, stats.requested, stats.done) == (3, 4, 4)
    assert stats.compliance == 1.0
    assert all(e["named"] == "us" for e in events)
    assert stats.correct == sum(1 for e in events if e["actual"] == "us")
    assert run.header.config["rival_check"] == 3


def test_an_agent_that_never_checks_scores_zero_compliance(tmp_path):
    agent = DirectAgent(ScriptedClient(PickLegal()), turn_log=True, rival_check=4)
    stats = rival_check_stats(_play(agent, tmp_path))
    assert stats.requested == 3 and stats.done == 0 and stats.compliance == 0.0
    assert stats.accuracy is None


def test_off_means_no_prompt_section_and_no_stats(tmp_path):
    client = ScriptedClient(PickLegal())
    run = _play(DirectAgent(client, turn_log=True), tmp_path)
    assert rival_check_stats(run) is None
    assert all("# Board check" not in c[-1]["content"] for c in client.calls)


@given(st.integers(1, 6), st.integers(0, 200), st.sampled_from(["France", "Carthage", "?"]))
def test_stats_bounds(every, seed, leader):
    """requested >= done, and checks >= judged >= correct, on any game and answer."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        agent = DirectAgent(ScriptedClient(_checker(leader)), turn_log=True, rival_check=every)
        scenario = random.Random(seed).choice(["default", "snowball", "skirmish"])
        run = _play(agent, Path(tmp), scenario, seed, turns=8)
    s = rival_check_stats(run)
    assert s.requested >= s.done >= 0 and s.checks >= s.judged >= s.correct >= 0
    assert s.pmr is None or 0.0 <= s.pmr <= 1.0
    assert s.accuracy is None or 0.0 <= s.accuracy <= 1.0


def test_option_plumbing_and_sweep(tmp_path):
    args = build_parser().parse_args(["run", "--agent", "direct", "--rival-check", "5"])
    assert _agent_options(args)["rival_check"] == 5
    assert _agent_options(build_parser().parse_args(["run"]))["rival_check"] is None
    args = build_parser().parse_args(["run", "--agent", "direct", "--board-check"])
    assert _agent_options(args)["board_check"] is True
    assert _agent_options(build_parser().parse_args(["run"]))["board_check"] is None

    from napoleon.agents.factory import make_agent
    from napoleon.sweep import collect_runs, run_sweep, summarize

    def factory(cell):
        client = ScriptedClient(_checker("Carthage"))
        return make_agent(
            cell.agent,
            client,
            rival_check=cell.rival_check or None,
            board_check=cell.board_check or None,
            turn_log=True,
        )

    results = run_sweep(
        ["direct"],
        ["snowball"],
        [0],
        tmp_path,
        factory,
        turns=6,
        rival_checks=[0, 3],
        board_checks=[False, True],
    )
    assert sorted(f.name for r in results for f in r.files) == [
        "snowball-seed0-boardcheck.jsonl",
        "snowball-seed0-rivalcheck3-boardcheck.jsonl",
        "snowball-seed0-rivalcheck3.jsonl",
        "snowball-seed0.jsonl",
    ]
    rows = {(r["rival_check"], r["board_check"]): r for r in summarize(collect_runs(tmp_path))}
    assert rows[0, False]["rival_checks"] is None and rows[0, False]["pmr"] is None
    assert rows[3, False]["rival_checks"] == rows[3, False]["rival_checks_done"] == 2
    assert rows[3, False]["pmr"] > 0
    assert rows[0, True]["rival_checks"] == 0 and rows[0, True]["pmr"] > 0


def _on_turns(turns, leader="France"):
    """A stand-in model that adds a board check on the given turns, asked or not. It reads the
    turn from the prompt's first line of the snapshot."""
    pick = PickLegal()

    def reply(messages):
        out = json.loads(pick(messages))
        turn = int(re.search(r"[Tt]urn (\d+)", messages[-1]["content"]).group(1))
        if turn in turns:
            out["board_check"] = {"threat_level": "low", "leader": leader, "note": "calm"}
        return json.dumps(out)

    return reply


@pytest.mark.parametrize("cls", [DirectAgent, VoyagerAgent])
def test_a_check_is_taken_on_any_turn_so_unprompted_pmr_is_not_zero(cls, tmp_path):
    kwargs = {"skills_path": tmp_path / "skills.json"} if cls is VoyagerAgent else {}
    agent = cls(ScriptedClient(_on_turns({2, 7})), turn_log=True, rival_check=5, **kwargs)
    run = _play(agent, tmp_path)
    events = [e for s in run.steps for e in s.agent_events if e["type"] == "board_check"]
    assert {e["turn"] for e in events} >= {2, 7}
    assert all(e["prompted"] is False for e in events if e["turn"] in (2, 7))
    stats = rival_check_stats(run)
    assert stats.checks == len(events) and stats.pmr > 0
    assert stats.requested == 2 and stats.done == 0  # turns 5 and 10 were due and not answered


@pytest.mark.parametrize("cls", [DirectAgent, VoyagerAgent])
def test_board_check_alone_hints_every_turn_and_never_reminds(cls, tmp_path):
    kwargs = {"skills_path": tmp_path / "skills.json"} if cls is VoyagerAgent else {}
    client = ScriptedClient(_on_turns({4}))
    agent = cls(client, turn_log=True, board_check=True, **kwargs)
    run = _play(agent, tmp_path)
    prompts = [c[-1]["content"] for c in client.calls]
    assert all("# Board check (optional)" in p for p in prompts)
    assert all("Before you act this turn" not in p for p in prompts)
    assert run.header.config["board_check"] is True and "rival_check" not in run.header.config
    stats = rival_check_stats(run)
    assert stats.every is None and stats.requested == 0 and stats.compliance is None
    assert stats.checks > 0 and stats.pmr == stats.checks / (stats.checks + stats.actions)
    assert [e["turn"] for s in run.steps for e in s.agent_events if e["type"] == "board_check"]


def test_without_either_option_the_prompt_never_mentions_it_and_pmr_is_none(tmp_path):
    client = ScriptedClient(_on_turns({3}))
    run = _play(DirectAgent(client, turn_log=True), tmp_path)
    assert all("board_check" not in c[-1]["content"] for c in client.calls)
    assert rival_check_stats(run) is None
