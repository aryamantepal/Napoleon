"""--rival-check (issue #55): the schedule, parsing a board check, reading the named leader,
the ground truth, recording and reporting compliance and accuracy, and the sweep plumbing."""

import json
import random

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
def test_a_check_is_due_every_n_turns_until_given(every, turn):
    rc = RivalCheck(every)
    s = snap(turn=turn)
    due = turn % every == 0
    assert rc.due(s) == due and bool(rc.section(s)) == due
    given_reply = json.dumps({"board_check": {"threat_level": "low", "leader": "France"}})
    events = rc.take(s, given_reply)
    assert len(events) == (1 if due else 0)
    assert not rc.due(s)  # given (or never due) this turn
    assert rc.take(s, given_reply) == ()
    rc.reset()
    assert rc.due(s) == due


def test_bad_intervals_are_refused():
    with pytest.raises(ValueError):
        RivalCheck(0)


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
    """requested >= done >= judged >= correct, on any game and answer."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        agent = DirectAgent(ScriptedClient(_checker(leader)), turn_log=True, rival_check=every)
        scenario = random.Random(seed).choice(["default", "snowball", "skirmish"])
        run = _play(agent, Path(tmp), scenario, seed, turns=8)
    s = rival_check_stats(run)
    assert s.requested >= s.done >= s.judged >= s.correct >= 0
    assert s.accuracy is None or 0.0 <= s.accuracy <= 1.0


def test_option_plumbing_and_sweep(tmp_path):
    args = build_parser().parse_args(["run", "--agent", "direct", "--rival-check", "5"])
    assert _agent_options(args)["rival_check"] == 5
    assert _agent_options(build_parser().parse_args(["run"]))["rival_check"] is None

    from napoleon.agents.factory import make_agent
    from napoleon.sweep import collect_runs, run_sweep, summarize

    def factory(cell):
        client = ScriptedClient(_checker("Carthage"))
        return make_agent(cell.agent, client, rival_check=cell.rival_check or None, turn_log=True)

    results = run_sweep(
        ["direct"], ["snowball"], [0], tmp_path, factory, turns=6, rival_checks=[0, 3]
    )
    assert sorted(f.name for r in results for f in r.files) == [
        "snowball-seed0-rivalcheck3.jsonl",
        "snowball-seed0.jsonl",
    ]
    rows = {r["rival_check"]: r for r in summarize(collect_runs(tmp_path))}
    assert rows[0]["rival_checks"] is None
    assert rows[3]["rival_checks"] == rows[3]["rival_checks_done"] == 2
