"""--rival-check (issue #55): the schedule, parsing a board check, reading the named leader,
the ground truth, recording and reporting compliance and accuracy, and the sweep plumbing."""

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from napoleon.rivalcheck import (
    BoardCheck,
    RivalCheck,
    actual_leader,
    named_side,
    parse_check,
)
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
