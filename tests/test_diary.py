"""The --diary condition: entry schema, the prompt window, one entry per finished turn, usage
accounting, failing soft on bad output, determinism, and the plumbing into config and sweep."""

import json

from hypothesis import given
from hypothesis import strategies as st

from napoleon.diary import (
    FIELD_CHARS,
    FIELDS,
    MAX_INTENTS,
    DiaryEntry,
    Intent,
    parse_entry,
    render_entries,
)
from napoleon.schema import Coord

text = st.text(min_size=0, max_size=80)
intent = st.builds(
    Intent,
    type=st.sampled_from(
        ["move_unit", "unit_command", "set_production", "set_research", "set_civic"]
    ),
    target=st.one_of(
        st.integers(0, 50),
        st.builds(Coord, q=st.integers(-6, 6), r=st.integers(-6, 6)),
        st.sampled_from(["pottery", "warrior", "code_of_laws"]),
    ),
    by_turn=st.integers(1, 100),
    command=st.one_of(st.none(), st.sampled_from(["found_city", "fortify", "skip"])),
)
entries = st.builds(
    DiaryEntry,
    turn=st.integers(1, 100),
    tactical=text,
    strategic=text,
    tooling=text,
    planning=text,
    hypothesis=text,
    intents=st.lists(intent, max_size=MAX_INTENTS).map(tuple),
)


@given(entries)
def test_entry_round_trips_through_json(entry):
    assert DiaryEntry.model_validate_json(entry.model_dump_json()) == entry


@given(st.dictionaries(st.sampled_from(FIELDS), st.one_of(text, st.integers(), st.none())))
def test_fields_are_text_with_bounded_length(fields):
    e = DiaryEntry(turn=1, **fields)
    assert all(isinstance(getattr(e, k), str) and len(getattr(e, k)) <= FIELD_CHARS for k in FIELDS)


@given(st.lists(entries, max_size=12), st.integers(0, 8))
def test_the_prompt_shows_the_last_window_entries_oldest_first(es, window):
    section = render_entries(es, window)
    if window == 0:
        assert section == ""
        return
    assert section.startswith("\n\n# Diary")
    shown = es[-window:]
    heads = [ln for ln in section.splitlines() if ln.startswith("Turn ")]
    assert heads == [f"Turn {e.turn}:" for e in shown]
    if not shown:
        assert "No entries yet." in section


def _reply(**fields):
    return json.dumps(fields)


def test_parse_entry_keeps_good_intents_and_drops_bad_ones():
    reply = _reply(
        tactical="settled",
        planning="build a warrior",
        intents=[
            {"type": "set_production", "target": 3, "by_turn": 5},
            {"type": "teleport", "target": 1, "by_turn": 2},
            "nonsense",
            {"type": "move_unit", "target": {"q": 1, "r": -1}, "by_turn": 6},
            {"type": "set_research", "target": "pottery", "by_turn": 7},
            {"type": "set_civic", "target": "code_of_laws", "by_turn": 8},
        ],
    )
    entry, error = parse_entry(reply, 4)
    assert error is None and entry is not None and entry.turn == 4
    assert [i.type for i in entry.intents] == ["set_production", "move_unit", "set_research"]


@given(st.text(max_size=200))
def test_parse_entry_never_raises(garbage):
    entry, error = parse_entry(garbage, 1)
    assert (entry is None) == (error is not None)


def test_an_entry_needs_at_least_one_field():
    assert parse_entry(_reply(intents=[]), 1) == (None, "none of the five diary fields was filled")


def test_the_prompt_describes_the_five_fields_as_civbench_does():
    """CivBench's AGENTS.md: tactical is what happened (units, tiles, outcomes), strategic the
    standings against rivals with numbers, tooling the issues seen or "No issues", planning the
    next 5-10 turns with turn estimates, and hypothesis specific predictions and risks."""
    from napoleon.diary import DIARY_FORMAT

    wanted = {
        "tactical": ("specific units, tiles and outcomes",),
        "strategic": ("standings vs rivals", "yields", "city count", "victory path", "numbers"),
        "tooling": ("issues", "No issues"),
        "planning": ("next 5-10 turns", "turn estimates"),
        "hypothesis": ("specific predictions", "attack timing", "milestone turns", "risks"),
    }
    assert tuple(wanted) == FIELDS
    for name, phrases in wanted.items():
        line = next(line for line in DIARY_FORMAT.splitlines() if f'"{name}"' in line)
        assert all(p in line for p in phrases), (name, line)
