"""The --diary condition: entry schema, the prompt window, one entry per finished turn, usage
accounting, failing soft on bad output, determinism, and the plumbing into config and sweep."""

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
from napoleon.diary import (
    FIELD_CHARS,
    FIELDS,
    MAX_INTENTS,
    Diary,
    DiaryEntry,
    Intent,
    parse_entry,
    render_entries,
)
from napoleon.llm import ScriptedClient
from napoleon.recording import load_run
from napoleon.runner import run_game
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


def _diary_aware(entry_reply):
    """A stand-in model: diary requests get ``entry_reply`` (text or a function of the turn),
    every other request is answered like PickLegal."""
    pick = PickLegal()

    def reply(messages):
        last = messages[-1]["content"]
        if "Write your diary entry for turn" in last:
            turn = int(last.rsplit("turn ", 1)[1].rstrip("."))
            return entry_reply(turn) if callable(entry_reply) else entry_reply
        return pick(messages)

    return reply


def _play(agent, scenario="default", seed=0, turns=6, tmp_path=None):
    out = tmp_path / f"{agent.name}-{scenario}-{seed}.jsonl"
    env = new_env(turns)
    run_game(env, agent, out, backend="fake", scenario=scenario, seed=seed, max_steps=400)
    return load_run(out)


def _events(run):
    return [e for s in run.steps for e in s.agent_events if e.get("type") == "diary"]


@pytest.mark.parametrize("cls", [DirectAgent, VoyagerAgent])
def test_one_entry_per_finished_turn_and_its_cost_is_counted(cls, tmp_path):
    client = ScriptedClient(_diary_aware(lambda t: _reply(tactical=f"turn {t} done", planning="x")))
    kwargs = {"skills_path": tmp_path / "skills.json"} if cls is VoyagerAgent else {}
    agent = cls(client, diary=True, turn_log=True, **kwargs)
    run = _play(agent, tmp_path=tmp_path)
    events = _events(run)
    final_turn = run.footer.final_snapshot.turn
    # Every turn that ended before the last decision has exactly one entry, in order.
    assert [e["turn"] for e in events] == list(range(1, final_turn - 1 + 1))[: len(events)]
    assert len(events) >= final_turn - 2
    assert all(e["entry"]["tactical"] == f"turn {e['turn']} done" for e in events)
    calls = sum(s.usage.calls for s in run.steps if s.usage)
    assert calls == len(client.calls)  # the diary calls are counted on their steps
    assert run.header.config["diary"] is True and run.header.config["diary_window"] == 5


def test_later_prompts_carry_the_window(tmp_path):
    client = ScriptedClient(_diary_aware(lambda t: _reply(strategic=f"plan from turn {t}")))
    agent = DirectAgent(client, diary=True, diary_window=2)
    _play(agent, turns=6, tmp_path=tmp_path)
    action_prompts = [c[-1]["content"] for c in client.calls if "Legal actions" in c[-1]["content"]]
    last = action_prompts[-1]
    assert "# Diary (your last 2 entries, oldest first)" in last
    shown = [ln for ln in last.splitlines() if ln.startswith("  strategic: plan from turn")]
    assert len(shown) == 2
    assert "Turn 1:" not in last.split("# Diary")[1]  # older entries fell out of the window


@given(st.text(max_size=120), st.integers(0, 300))
def test_malformed_diary_output_fails_soft(garbage, seed):
    """Whatever the model writes as a diary entry, the turn still plays: actions keep being
    legal or rejected cleanly, unusable entries are recorded as errors, and the game ends."""
    client = ScriptedClient(_diary_aware(garbage))
    agent = DirectAgent(client, diary=True, turn_log=True)
    env = new_env(4)
    snap = env.reset("default", seed)
    agent.reset(seed)
    errors = 0
    for _ in range(300):
        if snap.done:
            break
        d = agent.act(snap)
        errors += sum(1 for e in d.events if e.get("type") == "diary" and "error" in e)
        snap, _ = env.step(d.action)
    assert snap.done
    entry, error = parse_entry(garbage, 1)
    if entry is None:
        assert len(agent.diary.entries) == 0 and errors >= 1


def test_runs_with_a_fake_model_are_deterministic(tmp_path):
    def run_once(sub):
        client = ScriptedClient(_diary_aware(lambda t: _reply(planning=f"p{t}", hypothesis="h")))
        (tmp_path / sub).mkdir()
        run = _play(DirectAgent(client, diary=True, turn_log=True), tmp_path=tmp_path / sub)
        return [
            (s.snapshot_hash, s.action and s.action.model_dump_json(), s.agent_events)
            for s in run.steps
        ], [json.dumps(c) for c in client.calls]

    assert run_once("a") == run_once("b")


def test_the_diary_off_changes_nothing(tmp_path):
    """With the diary off the prompts are exactly the old ones (the probes check this for every
    agent; here directly, against a diary that was never asked for)."""
    a, b = ScriptedClient(PickLegal()), ScriptedClient(PickLegal())
    _play(DirectAgent(a, turn_log=True), tmp_path=tmp_path)
    (tmp_path / "x").mkdir()
    _play(DirectAgent(b, turn_log=True, diary=False), tmp_path=tmp_path / "x")
    assert a.calls == b.calls and all("# Diary" not in c[-1]["content"] for c in a.calls)


def test_diary_options_reach_the_agent_config():
    args = build_parser().parse_args(["run", "--agent", "direct", "--diary", "--diary-window", "3"])
    opts = _agent_options(args)
    assert opts["diary"] is True and opts["diary_window"] == 3
    agent = DirectAgent(ScriptedClient("{}"), diary=True, diary_window=3)
    assert agent.config()["diary"] is True and agent.config()["diary_window"] == 3
    off = _agent_options(build_parser().parse_args(["run", "--agent", "direct"]))
    assert off["diary"] is None and off["diary_window"] is None
    with pytest.raises(ValueError):
        Diary(window=-1)


def test_sweep_compares_diary_off_and_on(tmp_path):
    from napoleon.agents.factory import make_agent
    from napoleon.sweep import collect_runs, run_sweep, summarize

    def factory(cell):
        client = ScriptedClient(_diary_aware(lambda t: _reply(tactical="ok")))
        return make_agent(cell.agent, client, diary=cell.diary or None, turn_log=True)

    results = run_sweep(
        ["direct", "greedy"], ["default"], [0], tmp_path, factory, turns=3, diaries=[False, True]
    )
    stems = sorted(f.name for r in results for f in r.files)
    assert stems == ["default-seed0-diary.jsonl", "default-seed0.jsonl", "default-seed0.jsonl"]
    rows = summarize(collect_runs(tmp_path))
    assert sorted((r["agent"], r["diary"]) for r in rows) == [
        ("direct", False),
        ("direct", True),
        ("greedy", False),
    ]


@given(st.integers(0, 500))
def test_diary_turns_are_increasing_and_unique(seed):
    client = ScriptedClient(_diary_aware(lambda t: _reply(tooling="fine")))
    agent = DirectAgent(client, diary=True, turn_log=True)
    env = new_env(5)
    snap = env.reset(random.Random(seed).choice(["default", "bad_opening", "skirmish"]), seed)
    agent.reset(seed)
    turns = []
    while not snap.done:
        d = agent.act(snap)
        turns += [e["turn"] for e in d.events if e.get("type") == "diary"]
        snap, _ = env.step(d.action)
    assert turns == sorted(set(turns))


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
