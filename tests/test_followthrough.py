"""Plan follow-through (issue #54): hand-built run files for fulfilled, expired, partial-match
and censored intents, old runs without a diary, the report columns, and properties."""

from hypothesis import given
from hypothesis import strategies as st

from napoleon.cli import main
from napoleon.diary import Intent
from napoleon.followthrough import follow_through, matches, pooled
from napoleon.metrics import compute_metrics
from napoleon.recording import RunFooter, RunHeader, StepRecord, load_run
from napoleon.schema import (
    Coord,
    EndTurn,
    MoveUnit,
    Player,
    SetCivic,
    SetProduction,
    SetResearch,
    Snapshot,
    StepResult,
    UnitCommand,
)

PLAYER = Player(id=0, civ="France")


def snap(turn):
    return Snapshot(turn=turn, max_turns=40, player=PLAYER)


def entry(turn, *intents):
    return {
        "type": "diary",
        "turn": turn,
        "entry": {
            "turn": turn,
            "tactical": "t",
            "strategic": "",
            "tooling": "",
            "planning": "p",
            "hypothesis": "",
            "intents": list(intents),
        },
    }


def write_run(path, steps, final_turn, diary=True, **config):
    """A run file written line by line: ``steps`` is a list of (turn, action, ok, events)."""
    lines = [
        RunHeader(
            backend="fake",
            scenario="default",
            seed=0,
            agent="direct",
            config={"diary": diary, **config},
        )
    ]
    last = None
    for n, (turn, action, ok, events) in enumerate(steps):
        lines.append(
            StepRecord(
                step=n,
                turn=turn,
                snapshot_hash=f"{turn:016x}",
                snapshot=snap(turn) if turn != last else None,
                action=action,
                result=StepResult(ok=ok, error=None if ok else "illegal action"),
                agent_events=list(events),
            )
        )
        last = turn
    lines.append(RunFooter(final_snapshot=snap(final_turn), steps=len(steps)))
    path.write_text("".join(m.model_dump_json() + "\n" for m in lines), encoding="utf-8")
    return load_run(path)


RESEARCH = {"type": "set_research", "target": "pottery", "by_turn": 5}


def test_fulfilled(tmp_path):
    run = write_run(
        tmp_path / "f.jsonl",
        [
            (1, EndTurn(), True, ()),
            (2, SetResearch(tech="mining"), True, (entry(1, RESEARCH),)),  # same type, other tech
            (2, EndTurn(), True, ()),
            (3, SetResearch(tech="pottery"), True, ()),
            (3, EndTurn(), True, ()),
        ],
        final_turn=20,
    )
    ft = follow_through(run)
    assert (ft.stated, ft.fulfilled, ft.expired, ft.censored) == (1, 1, 0, 0)
    assert ft.delays == (2,) and ft.on_time == 1 and ft.rate == 1.0 and ft.median_delay == 2.0


def test_expired_and_partial_match(tmp_path):
    """The agent researched something else and never pottery: expired, with a partial match.
    An illegal attempt at the right action does not count."""
    steps = [(1, EndTurn(), True, ())]
    steps.append((2, SetResearch(tech="mining"), True, (entry(1, RESEARCH),)))
    steps.append((3, SetResearch(tech="pottery"), False, ()))  # rejected by the game
    steps += [(t, EndTurn(), True, ()) for t in range(2, 14)]
    run = write_run(tmp_path / "e.jsonl", steps, final_turn=14)
    ft = follow_through(run, window=10)
    assert (ft.stated, ft.fulfilled, ft.expired, ft.partial) == (1, 0, 1, 1)
    assert ft.rate == 0.0 and ft.median_delay is None


def test_censored_when_the_game_ends_inside_the_window(tmp_path):
    run = write_run(
        tmp_path / "c.jsonl",
        [(1, EndTurn(), True, ()), (2, EndTurn(), True, (entry(1, RESEARCH),))],
        final_turn=3,
    )
    ft = follow_through(run)
    assert (ft.stated, ft.censored, ft.resolved) == (1, 1, 0) and ft.rate is None


def test_every_restatement_counts_and_one_action_fulfils_them_all(tmp_path):
    run = write_run(
        tmp_path / "r.jsonl",
        [
            (1, EndTurn(), True, ()),
            (2, EndTurn(), True, (entry(1, RESEARCH),)),
            (3, EndTurn(), True, (entry(2, RESEARCH),)),
            (4, SetResearch(tech="pottery"), True, (entry(3, RESEARCH),)),
        ],
        final_turn=30,
    )
    ft = follow_through(run)
    assert (ft.stated, ft.fulfilled) == (3, 3) and ft.delays == (3, 2, 1)


def test_targets_by_type(tmp_path):
    """Each intent type matches only its own target: unit id or destination tile for moves,
    unit id and command for unit commands, city id or item for production."""

    def i(type_, target, command=None):
        return Intent(type=type_, target=target, by_turn=9, command=command)

    here, there = Coord(q=1, r=0), Coord(q=0, r=1)
    cases = [
        (i("move_unit", 3), MoveUnit(unit_id=3, to=here), True),
        (i("move_unit", here), MoveUnit(unit_id=7, to=here), True),
        (i("move_unit", here), MoveUnit(unit_id=3, to=there), False),
        (i("unit_command", 4, "found_city"), UnitCommand(unit_id=4, command="found_city"), True),
        (i("unit_command", 4, "found_city"), UnitCommand(unit_id=4, command="skip"), False),
        (i("unit_command", 4), UnitCommand(unit_id=4, command="skip"), True),
        (i("set_production", 2), SetProduction(city_id=2, item="settler"), True),
        (i("set_production", "settler"), SetProduction(city_id=5, item="settler"), True),
        (i("set_production", "settler"), SetProduction(city_id=5, item="warrior"), False),
        (i("set_civic", "code_of_laws"), SetCivic(civic="code_of_laws"), True),
        (i("set_civic", "code_of_laws"), SetResearch(tech="code_of_laws"), False),
    ]
    for intent, action, expect in cases:
        assert matches(intent, action) is expect, (intent, action)


def test_old_runs_without_a_diary_report_none(tmp_path):
    run = write_run(tmp_path / "o.jsonl", [(1, EndTurn(), True, ())], final_turn=2, diary=False)
    assert follow_through(run) is None
    assert compute_metrics(run).followthrough is None
    assert pooled([None, None]) is None


def test_metrics_and_report_show_follow_through(tmp_path, capsys):
    run_dir = tmp_path / "sweep" / "direct"
    run_dir.mkdir(parents=True)
    write_run(
        run_dir / "default-seed0-diary.jsonl",
        [(1, EndTurn(), True, ()), (2, SetResearch(tech="pottery"), True, (entry(1, RESEARCH),))],
        final_turn=20,
    )
    write_run(
        run_dir / "default-seed0.jsonl", [(1, EndTurn(), True, ())], final_turn=20, diary=False
    )
    assert main(["metrics", str(run_dir / "default-seed0-diary.jsonl")]) == 0
    assert '"rate": 1.0' in capsys.readouterr().out
    assert main(["report", str(tmp_path / "sweep"), "--rag-k", "5"]) == 0
    csv_text = (tmp_path / "sweep" / "summary.csv").read_text()
    assert "followthrough" in csv_text.splitlines()[0]
    md = (tmp_path / "sweep" / "summary.md").read_text()
    assert "follow-through" in md and "| 1 |" in md  # the diary row's rate


intent_st = st.fixed_dictionaries(
    {
        "type": st.just("set_research"),
        "target": st.sampled_from(["pottery", "mining", "writing"]),
        "by_turn": st.integers(1, 30),
    }
)
step_st = st.tuples(
    st.sampled_from(["pottery", "mining", "writing", None]),  # research this, or end the turn
    st.booleans(),  # accepted
    st.lists(intent_st, max_size=3),  # intents stated in a diary entry on this step
    st.booleans(),  # does a new turn start here
)


def _random_run(tmp_path, spec, window):
    steps, turn = [], 1
    for tech, ok, intents, advance in spec:
        turn += advance
        action = SetResearch(tech=tech) if tech else EndTurn()
        events = (entry(turn - 1, *intents),) if intents and turn > 1 else ()
        steps.append((turn, action, ok, events))
    return write_run(tmp_path / "p.jsonl", steps, final_turn=turn + 1)


@given(st.lists(step_st, min_size=1, max_size=40), st.integers(1, 12))
def test_properties(tmp_path_factory, spec, window):
    """fulfilled <= stated; every intent ends up fulfilled, expired or censored exactly once;
    every delay is between 1 and the window; the rate is a fraction; partial matches are
    among the expired."""
    run = _random_run(tmp_path_factory.mktemp("ft"), spec, window)
    ft = follow_through(run, window)
    if ft is None:
        return
    assert ft.fulfilled <= ft.stated
    assert ft.fulfilled + ft.expired + ft.censored == ft.stated
    assert all(1 <= d <= window for d in ft.delays) and len(ft.delays) == ft.fulfilled
    assert ft.rate is None or 0.0 <= ft.rate <= 1.0
    assert ft.partial <= ft.expired and ft.on_time <= ft.fulfilled


@given(st.lists(step_st, min_size=1, max_size=40), st.integers(1, 12))
def test_rejected_actions_never_fulfil_anything(tmp_path_factory, spec, window):
    """Marking every action as rejected leaves nothing fulfilled."""
    rejected = [(tech, False, intents, adv) for tech, _, intents, adv in spec]
    run = _random_run(tmp_path_factory.mktemp("ft"), rejected, window)
    ft = follow_through(run, window)
    assert ft is None or ft.fulfilled == 0


@given(st.lists(step_st, min_size=1, max_size=40))
def test_a_longer_window_never_fulfils_less(tmp_path_factory, spec):
    run = _random_run(tmp_path_factory.mktemp("ft"), spec, 5)
    short, long = follow_through(run, 3), follow_through(run, 10)
    if short is not None:
        assert long.fulfilled >= short.fulfilled
