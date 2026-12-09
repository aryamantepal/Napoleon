"""CivBench's metrics as we compute them: RAG@K (the reflection-action gap) from the diary's typed
intents, and PMR with its companions (victory-check count and frequency, the missed-warning flag).
Hand-built run files fix the arithmetic, an independent oracle and Hypothesis check the rest."""

import csv
import json

from hypothesis import given
from hypothesis import strategies as st
from test_followthrough import entry, write_run

from napoleon.cli import build_parser, main
from napoleon.diary import Intent
from napoleon.followthrough import follow_through, matches, pooled, same_type
from napoleon.metrics import compute_metrics
from napoleon.recording import Run
from napoleon.rivalcheck import LAST_TURNS, rival_check_stats
from napoleon.schema import EndTurn, SetResearch

POTTERY = {"type": "set_research", "target": "pottery", "by_turn": 5}
MINING = {"type": "set_research", "target": "mining", "by_turn": 5}
WRITING = {"type": "set_research", "target": "writing", "by_turn": 5}
CIVIC = {"type": "set_civic", "target": "code_of_laws", "by_turn": 5}


def research(turn, tech, *events):
    return (turn, SetResearch(tech=tech), True, events)


def end(turn, *events):
    return (turn, EndTurn(), True, events)


# RAG@K ---------------------------------------------------------------------------------------


def test_rag_is_y_plus_half_p_over_judged(tmp_path):
    """Three commitments: pottery is researched (Y), mining is not but another tech is (P), and
    the civic is never touched (N). RAG@10 = (1 + 0.5) / 3."""
    steps = [
        end(1),
        research(2, "pottery", entry(1, POTTERY, MINING, CIVIC)),
        *[end(t) for t in range(3, 14)],
    ]
    run = write_run(tmp_path / "a.jsonl", steps, final_turn=40)
    ft = follow_through(run, 10)
    assert (ft.fulfilled, ft.partial, ft.expired, ft.censored) == (1, 1, 2, 0)
    assert ft.rag == (1 + 0.5 * 1) / 3 == 0.5
    assert ft.summary()["rag_at_k"] == 0.5 and ft.summary()["rag_k"] == 10


def test_rag_counts_a_commitment_with_no_matching_type_as_not_executed(tmp_path):
    steps = [end(1), end(2, entry(1, POTTERY)), *[end(t) for t in range(3, 14)]]
    ft = follow_through(write_run(tmp_path / "n.jsonl", steps, final_turn=40), 10)
    assert (ft.fulfilled, ft.partial, ft.expired) == (0, 0, 1) and ft.rag == 0.0


def test_censored_commitments_are_left_out_of_the_denominator(tmp_path):
    """Pottery was done; mining was stated too and the game ended inside its window."""
    steps = [end(1), research(2, "pottery", entry(1, POTTERY, MINING)), end(2)]
    ft = follow_through(write_run(tmp_path / "c.jsonl", steps, final_turn=4), 10)
    assert (ft.stated, ft.fulfilled, ft.censored, ft.resolved) == (2, 1, 1, 1)
    assert ft.rag == 1.0


def test_rag_at_5_10_and_20_differ_by_how_long_the_agent_takes(tmp_path):
    """Pottery is researched 4, 8 and 15 turns after being planned in three entries, so a
    bigger K credits more of them."""
    steps = [end(1), end(2, entry(1, POTTERY))]
    steps += [end(t) for t in range(3, 5)] + [research(5, "pottery")]  # 4 after turn 1
    steps += [end(5, entry(5, MINING))] + [end(t) for t in range(6, 13)]
    steps += [research(13, "mining")]  # 8 after turn 5
    steps += [end(13, entry(13, WRITING))] + [end(t) for t in range(14, 28)]
    steps += [research(28, "writing")]  # 15 after turn 13
    run = write_run(tmp_path / "k.jsonl", steps, final_turn=60)
    assert [follow_through(run, k).fulfilled for k in (5, 10, 20)] == [1, 2, 3]
    rags = [follow_through(run, k).rag for k in (5, 10, 20)]
    assert rags == [1 / 3, 2 / 3, 1.0]
    assert [compute_metrics(run, k).followthrough.window for k in (5, 10, 20)] == [5, 10, 20]


def test_a_plan_restated_every_turn_does_not_score_lower_with_a_longer_k(tmp_path):
    """Regression: when a restatement was merged into the open intent, K=10 scored 0 and K=5
    scored 0.5 here, since the merged intent had expired by the turn pottery was researched."""
    steps = [end(1)] + [end(t, entry(t - 1, POTTERY)) for t in range(2, 9)]
    steps += [research(12, "pottery")]
    run = write_run(tmp_path / "s.jsonl", steps, final_turn=60)
    rag5, rag10 = follow_through(run, 5).rag, follow_through(run, 10).rag
    assert rag5 is not None and rag10 is not None and rag10 >= rag5


def test_old_runs_without_intents_have_no_rag_not_zero(tmp_path):
    no_diary = write_run(tmp_path / "o.jsonl", [end(1)], final_turn=3, diary=False)
    assert follow_through(no_diary) is None
    assert compute_metrics(no_diary).followthrough is None
    only_text = write_run(tmp_path / "t.jsonl", [end(1), end(2, entry(1))], final_turn=40)
    ft = follow_through(only_text)
    assert ft.stated == 0 and ft.rag is None and ft.summary()["rag_at_k"] is None
    assert pooled([None, None]) is None


def test_rag_k_is_one_knob_with_the_old_name_as_an_alias():
    parse = build_parser().parse_args
    assert parse(["metrics", "x.jsonl"]).rag_k == 10
    assert parse(["metrics", "x.jsonl", "--rag-k", "5"]).rag_k == 5
    assert parse(["metrics", "x.jsonl", "--followthrough-window", "20"]).rag_k == 20
    assert parse(["report", "d", "--rag-k", "5"]).rag_k == 5
    assert parse(["report", "d", "--followthrough-window", "5"]).rag_k == 5
    assert parse(["sweep", "--agents", "greedy", "--rag-k", "20"]).rag_k == 20


def test_metrics_report_and_sweep_files_carry_rag_and_k(tmp_path, capsys):
    steps = [end(1), research(2, "pottery", entry(1, POTTERY, CIVIC)), *[end(2)] * 2]
    steps += [end(t) for t in range(3, 14)]
    run_dir = tmp_path / "sweep"
    run_dir.mkdir()
    write_run(run_dir / "default-seed0-diary.jsonl", steps, final_turn=40)
    write_run(run_dir / "default-seed1.jsonl", [end(1)], final_turn=3, diary=False)

    assert main(["metrics", str(run_dir / "default-seed0-diary.jsonl"), "--rag-k", "20"]) == 0
    out = json.loads(capsys.readouterr().out)["followthrough"]
    assert out["rag_at_k"] == 0.5 and out["rag_k"] == 20 and out["rate"] == 0.5

    assert main(["report", str(run_dir), "--rag-k", "20"]) == 0
    assert "RAG@20" in capsys.readouterr().out
    summary = list(csv.DictReader((run_dir / "summary.csv").open()))
    by_diary = {r["diary"]: r for r in summary}
    assert by_diary["True"]["rag_at_k"] == "0.5" and by_diary["True"]["rag_k"] == "20"
    assert by_diary["False"]["rag_at_k"] == "" and by_diary["False"]["rag_k"] == ""
    runs = list(csv.DictReader((run_dir / "runs.csv").open()))
    assert {r["rag_at_k"] for r in runs} == {"0.5", ""}


# the oracle and the properties ------------------------------------------------------------

intent_st = st.fixed_dictionaries(
    {
        "type": st.just("set_research"),
        "target": st.sampled_from(["pottery", "mining", "writing"]),
        "by_turn": st.integers(1, 30),
    }
)
step_st = st.tuples(
    st.sampled_from(["pottery", "mining", "writing", None]),
    st.booleans(),
    st.lists(intent_st, max_size=3),
    st.booleans(),
)


def _run(tmp_path, spec, tail):
    """A run from ``spec``; the game ends ``tail`` turns after the last step."""
    steps, turn = [], 1
    for tech, ok, intents, advance in spec:
        turn += advance
        action = SetResearch(tech=tech) if tech else EndTurn()
        events = (entry(turn - 1, *intents),) if intents and turn > 1 else ()
        steps.append((turn, action, ok, events))
    return write_run(tmp_path / "p.jsonl", steps, final_turn=turn + tail)


def _oracle(run: Run, k: int) -> tuple[int, int, int]:
    """(Y, P, judged) straight from the definition, one commitment per statement: look at the
    accepted actions from the entry's step on, in the k turns after the entry's turn."""
    last = run.footer.final_snapshot.turn
    y = p = judged = 0
    for idx, s in enumerate(run.steps):
        for event in s.agent_events:
            for intent in event["entry"]["intents"]:
                i, t = Intent.model_validate(intent), event["entry"]["turn"]
                acts = [
                    a.action
                    for a in run.steps[idx:]
                    if a.turn <= t + k and a.action is not None and a.result.ok
                ]
                if any(matches(i, a) for a in acts):
                    y += 1
                    judged += 1
                elif last > t + k:
                    p += any(same_type(i, a) for a in acts)
                    judged += 1
    return y, p, judged


@given(st.lists(step_st, min_size=1, max_size=40), st.integers(1, 20), st.integers(0, 30))
def test_rag_properties(tmp_path_factory, spec, k, tail):
    """0 <= RAG <= 1; RAG >= the fulfilled rate; RAG == (Y + 0.5 P) / judged exactly, and agrees
    with an oracle that reads the definition off the run file."""
    run = _run(tmp_path_factory.mktemp("rag"), spec, tail)
    ft = follow_through(run, k)
    if ft is None:
        return
    y, p, judged = _oracle(run, k)
    assert (ft.fulfilled, ft.partial, ft.resolved) == (y, p, judged)
    if ft.rag is None:
        assert judged == 0
        return
    assert 0.0 <= ft.rag <= 1.0
    assert ft.rate is not None and ft.rag >= ft.rate
    assert ft.rag == (ft.fulfilled + 0.5 * ft.partial) / ft.resolved
    assert ft.rag == (y + 0.5 * p) / judged


@given(
    st.lists(step_st, min_size=1, max_size=40),
    st.integers(1, 20),
    st.integers(1, 20),
)
def test_rag_never_falls_as_k_grows(tmp_path_factory, spec, k1, k2):
    """For K1 <= K2, RAG@K1 <= RAG@K2, on games that run past every window. (A window that
    outlasts the game is censored and leaves the denominator, so near the end of a game a larger
    K can drop a half-credited commitment and lower the mean; with the game over the same
    commitments are judged at every K.)"""
    k1, k2 = sorted((k1, k2))
    run = _run(tmp_path_factory.mktemp("mono"), spec, tail=25)
    short, long = follow_through(run, k1), follow_through(run, k2)
    if short is None:
        return
    assert short.censored == long.censored == 0 and short.stated == long.stated
    if short.rag is not None and long.rag is not None:
        assert short.rag <= long.rag + 1e-12
    assert short.fulfilled <= long.fulfilled


@given(st.lists(step_st, min_size=1, max_size=30), st.lists(st.integers(1, 20), min_size=1))
def test_pooled_rag_is_the_ratio_of_the_sums(tmp_path_factory, spec, ks):
    run = _run(tmp_path_factory.mktemp("pool"), spec, tail=25)
    parts = [follow_through(run, 10)] * len(ks)
    pool = pooled(parts)
    if pool is None or pool.rag is None:
        return
    one = parts[0]
    assert abs(pool.rag - one.rag) < 1e-12 and pool.stated == len(ks) * one.stated


# PMR and its companions ----------------------------------------------------------------------


def check_event(turn, prompted=False, named="us", actual="us"):
    return {
        "type": "board_check",
        "turn": turn,
        "prompted": prompted,
        "check": {"threat_level": "low", "leader": "France", "note": ""},
        "named": named,
        "actual": actual,
    }


def monitored(tmp_path, steps, final_turn, **config):
    return write_run(tmp_path / "m.jsonl", steps, final_turn=final_turn, diary=False, **config)


def test_pmr_counts_checks_over_non_infrastructure_decisions(tmp_path):
    """Two checks and eight decisions that are not end_turn (one rejected): the end_turns are
    infrastructure and left out. PMR = 2 / (8 + 2)."""
    steps = [end(t) for t in range(1, 5)]
    steps += [research(t, "pottery") for t in range(5, 12)]
    steps += [(12, SetResearch(tech="mining"), False, ())]
    steps[2] = end(3, check_event(3))
    steps[6] = research(7, "pottery", check_event(7, prompted=True))
    run = monitored(tmp_path, steps, 30, board_check=True)
    s = rival_check_stats(run)
    assert (s.checks, s.actions) == (2, 8)
    assert s.pmr == 2 / 10 and s.summary()["pmr"] == 0.2
    assert s.every is None and s.requested == 0 and s.compliance is None


def test_victory_check_count_and_frequency(tmp_path):
    steps = [end(t, *([check_event(t)] if t in (3, 9) else [])) for t in range(1, 21)]
    run = monitored(tmp_path, steps, 21, board_check=True)
    s = rival_check_stats(run)
    assert s.victory_check_freq == 2 / 20 == s.checks / s.turns_played
    assert s.summary()["victory_check_count"] == 2


def test_queried_last_20_is_the_missed_warning_flag(tmp_path):
    def flag(check_turn, final):
        steps = [end(t, *([check_event(t)] if t == check_turn else [])) for t in range(1, final)]
        return rival_check_stats(monitored(tmp_path, steps, final, board_check=True))

    assert LAST_TURNS == 20
    assert flag(check_turn=50, final=70).queried_last_20 is False  # 20 turns before the end: out
    assert flag(check_turn=51, final=70).queried_last_20 is True  # inside the last 20
    assert flag(check_turn=69, final=70).queried_last_20 is True
    assert flag(check_turn=None, final=70).queried_last_20 is False


def test_a_run_with_neither_option_has_no_pmr_not_zero(tmp_path):
    run = monitored(tmp_path, [end(1), research(2, "pottery")], 5)
    assert rival_check_stats(run) is None and compute_metrics(run).rival_check is None


def test_prompted_runs_keep_requested_done_judged_correct_and_accuracy(tmp_path):
    steps = [end(t) for t in range(1, 21)]
    steps[4] = end(5, check_event(5, prompted=True, named="us", actual="us"))
    steps[9] = end(10, check_event(10, prompted=True, named="rival", actual="us"))
    steps[11] = end(12, check_event(12, named="us", actual="tie"))  # unprompted, not judged
    run = monitored(tmp_path, steps, 21, rival_check=5)
    s = rival_check_stats(run)
    assert (s.every, s.requested, s.done, s.judged, s.correct) == (5, 4, 2, 2, 1)
    assert s.compliance == 0.5 and s.accuracy == 0.5 and s.checks == 3


@given(
    st.lists(st.tuples(st.booleans(), st.booleans(), st.booleans()), min_size=1, max_size=40),
    st.integers(0, 30),
)
def test_pmr_properties(tmp_path_factory, spec, tail):
    """0 <= PMR <= 1 and PMR == checks / (decisions + checks); frequency == checks / turns."""
    steps, turn = [], 1
    for advance, is_action, has_check in spec:
        turn += advance
        steps.append(
            (
                turn,
                SetResearch(tech="pottery") if is_action else EndTurn(),
                True,
                (check_event(turn),) if has_check else (),
            )
        )
    run = monitored(tmp_path_factory.mktemp("pmr"), steps, turn + tail, board_check=True)
    s = rival_check_stats(run)
    checks = sum(c for *_, c in spec)
    decisions = sum(a for _, a, _ in spec)
    assert s.checks == checks and s.actions == decisions
    if checks + decisions:
        assert s.pmr == checks / (checks + decisions) and 0.0 <= s.pmr <= 1.0
    else:
        assert s.pmr is None
    assert s.victory_check_freq is None or s.victory_check_freq == checks / s.turns_played
    assert s.queried_last_20 == any(
        has and turn_of > run.footer.final_snapshot.turn - LAST_TURNS
        for turn_of, (_, _, has) in zip(_turns(spec), spec, strict=True)
    )


def _turns(spec):
    turn, out = 1, []
    for advance, _, _ in spec:
        turn += advance
        out.append(turn)
    return out


def test_sweep_files_carry_pmr_and_its_companions(tmp_path, capsys):
    run_dir = tmp_path / "sweep"
    run_dir.mkdir()
    steps = [end(t, *([check_event(t)] if t == 4 else [])) for t in range(1, 11)]
    steps += [research(t, "pottery") for t in range(1, 11)]
    steps.sort(key=lambda s: s[0])
    write_run(run_dir / "default-seed0-boardcheck.jsonl", steps, final_turn=11, diary=False,
              board_check=True)  # fmt: skip
    write_run(run_dir / "default-seed1.jsonl", [end(1)], final_turn=3, diary=False)
    assert main(["report", str(run_dir)]) == 0
    assert "PMR" in capsys.readouterr().out
    by_board = {r["board_check"]: r for r in csv.DictReader((run_dir / "summary.csv").open())}
    on = by_board["True"]
    assert on["pmr"] == str(round(1 / 11, 4)) and on["victory_checks_per_game"] == "1.0"
    assert on["victory_check_freq"] == str(round(1 / 10, 4)) and on["queried_last_20"] == "1.0"
    assert by_board["False"]["pmr"] == ""
    runs = {r["board_check"]: r for r in csv.DictReader((run_dir / "runs.csv").open())}
    assert runs["True"]["victory_check_count"] == "1" and runs["True"]["queried_last_20"] == "True"
    assert runs["False"]["pmr"] == ""
