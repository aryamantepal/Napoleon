"""TurnPlanPolicy on the fake game with stub LLMs: plan parsing, repair and logging only.

Nothing here measures strength; that is for live Civ VI (#98).
"""

import json

import pytest
from stubs import PickLegal, chat_server, legal_lines

from napoleon.agents import AGENTS, LLM_AGENTS, TurnPlanPolicy
from napoleon.agents.factory import make_agent
from napoleon.agents.turnplan import PLAN_FORMAT, parse_plan
from napoleon.cli import main
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.lessons.export import export
from napoleon.llm import ScriptedClient
from napoleon.recording import load_run
from napoleon.runner import run_game
from napoleon.schema import EndTurn, SetCivic, SetResearch, UnitCommand

BOGUS = {"type": "unit_command", "unit_id": 999, "command": "skip"}  # no such unit: illegal
JUNK = {"type": "teleport", "unit_id": 2}  # not an action at all


def _env(turns=20):
    return CivEnv(FakeCivGame(max_turns=turns))


def _is_plan(messages):
    return "Plan your whole turn" in messages[0]["content"]


def blocker_orders(messages):
    """One order per unit, city, tree and policy slot, read off the legal actions."""
    orders, seen = [], set()
    for line in legal_lines(messages):
        a = json.loads(line)
        if a["type"] == "unit_command" and a["command"] == "skip":
            key = ("u", a["unit_id"])
        elif a["type"] in ("set_research", "set_civic", "set_government"):
            key = (a["type"],)
        elif a["type"] == "set_production" and "at" not in a:
            key = ("c", a["city_id"])
        elif a["type"] == "set_policy":
            key = ("p", a["slot"])
        else:
            continue
        if key not in seen:
            seen.add(key)
            orders.append(a)
    return orders


class Planner:
    """Plans every blocker's order, with one illegal and one malformed order in front.
    Repairs like ``PickLegal``. Counts the calls of each kind."""

    def __init__(self):
        self.repair = PickLegal()
        self.plans = self.repairs = 0

    def __call__(self, messages):
        if _is_plan(messages):
            self.plans += 1
            return json.dumps(
                {"goal": "clear blockers", "orders": [BOGUS, JUNK] + blocker_orders(messages)}
            )
        self.repairs += 1
        return self.repair(messages)


def test_registered_and_built_by_the_factory():
    assert AGENTS["turnplan"] is TurnPlanPolicy and "turnplan" in LLM_AGENTS
    agent = make_agent("turnplan", ScriptedClient("{}"), max_repairs=3, shots=2)
    assert agent.name == "turnplan" and agent.max_repairs == 3


def test_parse_plan_keeps_unparsed_orders_for_repair():
    plan = parse_plan(
        '<think>hm</think>{"goal": "grow", "orders": [{"type": "end_turn"}, {"type": "x"}, 7]}'
    )
    assert plan.goal == "grow" and plan.orders == [EndTurn(), {"type": "x"}, "7"]
    assert parse_plan('{"goal": "no orders"}') is None
    assert parse_plan("no json") is None
    assert parse_plan('{"orders": []}').goal == ""


def test_legal_plan_plays_in_order_with_one_call_and_no_repair():
    snap = _env().reset(seed=0)
    orders = [
        SetResearch(tech="mining"),
        SetCivic(civic="code_of_laws"),
        UnitCommand(unit_id=3, command="fortify"),
    ]
    plan = {"goal": "g", "orders": [o.model_dump(mode="json", exclude_none=True) for o in orders]}
    client = ScriptedClient([json.dumps(plan)])
    agent = TurnPlanPolicy(client)
    played = [agent.act(snap) for _ in orders]
    assert [d.action for d in played] == orders and len(client.calls) == 1
    assert played[0].usage.calls == 1 and played[1].usage is None
    first = played[0].events[0]
    assert first["type"] == "turn_plan" and first["goal"] == "g" and len(first["orders"]) == 3


def test_only_illegal_orders_are_repaired():
    snap = _env().reset(seed=0)
    good = SetResearch(tech="mining")
    plan = {"goal": "g", "orders": [BOGUS, good.model_dump(mode="json")]}
    fix = (
        '{"reasoning": "fix", "action": {"type": "unit_command", "unit_id": 3, "command": "skip"}}'
    )
    client = ScriptedClient([json.dumps(plan), fix])
    agent = TurnPlanPolicy(client)
    d1, d2 = agent.act(snap), agent.act(snap)
    assert d1.action == UnitCommand(unit_id=3, command="skip") and d1.reasoning == "[repair] fix"
    assert d2.action == good and len(client.calls) == 2  # the legal order needed no call
    repair = next(e for e in d1.events if e["type"] == "plan_repair")
    assert repair["order"] == json.dumps(BOGUS, separators=(",", ":")) and repair["legal"]
    assert "999" in client.calls[1][-1]["content"]  # the repair prompt names the bad order


def test_repair_can_drop_an_order():
    snap = _env().reset(seed=0)
    plan = {"goal": "g", "orders": [BOGUS, {"type": "set_research", "tech": "mining"}]}
    client = ScriptedClient([json.dumps(plan), '{"reasoning": "drop", "action": null}'])
    agent = TurnPlanPolicy(client)
    assert agent.act(snap).action == SetResearch(tech="mining")
    assert agent._stats.dropped == 1 and agent._stats.repaired == 0


def test_unusable_plan_is_retried():
    snap = _env().reset(seed=0)
    plan = '{"goal": "g", "orders": [{"type": "set_research", "tech": "mining"}]}'
    client = ScriptedClient(["no plan here", plan])
    d = TurnPlanPolicy(client, max_retries=1).act(snap)
    assert d.action == SetResearch(tech="mining") and d.usage.calls == 2


def test_full_loop_logs_plans_repairs_and_turn_totals(tmp_path):
    planner = Planner()
    out = tmp_path / "tp.jsonl"
    m = run_game(_env(8), TurnPlanPolicy(ScriptedClient(planner)), out, backend="fake")
    run = load_run(out)
    assert run.footer.reason == "done" and run.footer.final_snapshot.turn >= 8
    events = [e for s in run.steps for e in s.agent_events]
    plans = [e for e in events if e["type"] == "turn_plan"]
    totals = {e["turn"]: e for e in events if e["type"] == "turn_plan_turn"}
    repairs = [e for e in events if e["type"] == "plan_repair"]
    turns = sorted({s.turn for s in run.steps})
    assert [p["turn"] for p in plans] == turns and planner.plans == len(turns)
    assert set(totals) == set(turns)
    # The two bad orders at the front of every plan are illegal; each LLM call after the
    # plan is one repair, logged as a plan_repair event.
    for t in turns:
        here = [r for r in repairs if r["turn"] == t]
        assert totals[t]["illegal"] >= 2
        assert totals[t]["calls"] == 1 + len(here)
    assert len(repairs) == planner.repairs
    # LLM use is far below one call per action, and the recorded usage adds up.
    assert m.llm_calls == planner.plans + planner.repairs < len(run.steps)
    assert sum(t["calls"] for t in totals.values()) == m.llm_calls


def test_spent_repair_budget_falls_back_to_greedy(tmp_path):
    out = tmp_path / "fb.jsonl"
    client = ScriptedClient(
        lambda msgs: '{"goal": "nothing", "orders": []}' if _is_plan(msgs) else "junk"
    )
    run_game(_env(5), TurnPlanPolicy(client, max_repairs=1), out, backend="fake")
    run = load_run(out)
    assert run.footer.reason == "done"
    totals = [e for s in run.steps for e in s.agent_events if e["type"] == "turn_plan_turn"]
    # One plan a turn, and at most one repair (turn 1 has blockers; later turns may not).
    assert totals[0]["turn"] == 1 and totals[0]["calls"] == 2
    assert all(t["calls"] <= 2 for t in totals)
    # Ending the turn is not a planned order: an empty plan has nothing illegal in it.
    assert all(t["orders"] == t["illegal"] == 0 for t in totals)
    assert any(t["fallback"] for t in totals)
    assert any((s.reasoning or "").startswith("[greedy fallback]") for s in run.steps)


def test_cli_runs_turnplan(tmp_path):
    out = tmp_path / "cli.jsonl"
    with chat_server(Planner()) as (url, seen):
        code = main(
            [
                "run",
                "--agent",
                "turnplan",
                "--turns",
                "4",
                "--max-repairs",
                "4",
                "--base-url",
                url,
                "--model",
                "stub",
                "--out",
                str(out),
            ]
        )
    assert code == 0 and seen
    run = load_run(out)
    assert run.header.agent == "turnplan" and run.header.config["max_repairs"] == 4


# --candidates K: K plans in one call, the best-scoring one is played ------------------------

TURN_KEYS = {
    "type", "turn", "calls", "input_tokens", "output_tokens", "cost_usd", "orders", "played",
    "illegal", "repaired", "dropped", "fallback", "rejected", "errors",
}  # fmt: skip


class Candidates(Planner):
    """Answers a K-plan prompt with a bad plan, a complete one and a thin one; else as Planner."""

    def __init__(self, extra=()):
        super().__init__()
        self.extra = list(extra)
        self.max_tokens = []

    def __call__(self, messages):
        if not _is_plan(messages):
            return super().__call__(messages)
        self.plans += 1
        full = blocker_orders(messages)
        plans = [
            {"goal": "bad", "orders": [BOGUS, JUNK]},
            {"goal": "complete", "orders": full},
            {"goal": "thin", "orders": full[:1]},
            *self.extra,
        ]
        return json.dumps({"plans": plans})


def _agent_events(path):
    run = load_run(path)
    return run, [e for s in run.steps for e in s.agent_events]


def test_one_candidate_is_the_old_behaviour(tmp_path):
    out = tmp_path / "k1.jsonl"
    client = ScriptedClient(Planner())
    run_game(_env(6), TurnPlanPolicy(client), out, backend="fake")
    run, events = _agent_events(out)
    system = next(c[0]["content"] for c in client.calls if PLAN_FORMAT in c[0]["content"])
    assert "different ways" not in system and '"plans"' not in system
    assert not [e for e in events if e["type"] == "turn_plan_candidates"]
    totals = [e for e in events if e["type"] == "turn_plan_turn"]
    assert totals and all(set(t) == TURN_KEYS for t in totals)
    assert "candidates" not in run.header.config
    # An explicit candidates=1 is the same agent.
    other = ScriptedClient(Planner())
    run_game(_env(6), TurnPlanPolicy(other, candidates=1), tmp_path / "o.jsonl", backend="fake")
    assert other.calls == client.calls


def test_best_scoring_candidate_is_played_and_logged(tmp_path):
    out = tmp_path / "k3.jsonl"
    planner = Candidates()
    run_game(_env(6), TurnPlanPolicy(ScriptedClient(planner), candidates=3), out, backend="fake")
    run, events = _agent_events(out)
    cands = [e for e in events if e["type"] == "turn_plan_candidates"]
    plans = [e for e in events if e["type"] == "turn_plan"]
    assert cands and len(cands) == len(plans) == planner.plans
    for c, p in zip(cands, plans, strict=True):
        assert [x["goal"] for x in c["candidates"]] == ["bad", "complete", "thin"]
        assert [x["orders"] for x in c["candidates"]][0] == 2
        scores = [x["score"] for x in c["candidates"]]
        assert c["chosen"] == scores.index(max(scores)) == 1 and c["malformed"] == 0
        assert scores[0] < scores[1]
        assert p["goal"] == "complete" and p["turn"] == c["turn"]
    assert run.header.config["candidates"] == 3
    assert run.footer.reason == "done"


def test_prompt_asks_for_k_plans_and_budgets_k_times_the_tokens():
    snap = _env().reset(seed=0)
    seen = []

    class Spy(ScriptedClient):
        def complete(self, messages, *, max_tokens=1024):
            seen.append(max_tokens)
            return super().complete(messages, max_tokens=max_tokens)

    agent = TurnPlanPolicy(
        Spy('{"plans": [{"goal": "g", "orders": [{"type": "set_research", "tech": "mining"}]}]}'),
        candidates=3,
        max_tokens=1000,
    )
    assert agent.act(snap).action == SetResearch(tech="mining")
    system = agent.plan_messages(snap)[0]["content"]
    assert "in 3 different ways" in system and '{"plans": [{"goal"' in system
    assert PLAN_FORMAT not in system and seen == [3000]
    assert (
        "different ways"
        not in TurnPlanPolicy(ScriptedClient("{}")).plan_messages(snap)[0]["content"]
    )


def test_malformed_candidates_are_dropped_and_counted():
    snap = _env().reset(seed=0)
    good = {"goal": "ok", "orders": [{"type": "set_research", "tech": "mining"}]}
    reply = {"plans": ["junk", 7, {"goal": "no orders list"}, {"orders": "nope"}, good]}
    agent = TurnPlanPolicy(ScriptedClient(json.dumps(reply)), candidates=3)
    d = agent.act(snap)
    assert d.action == SetResearch(tech="mining") and d.usage.calls == 1
    cand = next(e for e in d.events if e["type"] == "turn_plan_candidates")
    assert [c["goal"] for c in cand["candidates"]] == ["ok"] and cand["malformed"] == 4
    assert cand["chosen"] == 0
    assert agent._stats.event()["candidates"] == 1 and agent._stats.event()["malformed"] == 4


def test_no_usable_candidate_retries_then_repairs():
    snap = _env().reset(seed=0)
    client = ScriptedClient(['{"plans": ["x"]}', "no json", '{"plans": []}'])
    agent = TurnPlanPolicy(client, candidates=2, max_retries=2)
    d = agent.act(snap)  # no plan: the turn is played through repair (here: junk replies)
    assert len(client.calls) >= 3 and agent.plan.orders == []
    assert (
        "rejected" in client.calls[1][-1]["content"] and '"plans"' in client.calls[1][-1]["content"]
    )
    assert not [e for e in d.events if e["type"] == "turn_plan_candidates"]


def test_single_plan_reply_counts_as_one_candidate():
    snap = _env().reset(seed=0)
    one = '{"goal": "g", "orders": [{"type": "set_research", "tech": "mining"}]}'
    d = TurnPlanPolicy(ScriptedClient(one), candidates=4).act(snap)
    cand = next(e for e in d.events if e["type"] == "turn_plan_candidates")
    assert len(cand["candidates"]) == 1 and d.action == SetResearch(tech="mining")


def test_extra_candidates_are_ignored_and_ties_go_to_the_first():
    snap = _env().reset(seed=0)
    plan = lambda goal: {"goal": goal, "orders": [{"type": "set_research", "tech": "mining"}]}  # noqa: E731
    reply = json.dumps({"plans": [plan("a"), plan("b"), plan("c")]})
    agent = TurnPlanPolicy(ScriptedClient(reply), candidates=2)
    d = agent.act(snap)
    cand = next(e for e in d.events if e["type"] == "turn_plan_candidates")
    assert [c["goal"] for c in cand["candidates"]] == ["a", "b"]
    assert cand["chosen"] == 0 and agent.plan.goal == "a"


def test_custom_scorer_is_used():
    snap = _env().reset(seed=0)
    reply = json.dumps(
        {"plans": [{"goal": "short", "orders": []}, {"goal": "long", "orders": [{"x": 1}] * 3}]}
    )
    agent = TurnPlanPolicy(
        ScriptedClient(reply), candidates=2, scorer=lambda snap, orders: float(len(orders))
    )
    agent.act(snap)
    assert agent.plan.goal == "long"


def test_candidates_must_be_positive():
    with pytest.raises(ValueError, match="candidates"):
        TurnPlanPolicy(ScriptedClient("{}"), candidates=0)


def test_cost_per_turn_is_one_call_whatever_k(tmp_path):
    """K plans are one call: calls per turn stay at 1 plus repairs, and only output grows."""
    calls = {}
    for k in (1, 3):
        out = tmp_path / f"k{k}.jsonl"
        planner = Candidates() if k > 1 else Planner()
        run_game(
            _env(6), TurnPlanPolicy(ScriptedClient(planner), candidates=k), out, backend="fake"
        )
        run, events = _agent_events(out)
        totals = [e for e in events if e["type"] == "turn_plan_turn"]
        repairs = [e for e in events if e["type"] == "plan_repair"]
        assert sum(t["calls"] for t in totals) == planner.plans + len(repairs)
        assert totals[0]["candidates"] == 3 if k > 1 else "candidates" not in totals[0]
        calls[k] = planner.plans
    assert calls[1] == calls[3]  # one plan call a turn either way


def test_candidate_run_replays_exports_and_reports_metrics(tmp_path, capsys):
    out = tmp_path / "k3.jsonl"
    run_game(
        _env(6), TurnPlanPolicy(ScriptedClient(Candidates()), candidates=3), out, backend="fake"
    )
    assert main(["replay", str(out)]) == 0
    assert main(["metrics", str(out)]) == 0
    sft = tmp_path / "sft.jsonl"
    info = export([out], sft, "sft")
    rows = [json.loads(line) for line in sft.read_text().splitlines()]
    assert info and rows
    # The prompt is the one-plan prompt, paired with the plan that was chosen.
    system = rows[0]["messages"][0]["content"]
    assert PLAN_FORMAT in system and "different ways" not in system
    assert json.loads(rows[0]["messages"][-1]["content"])["goal"] == "complete"


def test_cli_candidates_flag(tmp_path):
    out = tmp_path / "cli3.jsonl"
    planner = Candidates()
    with chat_server(planner) as (url, seen):
        code = main(
            ["run", "--agent", "turnplan", "--turns", "3", "--candidates", "3"]
            + ["--max-tokens", "500", "--base-url", url, "--model", "stub", "--out", str(out)]
        )
    assert code == 0 and seen
    plan_calls = [r for r in seen if "different ways" in r["messages"][0]["content"]]
    assert plan_calls and all(r["max_tokens"] == 1500 for r in plan_calls)
    run, events = _agent_events(out)
    assert run.header.config["candidates"] == 3
    assert any(e["type"] == "turn_plan_candidates" for e in events)
    assert main(["run", "--agent", "turnplan", "--turns", "1", "--candidates", "0"]) != 0
