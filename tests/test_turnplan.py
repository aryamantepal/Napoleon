"""TurnPlanPolicy on the fake game with stub LLMs: plan parsing, repair and logging only.

Nothing here measures strength; that is for live Civ VI (#98).
"""

import json

from stubs import PickLegal, chat_server, legal_lines

from napoleon.agents import AGENTS, LLM_AGENTS, TurnPlanPolicy
from napoleon.agents.factory import make_agent
from napoleon.agents.turnplan import PLAN_FORMAT, parse_plan
from napoleon.cli import main
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.llm import ScriptedClient
from napoleon.recording import load_run
from napoleon.runner import run_game
from napoleon.schema import EndTurn, SetCivic, SetResearch, UnitCommand

BOGUS = {"type": "unit_command", "unit_id": 999, "command": "skip"}  # no such unit: illegal
JUNK = {"type": "teleport", "unit_id": 2}  # not an action at all


def _env(turns=20):
    return CivEnv(FakeCivGame(max_turns=turns))


def _is_plan(messages):
    return PLAN_FORMAT in messages[0]["content"]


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
