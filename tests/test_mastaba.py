import json
import re

import pytest
from stubs import chat_server

from napoleon.agents import AGENTS, LLM_AGENTS, GreedyAgent, MastabaAgent
from napoleon.agents.factory import make_agent
from napoleon.agents.greedy import UNIT_ITEMS
from napoleon.agents.mastaba import Choice, Plan, parse_choices, parse_plan
from napoleon.cli import main
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.llm import LLMError, ScriptedClient
from napoleon.metrics import compute_metrics
from napoleon.recording import load_run
from napoleon.runner import run_game
from napoleon.schema import Coord, EndTurn, MoveUnit, SetProduction, SetResearch, UnitCommand

# A plan with no targets keeps greedy's own research and civic order.
EMPTY_PLAN = {"goal": "science", "expand": 6, "research": [], "civics": [], "build": []}


def is_advisor(messages: list[dict]) -> bool:
    return "strategic advisor" in messages[0]["content"]


def keys_of(messages: list[dict]) -> list[str]:
    text = messages[-1]["content"]
    return text.rsplit("Answer every key: ", 1)[1].rstrip(".").split(", ")


class Stub:
    """A stand-in model: the advisor writes ``plan``; workers answer ``pick(key, prompt)``."""

    def __init__(self, plan=EMPTY_PLAN, pick=lambda key, prompt: 0) -> None:
        self.plan = plan
        self.pick = pick

    def __call__(self, messages: list[dict]) -> str:
        if is_advisor(messages):
            return json.dumps(self.plan)
        prompt = messages[-1]["content"]
        return json.dumps({"choices": {k: self.pick(k, prompt) for k in keys_of(messages)}})


def play(tmp_path, agent, name: str, turns: int = 25, seed: int = 0):
    path = tmp_path / f"{name}.jsonl"
    run_game(CivEnv(FakeCivGame(max_turns=turns)), agent, path, backend="fake", seed=seed)
    return load_run(path)


def actions(run) -> list:
    return [s.action for s in run.steps]


def events(run, kind: str) -> list[dict]:
    return [e for s in run.steps for e in s.agent_events if e["type"] == kind]


# Registration ----------------------------------------------------------------------------


def test_registered_and_built_by_name():
    assert AGENTS["mastaba"] is MastabaAgent and "mastaba" in LLM_AGENTS
    client = ScriptedClient(Stub())
    agent = make_agent("mastaba", client, advisor_every=3, turn_tokens=4000, shots=2, batch=False)
    assert agent.advisor_every == 3 and agent.turn_tokens == 4000 and agent.batch is False
    assert MastabaAgent().name == "mastaba"  # no client needed until the first call
    with pytest.raises(ValueError):
        MastabaAgent(client, advisor_every=0)


def test_cli_runs_mastaba_against_an_openai_compatible_server(tmp_path, capsys):
    out = tmp_path / "cli.jsonl"
    with chat_server(Stub()) as (url, seen):
        code = main(
            [
                "run",
                "--agent",
                "mastaba",
                "--turns",
                "4",
                "--out",
                str(out),
                "--base-url",
                url,
                "--advisor-every",
                "2",
                "--turn-tokens",
                "6000",
                "--no-batch",
            ]
        )
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["turns_played"] == 4 and summary["failed_steps"] == 0
    assert summary["llm_calls"] == len(seen) > 0
    config = load_run(out).header.config
    assert config["advisor_every"] == 2 and config["turn_tokens"] == 6000
    assert config["batch"] is False


# Reading the advisor's plan --------------------------------------------------------------


def test_parse_plan_reads_every_field_and_normalises_names():
    text = json.dumps(
        {
            "goal": "Culture",
            "expand": "8",
            "priorities": ["defend", "expand"],
            "research": ["Bronze Working", "mining", "mining"],
            "civics": "code of laws, early-empire",
            "build": ["Campus", "library"],
            "notes": "hold the river",
        }
    )
    plan, problems = parse_plan(f"<think>hm</think>```json\n{text}\n```", Plan(), turn=7)
    assert problems == []
    assert plan == Plan(
        goal="culture",
        expand=8,
        priorities=("defend", "expand", "build"),
        research=("bronze_working", "mining"),
        civics=("code_of_laws", "early_empire"),
        build=("campus", "library"),
        notes="hold the river",
        turn=7,
    )


def test_parse_plan_keeps_the_previous_value_of_a_bad_field():
    before = Plan(goal="culture", expand=5, research=("mining",), turn=1)
    plan, problems = parse_plan(
        '{"goal": "domination", "expand": 40, "priorities": "chaos", "research": 3}',
        before,
        turn=6,
    )
    assert plan.goal == "culture" and plan.research == ("mining",)  # kept
    assert plan.expand == 12 and plan.turn == 6  # clamped to the most cities allowed
    assert plan.priorities == before.priorities
    assert any("goal" in p for p in problems) and any("research" in p for p in problems)
    assert any("priorities" in p for p in problems)


def test_parse_plan_salvages_fields_from_broken_json():
    # A real qwen3:8b reply: a quote and a bracket went missing inside "priorities".
    text = (
        '{"goal": "science", "expand": 7, "priorities": ["expand", "build", "def, '
        '"research": ["pottery", "mining"], "civics": ["code_of_laws"], '
        '"build": ["campus", "library"], "notes": "Expand early."}'
    )
    plan, problems = parse_plan(text, Plan(), turn=6)
    assert plan.expand == 7 and plan.research == ("pottery", "mining")
    assert plan.civics == ("code_of_laws",) and plan.build == ("campus", "library")
    assert plan.priorities[:2] == ("expand", "build") and plan.notes == "Expand early."
    assert any("not valid JSON" in p for p in problems)


def test_parse_plan_without_a_usable_field_returns_the_previous_plan():
    before = Plan(turn=1)
    assert parse_plan("I would expand a lot.", before, turn=6) == (
        before,
        ["the reply is not a JSON object"],
    )
    plan, problems = parse_plan('{"goal": "domination"}', before, turn=6)
    assert plan is before and problems


# Reading worker replies ------------------------------------------------------------------


def _choice(key: str = "u7") -> Choice:
    skip = UnitCommand(unit_id=7, command="skip")
    move = MoveUnit(unit_id=7, to=Coord(q=1, r=0))
    return Choice(key, "military", "military", "warrior 7", (skip, move), ("skip", "move"))


def test_parse_choices_takes_numbers_and_listed_actions():
    a, b, c = _choice("u7"), _choice("u8"), _choice("u9")
    reply = json.dumps(
        {
            "why": "hold",
            "choices": {
                "[U7]": "1",
                "u8": {"type": "move_unit", "unit_id": 7, "to": {"q": 1, "r": 0}},
                "u9": 0,
            },
        }
    )
    picks, unusable, why = parse_choices(reply, [a, b, c])
    assert unusable == 0 and why == "hold"
    assert picks["u7"].action == a.options[1] and not picks["u7"].default
    assert picks["u8"].action == b.options[1]
    assert picks["u9"].default and picks["u9"].label == "skip"


def test_parse_choices_counts_answers_that_are_no_option():
    a, b, c = _choice("u7"), _choice("u8"), _choice("u9")
    illegal = {"type": "move_unit", "unit_id": 7, "to": {"q": 40, "r": 40}}
    reply = json.dumps({"u7": 5, "u8": illegal, "u9": True})  # bare object, no "choices"
    picks, unusable, _ = parse_choices(reply, [a, b, c])
    assert picks == {} and unusable == 3
    assert parse_choices("no idea", [a]) == ({}, 0, "")


# Playing ---------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 3])
def test_keeping_every_default_plays_exactly_like_greedy(tmp_path, seed):
    greedy = play(tmp_path, GreedyAgent(), "greedy", turns=60, seed=seed)
    agent = MastabaAgent(ScriptedClient(Stub()))
    mastaba = play(tmp_path, agent, "mastaba", turns=60, seed=seed)
    assert actions(mastaba) == actions(greedy)
    assert sum(e["asked"] for e in events(mastaba, "mastaba_turn")) > 0


def test_unusable_replies_fall_back_to_greedy(tmp_path):
    client = ScriptedClient("I'd rather discuss the weather.")
    run = play(tmp_path, MastabaAgent(client), "chatty", turns=12)
    assert actions(run) == actions(play(tmp_path, GreedyAgent(), "greedy", turns=12))
    assert events(run, "mastaba_plan") == []
    rejected = events(run, "mastaba_plan_rejected")
    assert rejected and rejected[0]["reply"].startswith("I'd rather")


def test_illegal_answers_fall_back_to_greedy(tmp_path):
    def illegal(key, prompt):
        return {"type": "move_unit", "unit_id": 999, "to": {"q": 50, "r": 50}}

    run = play(tmp_path, MastabaAgent(ScriptedClient(Stub(pick=illegal))), "illegal", turns=60)
    greedy = play(tmp_path, GreedyAgent(), "greedy", turns=60)
    assert actions(run) == actions(greedy)
    assert compute_metrics(run).failed_steps == 0
    turns = events(run, "mastaba_turn")
    assert sum(e["unusable"] for e in turns) == sum(e["asked"] for e in turns) > 0
    assert sum(e["played"] for e in turns) == 0


def test_a_changed_pick_replaces_greedys_step(tmp_path):
    second: dict[tuple[int, str], str] = {}  # (turn, key) -> option 1

    def second_option(key, prompt):
        if not key.startswith("c"):
            return 0
        block = prompt.split(f"[{key}]", 1)[1]
        turn = int(re.match(r"Turn (\d+)", prompt)[1])
        second[turn, key] = re.search(r"^  1 (\S+)", block, re.MULTILINE)[1]
        return 1

    # Cities choose among buildings only once greedy wants no unit from them: late on.
    agent = MastabaAgent(ScriptedClient(Stub(pick=second_option)))
    run = play(tmp_path, agent, "changed", turns=100)
    played = [
        s
        for s in run.steps
        if isinstance(s.action, SetProduction) and "worker]" in (s.reasoning or "")
    ]
    assert played and all(s.result.ok for s in played)
    assert all(s.action.item == second[s.turn, f"c{s.action.city_id}"] for s in played)
    assert actions(run) != actions(play(tmp_path, GreedyAgent(), "greedy", turns=100))


def test_workers_choose_among_greedys_own_top_picks(tmp_path):
    blocks: list[tuple[str, list[str]]] = []
    purchases: list[tuple[int, list[int]]] = []  # (gold to spare, prices offered)
    keep_gold: list[bool] = []  # a purchase is asked only when greedy buys; keeping is last

    def record(key, prompt):
        block = prompt.split(f"[{key}]", 1)[1].split("\n[", 1)[0].split("\n\n", 1)[0]
        blocks.append((key, re.findall(r"^  \d+ (\S+)", block, re.MULTILINE)))
        if key[0] == "b":
            spare = int(re.search(r"(\d+) gold to spare", block)[1])
            purchases.append((spare, [int(g) for g in re.findall(r"for (\d+) gold", block)]))
            labels = re.findall(r"^  \d+ (.+)$", block, re.MULTILINE)
            keep_gold.append(labels[-1] == "buy nothing" and "nothing" not in labels[0])
        return 0

    play(tmp_path, MastabaAgent(ScriptedClient(Stub(pick=record))), "ranked", turns=100)
    ranked = [(k, opts) for k, opts in blocks if k[0] in "cu"]
    assert ranked and all(2 <= len(opts) <= 3 for _, opts in ranked)
    errands = {"move", "attack", "skip", "fortify"}  # only ever greedy's own pick
    assert not any(errands & set(opts[1:]) for _, opts in ranked)
    production = [opts for k, opts in ranked if k[0] == "c"]
    assert production and not any(UNIT_ITEMS & set(opts) for opts in production)
    assert purchases and all(max(prices) <= spare for spare, prices in purchases)
    assert all(keep_gold)


def test_batching_cuts_the_call_count(tmp_path):
    batched = ScriptedClient(Stub())
    single = ScriptedClient(Stub())
    # Early on most decisions have one sensible option and are not asked; by turn 60 some
    # turns ask four.
    play(tmp_path, MastabaAgent(batched, batch=True), "batched", turns=60)
    run = play(tmp_path, MastabaAgent(single, batch=False), "single", turns=60)

    def worker_calls(client):
        return sum(1 for m in client.calls if not is_advisor(m))

    workers = {e["turn"]: e["asked"] for e in events(run, "mastaba_turn")}
    assert worker_calls(batched) < worker_calls(single)
    assert worker_calls(batched) <= sum(1 for n in workers.values() if n) * 2
    assert worker_calls(single) >= max(workers.values()) > 1


def test_turn_events_log_llm_use_and_plans(tmp_path):
    run = play(tmp_path, MastabaAgent(ScriptedClient(Stub()), advisor_every=5), "log", turns=12)
    turns = events(run, "mastaba_turn")
    assert [e["turn"] for e in turns] == list(range(1, 13))
    m = compute_metrics(run)
    assert sum(e["calls"] for e in turns) == m.llm_calls > 0
    assert sum(e["input_tokens"] for e in turns) == m.input_tokens
    assert [e["turn"] for e in events(run, "mastaba_plan")] == [1, 6, 11]
    assert all(
        isinstance(s.action, EndTurn)
        for s in run.steps
        if s.agent_events and any(e["type"] == "mastaba_turn" for e in s.agent_events)
    )


def test_the_token_cap_holds_every_turn(tmp_path):
    agent = MastabaAgent(ScriptedClient(Stub()), turn_tokens=300, max_tokens=50)
    run = play(tmp_path, agent, "capped", turns=60)
    turns = events(run, "mastaba_turn")
    assert all(e["input_tokens"] + e["output_tokens"] <= 300 for e in turns)
    assert sum(e["trimmed"] for e in turns) > 0  # decisions left to greedy to fit
    assert events(run, "mastaba_plan") == []  # the advisor's prompt never fits
    assert sum(e["calls"] for e in turns) > 0
    assert compute_metrics(run).failed_steps == 0


def test_the_plan_steers_greedy(tmp_path):
    plan = {**EMPTY_PLAN, "goal": "culture", "expand": 4, "research": ["Masonry"]}
    agent = MastabaAgent(ScriptedClient(Stub(plan=plan)))
    run = play(tmp_path, agent, "steered", turns=10)
    assert agent.greedy.goal == "culture" and agent.greedy.max_cities == 4
    first = next(s for s in run.steps if isinstance(s.action, SetResearch))
    assert first.action == SetResearch(tech="masonry") and first.reasoning.startswith("[plan]")


def test_a_failed_call_falls_back_but_a_dead_server_stops_the_run(tmp_path):
    calls = {"n": 0}

    def flaky(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            raise LLMError("timed out")
        return Stub()(messages)

    run = play(tmp_path, MastabaAgent(ScriptedClient(flaky)), "flaky", turns=6)
    assert events(run, "mastaba_turn")[0]["errors"] == 1
    assert compute_metrics(run).turns_played == 6

    def down(messages):
        raise LLMError("connection refused")

    with pytest.raises(LLMError):
        play(tmp_path, MastabaAgent(ScriptedClient(down), advisor_every=1), "down", turns=6)
