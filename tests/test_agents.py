import json
from types import SimpleNamespace

import pytest

from napoleon.agents import AGENTS, Agent, GreedyAgent, RandomAgent
from napoleon.cli import main
from napoleon.env import CivEnv
from napoleon.fake import SCENARIOS, FakeCivGame
from napoleon.recording import load_run
from napoleon.runner import run_game


@pytest.mark.parametrize("name", sorted(AGENTS))
def test_agents_satisfy_protocol(name):
    assert isinstance(AGENTS[name](), Agent)


@pytest.mark.parametrize("agent_cls", [RandomAgent, GreedyAgent])
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sanity_agents_finish_cleanly(tmp_path, agent_cls, scenario, seed):
    env = CivEnv(FakeCivGame(max_turns=40))
    m = run_game(
        env, agent_cls(), tmp_path / "r.jsonl", backend="fake", scenario=scenario, seed=seed
    )
    assert m.failed_steps == 0
    assert load_run(tmp_path / "r.jsonl").footer.reason == "done"
    assert m.turns_played >= 1


def test_greedy_beats_random_on_score(tmp_path):
    def score(agent, seed):
        env = CivEnv(FakeCivGame(max_turns=60))
        return run_game(
            env, agent, tmp_path / f"{agent.name}{seed}.jsonl", backend="fake", seed=seed
        ).final_score

    greedy = sum(score(GreedyAgent(), s) for s in range(3))
    rand = sum(score(RandomAgent(), s) for s in range(3))
    assert greedy > rand


def test_greedy_expands(tmp_path):
    env = CivEnv(FakeCivGame(max_turns=80))
    m = run_game(env, GreedyAgent(), tmp_path / "g.jsonl", backend="fake", seed=0)
    assert m.cities_by_turn[-1][1] >= 2


def test_step_limit_is_recorded(tmp_path):
    env = CivEnv(FakeCivGame(max_turns=40))
    run_game(env, RandomAgent(), tmp_path / "s.jsonl", backend="fake", max_steps=5)
    run = load_run(tmp_path / "s.jsonl")
    assert run.footer.reason == "step_limit"
    assert len(run.steps) == 5


def test_cli_run_and_metrics(tmp_path, capsys):
    out = tmp_path / "cli.jsonl"
    assert main(["run", "--agent", "greedy", "--turns", "10", "--out", str(out)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["turns_played"] == 10
    assert main(["metrics", str(out)]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["final_score"] == first["final_score"]


def test_cli_max_steps_stops_a_run(tmp_path, capsys):
    out = tmp_path / "m.jsonl"
    assert (
        main(["run", "--agent", "greedy", "--turns", "50", "--max-steps", "7", "--out", str(out)])
        == 0
    )
    capsys.readouterr()
    run = load_run(out)
    assert run.footer.reason == "step_limit" and len(run.steps) == 7


def test_civ6_water_and_mountains_are_not_city_sites():
    from napoleon.sites import can_settle

    assert not can_settle("coast") and not can_settle("lake") and not can_settle("ocean")
    assert not can_settle("mountains") and not can_settle("grass_mountain")
    assert can_settle("grass") and can_settle("plains_hills")


def test_land_steps_go_around_water():
    from napoleon.schema import Coord, Snapshot
    from napoleon.sites import land_steps

    snap = Snapshot.model_construct(
        tiles=[
            SimpleNamespace(coord=Coord(q=q, r=0), terrain="coast" if q == 1 else "grass")
            for q in range(3)
        ]
        + [SimpleNamespace(coord=Coord(q=q, r=-1), terrain="grass") for q in range(1, 4)]
    )
    steps = land_steps(snap, Coord(q=0, r=0))
    assert Coord(q=1, r=0) not in steps
    assert steps[Coord(q=2, r=0)] == 3  # (0,0) -> (1,-1) -> (2,-1) -> (2,0)


def test_greedy_does_not_resend_a_move_that_went_nowhere():
    from napoleon.agents.greedy import GreedyAgent
    from napoleon.env import CivEnv
    from napoleon.fake.game import FakeCivGame
    from napoleon.schema import MoveUnit

    snap = CivEnv(FakeCivGame()).reset("default", 0)
    agent = GreedyAgent()
    agent.reset(0)
    first = agent.act(snap).action
    if isinstance(first, MoveUnit):
        again = agent.act(snap).action  # the same snapshot: the move did nothing
        assert again != first and again.command == "skip"


def test_greedy_avoids_sites_near_a_refused_founding():
    from napoleon.agents.base import Decision
    from napoleon.agents.greedy import GreedyAgent
    from napoleon.env import CivEnv
    from napoleon.fake.game import FakeCivGame
    from napoleon.hexgrid import distance
    from napoleon.schema import StepResult, UnitCommand

    snap = CivEnv(FakeCivGame()).reset("default", 0)
    settler = next(u for u in snap.units if u.type == "settler")
    agent = GreedyAgent()
    agent.reset(0)
    refused = StepResult(ok=False, error="Error: CANNOT_FOUND|Too close to La Venta")
    found = UnitCommand(unit_id=settler.id, command="found_city")
    agent.observe_result(Decision(found), refused, snap)
    assert all(distance(c, settler.coord) > 4 for c in agent._sites(snap))


def test_greedy_builder_does_not_walk_back_into_enemy_reach():
    from napoleon.agents.greedy import GreedyAgent
    from napoleon.env import CivEnv
    from napoleon.fake.game import FakeCivGame
    from napoleon.hexgrid import distance
    from napoleon.schema import MoveUnit

    env = CivEnv(FakeCivGame(max_turns=60))
    snap = env.reset("default", 0)
    agent = GreedyAgent()
    agent.reset(0)
    while not snap.done:
        d = agent.act(snap)
        if isinstance(d.action, MoveUnit) and "heads for a job" in (d.reasoning or ""):
            foes = [u.coord for u in snap.units if u.owner != snap.player.id]
            assert all(distance(d.action.to, e) > 2 for e in foes)
        snap, _ = env.step(d.action)


def test_civ6_neighbours_and_civilians_are_not_threats():
    from napoleon.agents.greedy import hostile

    def unit(owner, kind):
        return SimpleNamespace(owner=owner, type=kind)

    assert hostile(unit(63, "slinger"), 0)  # a barbarian
    assert not hostile(unit(-1, "galley"), 0)  # another civ, at peace
    assert not hostile(unit(63, "settler"), 0)
    assert not hostile(unit(0, "warrior"), 0)


def test_greedy_idle_city_builds_a_building_before_another_builder():
    from napoleon.agents.greedy import GreedyAgent
    from napoleon.schema import SetProduction

    agent = GreedyAgent()
    city = SimpleNamespace(id=1, population=1)
    snap = SimpleNamespace(
        cities=[city],
        units=[SimpleNamespace(owner=0, type="builder"), SimpleNamespace(owner=0, type="warrior")],
        player=SimpleNamespace(id=0),
        tiles=[],
        trade=SimpleNamespace(capacity=0, used=0),
        legal_actions=[SetProduction(city_id=1, item=i) for i in ("builder", "water_mill")],
    )
    agent._expanding = lambda s: False
    agent._jobs_left = lambda s: 0
    legal = set(snap.legal_actions)
    assert agent._production(snap, 1, legal).item == "water_mill"


def test_greedy_does_not_repeat_an_action_the_game_refused_this_turn():
    from napoleon.schema import StepResult

    env = CivEnv(FakeCivGame(max_turns=20))
    snap = env.reset("default", 0)
    agent = GreedyAgent()
    agent.reset(0)
    first = agent.act(snap)
    agent.observe_result(first, StepResult(ok=False, error="CANNOT_PURCHASE|unknown"), snap)
    assert agent.act(snap).action != first.action


def test_greedy_stops_trying_policies_after_one_is_refused():
    from napoleon.agents.base import Decision
    from napoleon.schema import SetPolicy, StepResult

    env = CivEnv(FakeCivGame(max_turns=20))
    snap = env.reset("default", 0)
    agent = GreedyAgent()
    agent.reset(0)
    a, b = SetPolicy(slot=0, policy="discipline"), SetPolicy(slot=1, policy="god_king")
    snap = snap.model_copy(update={"legal_actions": (a, b, *snap.legal_actions)})
    agent.observe_result(Decision(a, "x"), StepResult(ok=False, error="SILENT_FAILURE"), snap)
    assert not isinstance(agent.act(snap).action, SetPolicy)
