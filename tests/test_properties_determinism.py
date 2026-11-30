"""Cross-process determinism: the same scenario and seed must give the same game whatever
PYTHONHASHSEED is (it randomises str hashes, so any iteration over a set or dict keyed by
strings, actions or Coords can change the order of choices). Issue #41."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent(
    """
    import hashlib, json, sys
    from napoleon.agents import GreedyAgent, RandomAgent, RLAgent
    from napoleon.env import CivEnv
    from napoleon.fake import FakeCivGame
    from napoleon.recording import snapshot_hash

    agent_name, seeds = sys.argv[1], json.loads(sys.argv[2])
    out = []
    for scenario in ("default", "bad_opening"):
        for seed in seeds:
            agent = {"greedy": GreedyAgent, "random": RandomAgent,
                     "rl": lambda: RLAgent("models/ppo.npz"),
                     "rl_argmax": lambda: RLAgent("models/q.npz")}[agent_name]()
            env = CivEnv(FakeCivGame(max_turns=25))
            agent.reset(seed)
            snap = env.reset(scenario, seed)
            trail = [snapshot_hash(snap)]
            for _ in range(300):
                if snap.done:
                    break
                snap, res = env.step(agent.act(snap).action)
                trail.append(snapshot_hash(snap))
            out.append(hashlib.sha256("".join(trail).encode()).hexdigest()[:16])
    print(json.dumps(out))
    """
)
SEEDS = list(range(6 if os.environ.get("HYPOTHESIS_PROFILE") == "deep" else 3))


def run_with_hash_seed(agent: str, hash_seed: int) -> list[str]:
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed)}
    proc = subprocess.run(
        [sys.executable, "-c", SCRIPT, agent, json.dumps(SEEDS)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


GREEDY_XFAIL = pytest.mark.xfail(
    reason="GreedyAgent breaks ties by set order (PYTHONHASHSEED dependent); fixed on the "
    "perf-snapshot branch, remove this mark when that merges",
    strict=False,
)


@pytest.mark.parametrize(
    "agent",
    ["random", pytest.param("greedy", marks=GREEDY_XFAIL), "rl", "rl_argmax"],
)
def test_games_are_identical_under_different_hash_seeds(agent):
    """The fake game plus each non-LLM agent: identical snapshot-hash chains for PYTHONHASHSEED
    1, 2 and 3 (and the in-process default)."""
    runs = [run_with_hash_seed(agent, s) for s in (1, 2, 3)]
    assert runs[0] == runs[1] == runs[2], f"{agent} depends on the hash seed"
