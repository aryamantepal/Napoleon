"""Same scenario and seed give the same game in every process, whatever PYTHONHASHSEED is."""

import os
import subprocess
import sys
from pathlib import Path

SCRIPT = """
import hashlib
from napoleon.agents import GreedyAgent
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
h = hashlib.sha256()
for scenario in ("default", "bad_opening", "skirmish"):
    for seed in range(3):
        env, agent = CivEnv(FakeCivGame(max_turns=25)), GreedyAgent()
        snap = env.reset(scenario, seed)
        agent.reset(seed)
        while not snap.done:
            h.update(snap.model_dump_json().encode())
            snap, _ = env.step(agent.act(snap).action)
print(h.hexdigest())
"""


def _digest(hash_seed: str) -> str:
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": src}
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_greedy_games_do_not_depend_on_the_hash_seed():
    # Greedy once broke ties by iterating a set of actions, whose order follows string hashes.
    assert _digest("1") == _digest("2") == _digest("3")
