"""Throughput of the fake game: steps/sec and wall time per game, per agent and seed.

    PYTHONPATH=src python scripts/bench_fake.py --setup civbench --seeds 0 1 2 \
        --agents greedy random rl:models/ppo.npz --out bench.json

Runs on the CPU, one game at a time, with no recording. ``--profile`` runs one game of the
first agent under cProfile and prints the hottest functions. See docs/fake-civbench.md.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import statistics
import time
from pathlib import Path

from napoleon.agents.base import Agent
from napoleon.agents.greedy import GreedyAgent
from napoleon.agents.random_agent import RandomAgent
from napoleon.agents.rl import RLAgent
from napoleon.env import CivEnv


def make_agent(spec: str) -> Agent:
    name, _, arg = spec.partition(":")
    if name == "greedy":
        return GreedyAgent()
    if name == "random":
        return RandomAgent()
    if name == "rl":
        return RLAgent(arg)
    raise SystemExit(f"unknown agent {spec!r}: use greedy, random or rl:<checkpoint>")


def play(spec: str, setup: str, seed: int, max_steps: int, turns: int | None) -> dict:
    env = CivEnv.fake(setup, **({} if turns is None else {"max_turns": turns}))
    agent = make_agent(spec)
    agent.reset(seed)
    snap = env.reset("default", seed)
    marks: dict[int, float] = {}  # turn -> seconds since the start, every 50 turns
    steps = 0
    start = time.perf_counter()
    while not snap.done and steps < max_steps:
        snap, _ = env.step(agent.act(snap).action)
        steps += 1
        if snap.turn % 50 == 0 and snap.turn not in marks:
            marks[snap.turn] = time.perf_counter() - start
    wall = time.perf_counter() - start
    return {
        "agent": spec,
        "seed": seed,
        "steps": steps,
        "wall_s": wall,
        "steps_per_s": steps / wall,
        "final_turn": snap.turn,
        "max_turns": snap.max_turns,
        "done": snap.done,
        "score": snap.player.score,
        "cities": len(snap.cities),
        "techs": len(snap.tech.completed),
        "revealed_tiles": len(snap.tiles),
        "seconds_at_turn": {str(t): round(s, 2) for t, s in marks.items()},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setup", default="civbench")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--agents", nargs="+", default=["greedy", "random"])
    p.add_argument("--max-steps", type=int, default=100_000)
    p.add_argument("--turns", type=int, default=None, help="override the setup's turn limit")
    p.add_argument("--profile", action="store_true", help="profile one game of the first agent")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if args.profile:
        prof = cProfile.Profile()
        prof.enable()
        play(args.agents[0], args.setup, args.seeds[0], args.max_steps, args.turns)
        prof.disable()
        stats = pstats.Stats(prof).sort_stats("tottime")
        stats.print_stats(18)
        stats.sort_stats("cumulative").print_stats(18)
        return

    rows = []
    for spec in args.agents:
        for seed in args.seeds:
            row = play(spec, args.setup, seed, args.max_steps, args.turns)
            rows.append(row)
            print(json.dumps(row), flush=True)
    print(f"\n{'agent':<22}{'games':>6}{'steps/game':>12}{'wall s/game':>13}{'steps/s':>10}")
    for spec in args.agents:
        mine = [r for r in rows if r["agent"] == spec]
        print(
            f"{spec:<22}{len(mine):>6}"
            f"{statistics.mean(r['steps'] for r in mine):>12.0f}"
            f"{statistics.mean(r['wall_s'] for r in mine):>13.1f}"
            f"{statistics.mean(r['steps_per_s'] for r in mine):>10.1f}"
        )
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
