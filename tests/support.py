"""Shared helpers and strategies for the property tests."""

from __future__ import annotations

import random

from hypothesis import strategies as st

from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.recording import snapshot_hash
from napoleon.schema import Snapshot

SCENARIOS = ("default", "bad_opening", "skirmish", "snowball")

scenarios = st.sampled_from(SCENARIOS)
seeds = st.integers(min_value=0, max_value=10_000)
small_games = st.tuples(scenarios, seeds, st.integers(min_value=3, max_value=14))


def new_env(max_turns: int = 10, radius: int = 7) -> CivEnv:
    return CivEnv(FakeCivGame(radius=radius, max_turns=max_turns))


def play_random(env: CivEnv, snap: Snapshot, rng: random.Random, max_steps: int = 2000):
    """Apply uniformly random legal actions (ending the turn when allowed 40% of the time).

    Yields ``(before, action, after, result)`` for every step until the game ends."""
    from napoleon.schema import EndTurn

    for _ in range(max_steps):
        if snap.done:
            return
        legal = list(snap.legal_actions)
        action = EndTurn() if EndTurn() in legal and rng.random() < 0.4 else rng.choice(legal)
        after, result = env.step(action)
        yield snap, action, after, result
        snap = after


def h(snap: Snapshot) -> str:
    return snapshot_hash(snap)
