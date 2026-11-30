"""Property tests for the skirmish scenario: env contract and combat invariants."""

import random

from hypothesis import given
from hypothesis import strategies as st
from support import h, new_env, play_random, seeds

from napoleon.fake.game import KILL_POINTS, MAX_HP
from napoleon.hexgrid import neighbors
from napoleon.schema import EndTurn, MoveUnit

turns = st.integers(min_value=3, max_value=20)


@given(seed=seeds, n=turns, rng_seed=st.integers(0, 500))
def test_every_legal_action_is_accepted_on_skirmish(seed, n, rng_seed):
    env = new_env(n)
    snap = env.reset("skirmish", seed)
    for before, action, _after, result in play_random(env, snap, random.Random(rng_seed)):
        assert result.ok, (action, result.error)
        assert action in before.legal_actions


@given(seed=seeds, rng_seed=st.integers(0, 500), data=st.data())
def test_illegal_actions_leave_skirmish_unchanged(seed, rng_seed, data):
    env = new_env(12)
    snap = env.reset("skirmish", seed)
    for _ in zip(
        range(data.draw(st.integers(0, 40))),
        play_random(env, snap, random.Random(rng_seed)),
        strict=False,
    ):
        pass
    snap = env.observe()
    if snap.done:
        return
    unit = data.draw(st.sampled_from([u for u in snap.units if u.owner == 0]))
    to = data.draw(st.sampled_from(neighbors(unit.coord)))
    action = MoveUnit(unit_id=unit.id, to=to)
    before = h(snap)
    after, result = env.step(action)
    if action in snap.legal_actions:
        assert result.ok
    else:
        assert not result.ok
        assert h(after) == before


@given(seed=seeds, n=turns, rng_seed=st.integers(0, 500))
def test_combat_invariants_hold_every_step(seed, n, rng_seed):
    env = new_env(n)
    game = env.backend
    snap = env.reset("skirmish", seed)
    kills = 0
    for before, action, after, _ in play_random(env, snap, random.Random(rng_seed)):
        assert all(0 < u.hp <= MAX_HP for u in game.units.values())
        assert all(0 < c.hp <= MAX_HP for c in game.cities.values())
        assert {u.id for u in after.units} <= set(game.units)
        assert game.kills >= kills
        assert after.player.score >= KILL_POINTS * game.kills
        if not isinstance(action, EndTurn):
            # Fighting never costs score; only a pillage at end of turn can shrink a city.
            assert after.player.score >= before.player.score
        kills = game.kills


@given(seed=seeds, rng_seed=st.integers(0, 500))
def test_dead_units_are_removed_and_kills_match_barbarian_losses(seed, rng_seed):
    env = new_env(15)
    game = env.backend
    snap = env.reset("skirmish", seed)
    spawned = sum(u.owner == game.BARBARIANS for u in game.units.values())
    for _, _, _after, result in play_random(env, snap, random.Random(rng_seed)):
        spawned += sum(1 for e in result.events if e.startswith("barbarians appeared"))
        alive = sum(u.owner == game.BARBARIANS for u in game.units.values())
        assert game.kills == spawned - alive
