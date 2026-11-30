"""Property tests for the env/game contract, termination and replay (issue #41)."""

import random

from hypothesis import given
from hypothesis import strategies as st
from support import SCENARIOS, h, new_env, play_random, scenarios, seeds, small_games

from napoleon.agents.random_agent import RandomAgent
from napoleon.fake import FakeCivGame
from napoleon.hexgrid import distance
from napoleon.recording import load_run
from napoleon.runner import run_game
from napoleon.schema import (
    Coord,
    EndTurn,
    MoveUnit,
    SetCivic,
    SetProduction,
    SetResearch,
    UnitCommand,
)

# Illegal and malformed actions -------------------------------------------------------

junk_json = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=12),
    lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=8), c, max_size=4),
    max_leaves=8,
)
action_keys = st.sampled_from(
    ["type", "unit_id", "to", "command", "city_id", "item", "tech", "civic", "q", "r"]
)
action_types = st.sampled_from(
    ["move_unit", "unit_command", "set_production", "set_research", "set_civic", "end_turn", "x"]
)
shaped_dicts = st.fixed_dictionaries(
    {"type": action_types},
    optional={
        "unit_id": st.integers(-5, 40),
        "to": st.fixed_dictionaries({"q": st.integers(-20, 20), "r": st.integers(-20, 20)}),
        "command": st.sampled_from(["fortify", "skip", "found_city", "explode"]),
        "city_id": st.integers(-5, 20),
        "item": st.sampled_from(["warrior", "settler", "library", "nothing"]),
        "tech": st.sampled_from(["pottery", "mining", "nope"]),
        "civic": st.sampled_from(["code_of_laws", "nope"]),
    },
)
bad_actions = (
    junk_json
    | shaped_dicts
    | st.text(max_size=60)
    | st.dictionaries(action_keys, junk_json, max_size=5)
    | shaped_dicts.map(lambda d: __import__("json").dumps(d))
)


@given(
    game=small_games, actions=st.lists(bad_actions, min_size=1, max_size=8), n=st.integers(0, 40)
)
def test_bad_actions_never_change_the_game(game, actions, n):
    """An action that is not accepted leaves the snapshot hash unchanged, and nothing raises."""
    scenario, seed, turns = game
    env = new_env(turns)
    snap = env.reset(scenario, seed)
    for _ in zip(range(n), play_random(env, snap, random.Random(seed)), strict=False):
        pass
    snap = env.observe()
    for action in actions:
        before = h(snap)
        legal_before = snap.legal_actions
        after, result = env.step(action)
        if result.ok:
            # accepted, so it must have been a legal action (junk can rarely be one)
            assert not snap.done and any(
                a.model_dump() == _as_dict(action) for a in legal_before
            ), action
            snap = after
        else:
            assert result.error
            assert h(after) == before == h(env.observe())
            assert after.legal_actions == legal_before


def _as_dict(action):
    import json

    return json.loads(action) if isinstance(action, str) else action


@given(game=small_games, data=st.data())
def test_mutated_legal_actions_are_rejected_without_change(game, data):
    """Take a real legal action and break one field: it is accepted only if still legal."""
    scenario, seed, turns = game
    env = new_env(turns)
    snap = env.reset(scenario, seed)
    for _ in range(data.draw(st.integers(0, 30))):
        if snap.done:
            return
        snap, _ = env.step(data.draw(st.sampled_from(snap.legal_actions)))
    if snap.done:
        return
    base = data.draw(st.sampled_from(snap.legal_actions)).model_dump()
    mutated = _mutate(base, data)
    before = h(snap)
    after, result = env.step(mutated)
    if not result.ok:
        assert h(after) == before
    else:
        assert any(a.model_dump() == mutated for a in snap.legal_actions)


def _mutate(d: dict, data) -> dict:
    d = dict(d)
    for key in list(d):
        if key == "type":
            continue
        if data.draw(st.booleans()):
            if isinstance(d[key], int):
                d[key] = data.draw(st.integers(-3, 60))
            elif isinstance(d[key], dict):
                d[key] = {k: data.draw(st.integers(-9, 9)) for k in d[key]}
            else:
                d[key] = data.draw(st.sampled_from(["a", "warrior", "fortify", ""]))
    return d


# Every legal action is accepted -----------------------------------------------------


@given(game=small_games, data=st.data())
def test_every_legal_action_is_accepted(game, data):
    """From a reachable state, each action listed as legal is accepted (checked on a replayed
    copy of the game, so every action in the list gets tried, not just one)."""
    scenario, seed, turns = game
    steps = data.draw(st.integers(0, 40))
    rng_seed = data.draw(st.integers(0, 1000))

    def reach():
        env = new_env(turns)
        snap = env.reset(scenario, seed)
        for _ in zip(range(steps), play_random(env, snap, random.Random(rng_seed)), strict=False):
            pass
        return env, env.observe()

    _, snap = reach()
    if snap.done:
        assert snap.legal_actions == ()
        return
    assert snap.legal_actions, "a running game always has a legal action"
    picks = data.draw(st.lists(st.integers(0, len(snap.legal_actions) - 1), max_size=6))
    for i in picks:
        env, snap2 = reach()
        assert snap2 == snap  # deterministic reach
        action = snap.legal_actions[i]
        after, result = env.step(action)
        assert result.ok, (action, result.error)
        if isinstance(action, EndTurn):
            assert result.turn_ended and after.turn == snap.turn + 1


@given(game=small_games, seed2=st.integers(0, 1000))
def test_legal_actions_are_unique_and_end_turn_matches_blockers(game, seed2):
    scenario, seed, turns = game
    env = new_env(turns)
    snap = env.reset(scenario, seed)
    for before, _, _, _ in play_random(env, snap, random.Random(seed2), max_steps=120):
        acts = before.legal_actions
        assert len(set(acts)) == len(acts)
        blocking = [b for b in before.blockers if b.kind != "other"]
        assert (EndTurn() in acts) == (not blocking)


# Determinism ---------------------------------------------------------------------------


@given(game=small_games, rng_seed=st.integers(0, 1000))
def test_same_scenario_and_seed_give_the_same_game(game, rng_seed):
    scenario, seed, turns = game
    trails = []
    for _ in range(2):
        env = new_env(turns)
        snap = env.reset(scenario, seed)
        trail = [h(snap)]
        for _, _, after, result in play_random(env, snap, random.Random(rng_seed), max_steps=150):
            trail += [h(after), result.model_dump_json()]
        trails.append(trail)
    assert trails[0] == trails[1]


@given(game=small_games)
def test_observe_is_pure_and_reset_restores_the_start(game):
    scenario, seed, turns = game
    env = new_env(turns)
    first = env.reset(scenario, seed)
    assert env.observe() == first == env.observe()
    for _ in zip(range(10), play_random(env, first, random.Random(1)), strict=False):
        pass
    assert env.reset(scenario, seed) == first


# Snapshot consistency ----------------------------------------------------------------


def check_snapshot(snap, game: FakeCivGame):
    coords = [t.coord for t in snap.tiles]
    assert len(set(coords)) == len(coords)
    on_map = set(coords)
    me = snap.player.id
    assert me == game.PLAYER
    owners = {game.PLAYER, game.RIVAL, game.BARBARIANS}
    unit_ids = [u.id for u in snap.units]
    assert len(set(unit_ids)) == len(unit_ids)
    for u in snap.units:
        assert u.coord in on_map, u
        assert u.owner in owners
        assert 0 <= u.hp <= 100 and 0 <= u.moves_left <= u.max_moves
    city_ids = [c.id for c in snap.cities]
    assert len(set(city_ids)) == len(city_ids)
    assert not set(city_ids) & set(unit_ids)
    for c in snap.cities:
        assert c.coord in on_map and c.owner in owners and c.population >= 1
    for t in snap.tiles:
        assert t.owner is None or t.owner in owners
        assert t.coord in game.terrain
    mine = {u.id for u in snap.units if u.owner == me}
    for b in snap.blockers:
        if b.kind == "unit_needs_orders":
            assert b.ref_id in mine
        elif b.kind == "city_needs_production":
            assert b.ref_id in set(city_ids)
        else:
            assert b.ref_id is None
    from napoleon.fake.game import TECHS

    assert snap.done == (snap.turn > snap.max_turns or len(snap.tech.completed) == len(TECHS))
    assert (snap.legal_actions == ()) == snap.done
    assert 1 <= snap.turn <= snap.max_turns + 1


@given(game=small_games, rng_seed=st.integers(0, 1000))
def test_snapshots_stay_internally_consistent(game, rng_seed):
    scenario, seed, turns = game
    backend = FakeCivGame(max_turns=turns)
    from napoleon.env import CivEnv

    env = CivEnv(backend)
    snap = env.reset(scenario, seed)
    check_snapshot(snap, backend)
    for _, _, after, _ in play_random(env, snap, random.Random(rng_seed), max_steps=250):
        check_snapshot(after, backend)


@given(game=small_games, rng_seed=st.integers(0, 1000))
def test_legal_actions_refer_to_real_things(game, rng_seed):
    scenario, seed, turns = game
    env = new_env(turns)
    snap = env.reset(scenario, seed)
    for before, _, _, _ in play_random(env, snap, random.Random(rng_seed), max_steps=150):
        mine = {u.id: u for u in before.units if u.owner == before.player.id}
        cities = {c.id for c in before.cities}
        tiles = {t.coord for t in before.tiles}
        for a in before.legal_actions:
            if isinstance(a, MoveUnit):
                assert a.unit_id in mine and a.to in tiles
                assert distance(mine[a.unit_id].coord, a.to) == 1
            elif isinstance(a, UnitCommand):
                assert a.unit_id in mine
            elif isinstance(a, SetProduction):
                assert a.city_id in cities
            elif isinstance(a, SetResearch):
                assert a.tech in before.tech.available
            elif isinstance(a, SetCivic):
                assert a.civic in before.civics.available


# Termination ---------------------------------------------------------------------------


@given(game=small_games, rng_seed=st.integers(0, 1000), p=st.floats(0.05, 0.95))
def test_random_legal_policy_terminates_within_a_step_bound(game, rng_seed, p):
    """Under any random legal policy the game ends. Bound: each turn needs at most
    ``STEPS_PER_TURN`` steps in expectation, so ``turns * 400`` is a generous cap."""
    scenario, seed, turns = game
    env = new_env(turns)
    agent = RandomAgent(end_turn_prob=p)
    agent.reset(rng_seed)
    snap = env.reset(scenario, seed)
    steps = 0
    bound = turns * 400
    while not snap.done:
        assert steps < bound, f"no end after {steps} steps (turn {snap.turn}/{turns})"
        snap, result = env.step(agent.act(snap).action)
        assert result.ok
        steps += 1
    assert snap.turn <= turns + 1 or snap.player is not None
    after, result = env.step(EndTurn())
    assert not result.ok and result.done and h(after) == h(snap)


@given(game=small_games)
def test_ending_every_turn_finishes_in_max_turns(game):
    """The 'end turn as soon as it is allowed, else clear blockers' policy needs bounded
    steps; with the turn limit it is also bounded in game turns."""
    scenario, seed, turns = game
    env = new_env(turns)
    snap = env.reset(scenario, seed)
    rng = random.Random(seed)
    for _ in range(turns * 300):
        if snap.done:
            break
        snap, _ = env.step(
            EndTurn() if EndTurn() in snap.legal_actions else rng.choice(snap.legal_actions)
        )
    assert snap.done


# Replay ----------------------------------------------------------------------------------


@given(game=small_games, rng_seed=st.integers(0, 300))
def test_a_recorded_run_reloads_and_replays_to_the_same_hashes(game, rng_seed, tmp_path_factory):
    scenario, seed, turns = game
    path = tmp_path_factory.mktemp("run") / "run.jsonl"
    env = new_env(turns)
    agent = RandomAgent()
    run_game(env, agent, path, backend="fake", scenario=scenario, seed=seed, max_steps=400)
    run = load_run(path)
    # replay the recorded actions in a fresh game
    env2 = new_env(turns)
    snap = env2.reset(scenario, seed)
    for step in run.steps:
        assert step.snapshot_hash == h(snap)
        if step.snapshot is not None:
            assert step.snapshot == snap
        assert step.action is not None
        snap, result = env2.step(step.action)
        assert result == step.result
    if run.footer is not None:
        assert run.footer.final_snapshot == snap and run.footer.steps == len(run.steps)


@given(scenario=scenarios, seed=seeds)
def test_unknown_scenarios_are_rejected_by_name(scenario, seed):
    import pytest

    assert scenario in SCENARIOS
    with pytest.raises(ValueError):
        new_env().reset("nope", seed)


def test_coord_type_is_hashable_for_snapshots():
    assert {Coord(q=1, r=2)} == {Coord(q=1, r=2)}


@given(
    action=st.one_of(
        st.none(), st.integers(), st.floats(), st.lists(st.integers(), max_size=3), st.binary()
    )
)
def test_regression_env_non_dict_non_str_actions_are_rejected_not_raised(action):
    """Found by this suite: ``step(None)`` (or a list, int, bytes) raised AttributeError
    instead of returning ok=False, so an agent returning a non-object crashed a run."""
    env = new_env()
    snap = env.reset("default", 0)
    after, result = env.step(action)
    assert not result.ok and "malformed" in (result.error or "") and after == snap
