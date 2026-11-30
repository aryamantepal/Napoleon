"""The skirmish scenario: a city, three warriors and barbarian waves."""

import pytest

from napoleon.agents import GreedyAgent
from napoleon.env import CivEnv
from napoleon.fake import SCENARIOS, FakeCivGame
from napoleon.fake.game import KILL_POINTS, SKIRMISH_CAMP, SKIRMISH_ESCORT, SKIRMISH_MAX_TURNS
from napoleon.hexgrid import distance, neighbors
from napoleon.recording import snapshot_hash
from napoleon.schema import MoveUnit


def start(seed: int = 0, scenario: str = "skirmish", turns: int = 50):
    game = FakeCivGame(max_turns=turns)
    env = CivEnv(game)
    env.reset(scenario, seed)
    return env, game


def test_skirmish_is_listed():
    assert "skirmish" in SCENARIOS


@pytest.mark.parametrize("seed", range(5))
def test_setup_is_a_city_an_escort_and_a_nearby_camp(seed):
    _, game = start(seed)
    mine = [c for c in game.cities.values() if c.owner == game.PLAYER]
    assert len(mine) == 1
    units = [u for u in game.units.values() if u.owner == game.PLAYER]
    assert [u.type for u in units] == ["warrior"] * SKIRMISH_ESCORT
    camp = [u for u in game.units.values() if u.owner == game.BARBARIANS]
    assert len(camp) == SKIRMISH_CAMP
    assert all(4 <= distance(u.coord, mine[0].coord) <= 5 for u in camp)
    assert not any(u.type == "settler" for u in game.units.values())


def test_episode_is_short():
    env, game = start(turns=100)
    assert env.observe().max_turns == SKIRMISH_MAX_TURNS
    # A later reset into another scenario gets the configured length back.
    env.reset("default", 0)
    assert env.observe().max_turns == 100


def test_same_seed_same_game_and_different_seeds_differ():
    def trace(seed):
        env, _ = start(seed)
        agent = GreedyAgent()
        agent.reset(seed)
        snap, hashes = env.observe(), []
        while not snap.done:
            hashes.append(snapshot_hash(snap))
            snap, _ = env.step(agent.act(snap).action)
        return hashes

    assert trace(1) == trace(1)
    assert trace(1) != trace(2)


def test_destroying_a_barbarian_scores_kill_points():
    env, game = start()
    warrior = next(u for u in game.units.values() if u.owner == game.PLAYER)
    barb = next(u for u in game.units.values() if u.owner == game.BARBARIANS)
    # Put a nearly dead barbarian next to the warrior and attack it.
    taken = {u.coord for u in game.units.values()}
    spot = next(
        n
        for n in neighbors(warrior.coord)
        if n not in taken and game.terrain[n] != "ocean" and game.terrain[n] != "mountains"
    )
    barb.coord = spot
    barb.hp = 1
    game._update_sight()
    before = env.observe().player.score
    env.step(MoveUnit(unit_id=warrior.id, to=spot))
    assert barb.id not in game.units
    assert game.kills == 1
    assert env.observe().player.score == before + KILL_POINTS


def test_kills_do_not_score_in_other_scenarios():
    env, game = start(scenario="default")
    before = game.score()
    game.kills = 5
    assert game.score() == before
