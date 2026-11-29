from napoleon.agents import GreedyAgent
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.hexgrid import neighbors
from napoleon.schema import Coord
from napoleon.sites import GOOD_SITE, site_value, terrain_map, tile_value


def test_site_value_ranks_grassland_over_desert():
    at = Coord(q=0, r=0)
    green = {at: "grassland", **{c: "plains" for c in neighbors(at)}}
    sand = {at: "desert", **{c: "desert" for c in neighbors(at)}}
    assert site_value(green, at) == 4.0 and site_value(sand, at) == 0.0
    assert site_value({}, at) == 2.0  # unknown tiles count as average land
    assert tile_value("desert_hills") == 1.0 and tile_value("grassland_hills") == 3.0


def _first_city(scenario: str, seed: int):
    env = CivEnv(FakeCivGame(max_turns=12))
    snap, agent = env.reset(scenario, seed), GreedyAgent()
    agent.reset(seed)
    while not snap.done:
        mine = [c for c in snap.cities if c.owner == snap.player.id]
        if mine:
            return snap, mine[0]
        snap, _ = env.step(agent.act(snap).action)
    return snap, None


def test_greedy_walks_off_a_bad_opening_and_settles_good_land():
    for seed in range(5):
        snap, city = _first_city("bad_opening", seed)
        assert city is not None and snap.turn <= 5
        assert site_value(terrain_map(snap), city.coord) >= GOOD_SITE


def test_greedy_still_settles_a_good_start_on_turn_one():
    snap, city = _first_city("default", 0)
    assert city is not None and snap.turn == 1
