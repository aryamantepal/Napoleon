"""The opt-in ``civbench`` setup of the fake game (docs/fake-civbench.md)."""

import re

import pytest

from napoleon.agents.greedy import GreedyAgent
from napoleon.cli import main
from napoleon.env import CivEnv
from napoleon.fake import CIVBENCH, DEFAULT, SCENARIOS, SETUPS, FakeCivGame
from napoleon.fake.game import PRODUCTION, TECHS
from napoleon.hexgrid import distance, neighbors


def civbench(seed: int = 0, **kw) -> FakeCivGame:
    game = FakeCivGame(setup="civbench", **kw)
    game.reset("default", seed)
    return game


def test_defaults_are_untouched():
    game = FakeCivGame()
    assert (game.setup, game.radius, game.max_turns, game.rivals) == (DEFAULT, 7, 100, [1])
    assert DEFAULT.scenarios == SCENARIOS
    assert DEFAULT.pace == 1.0 and DEFAULT.tree_ends_game
    assert FakeCivGame(radius=9, max_turns=30).radius == 9
    with pytest.raises(ValueError, match="unknown scenario"):
        game.reset("nope", 0)


def test_unknown_setup_and_fixed_map():
    with pytest.raises(ValueError, match="unknown setup"):
        FakeCivGame(setup="huge")
    with pytest.raises(ValueError, match="fixes the map radius"):
        FakeCivGame(setup="civbench", radius=9)
    with pytest.raises(ValueError, match="unknown scenario"):
        FakeCivGame(setup="civbench").reset("skirmish", 0)
    assert set(SETUPS) == {"default", "civbench"}


def test_civbench_shape():
    game = civbench()
    assert game.max_turns == 330 and len(game.rivals) == 7
    assert 6900 <= len(game.terrain) <= 7100  # Standard: 106 x 66 = 6996 tiles
    land = {c for c, t in game.terrain.items() if t != "ocean"}
    assert 0.28 <= len(land) / len(game.terrain) <= 0.42
    # One continent: every land tile is reachable from any other over land.
    seen, todo = set(), [next(iter(land))]
    while todo:
        c = todo.pop()
        if c in seen:
            continue
        seen.add(c)
        todo += [n for n in neighbors(c) if n in land and n not in seen]
    assert seen == land
    # Eight players, all on land, spread apart.
    capitals = [c for c in game.cities.values() if c.is_capital]
    assert sorted(c.owner for c in capitals) == game.rivals
    settler = next(u for u in game.units.values() if u.owner == game.PLAYER and u.type == "settler")
    starts = [c.coord for c in capitals] + [settler.coord]
    assert all(game.terrain[s] != "ocean" for s in starts)
    assert min(distance(a, b) for i, a in enumerate(starts) for b in starts[i + 1 :]) >= 8


def test_civbench_pace_scales_costs_only_there():
    game = civbench()
    assert game.tech.spec["pottery"][0] == round(TECHS["pottery"][0] * CIVBENCH.pace)
    assert game._cost("settler") == round(PRODUCTION["settler"][0] * CIVBENCH.pace)
    small = FakeCivGame()
    small.reset("default", 0)
    assert small.tech.spec is TECHS and small._cost("settler") == PRODUCTION["settler"][0]


def test_civbench_is_deterministic_and_seeded():
    def terrain(seed):
        return civbench(seed).terrain

    assert terrain(3) == terrain(3)
    assert terrain(3) != terrain(4)


def test_finishing_the_tree_ends_only_the_small_game():
    for setup, over in (("default", True), ("civbench", False)):
        game = FakeCivGame(setup=setup)
        game.reset("default", 0)
        game.tech.completed = list(TECHS)
        assert game._done() is over


def test_contacts_name_each_rival_met():
    game = civbench()
    capitals = {c.owner: c for c in game.cities.values() if c.is_capital}
    assert game.snapshot().contacts == ()
    for rid in (1, 3):
        game.units[next(iter(game.units))].coord = capitals[rid].coord
        game._snapshot = None
        game._update_sight()
    names = {c.player_id: c.civ for c in game.snapshot().contacts}
    assert names == {1: "Carthage", 3: game._civ(3)} and game._civ(3) != "Carthage"


def test_a_short_civbench_game_plays_to_the_end():
    env = CivEnv.fake("civbench", max_turns=15)
    snap = env.reset("default", 1)
    agent = GreedyAgent()
    agent.reset(1)
    steps = 0
    while not snap.done and steps < 2000:
        snap, result = env.step(agent.act(snap).action)
        assert result.ok
        steps += 1
    assert snap.done and snap.turn == 16 and snap.max_turns == 15
    assert len(snap.cities) >= 1


def test_rivals_expand_and_score_in_civbench():
    game = civbench()
    for _ in range(45):
        game._end_turn()
    assert all(sum(c.owner == r for c in game.cities.values()) >= 2 for r in game.rivals)
    assert all(s > 0 for s in game.rival_scores.values())


def test_cli_run_civbench(tmp_path, capsys):
    out = tmp_path / "run.jsonl"
    args = ["run", "--backend", "fake", "--setup", "civbench", "--turns", "6", "--out", str(out)]
    assert main(args) == 0
    assert re.search(r'"max_turns":\s*6\b', out.read_text())
    assert main(["run", "--backend", "civ6-scripted", "--setup", "civbench"]) == 2
    assert main([*args, "--scenario", "skirmish"]) == 2
    assert "only the scenarios" in capsys.readouterr().err


def test_cli_default_turns_unchanged(tmp_path):
    out = tmp_path / "run.jsonl"
    assert main(["run", "--max-steps", "1", "--out", str(out)]) == 0
    assert re.search(r'"max_turns":\s*100\b', out.read_text())
