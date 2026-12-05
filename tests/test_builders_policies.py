"""Builders, tile improvements, chopping, policies and governments in the fake game."""

from napoleon.agents import GreedyAgent
from napoleon.env import CivEnv
from napoleon.fake.game import CHOP_PRODUCTION, FakeCivGame
from napoleon.hexgrid import neighbors
from napoleon.schema import (
    Coord,
    EndTurn,
    ImproveTile,
    RemoveFeature,
    SetGovernment,
    SetPolicy,
    SetProduction,
    UnitCommand,
)


def start():
    """A game with one founded city at the origin, plain land around it, and its env."""
    game = FakeCivGame(max_turns=100)
    env = CivEnv(game)
    snap = env.reset("default", 0)
    settler = next(u for u in snap.units if u.type == "settler")
    env.step(UnitCommand(unit_id=settler.id, command="found_city"))
    for c in game.terrain:
        game.features.pop(c, None)
        game.resources.pop(c, None)
    game._yield_cache.clear()
    return env, game


def builder_at(env, game, coord, terrain="grassland", charges=3):
    game.terrain[coord] = terrain
    game.features.pop(coord, None)
    game.resources.pop(coord, None)
    unit = game._new_unit("builder", coord)
    unit.charges = charges
    game._snapshot = None
    game._tiles.clear()
    game._yield_cache.clear()
    return unit


def learn(game, *techs):
    game.tech.completed.extend(techs)
    game._snapshot = None


def tile(snap, coord):
    return next(t for t in snap.tiles if t.coord == coord)


def city_yields(env):
    return env.observe().cities[0].yields


def test_a_city_can_build_a_builder_and_it_has_charges():
    env, game = start()
    city = env.observe().cities[0]
    assert SetProduction(city_id=city.id, item="builder") in env.observe().legal_actions
    env.step(SetProduction(city_id=city.id, item="builder"))
    for _ in range(40):
        if any(u.type == "builder" for u in env.observe().units):
            break
        snap = env.observe()
        for b in snap.blockers:
            if b.kind == "unit_needs_orders":
                env.step(UnitCommand(unit_id=b.ref_id, command="skip"))
        game.tech.current = game.tech.current or "pottery"
        game.civics.current = game.civics.current or "code_of_laws"
        game.apply(EndTurn())
    builder = next(u for u in env.observe().units if u.type == "builder")
    assert builder.charges == 3 and builder.max_moves == 2


def test_only_a_builder_on_owned_land_gets_builder_actions():
    env, game = start()
    learn(game, "pottery")
    near = neighbors(Coord(q=0, r=0))[0]
    b = builder_at(env, game, near)
    acts = env.observe().legal_actions
    assert ImproveTile(unit_id=b.id, improvement="farm") in acts
    # A warrior gets none, and neither does a builder outside any border.
    assert not any(isinstance(a, ImproveTile) and a.unit_id != b.id for a in acts), (
        "only the builder improves"
    )
    far = Coord(q=-6, r=3)
    out = builder_at(env, game, far)
    assert not any(
        isinstance(a, ImproveTile | RemoveFeature) and a.unit_id == out.id
        for a in env.observe().legal_actions
    )


def test_illegal_builder_actions_are_errors_and_change_nothing():
    env, game = start()
    near = neighbors(Coord(q=0, r=0))[0]
    b = builder_at(env, game, near)  # pottery not known: no farm
    warrior = next(u for u in env.observe().units if u.type == "warrior")
    for bad in (
        ImproveTile(unit_id=b.id, improvement="farm"),
        ImproveTile(unit_id=b.id, improvement="mine"),
        ImproveTile(unit_id=b.id, improvement="spaceport"),
        ImproveTile(unit_id=warrior.id, improvement="farm"),
        RemoveFeature(unit_id=b.id),  # nothing to remove
        RemoveFeature(unit_id=warrior.id),
    ):
        before = env.observe()
        _, r = env.step(bad)
        assert not r.ok and r.error
        assert env.observe() == before


def test_an_improvement_changes_the_tile_and_the_city_yield():
    env, game = start()
    learn(game, "pottery")
    near = neighbors(Coord(q=0, r=0))[0]
    # Make the improved tile the one the city works: everything else is desert.
    for c in game.terrain:
        if c not in (Coord(q=0, r=0), near) and game.terrain[c] != "ocean":
            game.terrain[c] = "desert"
    b = builder_at(env, game, near, "plains")
    before = city_yields(env)
    _, r = env.step(ImproveTile(unit_id=b.id, improvement="farm"))
    assert r.ok
    snap = env.observe()
    assert tile(snap, near).improvement == "farm"
    assert snap.cities[0].yields.food == before.food + 1
    # It was the builder's turn; the charge is spent and the tile cannot take a second one.
    assert next(u for u in snap.units if u.id == b.id).charges == 2
    assert not any(isinstance(a, ImproveTile) for a in snap.legal_actions)


def test_a_mine_needs_hills_and_mining_and_a_resource_improvement_needs_its_resource():
    env, game = start()
    near = neighbors(Coord(q=0, r=0))[0]
    b = builder_at(env, game, near, "hills")
    assert not any(isinstance(a, ImproveTile) for a in env.observe().legal_actions)
    learn(game, "mining")
    assert ImproveTile(unit_id=b.id, improvement="mine") in env.observe().legal_actions
    assert ImproveTile(unit_id=b.id, improvement="quarry") not in env.observe().legal_actions
    game.resources[near] = "stone"
    game._snapshot = None
    acts = env.observe().legal_actions
    assert ImproveTile(unit_id=b.id, improvement="quarry") in acts
    assert ImproveTile(unit_id=b.id, improvement="mine") not in acts


def test_a_builder_is_used_up_after_its_charges():
    env, game = start()
    learn(game, "pottery")
    b = builder_at(env, game, neighbors(Coord(q=0, r=0))[0], charges=1)
    env.step(ImproveTile(unit_id=b.id, improvement="farm"))
    assert b.id not in {u.id for u in env.observe().units}


def test_a_feature_blocks_improvement_until_it_is_removed_and_gives_production():
    env, game = start()
    learn(game, "pottery")
    near = neighbors(Coord(q=0, r=0))[0]
    b = builder_at(env, game, near, "plains")
    game.features[near] = "woods"
    game._snapshot = None
    game._tiles.clear()
    snap = env.observe()
    assert tile(snap, near).feature == "woods"
    assert RemoveFeature(unit_id=b.id) in snap.legal_actions
    assert not any(isinstance(a, ImproveTile) for a in snap.legal_actions)
    progress = snap.cities[0].production_progress
    _, r = env.step(RemoveFeature(unit_id=b.id))
    assert r.ok
    snap = env.observe()
    assert tile(snap, near).feature is None
    assert snap.cities[0].production_progress == progress + CHOP_PRODUCTION
    assert next(u for u in snap.units if u.id == b.id).charges == 2
    # Next turn the cleared tile takes a farm.
    game.apply(EndTurn()) if not snap.blockers else None
    game.units[b.id].moves_left = 2
    game._snapshot = None
    assert ImproveTile(unit_id=b.id, improvement="farm") in env.observe().legal_actions


def test_chopping_feeds_the_nearest_city():
    env, game = start()
    far_city = game._new_city(game.PLAYER, Coord(q=-4, r=0))
    far_city.production = "warrior"
    near_tile = Coord(q=-3, r=0)  # next to the new city, two from the capital
    b = builder_at(env, game, near_tile, "plains")
    game.features[near_tile] = "woods"
    game._snapshot = None
    capital = next(c for c in game.cities.values() if c.is_capital)
    env.step(RemoveFeature(unit_id=b.id))
    assert far_city.production_progress == CHOP_PRODUCTION
    assert capital.production_progress == 0


def test_policy_slots_block_the_turn_until_filled():
    env, game = start()
    snap = env.observe()
    assert snap.government.current == "chiefdom"
    assert [(s.type, s.policy) for s in snap.government.slots] == [
        ("economic", None),
        ("military", None),
    ]
    assert not any(b.kind == "policy_needed" for b in snap.blockers)  # nothing to slot yet
    game.civics.completed.append("code_of_laws")
    game._snapshot = None
    snap = env.observe()
    assert snap.government.unlocked == ("colonization", "discipline")
    assert [b.ref_id for b in snap.blockers if b.kind == "policy_needed"] == [0, 1]
    assert EndTurn() not in snap.legal_actions
    fits = {a for a in snap.legal_actions if isinstance(a, SetPolicy)}
    assert fits == {
        SetPolicy(slot=0, policy="colonization"),
        SetPolicy(slot=1, policy="discipline"),
    }
    _, r = env.step(EndTurn())
    assert not r.ok and "blocked" in r.error
    for slot, policy in ((0, "colonization"), (1, "discipline")):
        _, r = env.step(SetPolicy(slot=slot, policy=policy))
        assert r.ok
    snap = env.observe()
    assert [s.policy for s in snap.government.slots] == ["colonization", "discipline"]
    assert not any(b.kind == "policy_needed" for b in snap.blockers)


def test_illegal_policy_actions_change_nothing():
    env, game = start()
    game.civics.completed.append("code_of_laws")
    game._snapshot = None
    for bad in (
        SetPolicy(slot=0, policy="urban_planning"),  # not unlocked yet
        SetPolicy(slot=0, policy="discipline"),  # military card in an economic slot
        SetPolicy(slot=5, policy="colonization"),  # no such slot
        SetPolicy(slot=0, policy="nonsense"),
        SetGovernment(government="classical_republic"),  # locked
        SetGovernment(government="nonsense"),
    ):
        before = env.observe()
        _, r = env.step(bad)
        assert not r.ok
        assert env.observe() == before
    env.step(SetPolicy(slot=0, policy="colonization"))
    _, r = env.step(SetPolicy(slot=1, policy="colonization"))  # already slotted elsewhere
    assert not r.ok


def test_policy_effects():
    env, game = start()
    game.civics.completed.extend(["code_of_laws", "craftsmanship", "early_empire"])
    game._snapshot = None
    base = city_yields(env)
    env.step(SetPolicy(slot=0, policy="urban_planning"))
    assert city_yields(env).production == base.production + 1
    env.step(SetPolicy(slot=0, policy="tax_collection"))  # replaces it
    assert city_yields(env).gold == base.gold + 2
    assert city_yields(env).production == base.production
    # Colonization speeds a settler by half.
    env.step(SetPolicy(slot=0, policy="colonization"))
    city = next(c for c in game.cities.values() if c.owner == game.PLAYER)
    city.production = "settler"
    city.production_progress = 0
    prod = city_yields(env).production
    game.civics.current = None
    game.tech.current = "pottery"
    game.apply(EndTurn())
    assert city.production_progress == prod * 1.5


def test_a_new_government_is_a_blocker_and_can_be_taken_or_kept():
    env, game = start()
    game.civics.current = "code_of_laws"
    game.civics.progress = 19.9
    game.apply(EndTurn())
    snap = env.observe()
    assert "oligarchy" in snap.government.available
    assert any(b.kind == "policy_needed" and b.ref_id is None for b in snap.blockers)
    keep = SetGovernment(government="chiefdom")
    assert keep in snap.legal_actions  # keeping it is how you decline
    _, r = env.step(SetGovernment(government="oligarchy"))
    assert r.ok
    snap = env.observe()
    assert snap.government.current == "oligarchy"
    assert [s.type for s in snap.government.slots] == ["economic", "economic", "military"]
    assert not any(b.ref_id is None and b.kind == "policy_needed" for b in snap.blockers)

    # Declining clears the blocker too, and keeping is not offered afterwards.
    env2, game2 = start()
    game2.civics.current = "code_of_laws"
    game2.civics.progress = 19.9
    game2.apply(EndTurn())
    _, r = env2.step(SetGovernment(government="chiefdom"))
    assert r.ok
    snap = env2.observe()
    assert not any(b.ref_id is None and b.kind == "policy_needed" for b in snap.blockers)
    assert SetGovernment(government="chiefdom") not in snap.legal_actions
    assert SetGovernment(government="oligarchy") in snap.legal_actions  # can still switch


def test_changing_government_keeps_the_policies_that_still_fit():
    env, game = start()
    game.civics.completed.append("code_of_laws")
    game._snapshot = None
    env.step(SetPolicy(slot=0, policy="colonization"))
    env.step(SetPolicy(slot=1, policy="discipline"))
    game.offered.add("oligarchy")
    game._snapshot = None
    env.step(SetGovernment(government="oligarchy"))
    slots = env.observe().government.slots
    assert [s.policy for s in slots] == ["colonization", None, "discipline"]


def test_greedy_builds_builders_improves_tiles_and_slots_policies():
    for seed in range(3):
        env = CivEnv(FakeCivGame(max_turns=100))
        snap = env.reset("default", seed)
        agent = GreedyAgent()
        agent.reset(seed)
        kinds: set[str] = set()
        most_cities = 0
        while not snap.done:
            d = agent.act(snap)
            snap, r = env.step(d.action)
            assert r.ok, (d.action, r.error)
            kinds.add(d.action.type)
            most_cities = max(most_cities, len(snap.cities))
        assert {"improve_tile", "set_policy", "set_government"} <= kinds
        assert any(t.improvement for t in snap.tiles)
        assert most_cities >= 4
        assert any(s.policy for s in snap.government.slots)


def test_new_actions_do_not_break_rl_features_or_prompts():
    import numpy as np

    from napoleon.agents.prompting import SYSTEM_PROMPT, render_snapshot
    from napoleon.rl.features import DIM, step_features

    env, game = start()
    learn(game, "pottery")
    game.civics.completed.append("code_of_laws")
    b = builder_at(env, game, neighbors(Coord(q=0, r=0))[0])
    snap = env.observe()
    types = {a.type for a in snap.legal_actions}
    assert {"improve_tile", "set_policy"} <= types
    phi, _ = step_features(snap)
    assert phi.shape == (len(snap.legal_actions), DIM) and np.isfinite(phi).all()
    text = render_snapshot(snap)
    assert f"charges {b.charges}" in text and "Government: chiefdom" in text
    assert "improve_tile" in SYSTEM_PROMPT and "set_policy" in SYSTEM_PROMPT
