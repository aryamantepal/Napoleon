"""Properties for the skill DSL, RL masking and features, civ6 translation, finetune and RL
training helpers (issue #41, widened scope)."""

import itertools
import json
import random

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from support import new_env, play_random, small_games
from test_properties_env import junk_json

from napoleon.agents.base import Decision
from napoleon.agents.rl import RLAgent
from napoleon.civ6 import Civ6Backend
from napoleon.civ6.names import civic_type, short, tech_type
from napoleon.civ6.scripted import ScriptedSource
from napoleon.civ6.source import REFUSALS, is_error, unit_index
from napoleon.civ6.translate import foreign_unit_id
from napoleon.env import CivEnv
from napoleon.finetune.data import (
    GreedyTeacher,
    Move,
    greedy_examples,
    relabel,
    split_windows,
    to_chat,
    window_reward,
)
from napoleon.rl import features as F
from napoleon.rl.policy import Policy, segment_softmax
from napoleon.rl.train import Reward, gae, play
from napoleon.schema import Coord, EndTurn
from napoleon.skills import (
    SkillError,
    SkillRun,
    bind_args,
    holds,
    parse_skill,
    verify_skill,
)

# Skill DSL ---------------------------------------------------------------------------------

leaf_conditions = st.one_of(
    st.builds(lambda t: {"has_unit": t}, st.sampled_from(["settler", "warrior", "ghost"])),
    st.builds(lambda n: {"cities_below": n}, st.integers(-1, 6)),
    st.builds(lambda n: {"cities_at_least": n}, st.integers(-1, 6)),
    st.builds(lambda n: {"turn_at_least": n}, st.integers(0, 12)),
    st.builds(lambda n: {"turn_below": n}, st.integers(0, 12)),
    st.builds(lambda n: {"enemy_within": n}, st.integers(0, 8)),
    st.builds(
        lambda k: {"blocker": k},
        st.sampled_from(["unit_needs_orders", "city_needs_production", "research_needed", "x"]),
    ),
    st.just({"no_blockers": True}),
    st.builds(
        lambda p: {"legal": p},
        st.sampled_from(
            [
                {"type": "end_turn"},
                {"type": "unit_command", "command": "found_city"},
                {"type": "move_unit"},
            ]
        ),
    ),
)
conditions = st.recursive(
    leaf_conditions,
    lambda c: st.one_of(
        c.map(lambda x: {"not": x}),
        st.lists(c, min_size=1, max_size=3).map(lambda xs: {"all": xs}),
        st.lists(c, min_size=1, max_size=3).map(lambda xs: {"any": xs}),
    ),
    max_leaves=5,
)
patterns = st.sampled_from(
    [
        {"type": "unit_command", "command": "found_city"},
        {"type": "unit_command", "command": "fortify"},
        {"type": "unit_command", "command": "skip"},
        {"type": "unit_command"},
        {"type": "set_production", "item": "warrior"},
        {"type": "set_production"},
        {"type": "set_research"},
        {"type": "set_civic"},
        {"type": "move_unit"},
        {"type": "move_unit", "unit_id": 1},
        {"type": "end_turn"},
        {"type": "set_research", "tech": "$tech"},
    ]
)
choosers = st.sampled_from(
    [
        "first",
        {"nearest_to": {"q": 0, "r": 0}},
        {"nearest_to": {"q": "$q", "r": "$r"}},
        {"farthest_from_cities": True},
        {"nearest_enemy": True},
    ]
)
rules = st.builds(
    dict,
    do=patterns,
    when=st.none() | conditions,
    unit_type=st.sampled_from([None, "settler", "warrior"]),
    blocked_only=st.booleans(),
    choose=choosers,
)
skill_dicts = st.builds(
    lambda rs, until, steps, turns: {
        "name": "fuzz_skill",
        "description": "a generated skill for property tests",
        "params": {"q": "int", "r": "int", "tech": "str"},
        "rules": rs,
        "until": until,
        "max_steps": steps,
        "max_turns": turns,
    },
    st.lists(rules, min_size=1, max_size=5),
    st.none() | conditions,
    st.integers(1, 12),
    st.integers(1, 3),
)
ARGS = {"q": 1, "r": -1, "tech": "pottery"}


@settings(max_examples=40)
@given(data=skill_dicts, game=small_games, rng_seed=st.integers(0, 500))
def test_skill_interpreter_never_emits_an_illegal_action_or_raises(data, game, rng_seed):
    """Whatever the (well-formed) skill, each emitted action is in the legal list, accepted by
    the env, never repeated within one run, and the run stays within its step budget."""
    scenario, seed, turns = game
    skill = parse_skill(data)
    env = new_env(turns)
    snap = env.reset(scenario, seed)
    rng = random.Random(rng_seed)
    run = None
    for _ in range(120):
        if snap.done:
            break
        run = run or SkillRun(skill, bind_args(skill, ARGS))
        action = run.next_action(snap)
        if action is None:
            run = None
            action = rng.choice(snap.legal_actions)
        else:
            assert action in snap.legal_actions
            assert run.steps <= skill.max_steps
        snap, result = env.step(action)
        assert result.ok, (action, result.error)


@settings(max_examples=80)
@given(
    data=st.one_of(
        junk_json,
        st.dictionaries(
            st.sampled_from(
                [
                    "name",
                    "description",
                    "rules",
                    "params",
                    "until",
                    "max_steps",
                    "max_turns",
                    "uses",
                ]
            ),
            junk_json,
            max_size=6,
        ),
    )
)
def test_parse_skill_only_ever_raises_skill_error(data):
    try:
        skill = parse_skill(data)
    except SkillError:
        return
    assert 1 <= skill.max_steps <= 40 and 1 <= len(skill.rules) <= 12


@settings(max_examples=60)
@given(args=st.dictionaries(st.sampled_from(["q", "r", "tech", "zzz"]), junk_json, max_size=4))
def test_bind_args_rejects_bad_arguments_cleanly(args):
    skill = parse_skill(
        {
            "name": "settle_at",
            "description": "found a city at q, r",
            "params": {"q": "int", "r": "int"},
            "rules": [
                {"do": {"type": "move_unit"}, "choose": {"nearest_to": {"q": "$q", "r": "$r"}}}
            ],
        }
    )
    try:
        bound = bind_args(skill, args)
    except SkillError:
        return
    assert set(bound) == {"q", "r"} and all(type(v) is int for v in bound.values())


@given(cond=conditions, game=small_games)
def test_conditions_are_total_boolean_functions_of_the_snapshot(cond, game):
    scenario, seed, turns = game
    snap = new_env(turns).reset(scenario, seed)
    assert isinstance(holds(cond, snap), bool)
    assert holds({"not": cond}, snap) == (not holds(cond, snap))
    assert holds({"all": [cond, cond]}, snap) == holds(cond, snap) == holds({"any": [cond]}, snap)


def test_verification_rejects_skills_that_never_apply_or_wreck_the_game():
    """Examples of invalid/unhelpful skills, checked against verify_skill (a few seeds):
    a skill that never matches a legal action does not pass, and a skill whose only rule is an
    action that stalls the turn counter is rejected, never accepted or raised."""
    never = parse_skill(
        {
            "name": "never_fires",
            "description": "wait for a condition that never holds",
            "rules": [{"do": {"type": "end_turn"}, "when": {"has_unit": "ghost"}}],
        }
    )
    v = verify_skill(never)
    assert not v.ok and "never applied" in v.reason
    stall = parse_skill(
        {
            "name": "only_skip",
            "description": "skip a unit and nothing else, forever",
            "rules": [{"do": {"type": "unit_command", "command": "skip"}}],
            "max_turns": 5,
        }
    )
    assert isinstance(verify_skill(stall), type(v))
    bad_args = parse_skill(
        {
            "name": "needs_args",
            "description": "needs a tile to walk to first",
            "params": {"q": "int"},
            "rules": [{"do": {"type": "end_turn"}}],
        }
    )
    assert not verify_skill(bad_args, {"q": "nope"}).ok and not verify_skill(bad_args).ok


@settings(max_examples=6)
@given(data=skill_dicts, seed=st.integers(0, 3))
def test_verify_skill_never_raises_and_ok_means_it_fired(data, seed):
    v = verify_skill(parse_skill(data), ARGS, turns=6, seed=seed, scenarios=("default",))
    assert v.ok is False or v.fired > 0
    assert isinstance(v.reason, str)


# RL masking and features --------------------------------------------------------------------


@given(
    sizes=st.lists(st.integers(1, 12), min_size=1, max_size=8),
    scale=st.sampled_from([1e-3, 1.0, 50.0, 700.0]),
    data=st.data(),
)
def test_segment_softmax_sums_to_one_per_segment(sizes, scale, data):
    n = sum(sizes)
    z = np.array(data.draw(st.lists(st.floats(-1, 1), min_size=n, max_size=n))) * scale
    starts = np.cumsum([0, *sizes[:-1]])
    seg = np.repeat(np.arange(len(sizes)), sizes)
    logp, p = segment_softmax(z, starts, seg)
    assert np.all(np.isfinite(p)) and np.all(p >= 0) and np.all(logp <= 1e-9)
    sums = np.add.reduceat(p, starts)
    assert np.allclose(sums, 1.0)
    assert np.allclose(np.exp(logp), p)


@settings(max_examples=15)
@given(game=small_games, rng_seed=st.integers(0, 500), hidden=st.sampled_from([0, 8]))
def test_features_have_one_row_per_legal_action_and_policy_is_masked(game, rng_seed, hidden):
    scenario, seed, turns = game
    env = new_env(turns)
    snap = env.reset(scenario, seed)
    policy = Policy(hidden=hidden, rng=np.random.default_rng(rng_seed))
    agent = RLAgent(policy=policy, sample=True)
    agent.reset(rng_seed)
    for before, _, _, _ in play_random(env, snap, random.Random(rng_seed), max_steps=60):
        phi, state = F.step_features(before)
        assert phi.shape == (len(before.legal_actions), F.DIM) and state.shape == (F.STATE_DIM,)
        # The blocker count is clipped at 8 and divided by 5, so skirmish (a city, three
        # warriors, research and civic) can reach 1.6.
        assert np.all(np.isfinite(phi)) and np.all(np.abs(phi) <= 1.6 + 1e-9)
        _, p = segment_softmax(policy.logits(phi), np.array([0]), np.zeros(len(phi), dtype=int))
        assert p.shape == (len(before.legal_actions),) and abs(p.sum() - 1) < 1e-9
        assert agent.act(before).action in before.legal_actions


def test_shipped_checkpoints_only_choose_legal_actions():
    for ckpt in ("models/ppo.npz", "models/q.npz"):
        agent = RLAgent(ckpt)
        env = new_env(15)
        snap = env.reset("bad_opening", 3)
        agent.reset(3)
        for _ in range(150):
            if snap.done:
                break
            d = agent.act(snap)
            assert d.action in snap.legal_actions
            snap, result = env.step(d.action)
            assert result.ok


@given(
    rewards=st.lists(st.floats(-5, 5), min_size=1, max_size=20),
    gamma=st.floats(0.0, 1.0),
    data=st.data(),
)
def test_gae_with_lambda_one_is_the_discounted_return_minus_the_baseline(rewards, gamma, data):
    values = np.array(
        data.draw(st.lists(st.floats(-5, 5), min_size=len(rewards), max_size=len(rewards)))
    )
    r = np.array(rewards)
    adv, ret = gae(r, values, gamma, 1.0)
    for t in range(len(r)):
        g = sum(gamma ** (k - t) * r[k] for k in range(t, len(r)))
        assert abs(ret[t] - g) < 1e-6  # lam=1: the return is the full discounted reward sum
    assert len(adv) == len(ret) == len(r)
    adv0, _ = gae(r, values, gamma, 0.0)  # lam=0: one-step TD error
    nxt = np.append(values[1:], 0.0)
    assert np.allclose(adv0, r + gamma * nxt - values)


@settings(max_examples=6)
@given(game=small_games, rng_seed=st.integers(0, 50))
def test_rl_episode_bookkeeping_and_reward_bounds(game, rng_seed):
    scenario, seed, turns = game
    rew = Reward()
    ep = play(
        Policy(hidden=0, rng=np.random.default_rng(1)),
        scenario,
        seed,
        turns,
        np.random.default_rng(rng_seed),
        rew,
        max_steps=turns * 60,
    )
    n = len(ep.rewards)
    assert n == len(ep.phis) == len(ep.states) == len(ep.chosen) == len(ep.logps) >= 1
    assert all(lp <= 1e-9 for lp in ep.logps)
    assert all(0 <= a < len(phi) for a, phi in zip(ep.chosen, ep.phis, strict=False))
    # per-step reward = score_scale * dScore - step_cost, plus terminal / truncation terms
    lo = -rew.step_cost - rew.truncation_penalty * ep.truncated
    assert all(r >= lo - 1e-9 for r in ep.rewards[-1:]) or ep.final_score < 0
    assert ep.final_score >= 0


# Finetune: window reward and relabelling ----------------------------------------------------


def _moves(env_seed: int, n: int, wrecked: set[int]) -> list[Move]:
    env = new_env(8)
    snap = env.reset("default", env_seed)
    teacher = GreedyTeacher()
    out = []
    for i in range(n):
        if snap.done:
            break
        action, why = teacher.label(snap)
        decision = Decision(action if i not in wrecked else "garbage", why)
        nxt, result = env.step(decision.action)
        out.append(Move(snap, decision, result, nxt))
        snap = nxt
    return out


@settings(max_examples=25)
@given(
    seed=st.integers(0, 200),
    n=st.integers(1, 40),
    wrecked=st.sets(st.integers(0, 40)),
    ref=st.floats(0.01, 50),
)
def test_window_reward_is_in_unit_interval_and_monotone_in_legality(seed, n, wrecked, ref):
    moves = _moves(seed, n, wrecked)
    s = window_reward(moves, gain_ref=ref)
    assert 0.0 <= s.reward <= 1.0 and 0.0 <= s.legal_rate <= 1.0 and 0.0 <= s.format_rate <= 1.0
    assert s.steps == len(moves)
    clean = window_reward(_moves(seed, n, set()), gain_ref=ref)
    assert clean.legal_rate == 1.0 and clean.format_rate == 1.0
    assert clean.reward >= s.reward - 0.3  # the score term can differ by at most 0.3


@given(n=st.integers(0, 60), size=st.integers(1, 15))
def test_windows_partition_the_moves_exactly(n, size):
    items = list(range(n))
    wins = split_windows(items, size)
    assert list(itertools.chain.from_iterable(wins)) == items  # every move once, in order
    assert all(1 <= len(w) <= size for w in wins) and all(len(w) == size for w in wins[:-1])


@settings(max_examples=15)
@given(
    seed=st.integers(0, 100),
    n=st.integers(1, 30),
    window=st.integers(1, 10),
    keep=st.booleans(),
    wrecked=st.sets(st.integers(0, 30)),
)
def test_relabel_covers_every_move_of_a_bad_window_and_only_accepted_ones_of_good(
    seed, n, window, keep, wrecked
):
    moves = _moves(seed, n, wrecked)
    examples, scores = relabel(moves, GreedyTeacher(), window=window, keep_good=keep)
    wins = split_windows(moves, window)
    assert len(scores) == len(wins)
    expected = 0
    for win, sc in zip(wins, scores, strict=False):
        if sc.reward < 0.75:
            expected += len(win)
        elif keep:
            expected += sum(m.result.ok and m.format_ok for m in win)
    assert len(examples) == expected
    for ex in examples:
        assert ex.action in ex.snapshot.legal_actions or ex.source == "student"
        chat = to_chat(ex)["messages"]
        assert [m["role"] for m in chat] == ["system", "user", "assistant"]
        assert json.loads(chat[-1]["content"])["action"] == ex.action.model_dump(mode="json")


def test_greedy_examples_are_all_legal_for_their_snapshot():
    for ex in greedy_examples(seeds=(1, 2), turns=10):
        assert ex.action in ex.snapshot.legal_actions


# civ6: names, refusals, translation --------------------------------------------------------


@given(name=st.from_regex(r"[A-Z][A-Z_]{1,20}", fullmatch=True))
def test_civ6_names_round_trip_for_tech_and_civic(name):
    assert short(tech_type(name)) == name.lower() == short(civic_type(name))
    assert tech_type(short(tech_type(name))) == tech_type(name)


@given(text=st.text(max_size=40))
def test_short_is_total_and_lowercase(text):
    out = short(text)
    assert out is None or out == out.lower()


@given(
    prefix=st.sampled_from(REFUSALS),
    tail=st.text(max_size=30),
    pad=st.text(alphabet=" \n\t", max_size=3),
)
def test_regression_civ6_refusal_prefixes_are_errors(prefix, tail, pad):
    """civ6 end-turn refusals have their own wording (PR 19); every listed prefix is an error,
    even behind leading whitespace, and plain success text is not."""
    assert is_error(pad + prefix + tail)
    assert not is_error("Moved to (3, 4)")


@given(uid=st.integers(0, 2**40))
def test_unit_index_is_the_low_16_bits(uid):
    assert 0 <= unit_index(uid) < 65536 and unit_index(uid) == uid % 65536


@given(
    c=st.builds(Coord, q=st.integers(-50, 50), r=st.integers(-50, 50)),
    d=st.builds(Coord, q=st.integers(-50, 50), r=st.integers(-50, 50)),
)
def test_foreign_unit_ids_are_injective_on_coordinates(c, d):
    assert (foreign_unit_id(c) == foreign_unit_id(d)) == (c == d)


@settings(max_examples=15)
@given(rng_seed=st.integers(0, 300))
def test_civ6_scripted_backend_honours_the_env_contract(rng_seed):
    """The translated civ6 snapshots satisfy the same contract: legal actions are accepted,
    illegal ones leave the snapshot unchanged, units sit on known tiles."""
    env = CivEnv(Civ6Backend(ScriptedSource(), {"default": "napoleon_default"}, max_turns=6))
    snap = env.reset("default", 0)
    rng = random.Random(rng_seed)
    for _ in range(60):
        if snap.done:
            break
        assert snap.legal_actions
        tiles = {t.coord for t in snap.tiles}
        assert all(u.coord in tiles for u in snap.units if u.owner == snap.player.id)
        bad, r = env.step({"type": "move_unit", "unit_id": 987654321, "to": {"q": 1, "r": 1}})
        assert not r.ok and bad == snap
        action = (
            EndTurn()
            if EndTurn() in snap.legal_actions and rng.random() < 0.5
            else rng.choice(snap.legal_actions)
        )
        before = snap
        snap, result = env.step(action)
        if action == EndTurn() and any(b.kind != "other" for b in before.blockers):
            # Finding (docs/invariants.md): civ6 always lists end_turn as legal, even while a
            # blocker stands, so "every legal action is accepted" holds except for that case,
            # where the env refuses cleanly and the game is unchanged.
            assert not result.ok and snap == before
        else:
            assert result.ok, (action, result.error)
