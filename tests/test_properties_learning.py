"""Invariants for the learning machinery: harness guardrails, refiner, fewshot selection,
reflexion memory, the skill library and usage accounting (issue #41, widened scope)."""

import json
import string

from hypothesis import given, settings
from hypothesis import strategies as st
from support import new_env
from test_properties_env import junk_json

from napoleon import harness as hx
from napoleon.agents.reflexion import Reflection, ReflectionMemory, digest_run, lessons_text
from napoleon.fewshot import FewShot, greedy_demos, render_summary, situation_features
from napoleon.llm import LLMResponse, ScriptedClient
from napoleon.recording import load_run
from napoleon.refiner import (
    Refiner,
    RollbackPolicy,
    Schedule,
    StepLog,
    clip,
    parse_edits,
    parse_markdown,
    stall_flags,
    window_stats,
)
from napoleon.runner import run_game
from napoleon.skills import Skill, SkillLibrary, Verification, parse_skill, tokens
from napoleon.usage import Pricing, Usage, total_usage

ok_verifier = lambda skill, args: Verification(True, "ok", 1)  # noqa: E731
LIMITS = hx.Limits()

big_text = st.text(max_size=900)
junk_item = st.one_of(
    junk_json,
    st.fixed_dictionaries(
        {},
        optional={
            "id": junk_json,
            "name": st.text(max_size=300),
            "title": st.text(max_size=300),
            "content": st.text(max_size=1500),
            "description": st.text(max_size=400),
            "directive": st.text(max_size=1500),
            "importance": junk_json,
            "effectiveness": junk_json,
            "max_turns": junk_json,
            "allowed_tools": st.lists(junk_json | st.sampled_from(hx.TOOL_WHITELIST), max_size=10),
            "params": junk_json,
            "rules": junk_json,
            "example_args": junk_json,
        },
    ),
)


def check_harness(h: hx.Harness, limits: hx.Limits = LIMITS):
    assert len(h.prompt) <= max(limits.max_prompt_chars, len(hx.DEFAULT_PROMPT))
    assert len(h.skills) <= limits.max_skills
    assert len(h.subagents) <= limits.max_subagents
    assert len(h.memory) <= limits.max_memory
    ids = [x.id for x in (*h.skills, *h.subagents, *h.memory)]
    assert len(set(ids)) == len(ids) and all(i < h.next_id for i in ids)
    for m in h.memory:
        assert 1 <= m.importance <= 5 and len(m.content) <= limits.max_memory_chars
        assert len(m.title) <= 80
    for g in h.subagents:
        assert 1 <= g.max_turns <= hx.MAX_SUBAGENT_TURNS
        assert set(g.allowed_tools) <= set(hx.TOOL_WHITELIST)
        assert len(g.directive) <= limits.max_directive_chars
    for s in h.skills:
        assert 0.0 <= s.effectiveness <= 1.0 and s.uses >= s.failures >= 0
    assert hx.Harness.model_validate_json(h.model_dump_json()) == h


EDITS = [
    lambda h, it: hx.add_memory(h, it, LIMITS),
    lambda h, it: hx.update_memory(h, it, LIMITS),
    lambda h, it: hx.retire_memory(h, it),
    lambda h, it: hx.add_subagent(h, it, LIMITS),
    lambda h, it: hx.update_subagent(h, it, LIMITS),
    lambda h, it: hx.retire_subagent(h, it),
    lambda h, it: hx.add_skill(h, it, LIMITS, ok_verifier),
    lambda h, it: hx.update_skill(h, it),
    lambda h, it: hx.retire_skill(h, it),
    lambda h, it: hx.set_prompt(h, it if isinstance(it, str) else json.dumps(it), LIMITS),
]


@settings(max_examples=60)
@given(ops=st.lists(st.tuples(st.integers(0, len(EDITS) - 1), junk_item), max_size=25))
def test_harness_edits_never_raise_and_keep_every_cap(ops):
    """Any sequence of edits with junk arguments leaves the harness inside its limits (size
    caps, tool whitelist, turn clamp, importance 1..5, unique ids) and serialisable."""
    h = hx.Harness()
    for which, item in ops:
        out = EDITS[which](h, item)
        assert out and all(
            isinstance(o, str) and o.split(":")[0] in ("ok", "rejected", "unchanged")
            for o in (out if isinstance(out, list) else [out])
        )
        check_harness(h)


@given(
    tools=st.lists(junk_json | st.sampled_from(hx.TOOL_WHITELIST + ("rm_rf", "shell")), max_size=12)
    | junk_json
)
def test_clamp_tools_only_keeps_the_whitelist(tools):
    kept, dropped = hx.clamp_tools(tools)
    assert set(kept) <= set(hx.TOOL_WHITELIST) and len(kept) == len(set(kept))
    assert not set(dropped) & set(hx.TOOL_WHITELIST)


@given(outcomes=st.lists(st.booleans(), max_size=60))
def test_skill_effectiveness_stays_in_unit_interval(outcomes):
    h = hx.Harness()
    s = parse_skill(
        {
            "name": "tidy_up",
            "description": "end the turn when allowed",
            "rules": [{"do": {"type": "end_turn"}}],
        }
    )
    h.skills.append(hx.SkillEntry(id=h.new_id(), name=s.name, description=s.description, body=s))
    for ok in outcomes:
        hx.record_skill_outcome(h, "tidy_up", ok)
        assert 0.0 <= h.skills[0].effectiveness <= 1.0
    assert h.skills[0].uses == len(outcomes)
    assert h.skills[0].failures == outcomes.count(False)


@given(text=big_text, limit=st.integers(1, 1000))
def test_set_prompt_respects_the_cap(text, limit):
    h = hx.Harness()
    hx.set_prompt(h, text, hx.Limits(max_prompt_chars=limit))
    assert h.prompt == hx.DEFAULT_PROMPT or len(h.prompt) <= limit


# Refiner -------------------------------------------------------------------------------------

step_logs = st.lists(
    st.builds(
        StepLog,
        step=st.integers(0, 500),
        turn=st.integers(1, 100),
        score=st.integers(0, 500),
        state=st.text(max_size=40),
        action=st.sampled_from(["a", "b", "c"]),
        ok=st.booleans(),
    ),
    max_size=40,
).map(lambda xs: sorted(xs, key=lambda s: (s.turn, s.step)))


@given(
    warmup=st.integers(0, 60),
    interval=st.integers(-3, 40),
    until=st.integers(0, 300),
    late=st.integers(-3, 200),
)
def test_schedule_due_never_raises_and_never_fires_before_warmup(warmup, interval, until, late):
    sch = Schedule(warmup=warmup, interval=interval, until=until, late_interval=late)
    fired = [s for s in range(0, 400) if sch.due(s)]
    assert all(s >= max(1, warmup) for s in fired)
    if warmup >= 1 and warmup <= until:
        assert fired and fired[0] == warmup


@given(w=step_logs)
def test_window_stats_and_stall_flags_are_in_bounds(w):
    st_ = window_stats(w)
    assert st_.steps == len(w) and 0.0 <= st_.illegal_rate <= 1.0
    flags = stall_flags(w)
    assert all(isinstance(f, str) and f for f in flags)


@given(a=step_logs, b=step_logs, pol=st.builds(RollbackPolicy, min_steps=st.integers(0, 20)))
def test_rollback_policy_never_blames_short_windows_or_improvements(a, b, pol):
    before, after = window_stats(a), window_stats(b)
    verdict = pol.worse(before, after)
    assert verdict is None or isinstance(verdict, str)
    if min(before.steps, after.steps) < pol.min_steps:
        assert verdict is None
    assert pol.worse(before, before) is None
    off = pol.model_copy(update={"enabled": False})
    assert off.worse(before, after) is None
    if after.illegal_rate <= before.illegal_rate and after.score_trend >= before.score_trend:
        assert verdict is None


@given(text=st.text(max_size=300), n=st.integers(1, 100))
def test_clip_is_bounded(text, n):
    assert len(clip(text, n)) <= n or len(" ".join(text.split())) <= n


@given(text=st.text(max_size=300) | junk_json.map(json.dumps))
def test_parse_edits_and_markdown_never_raise_unexpectedly(text):
    try:
        analysis, adds, updates, retires = parse_edits(text)
    except ValueError:
        pass
    else:
        assert isinstance(analysis, str)
        assert all(isinstance(x, dict) for x in adds + updates)
    out = parse_markdown(text)
    assert isinstance(out, str) and "<think>" not in out.lower()


@settings(max_examples=25)
@given(replies=st.lists(st.text(max_size=300) | junk_json.map(json.dumps), min_size=1, max_size=4))
def test_refiner_keeps_the_harness_in_bounds_under_garbage_replies(replies):
    """One pass failing must not stop the others, and no reply can break a cap or raise."""
    refiner = Refiner(ScriptedClient(replies), "FIXED", LIMITS, verifier=ok_verifier)
    base = hx.Harness()
    window = [StepLog(i, 1, 0, "s") for i in range(5)]
    out = refiner.refine(base, window)
    check_harness(out.harness)
    assert out.changed == (out.harness.generation == base.generation + 1)
    assert base == hx.Harness()  # the input harness is never mutated
    assert out.usage.calls <= 4


def test_refiner_cannot_widen_subagent_tools_or_turns():
    reply = json.dumps(
        {
            "add": [
                {
                    "name": "spy",
                    "description": "d",
                    "directive": "x",
                    "allowed_tools": ["shell", "inspect_unit"],
                    "max_turns": 999,
                }
            ]
        }
    )
    r = Refiner(ScriptedClient(["{}", reply, "{}", "{}"]), "F", LIMITS, verifier=ok_verifier)
    out = r.refine(hx.Harness(), [])
    (g,) = out.harness.subagents
    assert g.allowed_tools == ["inspect_unit"] and g.max_turns == hx.MAX_SUBAGENT_TURNS


# Few-shot ---------------------------------------------------------------------------------------

POOL = greedy_demos(seeds=(1, 2, 3), turns=12)


@given(
    k=st.integers(1, 8),
    seed=st.sampled_from([1, 2, 3, 99]),
    pick_from=st.integers(0, len(POOL) - 1),
)
def test_fewshot_never_shows_a_demo_from_the_seed_being_played(k, seed, pick_from):
    fs = FewShot(k, demos=POOL)
    fs.reset(seed)
    snap = POOL[pick_from].snapshot
    picked = fs.pick(snap)
    assert len(picked) <= k and all(d.seed != seed for d in picked)
    assert len({id(d) for d in picked}) == len(picked)
    assert fs.pick(snap) == picked  # deterministic
    msgs = fs.messages(snap)
    assert len(msgs) == 2 * len(picked)
    assert [m["role"] for m in msgs] == ["user", "assistant"] * len(picked)
    for m in msgs[1::2]:
        assert json.loads(m["content"])["action"]["type"]
    assert fs.config()["demo_pool"] == sum(1 for _, d in fs.pool if d.seed != seed)


@given(i=st.integers(0, len(POOL) - 1))
def test_situation_features_and_summary_are_total(i):
    snap = POOL[i].snapshot
    assert "clear" in situation_features(snap) or snap.blockers
    assert render_summary(snap).startswith(f"Turn {snap.turn} of")


# Reflexion memory -------------------------------------------------------------------------------


@given(texts=st.lists(st.text(max_size=80), max_size=6))
def test_reflection_memory_round_trips_in_order(texts, tmp_path_factory):
    mem = ReflectionMemory(tmp_path_factory.mktemp("m") / "r.jsonl")
    refl = [
        Reflection(episode=i, run_id="x", scenario="default", seed=i, final_score=i, text=t)
        for i, t in enumerate(texts)
    ]
    for r in refl:
        mem.append(r)
    assert mem.load() == refl
    out = lessons_text(refl)
    assert (out == "") == (not refl)
    assert all(f"Game {r.episode}" in out for r in refl)
    mem.clear()
    assert mem.load() == []


@settings(max_examples=6)
@given(seed=st.integers(0, 50), rows=st.integers(1, 6), fails=st.integers(0, 4))
def test_digest_run_is_bounded(seed, rows, fails, tmp_path_factory):
    from napoleon.agents.random_agent import RandomAgent

    path = tmp_path_factory.mktemp("d") / "r.jsonl"
    run_game(new_env(6), RandomAgent(), path, backend="fake", seed=seed, max_steps=300)
    text = digest_run(load_run(path), max_rows=rows, max_failures=fails, max_samples=rows)
    assert text.startswith("Game: scenario") and len(text.splitlines()) < 120


# Skill library and retrieval -----------------------------------------------------------------

skill_names = st.from_regex(r"[a-z][a-z0-9_]{2,20}", fullmatch=True)
words = st.text(alphabet=string.ascii_lowercase + " ", min_size=10, max_size=60)


@settings(max_examples=40)
@given(
    entries=st.lists(st.tuples(skill_names, words), max_size=8, unique_by=lambda t: t[0]),
    query=st.text(max_size=40),
    k=st.integers(0, 6),
)
def test_skill_retrieval_is_ranked_bounded_and_deterministic(entries, query, k, tmp_path_factory):
    lib = SkillLibrary(tmp_path_factory.mktemp("lib") / "s.json", max_skills=8)
    for name, desc in entries:
        if not desc.strip() or len(desc.strip()) < 10:
            continue
        lib.add(
            Skill(
                name=name,
                description=desc.strip(),
                rules=[{"do": {"type": "end_turn"}}],
            )
        )
    got = lib.retrieve(query, k)
    assert len(got) <= k and len({s.name for s in got}) == len(got)
    assert [s.name for s in got] == [s.name for s in lib.retrieve(query, k)]
    if not set(tokens(query)):
        assert got == []
    again = SkillLibrary(lib.path)  # persisted and reloaded identically
    assert again.skills == lib.skills


# Usage and cost --------------------------------------------------------------------------------

usages = st.builds(
    Usage,
    calls=st.integers(0, 50),
    input_tokens=st.integers(0, 10**6),
    output_tokens=st.integers(0, 10**6),
    cost_usd=st.floats(0, 100, allow_nan=False),
)


@given(a=usages, b=usages, c=usages)
def test_usage_addition_is_a_commutative_monoid(a, b, c):
    assert a + b == b + a and (a + Usage()) == a
    s1, s2 = (a + b) + c, a + (b + c)
    assert (s1.calls, s1.input_tokens, s1.output_tokens) == (
        s2.calls,
        s2.input_tokens,
        s2.output_tokens,
    )
    assert abs(s1.cost_usd - s2.cost_usd) < 1e-6


@given(items=st.lists(usages | st.none(), max_size=10))
def test_total_usage_ignores_none_and_is_nonnegative(items):
    t = total_usage(items)
    real = [u for u in items if u is not None]
    assert t.calls == sum(u.calls for u in real) and t.input_tokens >= 0


@given(i=st.integers(0, 10**7), o=st.integers(0, 10**7), pi=st.floats(0, 100), po=st.floats(0, 100))
def test_cost_is_nonnegative_linear_and_zero_for_local_models(i, o, pi, po):
    p = Pricing(input_per_mtok=pi, output_per_mtok=po)
    assert p.cost(i, o) >= 0 and Pricing().cost(i, o) == 0
    assert abs(p.cost(2 * i, 2 * o) - 2 * p.cost(i, o)) <= 1e-6 * max(1.0, p.cost(i, o))


@given(text=st.text(max_size=500))
def test_scripted_client_usage_counts_one_call(text):
    r = ScriptedClient(text).complete([{"role": "user", "content": "hi"}])
    assert isinstance(r, LLMResponse) and r.text == text and r.usage.calls == 1
    assert r.usage.input_tokens >= 1 and r.usage.output_tokens >= 1


LINE_BREAKERS = "\x85\u2028\u2029\x0b\x0c\x1c\x1d\x1e"


@given(text=st.text(alphabet=LINE_BREAKERS + "ab", max_size=30))
def test_regression_jsonl_readers_survive_unicode_line_separators(text, tmp_path_factory):
    """Found by this suite: JSON leaves U+0085, U+2028 etc. unescaped, and ``str.splitlines``
    splits on them, so a reflection, demo or DAgger example containing one corrupted its JSONL
    file. The readers now split on the newline only."""
    from napoleon.fewshot import Demo, load_demos, save_demos
    from napoleon.finetune.dagger import _append_examples, _read_examples
    from napoleon.finetune.data import Example
    from napoleon.schema import EndTurn

    d = tmp_path_factory.mktemp("jl")
    mem = ReflectionMemory(d / "m.jsonl")
    r = Reflection(episode=1, run_id="x", scenario="default", seed=1, final_score=1, text=text)
    mem.append(r)
    assert mem.load() == [r]
    snap = new_env().reset("default", 0)
    demo = Demo(scenario="default", seed=1, snapshot=snap, action=EndTurn(), reasoning=text)
    save_demos([demo], d / "demos.jsonl")
    assert load_demos(d / "demos.jsonl") == [demo]
    ex = Example(snapshot=snap, action=EndTurn(), reasoning=text)
    _append_examples(d / "ex.jsonl", [ex])
    assert _read_examples(d / "ex.jsonl") == [ex]
