"""Property tests for the LLM agents against garbage model replies (issue #41).

Whatever a model says, an agent must return a Decision, and the env must either accept its
action (so it was legal) or reject it without touching the game. No exception may escape.
"""

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from stubs import legal_lines
from support import h, new_env, scenarios, seeds
from test_properties_env import junk_json, shaped_dicts

from napoleon.agents import ContinualAgent, DirectAgent, ReActAgent, VoyagerAgent
from napoleon.agents.prompting import parse_reply
from napoleon.llm import ScriptedClient, clean_reply, extract_json
from napoleon.refiner import Schedule
from napoleon.schema import ACTION_ADAPTER
from napoleon.skills import Verification

# Reply strategies ---------------------------------------------------------------------

_keys = ["thought", "reasoning", "tool", "args", "arguments", "action", "new_skill", "use_skill"]
json_replies = st.dictionaries(
    st.sampled_from(_keys),
    junk_json | shaped_dicts | st.sampled_from(["list_options", "get_unit", "get_city", "x"]),
    max_size=5,
).map(json.dumps)

wrappers = st.sampled_from(
    [
        lambda s: s,
        lambda s: f"```json\n{s}\n```",
        lambda s: f"<think>hmm {{not json}}</think>\n{s}",
        lambda s: f"<think>unclosed {s}",
        lambda s: f"Sure! Here you go: {s} hope that helps",
        lambda s: s[: len(s) // 2],
        lambda s: s + "\n" + s,
        lambda s: "</think>" + s,
    ]
)


def _legal_reply(messages) -> str:
    lines = legal_lines(messages) if any("Legal actions" in m["content"] for m in messages) else []
    return lines[0] if lines else '{"type":"end_turn"}'


@st.composite
def replies(draw):
    kind = draw(st.sampled_from(["text", "json", "wrapped_json", "legal_wrapped", "legal_nested"]))
    if kind == "text":
        return draw(st.text(max_size=200))
    if kind == "json":
        return draw(json_replies)
    if kind == "wrapped_json":
        return draw(wrappers)(draw(json_replies))
    wrap = draw(wrappers)
    nested = kind == "legal_nested"
    thought = draw(st.one_of(st.text(max_size=20), junk_json))

    def reply(messages):
        action = _legal_reply(messages)
        body = {"thought": thought, "action": json.loads(action)} if nested else json.loads(action)
        return wrap(json.dumps(body))

    return reply


reply_lists = st.lists(replies(), min_size=1, max_size=4)


def never_ok_verifier(skill, args):
    return Verification(True, "ok", 1)


def make_agents(tmp_path):
    return {
        "direct": lambda c: DirectAgent(c, max_retries=1),
        "direct_log": lambda c: DirectAgent(c, max_retries=0, turn_log=True, cot=False),
        "react": lambda c: ReActAgent(c, max_inner_steps=2, max_retries=1),
        "voyager": lambda c: VoyagerAgent(
            c, skills_path=None, max_retries=1, verifier=never_ok_verifier
        ),
        "continual": lambda c: ContinualAgent(
            c,
            max_retries=1,
            max_tool_calls=2,
            schedule=Schedule(warmup=2, interval=2, until=1000),
            verifier=never_ok_verifier,
        ),
    }


AGENT_NAMES = ["direct", "direct_log", "react", "voyager", "continual"]


@pytest.mark.parametrize("which", AGENT_NAMES)
@settings(max_examples=12)
@given(script=reply_lists, scenario=scenarios, seed=seeds, steps=st.integers(1, 8))
def test_agent_decisions_are_legal_or_cleanly_rejected(which, script, scenario, seed, steps):
    env = new_env(6)
    agent = make_agents(None)[which](ScriptedClient(script))
    agent.reset(seed)
    snap = env.reset(scenario, seed)
    for _ in range(steps):
        if snap.done:
            break
        decision = agent.act(snap)  # must not raise
        assert decision.action is not None
        before, legal = h(snap), snap.legal_actions
        after, result = env.step(decision.action)
        if result.ok:
            parsed = (
                decision.action
                if not isinstance(decision.action, dict | str)
                else ACTION_ADAPTER.validate_json(decision.action)
                if isinstance(decision.action, str)
                else ACTION_ADAPTER.validate_python(decision.action)
            )
            assert parsed in legal
        else:
            assert h(after) == before
        observe = getattr(agent, "observe_result", None)
        if observe is not None:
            observe(decision, result, after)
        snap = after


# The reply parsers ------------------------------------------------------------------------


@given(text=st.text(max_size=400))
def test_parse_reply_and_extract_json_never_raise(text):
    reply = parse_reply(text)
    assert (reply.action is None) == (reply.error is not None)
    assert isinstance(reply.raw, dict | str)
    obj = extract_json(text)
    assert obj is None or isinstance(obj, dict)
    assert "<think>" not in clean_reply(text).lower()


@given(
    junk=junk_json,
    wrap=wrappers,
    action=st.sampled_from(
        [
            {"type": "end_turn"},
            {"type": "set_research", "tech": "pottery"},
            {"type": "move_unit", "unit_id": 1, "to": {"q": 0, "r": 1}},
        ]
    ),
    nested=st.booleans(),
)
def test_a_valid_action_survives_wrapping(junk, wrap, action, nested):
    """A well-formed action is recovered through fences, think blocks and chatter."""
    body = {"reasoning": "ok", "action": action} if nested else action
    text = wrap(json.dumps(body))
    if text == json.dumps(body)[: len(text)] and text != json.dumps(body):
        return  # the truncating wrapper cut the object, nothing to recover
    reply = parse_reply(text)
    if "unclosed" in text:
        return  # a cut-off <think> section is dropped, with everything after it
    assert reply.action == ACTION_ADAPTER.validate_python(action), text


@given(obj=st.dictionaries(st.text(max_size=6), junk_json, max_size=5))
def test_parse_reply_on_arbitrary_objects_returns_a_typed_action_or_an_error(obj):
    reply = parse_reply(json.dumps(obj))
    if reply.action is not None:
        assert ACTION_ADAPTER.validate_python(reply.action.model_dump()) == reply.action
