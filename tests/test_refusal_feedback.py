"""A refused order is explained to the model with the legal options of its type.

Regression for the qwen3:8b loop (HANDOFF, 2026-12-10, terminal-b): with ``--turn-log`` the
model re-sent ``set_research`` for the tech it was already researching, the game refused it each
time, the model never heard why, and the runner had to end 7 of 20 turns for it.
"""

from __future__ import annotations

import json
import re

import pytest

from napoleon.agents import DirectAgent, GreedyAgent, VoyagerAgent
from napoleon.agents.prompting import TurnLog, action_json, refusal_note
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.llm import ScriptedClient
from napoleon.recording import load_run
from napoleon.runner import FORCED_END_TURN, run_game
from napoleon.schema import EndTurn, MoveUnit, SetResearch, Snapshot

END_TURN = '{"type":"end_turn"}'
REFUSED = "Your last action was refused"


def _researching() -> tuple[CivEnv, Snapshot]:
    """A fake game played by greedy until a city exists and research is set."""
    env = CivEnv(FakeCivGame(max_turns=20))
    snap = env.reset(seed=0)
    greedy = GreedyAgent()
    greedy.reset(0)
    while snap.tech.current is None:
        snap, _ = env.step(greedy.act(snap).action)
    return env, snap


def test_note_on_the_current_tech_says_so_and_names_the_legal_research():
    env, snap = _researching()
    again = SetResearch(tech=snap.tech.current or "")
    after, result = env.step(again)
    assert not result.ok
    note = refusal_note(again, result.error, after)
    assert f"{snap.tech.current} is already your current research" in note
    options = [a for a in after.legal_actions if isinstance(a, SetResearch)]
    assert options
    for a in options:
        assert f"- {action_json(a)}" in note
    # The refused order is shown once, not repeated through the error text.
    assert note.count(action_json(again)) == 1


def test_note_keeps_to_the_same_unit_and_caps_the_list():
    env = CivEnv(FakeCivGame(max_turns=20))
    snap = env.reset(seed=0)
    unit = snap.units[0]
    bad = MoveUnit(unit_id=unit.id, to={"q": unit.coord.q + 9, "r": unit.coord.r})
    after, result = env.step(bad)
    assert not result.ok
    note = refusal_note(bad, result.error, after, limit=2)
    assert f"move_unit actions for unit {unit.id} now" in note
    listed = [ln for ln in note.splitlines() if ln.startswith('- {"type"')]
    assert 1 <= len(listed) <= 2
    assert all(f'"unit_id":{unit.id}' in ln for ln in listed)
    moves = [a for a in after.legal_actions if isinstance(a, MoveUnit) and a.unit_id == unit.id]
    if len(moves) > 2:
        assert f"... {len(moves) - 2} more" in note


def test_note_on_a_blocked_end_turn_and_a_malformed_reply():
    env = CivEnv(FakeCivGame(max_turns=20))
    snap = env.reset(seed=0)
    assert snap.blockers
    after, result = env.step(EndTurn())
    note = refusal_note(EndTurn(), result.error, after)
    assert "turn is blocked" in note and "blocker" in note.splitlines()[-1]
    assert "end_turn actions" not in note
    garbage = refusal_note("no json here", "malformed action: x", after)
    assert "copied exactly from the legal actions" in garbage


def test_note_lines_never_look_like_a_legal_action_line():
    """Prompt parsers (the probe model, test stubs) read lines that start with '{"type"' as
    the legal actions; the note's options are bulleted so they never add to that list."""
    env, snap = _researching()
    again = SetResearch(tech=snap.tech.current or "")
    after, result = env.step(again)
    note = refusal_note(again, result.error, after)
    assert not any(ln.startswith('{"type"') for ln in note.splitlines())


def test_turn_log_marks_only_refused_actions_and_drops_the_note_after_the_next_action():
    env, snap = _researching()
    log = TurnLog()
    again = SetResearch(tech=snap.tech.current or "")
    log.note(snap, again)
    after, result = env.step(again)
    log.observe(result, after)
    text = log.render(after)
    assert "(refused)" in text and REFUSED in text
    nxt = next(a for a in after.legal_actions if not isinstance(a, SetResearch))
    log.note(after, nxt)
    later, result = env.step(nxt)
    log.observe(result, later)
    text = log.render(later)
    assert result.ok and REFUSED not in text
    assert text.count("(refused)") == 1  # the earlier refusal stays marked in the list


class LoopingModel:
    """Plays like qwen3:8b did: while research is set it keeps re-sending ``set_research`` for
    the tech already being researched, until a prompt tells it that order was refused. Then it
    takes the first option the note names, and for the rest of the turn ends the turn when it
    may and otherwise tries each legal action once."""

    def __init__(self) -> None:
        self.turn: str | None = None
        self.tried: set[str] = set()
        self.warned = False  # saw a refusal note this turn

    def __call__(self, messages: list[dict]) -> str:
        text = messages[-1]["content"]
        lines = text.splitlines()
        turn = next(ln for ln in lines if ln.startswith("Turn "))
        if turn != self.turn:
            self.turn, self.tried, self.warned = turn, set(), False
        if REFUSED in text:
            self.warned = True
            after = text[text.index(REFUSED) :].splitlines()
            named = [ln[2:] for ln in after if ln.startswith('- {"type"')]
            if named:
                return self._send(named[0])
        current = re.search(r"^Research: current (\S+) ", text, re.M)
        if current and not self.warned:
            return self._send(json.dumps({"type": "set_research", "tech": current[1]}))
        legal = [ln for ln in lines if ln.startswith('{"type"')]
        fresh = [ln for ln in legal if ln not in self.tried] or legal
        return self._send(END_TURN if END_TURN in legal else fresh[0])

    def _send(self, action: str) -> str:
        self.tried.add(action)
        return json.dumps({"reasoning": "stub", "action": json.loads(action)})


def _agent(kind: str, client: ScriptedClient, tmp_path) -> DirectAgent | VoyagerAgent:
    if kind == "direct":
        return DirectAgent(client, turn_log=True)
    return VoyagerAgent(client, skills_path=tmp_path / "skills.json", turn_log=True)


@pytest.mark.parametrize("kind", ["direct", "voyager"])
def test_a_refused_set_research_is_recovered_from_within_two_steps(kind, tmp_path):
    """Without the refusal note this model re-sends the same refused order until the runner's
    per-turn budget ends the turn for it, on every turn it has research set."""
    client = ScriptedClient(LoopingModel())
    agent = _agent(kind, client, tmp_path)
    out = tmp_path / "run.jsonl"
    run_game(
        CivEnv(FakeCivGame(max_turns=20)),
        agent,
        out,
        backend="fake",
        seed=0,
        steps_per_turn=50,  # the SPRT budget (#114)
    )
    steps = load_run(out).steps
    refused = [
        i for i, s in enumerate(steps) if isinstance(s.action, SetResearch) and not s.result.ok
    ]
    assert len(refused) >= 5  # the stub did hit the loop on several turns
    for i in refused:
        assert any(s.result.ok for s in steps[i + 1 : i + 3]), f"no recovery after step {i}"
    forced = [s for s in steps if any(e.get("type") == FORCED_END_TURN for e in s.agent_events)]
    assert not forced
