"""Rival scores and civ6-mcp's end-turn victory warnings reach the deciding model.

On the civ6 path no agent saw either before: ``translate`` dropped civ6-mcp's score rankings,
and the end-turn report's victory warnings stayed in the step's events. CivBench's agents
lose to rivals they never see coming, so the prompts need both. A stand-in civ6-mcp puts a
rival far ahead and appends civ6-mcp's own warning text (b7b07ea ``end_turn.py``) to every
end-turn result; a stub model records every prompt.
"""

import json
from types import SimpleNamespace as NS

import pytest
from stubs import PickLegal
from test_mastaba import Stub as MastabaStub

from napoleon.agents.factory import make_agent
from napoleon.agents.prompting import TurnLog, victory_alerts
from napoleon.civ6.backend import Civ6Backend
from napoleon.civ6.scripted import ScriptedSource
from napoleon.env import CivEnv
from napoleon.llm import ScriptedClient
from napoleon.runner import run_game
from napoleon.schema import EndTurn, StepResult

RIVAL = 1
RIVAL_SCORE = 412
WARNING = (
    "!! DIPLOMATIC VICTORY THREAT: Rome has 18/20 DVP — wins IMMEDIATELY at 20, does not "
    "wait for WC. Must strip DVP at next World Congress BEFORE they reach 20."
)


class ThreatSource(ScriptedSource):
    """The scripted game with Rome far ahead on score and close to a diplomatic victory."""

    async def get_game_overview(self):
        ov = await super().get_game_overview()
        ov.rankings = [NS(player_id=RIVAL, civ_name="Rome", score=RIVAL_SCORE)]
        return ov

    async def end_turn(self):
        out = await super().end_turn()
        if out.startswith("Error"):
            return out
        return f"{out}\nTurn report:\n{WARNING}\nYour city grew."


class Recording:
    """A stub model that keeps every prompt it is sent."""

    def __init__(self, inner) -> None:
        self.inner, self.prompts = inner, []

    def __call__(self, messages):
        self.prompts.append("\n".join(m["content"] for m in messages))
        return self.inner(messages)


def end_turn_plan(messages):
    return json.dumps({"goal": "grow", "orders": [{"type": "end_turn"}]})


AGENTS = {
    "direct": ({"turn_log": True}, PickLegal),
    "voyager": ({"turn_log": True}, PickLegal),
    "turnplan": ({}, lambda: end_turn_plan),
    "mastaba": ({}, MastabaStub),
}


def prompts_of(name: str, tmp_path, turns: int = 8) -> str:
    options, model = AGENTS[name]
    recording = Recording(model())
    agent = make_agent(name, ScriptedClient(recording), **options)
    env = CivEnv(Civ6Backend(ThreatSource(), {"default": "napoleon_default"}, max_turns=turns))
    out = tmp_path / f"{name}.jsonl"
    run_game(env, agent, out, backend="civ6-scripted", steps_per_turn=30, max_steps=2000)
    assert recording.prompts, f"{name} never called the model"
    return "\n".join(recording.prompts)


def test_translate_keeps_the_rankings_scores():
    env = CivEnv(Civ6Backend(ThreatSource(), {"default": "napoleon_default"}, max_turns=8))
    snap = env.reset()
    for _ in range(40):  # play until Rome is met (the scripted game meets it on turn 2)
        if any(c.player_id == RIVAL for c in snap.contacts):
            break
        snap, _ = env.step(EndTurn() if snap.blockers == () else snap.legal_actions[0])
    rome = next(c for c in snap.contacts if c.player_id == RIVAL)
    assert rome.score == RIVAL_SCORE


@pytest.mark.parametrize("name", sorted(AGENTS))
def test_rival_score_reaches_the_prompt(name, tmp_path):
    assert str(RIVAL_SCORE) in prompts_of(name, tmp_path)


@pytest.mark.parametrize("name", ["direct", "voyager"])
def test_victory_warnings_reach_the_turn_log_agents(name, tmp_path):
    text = prompts_of(name, tmp_path)
    assert "Victory warnings from the end of last turn:" in text
    assert "Rome has 18/20 DVP" in text
    assert "Your city grew." not in text  # only the warning lines, not the whole report


def test_victory_alerts_keep_only_warning_lines():
    report = (f"Turn 5 ended.\n{WARNING}\nScience victory: Egypt 2/4 projects\nA city grew.",)
    assert victory_alerts(report) == [WARNING, "Science victory: Egypt 2/4 projects"]
    assert len(victory_alerts(("VICTORY\n" * 20,))) == 6
    assert victory_alerts(()) == []


def test_turn_log_shows_alerts_on_the_new_turn_only():
    from napoleon.fake import FakeCivGame

    game = FakeCivGame(max_turns=10)
    game.reset("default", 0)
    snap = game.snapshot()
    log = TurnLog()
    ended = StepResult(ok=True, turn_ended=True, events=(f"Turn ended.\n{WARNING}",))
    later = snap.model_copy(update={"turn": snap.turn + 1})
    log.observe(ended, later)
    assert "Rome has 18/20 DVP" in log.render(later)
    assert "Victory warnings" not in log.render(later.model_copy(update={"turn": later.turn + 1}))
    log.reset()
    assert "Victory warnings" not in log.render(later)
