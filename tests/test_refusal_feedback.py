"""A refused order is explained to the model with the legal options of its type.

Regression for the qwen3:8b loop (HANDOFF, 2026-12-10, terminal-b): with ``--turn-log`` the
model re-sent ``set_research`` for the tech it was already researching, the game refused it each
time, the model never heard why, and the runner had to end 7 of 20 turns for it.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import pytest

from napoleon.agents import DirectAgent, GreedyAgent, VoyagerAgent
from napoleon.agents.prompting import TurnLog, action_json, refusal_note
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.llm import ScriptedClient
from napoleon.recording import load_run
from napoleon.runner import FORCED_END_TURN, run_game
from napoleon.schema import (
    Coord,
    EndTurn,
    ImproveTile,
    MoveUnit,
    RemoveFeature,
    SetResearch,
    Snapshot,
    Unit,
    UnitCommand,
)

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


# Refused builder orders. The game only says "illegal action", and qwen3:8b re-sent
# remove_feature and improve_tile for one builder 47 times in the 2026-12-10 timing game.

FAR = Coord(q=-6, r=3)  # outside the first city's borders on the default map


class BuilderOutsideBorders(FakeCivGame):
    """A fake game that starts with the city founded and a builder on woods outside its
    borders, where no builder order is legal."""

    def reset(self, scenario: str, seed: int) -> None:
        super().reset(scenario, seed)
        settler = next(u for u in self.units.values() if u.type == "settler")
        self.apply(UnitCommand(unit_id=settler.id, command="found_city"))
        self.terrain[FAR] = "grassland"
        self.features[FAR] = "woods"
        self._new_unit("builder", FAR)
        self._update_sight()
        self._snapshot = None
        self._tiles.clear()
        self._yield_cache.clear()


def _builder_game() -> tuple[CivEnv, Snapshot, Unit]:
    env = CivEnv(BuilderOutsideBorders(max_turns=20))
    snap = env.reset(seed=0)
    builder = next(u for u in snap.units if u.type == "builder")
    return env, snap, builder


def test_note_on_a_builder_outside_borders_says_why_and_names_its_legal_actions():
    env, snap, builder = _builder_game()
    order = RemoveFeature(unit_id=builder.id)
    assert order not in snap.legal_actions
    after, result = env.step(order)
    assert not result.ok and (result.error or "").startswith("illegal action")
    note = refusal_note(order, result.error, after)
    assert "outside your borders" in note
    listed = [ln[2:] for ln in note.splitlines() if ln.startswith('- {"type"')]
    mine = [action_json(a) for a in after.legal_actions if getattr(a, "unit_id", 0) == builder.id]
    assert listed and listed == mine[: len(listed)]


def test_note_names_the_reason_for_each_kind_of_refused_builder_order():
    env, snap, builder = _builder_game()
    game = env.backend
    city = snap.cities[0]
    inside = next(t.coord for t in snap.tiles if t.owner == 0 and t.coord != city.coord)
    unit = game.units[builder.id]

    def why(order: ImproveTile | RemoveFeature) -> str:
        game._snapshot = None
        game._tiles.clear()
        after, result = env.step(order)
        assert not result.ok
        return refusal_note(order, result.error, after)

    unit.coord = city.coord
    assert "city center" in why(RemoveFeature(unit_id=builder.id))
    unit.coord = inside
    game.features.pop(inside, None)
    assert "no feature to remove" in why(RemoveFeature(unit_id=builder.id))
    game.improvements[inside] = "farm"
    assert "already has a farm" in why(ImproveTile(unit_id=builder.id, improvement="mine"))
    del game.improvements[inside]
    assert "can't be built" in why(ImproveTile(unit_id=builder.id, improvement="spaceport"))
    unit.moves_left = 0
    assert "no moves left this turn" in why(RemoveFeature(unit_id=builder.id))
    warrior = next(u for u in snap.units if u.type == "warrior")
    assert "is not a builder" in why(RemoveFeature(unit_id=warrior.id))


class BuilderLoopingModel:
    """Plays like qwen3:8b did: while a builder needs orders it sends remove_feature for it,
    until a refusal note names something that builder can do instead; then it takes the first
    thing named, and for the rest of the turn ends the turn when it may and otherwise tries
    each legal action once."""

    def __init__(self) -> None:
        self.turn: str | None = None
        self.tried: set[str] = set()
        self.unstuck: set[int] = set()  # builders a note named options for this turn

    def __call__(self, messages: list[dict]) -> str:
        text = messages[-1]["content"]
        lines = text.splitlines()
        turn = next(ln for ln in lines if ln.startswith("Turn "))
        if turn != self.turn:
            self.turn, self.tried, self.unstuck = turn, set(), set()
        if REFUSED in text:
            after = text[text.index(REFUSED) :].splitlines()
            named = [ln[2:] for ln in after if ln.startswith('- {"type"')]
            if named:
                self.unstuck.add(json.loads(named[0]).get("unit_id"))
                return self._send(named[0])
        waiting = re.findall(r"^- unit_needs_orders ref (\d+): builder", text, re.M)
        stuck = [int(b) for b in waiting if int(b) not in self.unstuck]
        if stuck:
            return self._send(json.dumps({"type": "remove_feature", "unit_id": stuck[0]}))
        legal = [ln for ln in lines if ln.startswith('{"type"')]
        fresh = [ln for ln in legal if ln not in self.tried] or legal
        return self._send(END_TURN if END_TURN in legal else fresh[0])

    def _send(self, action: str) -> str:
        self.tried.add(action)
        return json.dumps({"reasoning": "stub", "action": json.loads(action)})


@pytest.mark.parametrize("kind", ["direct", "voyager"])
def test_a_refused_builder_order_is_recovered_from_within_two_steps(kind, tmp_path):
    """Without a reason and the builder's own options, this model re-sends the refused order
    until the runner's per-turn budget ends the turn for it, on every turn."""
    client = ScriptedClient(BuilderLoopingModel())
    agent = _agent(kind, client, tmp_path)
    out = tmp_path / "run.jsonl"
    run_game(
        CivEnv(BuilderOutsideBorders(max_turns=8)),
        agent,
        out,
        backend="fake",
        seed=0,
        steps_per_turn=50,  # the SPRT budget (#114)
    )
    steps = load_run(out).steps
    refused = [
        i for i, s in enumerate(steps) if isinstance(s.action, RemoveFeature) and not s.result.ok
    ]
    assert len(refused) >= 3  # the stub hit the loop on several turns
    for i in refused:
        assert any(s.result.ok for s in steps[i + 1 : i + 3]), f"no recovery after step {i}"
    forced = [s for s in steps if any(e.get("type") == FORCED_END_TURN for e in s.agent_events)]
    assert not forced


# Research flip-flopping. In the 2026-12-11 timing game on main (02723b4), qwen3:8b set research
# and then kept switching it between masonry and mining, every switch accepted, for 30-odd
# steps of a turn in which end_turn was legal.

SETTLED = "You have already set research this turn"


def _research_shown(log: TurnLog, snap: Snapshot) -> list[SetResearch]:
    return [a for a in log.view(snap).legal_actions if isinstance(a, SetResearch)]


def _pick(env: CivEnv, log: TurnLog, snap: Snapshot, tech: str) -> tuple[Snapshot, bool]:
    order = SetResearch(tech=tech)
    log.note(snap, order)
    after, result = env.step(order)
    log.observe(result, after)
    return after, result.ok


def test_switching_research_to_new_techs_does_not_settle_it():
    """The probe model tries each legal action once a turn, so it may switch research to every
    tech in turn; that must not change its prompts (no probe fingerprint moves)."""
    env, snap = _researching()
    log = TurnLog()
    picked: set[str] = set()
    while fresh := [a.tech for a in _research_shown(log, snap) if a.tech not in picked]:
        snap, ok = _pick(env, log, snap, fresh[0])
        assert ok
        picked.add(fresh[0])
    assert len(picked) >= 2
    assert _research_shown(log, snap) == [
        a for a in snap.legal_actions if isinstance(a, SetResearch)
    ]
    assert SETTLED not in log.render(snap)


def test_going_back_to_an_earlier_pick_settles_research_for_the_turn():
    env, snap = _researching()
    log = TurnLog()
    first = snap.tech.current or ""
    other = _research_shown(log, snap)[0].tech
    snap, _ = _pick(env, log, snap, other)
    snap, ok = _pick(env, log, snap, first)  # back to where it started: not yet a repeat
    assert ok and _research_shown(log, snap)
    snap, ok = _pick(env, log, snap, other)  # a pick it already made this turn
    assert ok and not _research_shown(log, snap)
    text = log.render(snap)
    assert f"{SETTLED} ({other}, {first}, {other}). It stays {other} until next turn" in text
    assert any(isinstance(a, SetResearch) for a in snap.legal_actions)  # the game still has them
    # The next turn starts unsettled, and a tech picked last turn is a new pick again.
    snap, _ = env.force_end_turn()
    options = _research_shown(log, snap)
    assert options == [a for a in snap.legal_actions if isinstance(a, SetResearch)]
    snap, ok = _pick(env, log, snap, options[0].tech)
    assert ok and SETTLED not in log.render(snap) and _research_shown(log, snap)


def test_re_sending_the_current_tech_after_choosing_this_turn_settles_it_without_options():
    env, snap = _researching()
    log = TurnLog()
    other = _research_shown(log, snap)[0].tech
    snap, _ = _pick(env, log, snap, other)
    snap, ok = _pick(env, log, snap, other)
    assert not ok
    text = log.render(snap)
    assert f"{other} is already your current research" in text
    assert "If you want to change it" not in text and SETTLED in text
    assert not _research_shown(log, snap)


class FlipFlopModel:
    """Plays like qwen3:8b did: while the prompt offers a research change it takes the first one,
    so once research is set it switches back and forth; otherwise it ends the turn when it may
    and tries each legal action once."""

    def __init__(self) -> None:
        self.turn: str | None = None
        self.tried: set[str] = set()

    def __call__(self, messages: list[dict]) -> str:
        lines = messages[-1]["content"].splitlines()
        turn = next(ln for ln in lines if ln.startswith("Turn "))
        if turn != self.turn:
            self.turn, self.tried = turn, set()
        legal = [ln for ln in lines if ln.startswith('{"type"')]
        research = [ln for ln in legal if ln.startswith('{"type":"set_research"')]
        if research:
            return self._send(research[0])
        fresh = [ln for ln in legal if ln not in self.tried] or legal
        return self._send(END_TURN if END_TURN in legal else fresh[0])

    def _send(self, action: str) -> str:
        self.tried.add(action)
        return json.dumps({"reasoning": "stub", "action": json.loads(action)})


@pytest.mark.parametrize("kind", ["direct", "voyager"])
def test_research_flip_flopping_stops_within_the_turn(kind, tmp_path):
    """Without settling, this model switches research for the whole turn until the runner's
    per-turn budget ends it, on every turn with a city."""
    client = ScriptedClient(FlipFlopModel())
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
    switches = Counter(s.turn for s in steps if isinstance(s.action, SetResearch) and s.result.ok)
    assert switches and max(switches.values()) <= 3
    forced = [s for s in steps if any(e.get("type") == FORCED_END_TURN for e in s.agent_events)]
    assert not forced
