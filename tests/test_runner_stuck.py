"""The runner ends the turn for an agent stuck resending a refused action."""

from napoleon.agents.base import Decision
from napoleon.env import CivEnv
from napoleon.fake.game import FakeCivGame
from napoleon.recording import load_run
from napoleon.runner import STUCK_LIMIT, run_game
from napoleon.schema import UnitCommand


class Stubborn:
    name = "stubborn"

    def reset(self, seed: int) -> None:
        pass

    def act(self, snap):
        return Decision(UnitCommand(unit_id=999, command="found_city"), "again")


def test_stuck_agent_gets_its_turn_ended(tmp_path):
    out = tmp_path / "run.jsonl"
    run_game(
        CivEnv(FakeCivGame(max_turns=3)),
        Stubborn(),
        out,
        backend="fake",
        max_steps=40,
        stuck_limit=STUCK_LIMIT,
    )
    steps = load_run(out).steps
    forced = [s for s in steps if s.reasoning and s.reasoning.startswith("runner:")]
    assert forced and steps[STUCK_LIMIT].reasoning.startswith("runner:")


class Fortifier(Stubborn):
    """Repeats an order the game accepts."""

    def act(self, snap):
        warrior = next(u for u in snap.units if u.owner == snap.player.id and u.type == "warrior")
        return Decision(UnitCommand(unit_id=warrior.id, command="skip"), "again")


def test_an_accepted_order_repeated_all_turn_also_ends_the_turn(tmp_path):
    out = tmp_path / "run.jsonl"
    run_game(
        CivEnv(FakeCivGame(max_turns=3)),
        Fortifier(),
        out,
        backend="fake",
        max_steps=40,
        stuck_limit=STUCK_LIMIT,
    )
    steps = load_run(out).steps
    assert any(s.reasoning and s.reasoning.startswith("runner:") for s in steps)
