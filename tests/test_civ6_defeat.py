"""A live game the local player has lost ends the run with a footer that says so.

On the 2026-12-12 greedy baseline the player was eliminated at T288: Civ VI showed the
Defeat screen, civ6-mcp's game-over check never reported it, and ``end_turn`` timed out
every 240 s, each timeout writing a step. Here a scripted game reproduces that (civ6-mcp's
check says nothing, the turn never ends after the defeat) behind the real ``LiveSource``.
"""

import asyncio
from types import SimpleNamespace

import pytest

from napoleon.agents import GreedyAgent
from napoleon.civ6 import Civ6Backend
from napoleon.civ6.backend import describe_game_over
from napoleon.civ6.live import GameOver, LiveSource, parse_game_over
from napoleon.civ6.scripted import ScriptedSource
from napoleon.env import CivEnv
from napoleon.match import _finished
from napoleon.recording import load_run
from napoleon.runner import run_game

DEFEAT_TURN = 4  # the AI turns after this one take the player's last city


class ProbeConn:
    """Answers Napoleon's GameCore reads: the turn state and the game-over check."""

    def __init__(self, game: "LosingGame") -> None:
        self.game = game
        self.reads: list[str] = []

    async def execute_read(self, code: str) -> list[str]:
        self.reads.append(code)
        if "NAPGAMEOVER" in code:
            return [f"NAPGAMEOVER|{str(not self.game.dead).lower()}|-1|0", "END"]
        # LiveSource._turn_state: our turn is over (the AI turns are stuck on the Defeat screen).
        return [f"{self.game.turn}|{str(not self.game.dead).lower()}", "END"]


class LosingGame(ScriptedSource):
    """The scripted game, lost during the AI turns after ``DEFEAT_TURN``.

    Like civ6-mcp b7b07ea on the baseline run, ``check_game_over`` never reports it, and once
    the Defeat screen is up an end-turn request never comes back.
    """

    def __init__(self) -> None:
        super().__init__()
        self.dead = False
        self.conn = ProbeConn(self)
        self.end_turns_after_defeat = 0
        self._pending_end_turn = False
        self._pending_end_turn_from = None

    async def get_pantheon_status(self):
        return SimpleNamespace(has_pantheon=True, available_beliefs=[])  # LiveSource picks none

    async def end_turn(self) -> str:
        if self.dead or self.turn == DEFEAT_TURN:
            self.dead = True
            self.end_turns_after_defeat += 1
            await asyncio.sleep(60)  # the Defeat screen holds the game
        return await super().end_turn()


class ScriptedLiveSource(LiveSource):
    """The real ``LiveSource`` (end_turn, check_game_over) over the scripted game.

    Loading and the Lua-backed reads it adds are answered by the scripted game's own versions,
    and there are no diplomacy screens or advisor popups to clear.
    """

    async def load_game_save(self, save_name: str) -> str:
        return await self._gs.load_game_save(save_name)

    async def _settle_diplomacy(self, rounds: int = 6) -> None:
        return None

    async def dismiss_advisor(self) -> bool:
        return False

    async def end_turn_blockers(self):
        return await self._gs.end_turn_blockers()

    async def ready_unit_ids(self):
        return await self._gs.ready_unit_ids()

    async def available_governments(self):
        return await self._gs.available_governments()

    async def consider_government_change(self):
        return await self._gs.consider_government_change()

    async def get_policies(self):
        return await self._gs.get_policies()

    async def set_policies(self, assignments):
        return await self._gs.set_policies(assignments)


def losing_env(**timing: float) -> tuple[CivEnv, LosingGame]:
    game = LosingGame()
    source = ScriptedLiveSource(game, lua=SimpleNamespace(SENTINEL="END"), **timing)
    return CivEnv(Civ6Backend(source, {"default": "napoleon_default"}, max_turns=30)), game


@pytest.mark.parametrize(
    "timing",
    [
        # end_turn notices the defeat while it waits and gives up early.
        {"poll_every": 0.002, "stall_after": 0.01, "end_turn_timeout": 5.0},
        # end_turn times out as on the baseline run; the next read sees the defeat.
        {"poll_every": 0.002, "stall_after": 10.0, "end_turn_timeout": 0.05},
    ],
    ids=["noticed-in-end-turn", "after-timeout"],
)
def test_an_eliminated_player_ends_the_run_with_a_defeat_footer(tmp_path, timing):
    env, game = losing_env(**timing)
    out = tmp_path / "lost.jsonl"
    run_game(env, GreedyAgent(), out, backend="civ6", max_steps=500)

    run = load_run(out)
    assert run.footer is not None
    assert run.footer.reason == "done"
    assert run.footer.outcome == "defeat: eliminated"
    assert run.footer.final_snapshot.done
    assert run.footer.final_snapshot.turn == DEFEAT_TURN
    # One end-turn request after the defeat, not one every timeout until someone stops it.
    assert game.end_turns_after_defeat == 1
    assert run.steps[-1].action is not None and run.steps[-1].action.type == "end_turn"
    # match.py reads it as a defeat, not as a victory before the turn limit.
    finish = _finished(out)
    assert finish is not None and finish.ended == "defeat"


def test_the_footer_outcome_is_left_out_while_unknown(tmp_path):
    """Runs on backends that can't tell how the game ended keep their old footer."""
    from napoleon.env import CivEnv as Env

    out = tmp_path / "fake.jsonl"
    run_game(Env.fake(max_turns=3), GreedyAgent(), out, backend="fake")
    footer = out.read_text().splitlines()[-1]
    assert '"outcome"' not in footer
    assert load_run(out).footer.outcome is None


def test_parse_game_over():
    assert parse_game_over(["NAPGAMEOVER|true|-1|0", "END"]) is None
    dead = parse_game_over(["NAPGAMEOVER|false|-1|0"])
    assert dead is not None and not dead.player_alive and dead.is_defeat
    won = parse_game_over(["NAPGAMEOVER|true|0|0"])
    assert won is not None and won.is_game_over and not won.is_defeat
    lost = parse_game_over(["NAPGAMEOVER|true|3|0"])
    assert lost is not None and lost.is_defeat and lost.player_alive
    assert parse_game_over([]) is None  # nothing read: not over
    assert parse_game_over(["Runtime Error: attempt to index a nil value"]) is None


def test_describe_game_over():
    def status(**kw):
        base = {"is_defeat": False, "winner_name": "Egypt", "victory_type": "Unknown"}
        return SimpleNamespace(**{**base, "player_alive": True, **kw})

    assert describe_game_over(GameOver(True, True, "?", "?", "Elimination", False)) == (
        "defeat: eliminated"
    )
    # civ6-mcp reports the Defeat screen with no winner as a victory with the player dead.
    assert describe_game_over(status(player_alive=False)) == "defeat: eliminated"
    assert describe_game_over(status(is_defeat=True, victory_type="TurnLimit")) == (
        "defeat: turn limit"
    )
    assert describe_game_over(status(is_defeat=True, victory_type="VICTORY_SCORE")) == (
        "defeat: Egypt won (VICTORY_SCORE)"
    )
    assert describe_game_over(status(victory_type="VICTORY_SCORE")) == "victory: VICTORY_SCORE"


class OverGS:
    """civ6-mcp's GameState for ``check_game_over``: its own answer and a GameCore read."""

    def __init__(self, theirs, read):
        self.theirs = theirs
        self.conn = SimpleNamespace(execute_read=read)

    async def check_game_over(self):
        return self.theirs


def check(gs: OverGS):
    return asyncio.run(LiveSource(gs, lua=SimpleNamespace(SENTINEL="END")).check_game_over())


def test_check_game_over_prefers_civ6_mcp_and_falls_back_to_the_own_read():
    async def dead(code):
        return ["NAPGAMEOVER|false|-1|0", "END"]

    async def alive(code):
        return ["NAPGAMEOVER|true|-1|0", "END"]

    async def broken(code):
        raise RuntimeError("LuaError: ERR:...")

    theirs = SimpleNamespace(is_defeat=False, victory_type="VICTORY_SCORE", player_alive=True)
    assert check(OverGS(theirs, dead)) is theirs
    assert check(OverGS(None, alive)) is None
    assert check(OverGS(None, broken)) is None  # a failed read doesn't end the game
    over = check(OverGS(None, dead))
    assert over is not None and describe_game_over(over) == "defeat: eliminated"
