"""LiveSource's wrapping of civ6-mcp's GameState, against a stand-in GameState."""

import asyncio
from types import SimpleNamespace

from napoleon.civ6.live import LiveSource, base_game_lua
from napoleon.civ6.source import is_error


class FakeConn:
    def __init__(self, found: bool = True) -> None:
        self.reconnects = 0
        self.found = found
        self.scripts: list[str] = []

    async def execute_write(self, code: str) -> list[str]:
        self.scripts.append(code)
        if len(self.scripts) == 1:
            return []
        return ["RESULT|FOUND" if self.found else "RESULT|NOT_FOUND"]

    async def reconnect(self) -> None:
        self.reconnects += 1


class FakeGameState:
    """Answers reads only after ``loading_polls`` reconnects, like a reloading game."""

    def __init__(self, found: bool = True, loading_polls: int = 2) -> None:
        self.conn = FakeConn(found)
        self.loading_polls = loading_polls
        self._save_load_history = [(0.0, 40, "s"), (1.0, 80, "s")]
        self._run_aborted = True
        self._last_snapshot = object()

    async def get_game_overview(self):
        if self.conn.reconnects <= self.loading_polls:
            raise ConnectionError("GameCore_Tuner/InGame states not found")
        return SimpleNamespace(turn=1)


def load(gs: FakeGameState, timeout: float = 1.0) -> str:
    lua = SimpleNamespace(SENTINEL="END")
    src = LiveSource(gs, lua=lua, load_timeout=timeout, poll_every=0.001)
    return asyncio.run(src.load_game_save("s"))


def test_load_waits_for_the_game_and_forgets_earlier_loads():
    gs = FakeGameState()
    result = load(gs)
    assert not is_error(result)
    assert gs.conn.reconnects == 3
    assert gs._save_load_history == [] and gs._run_aborted is False
    assert gs._last_snapshot is None


def test_load_that_never_finishes_is_an_error():
    result = load(FakeGameState(loading_polls=10**9), timeout=0.02)
    assert is_error(result) and "did not finish loading" in result


def test_refused_load_is_passed_through_without_waiting():
    gs = FakeGameState(found=False)
    assert is_error(load(gs)) and gs.conn.reconnects == 0


def test_load_matches_the_save_with_or_without_its_extension():
    gs = FakeGameState()
    load(gs)
    assert 's.Name == "s" or s.Name == "s.Civ6Save"' in gs.conn.scripts[0]


def test_end_turn_refusals_count_as_errors():
    assert is_error("End turn blocked (turn 12): Choose production")
    assert is_error("End turn requested (turn is still 12). Check get_pending_diplomacy")
    assert is_error("RUN ABORTED — save scumming threshold exceeded.")
    assert not is_error("Turn 12 ended. Now turn 13.")


def test_base_game_lua_guards_expansion_calls():
    code = "local favor = p:GetFavor()\nlocal cult = c:GetCulturalIdentity()\nprint(1)"
    out = base_game_lua(code)
    assert "(p.GetFavor and p:GetFavor() or 0)" in out
    assert "(c.GetCulturalIdentity and c:GetCulturalIdentity() or nil)" in out
    assert out.count("\n") == code.count("\n")


def test_base_game_lua_shims_eras_on_the_first_line():
    code = "local a = 1\nlocal e = Game.GetEras():GetCurrentEra()"
    out = base_game_lua(code)
    assert "__napEras():GetCurrentEra()" in out
    assert out.count("\n") == code.count("\n")
    assert out.splitlines()[0].startswith("local function __napEras()")


def test_base_game_lua_leaves_other_code_alone():
    code = "print(p:GetScore())"
    assert base_game_lua(code) == code
