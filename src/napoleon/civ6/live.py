"""Connect ``Civ6Backend`` to a running Civ VI through civ6-mcp.

Needs civ6-mcp importable (``pip install -e path/to/civ6-mcp``) and Civ VI running with
FireTuner enabled and a game in progress. See ``docs/civ6-live-setup.md``.

Nothing here runs in CI. The Lua in ``READY_UNITS_LUA`` is unverified until it has run
against the game once; the setup notes list it as a first-session check.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from typing import Any

from napoleon.civ6.backend import Civ6Backend

READY_UNITS_LUA = """
local me = Game.GetLocalPlayer()
for _, unit in Players[me]:GetUnits():Members() do
    if unit:GetX() ~= -9999 and unit:GetMovesRemaining() > 0 then
        local ok, activity = pcall(function() return UnitManager.GetActivityType(unit) end)
        if not ok or activity == ActivityTypes.ACTIVITY_AWAKE then
            print("READY|" .. unit:GetID())
        end
    end
end
print("{sentinel}")
"""


# civ6-mcp's Lua assumes Gathering Storm. On the base game, expansion methods such as
# Player:GetFavor, City:GetCulturalIdentity and Game.GetEras are nil, and calling them
# fails the whole read. Guarded calls give a default instead. The prelude goes on the
# script's first line so error line numbers stay the same.
BASE_GAME_PRELUDE = (
    "local function __napEras() "
    "if Game.GetEras then return Game.GetEras() end "
    "local era = Players[Game.GetLocalPlayer()]:GetEra() "
    "local zero = function() return 0 end "
    "return {GetCurrentEra = function() return era end, GetPlayerCurrentScore = zero, "
    "GetPlayerDarkAgeThreshold = zero, GetPlayerGoldenAgeThreshold = zero} end "
)
# Expansion-only methods called with no arguments, and what a guarded call returns.
EXPANSION_METHODS = {"GetFavor": "0", "GetCulturalIdentity": "nil"}
_EXPANSION_CALL = re.compile(r"\b(\w+):(" + "|".join(EXPANSION_METHODS) + r")\(\)")


def base_game_lua(code: str) -> str:
    """Make civ6-mcp's Lua run on the base game, without the expansions."""
    code = _EXPANSION_CALL.sub(
        lambda m: f"({m[1]}.{m[2]} and {m[1]}:{m[2]}() or {EXPANSION_METHODS[m[2]]})", code
    )
    if "Game.GetEras()" in code:
        code = BASE_GAME_PRELUDE + code.replace("Game.GetEras()", "__napEras()")
    return code


class BaseGameConnection:
    """A civ6-mcp ``GameConnection`` that runs its Lua through ``base_game_lua``."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    async def execute_read(self, code: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.execute_read(base_game_lua(code), *args, **kwargs)

    async def execute_write(self, code: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.execute_write(base_game_lua(code), *args, **kwargs)

    async def execute_in_state(self, state: Any, code: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.execute_in_state(state, base_game_lua(code), *args, **kwargs)


# Starts a load of save {name} (with or without .Civ6Save). The list arrives as an
# event; the result is left in ExposedMembers.NapLoad for polling.
LOAD_SAVE_LUA = """
if not ExposedMembers then ExposedMembers = {} end
ExposedMembers.NapLoad = nil
local function OnResults(fileList, qid)
    UI.CloseFileListQuery(qid)
    LuaEvents.FileListQueryResults.Remove(OnResults)
    for _, s in ipairs(fileList) do
        if s.Name == "{name}" or s.Name == "{name}.Civ6Save" then
            ExposedMembers.NapLoad = "FOUND"
            Network.LeaveGame()
            Network.LoadGame(s, ServerType.SERVER_TYPE_NONE)
            return
        end
    end
    ExposedMembers.NapLoad = "NOT_FOUND"
end
LuaEvents.FileListQueryResults.Add(OnResults)
UI.QuerySaveGameList(SaveLocations.LOCAL_STORAGE, SaveTypes.SINGLE_PLAYER,
    SaveLocationOptions.NORMAL + SaveLocationOptions.AUTOSAVE
    + SaveLocationOptions.QUICKSAVE + SaveLocationOptions.LOAD_METADATA)
"""


class LiveSource:
    """civ6-mcp's ``GameState`` plus the two reads ``Civ6Source`` adds."""

    def __init__(
        self,
        game_state: Any,
        lua: Any,
        *,
        load_timeout: float = 120.0,
        poll_every: float = 2.0,
    ) -> None:
        self._gs = game_state
        self._lq = lua
        self.load_timeout = load_timeout
        self.poll_every = poll_every

    async def load_game_save(self, save_name: str) -> str:
        """Load a save and return once the reloaded game answers reads.

        The load starts through Lua (``_start_load``). The reload tears down the Lua
        states, so this reconnects and polls until the game reads back. It also
        forgets earlier loads: civ6-mcp counts loads across different turns as save
        scumming and aborts the run, but every Napoleon episode starts with one.
        """
        result: str = await self._start_load(save_name)
        if result.lstrip().startswith(("Error", "ERR", "FAILED")):
            return result
        self._gs._save_load_history.clear()
        self._gs._run_aborted = False
        self._gs._last_snapshot = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.load_timeout
        last_error: Exception | None = None
        while loop.time() < deadline:
            await asyncio.sleep(self.poll_every)
            try:
                await self._gs.conn.reconnect()
                await self._gs.get_game_overview()
                return result
            except Exception as exc:  # the game is still loading
                last_error = exc
        return f"Error: {save_name!r} did not finish loading: {last_error}"

    async def _start_load(self, save_name: str) -> str:
        """Find a save in the game's own list and start loading it.

        Not civ6-mcp's ``load_game_save``: on macOS the game lists saves with their
        ``.Civ6Save`` extension, civ6-mcp matches the bare name, misses, and falls
        back to killing and relaunching the game to load through the menus. This
        matches either form and never touches the game process.
        """
        conn = self._gs.conn
        sentinel = self._lq.SENTINEL
        name = save_name.replace("\\", "\\\\").replace('"', '\\"')
        await conn.execute_write(LOAD_SAVE_LUA.replace("{name}", name) + f'print("{sentinel}")')
        for _ in range(40):
            await asyncio.sleep(0.25)
            lines = await conn.execute_write(
                'if ExposedMembers.NapLoad then print("RESULT|" .. ExposedMembers.NapLoad) '
                f'else print("PENDING") end; print("{sentinel}")'
            )
            if "RESULT|FOUND" in lines:
                return f"Loading save: {save_name}."
            if "RESULT|NOT_FOUND" in lines:
                return f"Error: save {save_name!r} is not in the game's save list."
        return f"Error: the game did not answer the save list query for {save_name!r}."

    def __getattr__(self, name: str) -> Any:
        return getattr(self._gs, name)

    async def end_turn_blockers(self) -> list[tuple[str, str]]:
        lines = await self._gs.conn.execute_write(self._lq.build_end_turn_blocking_query())
        blockers: list[tuple[str, str]] = self._lq.parse_end_turn_blocking(lines)
        return blockers

    async def ready_unit_ids(self) -> list[int]:
        lines: list[str] = await self._gs.conn.execute_write(
            READY_UNITS_LUA.replace("{sentinel}", self._lq.SENTINEL)
        )
        return [int(line.split("|")[1]) for line in lines if line.startswith("READY|")]

    async def run_lua(self, code: str, *, core: bool = False) -> list[str]:
        """Run Lua and return its printed lines (``core`` picks the GameCore state)."""
        conn = self._gs.conn
        script = f'{code}\nprint("{self._lq.SENTINEL}")'
        lines: list[str] = await (conn.execute_read(script) if core else conn.execute_write(script))
        return lines


def connect(
    saves: Mapping[str, str],
    *,
    host: str = "127.0.0.1",
    port: int = 4318,
    max_turns: int | None = None,
) -> Civ6Backend:
    """Open a FireTuner connection and return a ready-to-reset backend."""
    try:
        from civ_mcp import lua as lq
        from civ_mcp.connection import GameConnection
        from civ_mcp.game_state import GameState
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise RuntimeError("civ6-mcp is not installed; see docs/civ6-live-setup.md") from exc

    loop = asyncio.new_event_loop()
    conn = GameConnection(host=host, port=port)
    loop.run_until_complete(conn.connect())
    source = LiveSource(GameState(BaseGameConnection(conn)), lq)
    return Civ6Backend(source, saves, max_turns=max_turns, loop=loop)
