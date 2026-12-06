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
# Methods that are nil in some Lua states, and what a guarded call returns when the
# method is missing. Some are expansion-only (Player:GetFavor, City:GetCulturalIdentity).
# Some are missing from the GameCore state that execute_read uses: there
# UnitManager.CanStartOperation is nil, so civ6-mcp's post-turn units query failed on
# every turn a ranged unit had an enemy in range beyond distance 1. An operation the
# engine cannot confirm counts as not startable. Method calls (``o:M(...)``) and dot
# calls (``o.M(...)``) are both guarded.
EXPANSION_METHODS = {
    "GetFavor": "0",
    "GetCulturalIdentity": "nil",
    "GetGrievancesAgainst": "0",
    "CanStartOperation": "false",
}
# __napCall guards a method call, __napDot a call without self. Both pass every argument
# and every return value through when the method exists.
CALL_PRELUDE = (
    "local function __napCall(o, m, d, ...) "
    "local f = o[m] if f then return f(o, ...) end return d end "
    "local function __napDot(o, m, d, ...) "
    "local f = o and o[m] if f then return f(...) end return d end "
)
_GUARDED_CALL = re.compile(r"([:.])(" + "|".join(EXPANSION_METHODS) + r")[ \t]*\(")
_NO_ARGS = re.compile(r"\s*\)")
_LONG_OPEN = re.compile(r"\[(=*)\[")
_LUA_KEYWORDS = frozenset(
    re.findall(
        r"\w+",
        "and break do else elseif end false for function goto if in local nil not or "
        "repeat return then true until while",
    )
)


def _mask_lua(code: str) -> str:
    """The code with string literals and comments blanked, same length, newlines kept.

    Searching the mask finds only real calls. Indexes into it fit the original.
    """
    out = list(code)
    n = len(code)
    i = 0
    while i < n:
        c = code[i]
        if c == "-" and code.startswith("--", i):
            m = _LONG_OPEN.match(code, i + 2)
            end = _long_end(code, m) if m else code.find("\n", i)
            end = n if end < 0 else end
        elif c == "[" and (m := _LONG_OPEN.match(code, i)):
            end = _long_end(code, m)
        elif c in "\"'":
            end = i + 1
            while end < n and code[end] not in (c, "\n"):
                end += 2 if code[end] == "\\" else 1
            end = min(end + 1, n)
        else:
            i += 1
            continue
        for k in range(i, end):
            if code[k] != "\n":
                out[k] = " "
        i = max(end, i + 1)
    return "".join(out)


def _long_end(code: str, opener: re.Match) -> int:
    """The index just past the ``]=*]`` that closes a long bracket, or the end of the code."""
    close = "]" + opener[1] + "]"
    at = code.find(close, opener.end())
    return len(code) if at < 0 else at + len(close)


def _open_of(s: str, close_at: int) -> int:
    """The index of the bracket that opens the group closing at ``close_at``, or -1."""
    depth = 0
    for k in range(close_at, -1, -1):
        if s[k] in ")]}":
            depth += 1
        elif s[k] in "([{":
            depth -= 1
            if depth == 0:
                return k
    return -1


def _receiver_start(s: str, end: int) -> int:
    """Where the receiver of the call at ``s[end]`` (a ``:`` or ``.``) starts, or -1.

    Walks back over names, dots, colons and balanced ``()``/``[]`` groups, so
    ``Players[me]``, ``a.b`` and ``p:GetDiplomacy()`` are each one receiver.
    """
    pos = end
    while True:
        c = s[pos - 1] if pos else ""
        if c in (")", "]"):
            pos = _open_of(s, pos - 1)
            if pos < 0:
                return -1
            before = s[pos - 1] if pos else ""
            if s[pos] == "(" and not (before.isalnum() or before in "_)]"):
                return pos  # a parenthesised expression, not a call
            if before.isalnum() or before == "_":
                j = pos
                while j and (s[j - 1].isalnum() or s[j - 1] == "_"):
                    j -= 1
                if s[j:pos] in _LUA_KEYWORDS:
                    return pos
        elif c.isalnum() or c == "_":
            j = pos
            while j and (s[j - 1].isalnum() or s[j - 1] == "_"):
                j -= 1
            if s[j:pos] in _LUA_KEYWORDS or s[j].isdigit():
                return -1
            pos = j
            if pos and s[pos - 1] in ".:" and not s.startswith("..", pos - 2):
                pos -= 1
            else:
                return pos
        else:
            return -1


def _guard_calls(code: str) -> str:
    """Rewrite each guarded call to ``__napCall``/``__napDot``, one line stays one line."""
    searched = 0
    while True:
        masked = _mask_lua(code)
        m = _GUARDED_CALL.search(masked, searched)
        while m and ((start := _receiver_start(masked, m.start())) < 0 or _defines(masked, start)):
            m = _GUARDED_CALL.search(masked, m.end())
        if not m:
            return code
        sep, method = m[1], m[2]
        helper = "__napCall" if sep == ":" else "__napDot"
        head = f'{helper}({code[start : m.start()]}, "{method}", {EXPANSION_METHODS[method]}'
        # Read from the code: the mask blanks strings. The ``)`` and any newline before it
        # stay where they are.
        if not _NO_ARGS.match(code, m.end()):
            head += ", "
        if start and (code[start - 1].isalnum() or code[start - 1] == "_"):
            head = " " + head  # ``return(p):GetFavor()``
        code = code[:start] + head + code[m.end() :]
        searched = start


def _defines(s: str, start: int) -> bool:
    """Whether the name at ``s[start]`` follows ``function``: a definition, not a call."""
    head = s[:start].rstrip()
    before = head[-9:-8]
    return head.endswith("function") and not (before.isalnum() or before == "_")


def base_game_lua(code: str) -> str:
    """Make civ6-mcp's Lua run on the base game, without the expansions."""
    prelude = ""
    guarded = _guard_calls(code)
    if guarded != code:
        prelude += CALL_PRELUDE
    if "Game.GetEras()" in guarded:
        prelude += BASE_GAME_PRELUDE
        guarded = guarded.replace("Game.GetEras()", "__napEras()")
    return prelude + guarded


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


# Policies the stopgap slots first, best first; anything else of the right type follows.
POLICY_PREFERENCE = (
    "POLICY_URBAN_PLANNING",
    "POLICY_ILKUM",
    "POLICY_GOD_KING",
    "POLICY_COLONIZATION",
    "POLICY_NATURAL_PHILOSOPHY",
    "POLICY_RATIONALISM",
    "POLICY_DISCIPLINE",
    "POLICY_AGOGE",
    "POLICY_CONSCRIPTION",
)


def pick_policies(status: Any) -> dict[int, str]:
    """Fill each empty slot with the most preferred unused policy that fits it."""
    rank = {p: i for i, p in enumerate(POLICY_PREFERENCE)}
    used = {s.current_policy for s in status.slots if s.current_policy}
    picks: dict[int, str] = {}
    for slot in status.slots:
        if slot.current_policy:
            continue
        fits = [
            p
            for p in status.available_policies
            if p.policy_type not in used
            and (slot.slot_type == "SLOT_WILDCARD" or p.slot_type == slot.slot_type)
        ]
        if fits:
            best = min(fits, key=lambda p: rank.get(p.policy_type, len(rank)))
            picks[slot.slot_index] = best.policy_type
            used.add(best.policy_type)
    return picks


# Pantheons for a wide, builder-heavy game on the base game, best first.
PANTHEON_PREFERENCE = (
    "BELIEF_FERTILITY_RITES",
    "BELIEF_RELIGIOUS_SETTLEMENTS",
    "BELIEF_GOD_OF_THE_FORGE",
    "BELIEF_DIVINE_SPARK",
    "BELIEF_CITY_PATRON_GODDESS",
)


def pick_pantheon(status: Any) -> str | None:
    """The most preferred belief on offer, else the first one, else None."""
    offered: list[str] = [b.belief_type for b in getattr(status, "available_beliefs", None) or ()]
    if getattr(status, "has_pantheon", False) or not offered:
        return None
    rank = {b: i for i, b in enumerate(PANTHEON_PREFERENCE)}
    return min(offered, key=lambda b: (rank.get(b, len(rank)), offered.index(b)))


def pick_envoy(status: Any) -> int | None:
    """Pile envoys on the city-state we already favour most, toward suzerainty."""
    states = list(getattr(status, "city_states", None) or ())
    if not states:
        return None
    best = max(states, key=lambda c: (c.envoys_sent, -c.player_id))
    best.envoys_sent += 1  # so several tokens in one turn keep piling on the same one
    player_id: int = best.player_id
    return player_id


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


# Run in the AdvisorPopup Lua state: presses OK if an advisor is showing.
ADVISOR_OK_LUA = (
    "if not ContextPtr:IsHidden() and not Controls.AdvisorBase:IsHidden() then "
    'OnInputActionTriggered(Input.GetActionId("TutorialContinue")) print("DISMISSED") end '
)


OBSOLETE_POLICIES_LUA = """
local c = Players[Game.GetLocalPlayer()]:GetCulture()
for p in GameInfo.Policies() do
    if c:IsPolicyUnlocked(p.Index) and c.IsPolicyObsolete and c:IsPolicyObsolete(p.Index) then
        print("OBSOLETE|" .. p.PolicyType)
    end
end
print("{sentinel}")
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
        end_turn_timeout: float = 240.0,
        stall_after: float = 20.0,
    ) -> None:
        self._gs = game_state
        self._lq = lua
        self.load_timeout = load_timeout
        self.poll_every = poll_every
        self.end_turn_timeout = end_turn_timeout
        self.stall_after = stall_after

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

    async def end_turn(self) -> str:
        """End the turn, first filling empty policy slots if the game demands it.

        Policy filling is a fallback for slot blockers no policy action cleared. Pending
        diplomacy is answered first (``_settle_diplomacy``), and pantheon and envoy
        blockers are cleared here, since agents have no actions for them yet.
        """
        await self._settle_diplomacy()
        await self.dismiss_advisor()
        blockers = await self.end_turn_blockers()
        kinds = {kind for kind, _ in blockers}
        if "ENDTURN_BLOCKING_PANTHEON" in kinds:
            belief = pick_pantheon(await self._gs.get_pantheon_status())
            if belief:
                await self._gs.choose_pantheon(belief)
        if "ENDTURN_BLOCKING_GIVE_INFLUENCE_TOKEN" in kinds:
            status = await self._gs.get_city_states()
            for _ in range(status.tokens_available):
                target = pick_envoy(status)
                if target is None:
                    break
                await self._gs.send_envoy(target)
        if "ENDTURN_BLOCKING_FILL_CIVIC_SLOT" in kinds:
            assignments = pick_policies(await self.get_policies())
            if assignments:
                await self.set_policies(assignments)
        try:
            result = await self._end_turn_watched()
        except TimeoutError:
            # Most often an advisor popup that appeared mid-turn and holds the AI turns.
            await self.dismiss_advisor()
            # After a mid-turn diplomacy pause civ6-mcp marks the end-turn request as in
            # flight and never sends it again; if the game did not carry on, every later
            # end_turn only waits. Clear the mark so the next one sends the request.
            self._gs._pending_end_turn = False
            self._gs._pending_end_turn_from = None
            return f"Error: end turn did not finish in {self.end_turn_timeout:.0f}s"
        return result

    async def _turn_state(self) -> tuple[int, bool] | None:
        """``(turn, our turn still active)`` from GameCore, safe while the AI moves."""
        code = (
            "local id = Game.GetLocalPlayer and Game.GetLocalPlayer() or 0 "
            "print(Game.GetCurrentGameTurn() .. '|' .. tostring(Players[id]:IsTurnActive())) "
            f'print("{self._lq.SENTINEL}")'
        )
        try:
            lines = await self._gs.conn.execute_read(code)
        except Exception:
            return None
        for line in lines:
            turn, _, active = line.partition("|")
            if turn.isdigit():
                return int(turn), active == "true"
        return None

    async def _end_turn_watched(self) -> str:
        """civ6-mcp's end_turn, abandoned early when the turn plainly did not end.

        civ6-mcp waits up to ten minutes for the turn number to move. When the game
        refuses to end the turn (a unit whose automated move just finished needs
        orders, a popup), it is still our turn and nothing will change, so after
        ``stall_after`` seconds of that this gives up and says what blocks the turn.
        """
        before = await self._turn_state()
        task = asyncio.ensure_future(self._gs.end_turn())
        waited = 0.0
        try:
            while waited < self.end_turn_timeout:
                done, _ = await asyncio.wait({task}, timeout=self.poll_every * 2.5)
                if done:
                    reply: str = task.result()
                    return reply
                waited += self.poll_every * 2.5
                if before is None or waited < self.stall_after:
                    continue
                now = await self._turn_state()
                if now is not None and now == (before[0], True):
                    task.cancel()
                    self._gs._pending_end_turn = False
                    self._gs._pending_end_turn_from = None
                    blockers = await self.end_turn_blockers()
                    what = "; ".join(f"{k}: {m}" for k, m in blockers) or "none reported"
                    return (
                        f"Error: the turn did not end after {waited:.0f}s, "
                        f"it is still our turn. Blockers: {what}"
                    )
            raise TimeoutError
        finally:
            if not task.done():
                task.cancel()

    async def dismiss_advisor(self) -> bool:
        """Press OK on a tutorial advisor popup, which holds every AI turn until answered.

        The popup runs in its own Lua state; its global ``OnInputActionTriggered`` takes
        the same "TutorialContinue" action the OK hotkey sends.
        """
        conn = self._gs.conn
        states = getattr(conn, "lua_states", None) or {}
        idx = next((i for i, name in states.items() if name == "AdvisorPopup"), None)
        if idx is None:
            return False
        lines = await conn.execute_in_state(idx, ADVISOR_OK_LUA + f'print("{self._lq.SENTINEL}")')
        return "DISMISSED" in lines

    async def _settle_diplomacy(self, rounds: int = 6) -> None:
        """Answer what civ6-mcp's end_turn refuses to pass: open dialogs and offered deals.

        Napoleon has no diplomacy actions, so first meetings get a friendly answer, a deal
        that only gives us something (a delegation) is accepted, and any other is declined.
        """
        for _ in range(rounds):
            sessions = await self._gs.get_diplomacy_sessions()
            if not sessions:
                break
            for s in sessions:
                await self._gs.diplomacy_respond(s.other_player_id, "POSITIVE")
        for deal in await self._gs.get_pending_deals():
            await self._gs.respond_to_deal(deal.other_player_id, not deal.items_from_us)

    async def end_turn_blockers(self) -> list[tuple[str, str]]:
        lines = await self._gs.conn.execute_write(self._lq.build_end_turn_blocking_query())
        blockers: list[tuple[str, str]] = self._lq.parse_end_turn_blocking(lines)
        return blockers

    async def get_policies(self) -> Any:
        """civ6-mcp's policy status without obsolete policies.

        civ6-mcp lists every unlocked policy, including ones a later civic made obsolete;
        the game refuses those without an error (SILENT_FAILURE), which left a slot empty
        and the turn blocked on "Fill Policy Slot".
        """
        status = await self._gs.get_policies()
        lines = await self._gs.conn.execute_write(
            OBSOLETE_POLICIES_LUA.replace("{sentinel}", self._lq.SENTINEL)
        )
        obsolete = {line.split("|")[1] for line in lines if line.startswith("OBSOLETE|")}
        if obsolete:
            status.available_policies = [
                p for p in status.available_policies if p.policy_type not in obsolete
            ]
        return status

    async def set_policies(self, assignments: dict[int, str]) -> str:
        """civ6-mcp's set_policies, after closing any open diplomacy screen.

        With a leader's dialog open the game refuses policy changes without an error.
        Live turn 283: Egypt's dialog stayed open, the empty slot stayed empty, and the
        turn never ended, so the end-turn settling never ran.
        """
        await self._settle_diplomacy()
        reply: str = await self._gs.set_policies(assignments)
        return reply

    async def ready_unit_ids(self) -> list[int]:
        lines: list[str] = await self._gs.conn.execute_write(
            READY_UNITS_LUA.replace("{sentinel}", self._lq.SENTINEL)
        )
        return [int(line.split("|")[1]) for line in lines if line.startswith("READY|")]

    async def available_governments(self) -> list[tuple[str, bool]]:
        """Unlocked governments as ``(GOVERNMENT_*, is_current)``, from civ6-mcp's own query.

        Unverified on the base game: it reads ``GameInfo.Government_SlotCounts``.
        """
        lines = await self._gs.conn.execute_write(self._lq.build_available_governments_query())
        out = []
        for line in lines:
            parts = line.split("|")
            if parts[0] == "GOV" and len(parts) >= 4:
                out.append((parts[1], parts[3] == "CURRENT"))
        return out

    async def consider_government_change(self) -> str:
        """Dismiss the "consider a government change" blocker, the way civ6-mcp's end_turn does."""
        await self._gs.conn.execute_write(
            "Players[Game.GetLocalPlayer()]:GetCulture():SetGovernmentChangeConsidered(true) "
            f'print("OK") print("{self._lq.SENTINEL}")'
        )
        return "OK:GOVERNMENT_CHANGE_CONSIDERED"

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
    attach: bool = False,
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
    return Civ6Backend(source, saves, max_turns=max_turns, loop=loop, attach=attach)
