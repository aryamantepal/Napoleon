"""LiveSource's wrapping of civ6-mcp's GameState, against a stand-in GameState."""

import asyncio
from types import SimpleNamespace

import pytest

from napoleon.civ6.live import (
    _GUARDED_CALL,
    LiveSource,
    _mask_lua,
    base_game_lua,
    pick_policies,
)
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
    assert '__napCall(p, "GetFavor", 0)' in out
    assert '__napCall(c, "GetCulturalIdentity", nil)' in out
    assert out.splitlines()[0].startswith("local function __napCall")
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


def test_base_game_lua_guards_expansion_calls_with_arguments():
    out = base_game_lua("local g = pDiplo:GetGrievancesAgainst(i)")
    assert out.endswith('local g = __napCall(pDiplo, "GetGrievancesAgainst", 0, i)')


def test_base_game_lua_guards_dot_calls():
    out = base_game_lua("local ok = UnitManager.CanStartOperation(u, op, nil, params)")
    assert out.endswith(
        'local ok = __napDot(UnitManager, "CanStartOperation", false, u, op, nil, params)'
    )


def test_base_game_lua_guards_the_units_query_line_that_failed_live():
    # civ6-mcp's units query, line 65 of the script. Live it ran in the GameCore state,
    # where UnitManager.CanStartOperation is nil: "function expected instead of nil".
    line = "losOK = UnitManager.CanStartOperation(u, UnitOperationTypes.RANGE_ATTACK, nil, lp)"
    out = base_game_lua(f"local lp = {{}}\n{line}\nprint(losOK)")
    assert out.splitlines()[1] == (
        'losOK = __napDot(UnitManager, "CanStartOperation", false, '
        "u, UnitOperationTypes.RANGE_ATTACK, nil, lp)"
    )
    assert "UnitManager.CanStartOperation(" not in out


def test_base_game_lua_guards_calls_on_an_indexed_receiver():
    out = base_game_lua("local favor = Players[me]:GetFavor()")
    assert out.endswith('local favor = __napCall(Players[me], "GetFavor", 0)')


def test_base_game_lua_guards_calls_on_a_chained_receiver():
    out = base_game_lua("local g = pPlayer:GetDiplomacy():GetGrievancesAgainst(i)")
    assert out.endswith('local g = __napCall(pPlayer:GetDiplomacy(), "GetGrievancesAgainst", 0, i)')
    out = base_game_lua("local f = Players[Game.GetLocalPlayer()]:GetFavor()")
    assert out.endswith('local f = __napCall(Players[Game.GetLocalPlayer()], "GetFavor", 0)')


def test_base_game_lua_guards_calls_on_a_dotted_receiver():
    out = base_game_lua("local f = a.b:GetFavor()")
    assert out.endswith('local f = __napCall(a.b, "GetFavor", 0)')


def test_base_game_lua_guards_calls_inside_arguments_and_receivers():
    out = base_game_lua("x = p:GetFavor(q:GetFavor(), UnitManager.CanStartOperation(u))")
    assert out.endswith(
        'x = __napCall(p, "GetFavor", 0, __napCall(q, "GetFavor", 0), '
        '__napDot(UnitManager, "CanStartOperation", false, u))'
    )
    out = base_game_lua("x = p:GetFavor():GetFavor()")
    assert out.endswith('x = __napCall(__napCall(p, "GetFavor", 0), "GetFavor", 0)')


def test_base_game_lua_does_not_guard_a_call_chained_onto_a_guarded_result():
    # The default is nil, so the outer call still fails on the base game. civ6-mcp only
    # chains onto a guarded result inside pcall, which catches it, so this is left alone.
    out = base_game_lua("local ci = c:GetCulturalIdentity():GetLoyalty()")
    assert out.endswith('local ci = __napCall(c, "GetCulturalIdentity", nil):GetLoyalty()')


@pytest.mark.parametrize(
    "code",
    [
        "x = p:GetFavorPerTurn()",
        "x = UnitManager.CanStartOperationNow(u)",
        "if p.GetFavor then x = 1 end",
        "if p:GetFavor then x = 1 end",
        "local ok = pcall(UnitManager.CanStartOperation, u)",
        'print("p:GetFavor() and UnitManager.CanStartOperation(u)")',
        "print('p:GetFavor()')",
        'print("a \\" p:GetFavor()")',
        "x = [[p:GetFavor()]]",
        "x = [==[ ]] p:GetFavor() ]==]",
        "-- p:GetFavor() UnitManager.CanStartOperation(u)",
        "--[[ p:GetFavor() ]] x = 1",
        "local GetFavor = 1",
        "function P.GetFavor(self) return 1 end",
        "function P:GetFavor() return 1 end",
    ],
)
def test_base_game_lua_leaves_near_misses_alone(code):
    assert base_game_lua(code) == code


def test_base_game_lua_guards_a_call_after_a_string_or_comment_with_the_same_text():
    code = 'print("p:GetFavor()") -- q:GetFavor()\nlocal f = r:GetFavor()'
    out = base_game_lua(code)
    assert out.splitlines()[1] == 'local f = __napCall(r, "GetFavor", 0)'
    assert out.splitlines()[0].endswith('print("p:GetFavor()") -- q:GetFavor()')


def test_base_game_lua_keeps_call_arguments_that_hold_strings():
    out = base_game_lua('local f = p:GetFavor("a)b")')
    assert out.endswith('local f = __napCall(p, "GetFavor", 0, "a)b")')


def test_base_game_lua_guards_calls_with_blanks_before_the_parens():
    out = base_game_lua("local f = p:GetFavor ( )")
    assert out.endswith('local f = __napCall(p, "GetFavor", 0 )')


def test_base_game_lua_keeps_a_newline_inside_empty_parens():
    code = "local f = p:GetFavor(\n)\nprint(f)"
    out = base_game_lua(code)
    assert out.splitlines()[0].endswith('local f = __napCall(p, "GetFavor", 0')
    assert out.splitlines()[1] == ")"
    assert out.count("\n") == code.count("\n")


def test_base_game_lua_does_not_glue_a_guarded_call_to_a_keyword():
    out = base_game_lua("return(p):GetFavor()")
    assert out.endswith('return __napCall((p), "GetFavor", 0)')


def test_base_game_lua_keeps_the_eras_shim_beside_the_call_guards():
    code = "local f = Players[me]:GetFavor()\nlocal e = Game.GetEras():GetCurrentEra()"
    out = base_game_lua(code)
    assert out.splitlines()[0].startswith("local function __napCall")
    assert "local function __napEras()" in out.splitlines()[0]
    assert "__napEras():GetCurrentEra()" in out
    assert out.count("\n") == code.count("\n")


def test_base_game_lua_over_civ6_mcps_own_builders():
    lq = pytest.importorskip("civ_mcp.lua")
    scripts = {
        name: getattr(lq, name)()
        for name in dir(lq)
        if name.startswith("build_") and "sentinel" not in name
        if _takes_no_arguments(getattr(lq, name))
    }
    assert len(scripts) > 20
    for name, code in scripts.items():
        out = base_game_lua(code)
        assert out.count("\n") == code.count("\n"), name
        assert not _GUARDED_CALL.search(_mask_lua(out)), name  # no unguarded call is left
        for m in _GUARDED_CALL.finditer(code):  # text in a string or comment is untouched
            if not _GUARDED_CALL.match(_mask_lua(code), m.start()):
                assert code[max(0, m.start() - 20) : m.end()] in out, name
    units = base_game_lua(scripts["build_units_query"])
    assert units.splitlines()[0].startswith("local function __napCall")
    ranged = [line for line in units.splitlines() if "RANGE_ATTACK, nil, lp)" in line]
    assert ranged
    assert all('__napDot(UnitManager, "CanStartOperation", false' in line for line in ranged)


def _takes_no_arguments(fn) -> bool:
    import inspect

    return callable(fn) and all(
        p.default is not inspect.Parameter.empty for p in inspect.signature(fn).parameters.values()
    )


def test_guard_helpers_pass_arguments_and_returns_through_in_lua():
    lupa = pytest.importorskip("lupa")
    lua = lupa.LuaRuntime()
    have = (
        "UnitManager = {CanStartOperation = function(u, op, a, b, c) "
        "return u == 1, select('#', u, op, a, b, c), b, c end} "
        "P = {fav = 7, GetFavor = function(self, x) return self.fav, x end} "
        "Players = {[3] = P} "
    )
    run = lambda setup, code: lua.execute(setup + base_game_lua(code))  # noqa: E731
    code = "return UnitManager.CanStartOperation(1, 'op', nil, 'b', 'c')"
    assert tuple(run(have, code)) == (True, 5, "b", "c")
    assert tuple(run(have, "return Players[3]:GetFavor('x')")) == (7, "x")
    assert run("UnitManager = {} ", code) is False
    assert run("UnitManager = nil ", code) is False
    assert run("Players = {[3] = {}} ", "return Players[3]:GetFavor('x')") == 0


def test_pick_policies_fills_empty_slots_by_preference_and_type():
    def slot(i, kind, cur=None):
        return SimpleNamespace(slot_index=i, slot_type=kind, current_policy=cur)

    def pol(name, kind):
        return SimpleNamespace(policy_type=name, slot_type=kind)

    status = SimpleNamespace(
        slots=[slot(0, "SLOT_MILITARY"), slot(1, "SLOT_ECONOMIC"), slot(2, "SLOT_WILDCARD")],
        available_policies=[
            pol("POLICY_GOD_KING", "SLOT_ECONOMIC"),
            pol("POLICY_SURVEY", "SLOT_MILITARY"),
            pol("POLICY_URBAN_PLANNING", "SLOT_ECONOMIC"),
        ],
    )
    assert pick_policies(status) == {
        0: "POLICY_SURVEY",
        1: "POLICY_URBAN_PLANNING",
        2: "POLICY_GOD_KING",
    }


class DiploGameState:
    """Has one first meeting that takes two answers, and two offered deals."""

    def __init__(self) -> None:
        self.answers: list[tuple[int, str]] = []
        self.deals: list[tuple[int, bool]] = []
        self.ended = False
        self.conn = SimpleNamespace(lua_states={})

    async def get_diplomacy_sessions(self):
        if len(self.answers) >= 2:
            return []
        return [SimpleNamespace(other_player_id=3)]

    async def diplomacy_respond(self, pid, response):
        self.answers.append((pid, response))
        return "OK"

    async def get_pending_deals(self):
        return [
            SimpleNamespace(other_player_id=3, items_from_us=[]),
            SimpleNamespace(other_player_id=4, items_from_us=["gold"]),
        ]

    async def respond_to_deal(self, pid, accept):
        self.deals.append((pid, accept))
        return "OK"

    async def end_turn(self):
        self.ended = True
        return "Turn 16 ended. Now turn 17."


def test_end_turn_answers_first_meetings_and_deals_first():
    gs = DiploGameState()
    src = LiveSource(gs, lua=SimpleNamespace(SENTINEL="END"))

    async def no_blockers():
        return []

    src.end_turn_blockers = no_blockers
    assert asyncio.run(src.end_turn()).startswith("Turn 16 ended")
    assert gs.answers == [(3, "POSITIVE"), (3, "POSITIVE")]
    assert gs.deals == [(3, True), (4, False)]


def test_diplomacy_refusal_counts_as_an_error():
    assert is_error("Cannot end turn: diplomacy encounter pending with Egypt (Cleopatra).")


class AdvisorConn:
    lua_states = {3: "InGame", 95: "AdvisorPopup"}

    def __init__(self) -> None:
        self.ran: list[tuple[int, str]] = []

    async def execute_in_state(self, idx, code):
        self.ran.append((idx, code))
        return ["DISMISSED"]


def test_dismiss_advisor_presses_ok_in_the_popup_state():
    gs = SimpleNamespace(conn=AdvisorConn())
    src = LiveSource(gs, lua=SimpleNamespace(SENTINEL="END"))
    assert asyncio.run(src.dismiss_advisor())
    idx, code = gs.conn.ran[0]
    assert idx == 95 and "TutorialContinue" in code


def test_end_turn_that_hangs_is_an_error():
    gs = DiploGameState()

    async def hang():
        await asyncio.sleep(10)

    gs.end_turn = hang
    src = LiveSource(gs, lua=SimpleNamespace(SENTINEL="END"), end_turn_timeout=0.01)

    async def no_blockers():
        return []

    src.end_turn_blockers = no_blockers
    gs._pending_end_turn, gs._pending_end_turn_from = True, 13
    assert is_error(asyncio.run(src.end_turn()))
    # civ6-mcp's in-flight mark is cleared, so the next end_turn sends the request again.
    assert gs._pending_end_turn is False and gs._pending_end_turn_from is None


def test_pick_pantheon_prefers_wide_play_and_falls_back_to_the_first():
    from napoleon.civ6.live import pick_pantheon

    def status(*names, has=False):
        beliefs = [SimpleNamespace(belief_type=n) for n in names]
        return SimpleNamespace(has_pantheon=has, available_beliefs=beliefs)

    assert pick_pantheon(status("BELIEF_X", "BELIEF_GOD_OF_THE_FORGE")) == "BELIEF_GOD_OF_THE_FORGE"
    assert pick_pantheon(status("BELIEF_X", "BELIEF_Y")) == "BELIEF_X"
    assert pick_pantheon(status("BELIEF_X", has=True)) is None


def test_pick_envoy_piles_onto_the_favourite():
    from napoleon.civ6.live import pick_envoy

    a = SimpleNamespace(player_id=12, envoys_sent=1)
    b = SimpleNamespace(player_id=13, envoys_sent=0)
    status = SimpleNamespace(city_states=[a, b])
    assert [pick_envoy(status), pick_envoy(status)] == [12, 12]
    assert pick_envoy(SimpleNamespace(city_states=[])) is None


def test_obsolete_policies_are_not_offered():
    import asyncio
    from types import SimpleNamespace as NS

    from napoleon.civ6.live import LiveSource

    class Conn:
        async def execute_write(self, code):
            return ["OBSOLETE|POLICY_GOD_KING", "DONE"]

    class GS:
        conn = Conn()

        async def get_policies(self):
            return NS(
                slots=[],
                available_policies=[
                    NS(policy_type="POLICY_GOD_KING"),
                    NS(policy_type="POLICY_LAND_SURVEYORS"),
                ],
            )

    src = LiveSource(GS(), NS(SENTINEL="DONE"))
    status = asyncio.run(src.get_policies())
    assert [p.policy_type for p in status.available_policies] == ["POLICY_LAND_SURVEYORS"]


def test_policies_are_set_after_open_diplomacy_is_answered():
    import asyncio
    from types import SimpleNamespace as NS

    from napoleon.civ6.live import LiveSource

    calls = []

    class GS:
        open = [NS(other_player_id=4)]

        async def get_diplomacy_sessions(self):
            return self.open

        async def diplomacy_respond(self, pid, answer):
            calls.append(("respond", pid))
            self.open = []

        async def get_pending_deals(self):
            return []

        async def set_policies(self, assignments):
            calls.append(("set", assignments))
            return "POLICIES_SET"

    asyncio.run(LiveSource(GS(), NS(SENTINEL="DONE")).set_policies({1: "POLICY_X"}))
    assert calls == [("respond", 4), ("set", {1: "POLICY_X"})]


def test_end_turn_gives_up_early_when_it_is_still_our_turn():
    class Conn:
        async def execute_read(self, code):
            return ["30|true", "END"]

    class GS:
        conn = Conn()
        _pending_end_turn = True
        _pending_end_turn_from = 30

        async def end_turn(self):
            await asyncio.sleep(10)

    src = LiveSource(GS(), lua=SimpleNamespace(SENTINEL="END"), poll_every=0.01, stall_after=0.05)

    async def blockers():
        return [("ENDTURN_BLOCKING_UNITS", "Command Units")]

    src.end_turn_blockers = blockers
    out = asyncio.run(src._end_turn_watched())
    assert out.startswith("Error: the turn did not end") and "Command Units" in out
    assert src._gs._pending_end_turn is False
