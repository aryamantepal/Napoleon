"""``GameBackend`` over civ6-mcp."""

from __future__ import annotations

import asyncio
import dataclasses
import re
import sys
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from napoleon.civ6.coords import axial_to_offset
from napoleon.civ6.incremental import (
    CITY_SIGHT,
    FULL,
    PLACEMENT_RANGE,
    UNIT_SIGHT,
    WARM_FULL,
    Plan,
    Read,
    ReadCache,
    action_key,
    is_dirty,
    plan_for,
    surprise,
)
from napoleon.civ6.names import (
    civic_type,
    government_type,
    improvement_type,
    policy_type,
    short,
    tech_type,
)
from napoleon.civ6.source import Civ6Source, is_error, unit_index
from napoleon.civ6.translate import Lookup, RawState, translate
from napoleon.schema import (
    Action,
    EndTurn,
    ImproveTile,
    MakeTradeRoute,
    MoveUnit,
    Purchase,
    RemoveFeature,
    SetCivic,
    SetGovernment,
    SetPolicy,
    SetProduction,
    SetResearch,
    Snapshot,
    StepResult,
    UnitCommand,
)

if TYPE_CHECKING:
    from napoleon.civ6.profile import ReadProfiler

T = TypeVar("T")

# The starting saves ``--backend civ6`` loads by scenario unless ``--save`` says otherwise
# (docs/civ6-live-setup.md). The last three are CivBench's scenarios, each a copy of a save in
# civ6-mcp's evals/saves/, so results line up with its leaderboard: ``ground_control`` is
# 0A_GROUND_CONTROL, ``snowflake`` is 0B_SNOWFLAKE and ``cry_havoc`` is 0C_CRY_HAVOC.
# TODO(#96): napoleon_snowflake and napoleon_cry_havoc must be copied into the game's save folder
# by hand (docs/civ6-live-setup.md), and all three need Gathering Storm, which this Mac lacks.
# No live run has loaded either of them yet.
DEFAULT_SAVES: dict[str, str] = {
    "default": "napoleon_default",
    "bad_opening": "napoleon_bad_desert",
    "bad_neighbor": "napoleon_bad_neighbor",
    "ground_control": "napoleon_ground_control",
    "snowflake": "napoleon_snowflake",
    "cry_havoc": "napoleon_cry_havoc",
}
GROUND_CONTROL_TURNS = 330  # CivBench's turn budget at Quick speed

# Districts that get placement reads: the goal districts greedy builds, and two more.
PLACED_DISTRICTS = ("campus", "commercial_hub", "industrial_zone", "holy_site")
MAX_EVENT_CHARS = 2000


class Civ6Backend:
    """Real Civ VI through civ6-mcp.

    ``saves`` maps scenario names to save names that ``load_game_save`` accepts, so
    ``reset("bad_opening", seed)`` loads the save named for ``bad_opening``. A save fixes
    the map and the AI, so ``seed`` is recorded by the runner but does not change the
    game.

    civ6-mcp is async; this class owns an event loop and runs each call to completion,
    so it fits the synchronous ``GameBackend`` protocol. Pass ``loop`` when the source
    was built on an existing loop (``napoleon.civ6.live`` does this).

    By default every action is followed by a full re-read of the game. ``incremental=True``
    re-reads only what the action can have changed (``napoleon.civ6.incremental.PLANS``) and
    reuses the last read for the rest. ``verify`` (``"log"`` or ``"raise"``) also does the
    full read after every action, compares the two snapshots and their lookups, and on a
    difference logs it (and carries on with the full read) or raises ``IncrementalMismatch``.
    ``profiler`` times every read (``napoleon.civ6.profile``).
    """

    def __init__(
        self,
        source: Civ6Source,
        saves: Mapping[str, str],
        *,
        max_turns: int | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        attach: bool = False,
        incremental: bool = False,
        verify: Literal["log", "raise"] | None = None,
        profiler: ReadProfiler | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.source = source
        self.attach_only = attach
        self.saves = dict(saves)
        self.max_turns = max_turns
        self.loop = loop or asyncio.new_event_loop()
        self.incremental = incremental or verify is not None
        self.verify = verify
        self.profiler = profiler
        self.log = log or _stderr
        self.mismatches = 0
        self._snap: Snapshot | None = None
        self._lookup = Lookup()
        self._raw: RawState | None = None  # what the last refresh read, for the next one
        self._cache = ReadCache()
        self._pending = FULL  # what the next refresh reads again
        self._phase = "first"  # for the profiler: what the next snapshot read follows
        self._ready = False

    def run(self, coro: Awaitable[T]) -> T:
        return self.loop.run_until_complete(coro)

    def attach(self) -> None:
        """Use the game already running instead of loading a save with ``reset``."""
        self._ready = True
        self._forget()

    def _forget(self) -> None:
        self._snap = None
        self._raw = None
        self._cache = ReadCache()
        self._pending = FULL

    def refresh(self) -> None:
        """Forget the cached snapshot so the next ``snapshot()`` reads the whole game again."""
        self._snap = None
        self._pending = FULL

    # GameBackend -----------------------------------------------------------------

    def reset(self, scenario: str, seed: int) -> None:
        if self.attach_only:  # play on from the game as it stands, no load
            self.attach()
            return
        if scenario not in self.saves:
            raise ValueError(f"no save for scenario {scenario!r}; known: {sorted(self.saves)}")
        result = self.run(self.source.load_game_save(self.saves[scenario]))
        if is_error(result):
            raise RuntimeError(f"could not load {self.saves[scenario]!r}: {result}")
        self._ready = True
        self._forget()

    def snapshot(self) -> Snapshot:
        if not self._ready:
            raise RuntimeError("call reset() first")
        if self._snap is None:
            self._snap, self._lookup = self._read_snapshot()
        return self._snap

    def outcome(self) -> str | None:
        """Why the game ended, from the last read (``describe_game_over``), ``"turn_limit"``
        when it ran out of turns, or ``None`` while it goes on."""
        snap = self.snapshot()
        if not snap.done:
            return None
        if self._raw is not None and self._raw.game_over is not None:
            return describe_game_over(self._raw.game_over)
        return "turn_limit"

    def full_read(self) -> tuple[Snapshot, Lookup]:
        """A snapshot from a cold full read: nothing cached is used and nothing is kept."""
        raw = self.run(self._read_state(None, FULL, ReadCache()))
        return translate(raw, max_turns=self.max_turns)

    def apply(self, action: Action) -> StepResult:
        before = self.snapshot()
        plan = FULL
        phase = "after:" + action_key(action, self._lookup)
        if self.incremental and self._raw is not None:
            plan = plan_for(action, self._raw, self._lookup)
        if self.profiler:
            self.profiler.phase = phase
        try:
            result = self.run(self._dispatch(action))
        finally:
            self._snap = None
            self._pending = FULL  # an action that raised may have done anything
        if is_error(result) or "SILENT_FAILURE" in result or _stuck_move(result):
            # A refused action should have changed nothing, but a move can stop halfway, so
            # the next read is a full one.
            return StepResult(ok=False, error=_clip(result))
        self._pending, self._phase = plan, phase
        after = self.snapshot()
        return StepResult(
            ok=True,
            events=(_clip(result),) if result else (),
            turn_ended=after.turn > before.turn,
            done=after.done,
        )

    # Reads -----------------------------------------------------------------------

    def _read_snapshot(self) -> tuple[Snapshot, Lookup]:
        """Read the game, all of it or what the last action made stale, and translate it."""
        plan, phase = self._pending, self._phase
        self._pending, self._phase = FULL, "refresh"
        prof = self.profiler
        if prof:
            prof.begin(phase)
        prev = self._raw if self.incremental and plan is not FULL else None
        mode = "full" if prev is None else "incremental"
        if prev is None:
            plan = FULL
            if self.incremental:
                self._cache = ReadCache()  # a full read in this mode starts cold
            else:
                plan = WARM_FULL  # the default mode keeps district placements for the turn
        raw = self.run(self._read_state(prev, plan, self._cache))
        if prev is not None and plan.watch and (changed := surprise(plan, prev, raw)):
            self.log(f"incremental: {phase} changed {', '.join(changed)}; reading everything")
            self._cache = ReadCache()
            raw, mode = self.run(self._read_state(None, FULL, self._cache)), "escalated"
        snap, look = translate(raw, max_turns=self.max_turns)
        if self.verify and mode != "full":
            snap, look, raw = self._verified(phase, snap, look, raw)
        self._raw = raw
        if prof:
            prof.end(mode)
        return snap, look

    def _verified(
        self, phase: str, snap: Snapshot, look: Lookup, raw: RawState
    ) -> tuple[Snapshot, Lookup, RawState]:
        """Compare an incremental read with a cold full one. On a difference: log it and carry
        on with the full read, or raise (``verify="raise"``)."""
        cache = ReadCache()
        if self.profiler:
            self.profiler.pause()  # the check is not part of what a refresh costs
        try:
            full_raw = self.run(self._read_state(None, FULL, cache))
        finally:
            if self.profiler:
                self.profiler.resume()
        full_snap, full_look = translate(full_raw, max_turns=self.max_turns)
        if snap == full_snap and look == full_look:
            return snap, look, raw
        self.mismatches += 1
        message = (
            f"incremental MISMATCH {phase}: "
            f"snapshot {_differ(snap, full_snap)}; lookup {_differ(look, full_look)}; "
            f"raw {_differ(raw, full_raw)}"
        )
        if self.verify == "raise":
            raise IncrementalMismatch(message)
        self.log(message)
        self._cache = cache
        return full_snap, full_look, full_raw

    async def _read_state(self, prev: RawState | None, plan: Plan, cache: ReadCache) -> RawState:
        """Read what ``plan`` says is stale; take the rest from ``prev``. A full read is
        ``prev=None`` with ``FULL`` (or ``WARM_FULL``), so both paths run the same code."""
        s = self.source

        def stale(read: Read) -> bool:
            return read in plan.reads

        def old(name: str) -> Any:
            return getattr(prev, name)

        overview = await s.get_game_overview() if stale(Read.OVERVIEW) else old("overview")
        units = await s.get_units() if stale(Read.UNITS) else old("units")
        cities = (await s.get_cities())[0] if stale(Read.CITIES) else old("cities")
        tech = await s.get_tech_civics() if stale(Read.TECH) else old("tech")
        diplomacy = await s.get_diplomacy() if stale(Read.DIPLOMACY) else old("diplomacy")
        if stale(Read.BLOCKERS):
            blockers = await s.end_turn_blockers()
            ready = await s.ready_unit_ids()
        else:
            blockers, ready = old("blockers"), old("ready_units")
        game_over = await s.check_game_over() if stale(Read.GAME_OVER) else old("game_over")
        if stale(Read.POLICIES):
            policies = await s.get_policies()
            governments = await s.available_governments()
        else:
            policies, governments = old("policies"), old("governments")
        if stale(Read.TRADE):
            trade, destinations = await self._read_trade(units, cities)
        else:
            trade, destinations = old("trade"), old("trade_destinations")

        # Where the acting unit ended up, so the map areas along its path count as changed.
        dest = next(((u.x, u.y) for u in units if u.unit_id == plan.unit_id), None)
        centers: dict[tuple[int, int], int] = {}
        for c in cities:
            centers[(c.x, c.y)] = max(centers.get((c.x, c.y), 0), CITY_SIGHT)
        for u in units:
            centers[(u.x, u.y)] = max(centers.get((u.x, u.y), 0), UNIT_SIGHT)
        tiles: list[Any] = []
        areas: dict[tuple[int, int, int], list[Any]] = {}
        for (x, y), radius in sorted(centers.items()):
            area = None if stale(Read.TILES) else cache.tiles.get((x, y, radius))
            if area is None or is_dirty(plan, dest, (x, y), radius, square=True):
                area = await s.get_map_area(x, y, radius)
            areas[(x, y, radius)] = area
            tiles += area
        cache.tiles = areas

        before: dict[int, list[Any]] = {} if prev is None else prev.production
        production: dict[int, list[Any]] = {}
        for c in cities:
            if (
                stale(Read.PRODUCTION)
                or (plan.city and c.city_id == plan.city_id)
                or c.city_id not in before
            ):
                production[c.city_id] = await s.list_city_production(c.city_id)
            else:
                production[c.city_id] = before[c.city_id]

        if stale(Read.ADVISOR):
            cache.placements = {}
        else:
            for c in cities:
                if is_dirty(plan, dest, (c.x, c.y), PLACEMENT_RANGE):
                    for key in [k for k in cache.placements if k[0] == c.city_id]:
                        del cache.placements[key]
        placements = await self._read_placements(cities, production, overview.turn, cache)
        return RawState(
            overview=overview,
            units=units,
            cities=cities,
            tech=tech,
            diplomacy=diplomacy,
            tiles=tiles,
            production=production,
            blockers=blockers,
            ready_units=ready,
            game_over=game_over,
            policies=policies,
            governments=governments,
            trade=trade,
            trade_destinations=destinations,
            placements=placements,
        )

    async def _read_placements(
        self,
        cities: list[Any],
        production: dict[int, list[Any]],
        turn: int,
        cache: ReadCache,
    ) -> dict[int, dict[str, list[Any]]]:
        """District placements, for cities with nothing in production only (the read costs a
        game query per district, and production can only change then). Answers are kept for
        the turn: the snapshot is read again after every action. A failed or refused read
        (the Lua is unverified on the base game) drops that district, not the snapshot.
        """
        if turn != cache.placement_turn:
            cache.placement_turn, cache.placements = turn, {}
        out: dict[int, dict[str, list[Any]]] = {}
        for c in cities:
            if short(getattr(c, "currently_building", None)):
                continue
            for o in production.get(c.city_id, ()):
                name = short(o.item_name)
                if o.category != "DISTRICT" or getattr(o, "is_repair", False):
                    continue
                if name not in PLACED_DISTRICTS:
                    continue
                key = (c.city_id, name)
                if key not in cache.placements:
                    try:
                        found = await self.source.get_district_advisor(c.city_id, o.item_name)
                    except Exception:
                        found = []
                    cache.placements[key] = found if isinstance(found, list) else []
                if cache.placements[key]:
                    out.setdefault(c.city_id, {})[name] = cache.placements[key]
        return out

    async def _read_trade(
        self, units: list[Any], cities: list[Any]
    ) -> tuple[Any | None, dict[int, list[Any]]]:
        """Route capacity, and the destinations for each idle trader standing in a city.

        A failed trade read (the Lua is unverified on the base game) leaves the snapshot
        without trade information instead of failing the whole read.
        """
        if not cities:
            return None, {}
        s = self.source
        try:
            trade = await s.get_trade_routes()
            idle = {t.unit_id for t in trade.traders if not t.on_route}
            in_city = {(c.x, c.y) for c in cities}
            destinations: dict[int, list[Any]] = {}
            if trade.active_count < trade.capacity:
                for u in units:
                    if (
                        "TRADER" in u.unit_type
                        and u.moves_remaining > 0
                        and (u.unit_id in idle or unit_index(u.unit_id) in idle)
                        and (u.x, u.y) in in_city
                    ):
                        destinations[u.unit_id] = await s.get_trade_destinations(
                            unit_index(u.unit_id)
                        )
        except Exception:
            return None, {}
        return trade, destinations

    # Actions ---------------------------------------------------------------------

    async def _dispatch(self, action: Action) -> str:
        s = self.source
        match action:
            case MoveUnit(unit_id=uid, to=to):
                x, y = axial_to_offset(to)
                if to in self._lookup.foreign_units:
                    return await s.attack_unit(unit_index(uid), x, y)
                return await s.move_unit(unit_index(uid), x, y)
            case UnitCommand(unit_id=uid, command="found_city"):
                return await s.found_city(unit_index(uid))
            case UnitCommand(unit_id=uid, command="fortify"):
                result = await s.fortify_unit(unit_index(uid))
                if result.startswith("ALREADY_FORTIFIED"):
                    # The game can list a fortified unit as awaiting orders; fortifying again
                    # changes nothing, so the turn would stay blocked. Skip it instead.
                    return await s.skip_unit(unit_index(uid))
                return result
            case UnitCommand(unit_id=uid, command="skip"):
                return await s.skip_unit(unit_index(uid))
            case SetProduction(city_id=cid, item=item, at=at) if at is not None:
                category, name = self._lookup.districts[(cid, item)]
                x, y = axial_to_offset(at)
                return await s.set_city_production(cid, category, name, x, y)
            case SetProduction(city_id=cid, item=item):
                category, name = self._lookup.production[(cid, item)]
                return await s.set_city_production(cid, category, name)
            case Purchase(city_id=cid, item=item):
                category, name = self._lookup.purchases[(cid, item)]
                return await s.purchase_item(cid, category, name)
            case SetResearch(tech=t):
                return await s.set_research(self._lookup.techs.get(t, tech_type(t)))
            case SetCivic(civic=c):
                return await s.set_civic(self._lookup.civics.get(c, civic_type(c)))
            case ImproveTile(unit_id=uid, improvement=name):
                return await s.improve_tile(unit_index(uid), improvement_type(name))
            case RemoveFeature(unit_id=uid):
                return await s.remove_feature(unit_index(uid))
            case MakeTradeRoute(unit_id=uid, target_city_id=target):
                x, y = self._lookup.trade_targets[(uid, target)]
                return await s.make_trade_route(unit_index(uid), x, y)
            case SetPolicy(slot=slot, policy=name):
                full = self._lookup.policies.get(name, policy_type(name))
                return await s.set_policies({slot: full})
            case SetGovernment(government=name):
                if name == self._lookup.government:
                    return await s.consider_government_change()
                return await s.change_government(
                    self._lookup.governments.get(name, government_type(name))
                )
            case EndTurn():
                return await s.end_turn()
        raise TypeError(f"unsupported action {action!r}")


class IncrementalMismatch(AssertionError):
    """An incremental snapshot differs from a full read (``verify="raise"``)."""


def describe_game_over(status: Any) -> str:
    """One line for a game-over status (civ6-mcp's ``GameOverStatus`` or ``live.GameOver``):
    ``defeat: eliminated``, ``defeat: turn limit``, ``defeat: <winner> won (<victory>)`` or
    ``victory: <victory>``. A dead local player is an elimination whatever else it says:
    civ6-mcp reports the Defeat screen with no winner as a victory with the player dead."""
    if not getattr(status, "player_alive", True):
        return "defeat: eliminated"
    kind = getattr(status, "victory_type", None) or "Unknown"
    if getattr(status, "is_defeat", False):
        if kind == "TurnLimit":
            return "defeat: turn limit"
        return f"defeat: {getattr(status, 'winner_name', None) or 'Unknown'} won ({kind})"
    return f"victory: {kind}"


def _stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _differ(a: Any, b: Any) -> str:
    """Names of the fields that differ between two models or dataclasses, for the log."""
    names = list(type(a).model_fields) if hasattr(type(a), "model_fields") else None
    if names is None:
        names = [f.name for f in dataclasses.fields(a)]
    bad = [n for n in names if getattr(a, n) != getattr(b, n)]
    if "legal_actions" in bad:
        have, want = {repr(x) for x in a.legal_actions}, {repr(x) for x in b.legal_actions}
        bad.append(f"extra={sorted(have - want)[:3]} missing={sorted(want - have)[:3]}")
    return "[" + ", ".join(bad) + "]"


def _stuck_move(result: str) -> bool:
    """civ6-mcp's move reply when the unit went nowhere: ``...from:X,Y|now_at:X,Y|BLOCKED``."""
    m = re.search(r"from:(-?\d+,-?\d+)\|now_at:(-?\d+,-?\d+)\|BLOCKED", result)
    return m is not None and m[1] == m[2]


def _clip(text: str) -> str:
    text = text.strip()
    return text if len(text) <= MAX_EVENT_CHARS else text[: MAX_EVENT_CHARS - 1] + "…"
