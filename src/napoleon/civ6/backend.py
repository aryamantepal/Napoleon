"""``GameBackend`` over civ6-mcp."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Mapping
from typing import Any, TypeVar

from napoleon.civ6.coords import axial_to_offset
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
CITY_SIGHT = 3
UNIT_SIGHT = 2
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
    """

    def __init__(
        self,
        source: Civ6Source,
        saves: Mapping[str, str],
        *,
        max_turns: int | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        attach: bool = False,
    ) -> None:
        self.source = source
        self.attach_only = attach
        self.saves = dict(saves)
        self.max_turns = max_turns
        self.loop = loop or asyncio.new_event_loop()
        self._snap: Snapshot | None = None
        self._lookup = Lookup()
        self._ready = False
        self._placement_turn = 0
        self._placement_cache: dict[tuple[int, str], list[Any]] = {}

    def run(self, coro: Awaitable[T]) -> T:
        return self.loop.run_until_complete(coro)

    def attach(self) -> None:
        """Use the game already running instead of loading a save with ``reset``."""
        self._ready = True
        self._snap = None

    def refresh(self) -> None:
        """Forget the cached snapshot so the next ``snapshot()`` reads the game again."""
        self._snap = None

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
        self._snap = None

    def snapshot(self) -> Snapshot:
        if not self._ready:
            raise RuntimeError("call reset() first")
        if self._snap is None:
            raw = self.run(self._read())
            self._snap, self._lookup = translate(raw, max_turns=self.max_turns)
        return self._snap

    def apply(self, action: Action) -> StepResult:
        before = self.snapshot()
        try:
            result = self.run(self._dispatch(action))
        finally:
            self._snap = None
        if is_error(result) or "SILENT_FAILURE" in result or _stuck_move(result):
            return StepResult(ok=False, error=_clip(result))
        after = self.snapshot()
        return StepResult(
            ok=True,
            events=(_clip(result),) if result else (),
            turn_ended=after.turn > before.turn,
            done=after.done,
        )

    # Reads -----------------------------------------------------------------------

    async def _read(self) -> RawState:
        s = self.source
        overview = await s.get_game_overview()
        units = await s.get_units()
        cities, _ = await s.get_cities()
        tech = await s.get_tech_civics()
        diplomacy = await s.get_diplomacy()
        blockers = await s.end_turn_blockers()
        ready = await s.ready_unit_ids()
        game_over = await s.check_game_over()
        policies = await s.get_policies()
        governments = await s.available_governments()
        trade, destinations = await self._read_trade(units, cities)

        centers: dict[tuple[int, int], int] = {}
        for c in cities:
            centers[(c.x, c.y)] = max(centers.get((c.x, c.y), 0), CITY_SIGHT)
        for u in units:
            centers[(u.x, u.y)] = max(centers.get((u.x, u.y), 0), UNIT_SIGHT)
        tiles: list[Any] = []
        for (x, y), radius in sorted(centers.items()):
            tiles += await s.get_map_area(x, y, radius)

        production = {c.city_id: await s.list_city_production(c.city_id) for c in cities}
        placements = await self._read_placements(cities, production, overview.turn)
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
        self, cities: list[Any], production: dict[int, list[Any]], turn: int
    ) -> dict[int, dict[str, list[Any]]]:
        """District placements, for cities with nothing in production only (the read costs a
        game query per district, and production can only change then). Answers are kept for
        the turn: the snapshot is read again after every action. A failed or refused read
        (the Lua is unverified on the base game) drops that district, not the snapshot.
        """
        if turn != self._placement_turn:
            self._placement_turn, self._placement_cache = turn, {}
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
                if key not in self._placement_cache:
                    try:
                        found = await self.source.get_district_advisor(c.city_id, o.item_name)
                    except Exception:
                        found = []
                    self._placement_cache[key] = found if isinstance(found, list) else []
                if self._placement_cache[key]:
                    out.setdefault(c.city_id, {})[name] = self._placement_cache[key]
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


def _stuck_move(result: str) -> bool:
    """civ6-mcp's move reply when the unit went nowhere: ``...from:X,Y|now_at:X,Y|BLOCKED``."""
    m = re.search(r"from:(-?\d+,-?\d+)\|now_at:(-?\d+,-?\d+)\|BLOCKED", result)
    return m is not None and m[1] == m[2]


def _clip(text: str) -> str:
    text = text.strip()
    return text if len(text) <= MAX_EVENT_CHARS else text[: MAX_EVENT_CHARS - 1] + "…"
