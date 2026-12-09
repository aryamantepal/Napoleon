"""Which reads an action makes stale (issue #92).

``Civ6Backend`` used to read the whole game after every action: about 18 civ6-mcp calls, one
map read per unit and city, one production read per city, and district advisor reads. Most
actions change a small part of that. ``PLANS`` says, per kind of action, which reads to
repeat; everything else comes from the last ``RawState``. ``translate`` then runs on the mixed
state exactly as on a full read, so the snapshot and ``legal_actions`` are built by the same
code either way.

The rule is to re-read more when the effect is not certain. Real Civ VI actions have side
effects the scripted stand-in does not model, and a missed one means the agent plays on a
stale snapshot. ``--verify-incremental`` checks every refresh against a full read.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from napoleon.civ6.coords import axial_to_offset, offset_to_axial
from napoleon.hexgrid import distance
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
    UnitCommand,
)

if TYPE_CHECKING:
    from napoleon.civ6.translate import Lookup, RawState

CITY_SIGHT = 3  # map area read around a city
UNIT_SIGHT = 2  # map area read around a unit
PLACEMENT_RANGE = 3  # a city's districts go within this many tiles of it
# How far a move can change what the map reads show: unit vision is 2 and the furthest
# sighted unit sees 3. The move's own length is added on top (multi-turn paths).
MOVE_REACH = 3
TILE_REACH = 1  # an improvement, a felled feature or a new district changes only its own tile

Offset = tuple[int, int]  # civ6-mcp plot coordinates


class Read(enum.Enum):
    """One group of civ6-mcp reads (or, for ``ADVISOR``, the district advisor's cache)."""

    OVERVIEW = "overview"
    BLOCKERS = "blockers"  # end_turn_blockers and ready_unit_ids
    UNITS = "units"
    CITIES = "cities"
    TECH = "tech"
    DIPLOMACY = "diplomacy"
    GAME_OVER = "game_over"
    POLICIES = "policies"  # get_policies and available_governments
    TRADE = "trade"  # get_trade_routes and the destinations for idle traders
    TILES = "tiles"  # every map area
    PRODUCTION = "production"  # every city's production list
    ADVISOR = "advisor"  # forget every cached district placement


@dataclass(frozen=True)
class Plan:
    """What to read again after one action."""

    reads: frozenset[Read]
    # Also re-read the map areas and district placements within this many tiles of ``origin``
    # (plus how far the acting unit went). None: no map area changed.
    near: int | None = None
    # Also re-read the production list of ``city_id`` (``PRODUCTION`` already covers all cities).
    city: bool = False
    # After the reads, compare what should not have changed (gold, yields, score, the unit
    # list, techs, contacts) with the last state. A difference means something happened that
    # this plan does not know about (a goody hut, a first meeting), and the refresh is
    # widened to a full read.
    watch: bool = False
    # Filled in per action by ``plan_for``.
    unit_id: int | None = None
    origin: Offset | None = None  # where the acting unit stood, or the tile acted on
    city_id: int | None = None


def _plan(*reads: Read, near: int | None = None, city: bool = False, watch: bool = False) -> Plan:
    # The overview (gold, score, turn) and the blockers are cheap, and nearly every action
    # moves one of them, so every plan reads both.
    return Plan(frozenset({Read.OVERVIEW, Read.BLOCKERS, *reads}), near, city, watch)


FULL = Plan(frozenset(Read))
# A full read that keeps the district placements read earlier in the turn: what every refresh
# did before the incremental mode, so the default mode costs what it always did.
WARM_FULL = Plan(frozenset(Read) - {Read.ADVISOR})

# The action to reads map. Each key is what ``action_key`` returns. A plan lists what to read
# again on top of the overview and the blockers; unlisted reads come from the last state.
R = Read
PLANS: dict[str, Plan] = {
    # A move can pop a goody hut (gold, a tech boost, a free unit), meet a civ (contacts, a
    # diplomacy screen), reveal fog and new enemy units, and lift fog off tiles the unit
    # left. So: units, tech and diplomacy, and the map areas near the path. ``watch`` widens
    # the refresh to a full read if gold, techs, contacts or the unit list changed.
    "move": _plan(R.UNITS, R.TECH, R.DIPLOMACY, near=MOVE_REACH, watch=True),
    # An attack changes enemy units, can capture a city (new city, new borders), can start a
    # war and can end the game. Too many ways to change the world: read everything.
    "attack": FULL,
    # A new city claims tiles, adds production lists and a placement for every district, and
    # can change trade capacity and amenities elsewhere. Read everything.
    "found_city": FULL,
    # Orders change only that unit and whether the turn is blocked.
    "fortify": _plan(R.UNITS, watch=True),
    "skip": _plan(R.UNITS, watch=True),
    # A city's production changes that city (what it builds) and its list. Setting production
    # can also change which tile another city's districts may take, so placements go.
    "set_production": _plan(R.CITIES, R.ADVISOR, city=True),
    # A district takes its tile when production starts, so that tile's map area changes too
    # (``plan_for`` sets ``near`` and ``origin`` from ``at``).
    "set_production_at": _plan(R.CITIES, R.ADVISOR, city=True),
    # A bought unit appears at the city, costs population (a settler) or a strategic
    # resource, which can remove items from every city's list; a bought unit may be a trader.
    "purchase_unit": _plan(R.CITIES, R.UNITS, R.TRADE, R.PRODUCTION),
    # A bought building changes that city's yields and list. Some buildings add a trade route
    # (a market) or a policy slot (a government building), so those reads repeat too.
    "purchase_building": _plan(R.CITIES, R.POLICIES, R.TRADE, city=True),
    # Research and civics change the tech state. The new target can come with a boost.
    "set_research": _plan(R.TECH),
    "set_civic": _plan(R.TECH),
    # A builder's improvement changes its tile, the city's yields and the builder's charges.
    # On a resource it can connect a strategic resource (every list changes) or a luxury.
    "improve_tile": _plan(R.UNITS, R.CITIES, near=TILE_REACH),
    # Felling a feature changes the tile, the city's yields and production, and the builder.
    "remove_feature": _plan(R.UNITS, R.CITIES, near=TILE_REACH),
    # A trader starts walking, so like a move it can meet civs and reveal fog. The route
    # changes trade capacity, gold per turn and city yields.
    "make_trade_route": _plan(
        R.UNITS, R.CITIES, R.TECH, R.DIPLOMACY, R.TRADE, near=MOVE_REACH, watch=True
    ),
    # A policy changes yields everywhere, production costs and purchase prices (a settler
    # discount), trade capacity, and unit stats. Everything except the map, contacts and the
    # game-over check.
    "set_policy": _plan(R.UNITS, R.CITIES, R.TECH, R.POLICIES, R.TRADE, R.PRODUCTION),
    # A government change swaps the slots (and empties them), policies and yields. Rare.
    "set_government": FULL,
    # The AI plays: everything can change.
    "end_turn": FULL,
}
del R


def action_key(action: Action, look: Lookup) -> str:
    """The ``PLANS`` key for an action."""
    match action:
        case MoveUnit(to=to):
            return "attack" if to in look.foreign_units else "move"
        case UnitCommand(command=command):
            return command
        case SetProduction(at=at):
            return "set_production" if at is None else "set_production_at"
        case Purchase(city_id=cid, item=item):
            category = look.purchases.get((cid, item), ("UNIT", ""))[0]
            return "purchase_unit" if category == "UNIT" else "purchase_building"
        case SetResearch():
            return "set_research"
        case SetCivic():
            return "set_civic"
        case ImproveTile():
            return "improve_tile"
        case RemoveFeature():
            return "remove_feature"
        case MakeTradeRoute():
            return "make_trade_route"
        case SetPolicy():
            return "set_policy"
        case SetGovernment():
            return "set_government"
        case EndTurn():
            return "end_turn"
    return "end_turn"  # an action this table does not know: read everything


def plan_for(action: Action, raw: RawState, look: Lookup) -> Plan:
    """The reads to repeat after ``action``, from the state it was chosen in."""
    plan = PLANS[action_key(action, look)]
    if plan is FULL:
        return plan
    uid = getattr(action, "unit_id", None)
    if uid is not None:
        unit = next((u for u in raw.units if u.unit_id == uid), None)
        if unit is None:
            return FULL  # an acting unit the last read does not list: do not guess
        reads = set(plan.reads)
        if "TRADER" in str(unit.unit_type):
            reads.add(Read.TRADE)  # a trader's moves decide its route offers
        if isinstance(action, ImproveTile) and _tile(raw, unit.x, unit.y, "resource"):
            reads.add(Read.PRODUCTION)  # a connected strategic resource opens other lists
        near = plan.near
        if isinstance(action, ImproveTile | RemoveFeature) and _last_charge(unit):
            # The builder is used up, and what only it saw goes back to fog: as far as a
            # unit sees, like a move.
            near = MOVE_REACH
        return replace(
            plan, reads=frozenset(reads), near=near, unit_id=uid, origin=(unit.x, unit.y)
        )
    if isinstance(action, SetProduction):
        origin = None if action.at is None else axial_to_offset(action.at)
        return replace(plan, city_id=action.city_id, origin=origin, near=_near(origin))
    if isinstance(action, Purchase):
        return replace(plan, city_id=action.city_id)
    return plan


def _last_charge(unit: Any) -> bool:
    charges = getattr(unit, "build_charges", None)
    return charges is None or charges <= 1  # unknown: assume the builder may go


def _near(origin: Offset | None) -> int | None:
    return None if origin is None else TILE_REACH


def _tile(raw: RawState, x: int, y: int, attr: str) -> Any:
    tile = next((t for t in raw.tiles if (t.x, t.y) == (x, y)), None)
    return getattr(tile, attr, None)


def reach(plan: Plan, dest: Offset | None) -> int | None:
    """How many tiles around ``plan.origin`` may have changed, or None when none did."""
    if plan.near is None or plan.origin is None:
        return None
    moved = 0 if dest is None else distance(_axial(plan.origin), _axial(dest))
    return plan.near + moved


def is_dirty(
    plan: Plan, dest: Offset | None, center: Offset, radius: int, *, square: bool = False
) -> bool:
    """Whether a tile within ``radius`` of ``center`` may differ from the last read.

    ``square=True`` is for a civ6-mcp map area, which is a square of offset coordinates, not a
    hex: its corners lie up to half again as far from ``center`` as ``radius``.
    """
    r = reach(plan, dest)
    if r is None or plan.origin is None:
        return False
    origin = _axial(plan.origin)
    gap = distance(origin, _axial(center))
    if gap <= radius + r:
        return True
    if not square or gap > 2 * radius + r:  # no tile of the square is that far from center
        return False
    cx, cy = center
    return any(
        distance(origin, _axial((x, y))) <= r
        for y in range(cy - radius, cy + radius + 1)
        for x in range(cx - radius, cx + radius + 1)
    )


def _axial(offset: Offset) -> Any:
    return offset_to_axial(*offset)


# Overview fields a move, an order or a failed read must leave alone.
WATCHED_OVERVIEW = (
    "gold",
    "gold_per_turn",
    "science_yield",
    "culture_yield",
    "faith",
    "score",
    "num_cities",
    "num_units",
    "current_research",
    "current_civic",
    "era_name",
)


def surprise(plan: Plan, old: RawState, new: RawState) -> list[str]:
    """What changed that a ``watch`` plan did not expect (empty when nothing did)."""
    out = [
        f"overview.{f}"
        for f in WATCHED_OVERVIEW
        if getattr(old.overview, f, None) != getattr(new.overview, f, None)
    ]
    if {u.unit_id for u in old.units} != {u.unit_id for u in new.units}:
        out.append("units")
    if Read.TECH in plan.reads and old.tech != new.tech:
        out.append("tech")
    if Read.DIPLOMACY in plan.reads and old.diplomacy != new.diplomacy:
        out.append("diplomacy")
    return out


@dataclass
class ReadCache:
    """Reads kept between refreshes: map areas by (x, y, radius) and district placements."""

    tiles: dict[tuple[int, int, int], list[Any]] = field(default_factory=dict)
    placements: dict[tuple[int, str], list[Any]] = field(default_factory=dict)
    placement_turn: int = 0
