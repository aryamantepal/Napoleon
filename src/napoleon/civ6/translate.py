"""civ6-mcp state to a Napoleon ``Snapshot``.

``RawState`` holds what one round of reads returned. ``translate`` turns it into a
snapshot and a ``Lookup`` that maps the snapshot's short names and ids back onto what
civ6-mcp's action methods take.

Known gaps, to close against the live game:

- civ6-mcp reports no fortified flag, so ``Unit.fortified`` is always ``False``.
- Foreign units come from tile reads, which give a label such as ``Barbarian WARRIOR``
  but no id or owner. They get a negative id from their plot, and owner 63 (Civ VI's
  barbarian player) for barbarians or -1 otherwise.
- A district is offered (``SetProduction.at``) only for a city with no production, at the
  best few tiles civ6-mcp's district advisor returns; the backend reads them. Unverified on
  the base game: a failed read leaves districts out.
- Completed techs and civics are counted by civ6-mcp but not listed, so
  ``ResearchState.completed`` is empty.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from napoleon.civ6.coords import axial_to_offset, offset_to_axial
from napoleon.civ6.names import short
from napoleon.hexgrid import neighbors
from napoleon.schema import (
    Action,
    Blocker,
    City,
    Contact,
    Coord,
    EndTurn,
    Government,
    ImproveTile,
    MakeTradeRoute,
    MoveUnit,
    Player,
    PolicySlot,
    Purchase,
    RemoveFeature,
    ResearchState,
    SetCivic,
    SetGovernment,
    SetPolicy,
    SetProduction,
    SetResearch,
    Snapshot,
    Tile,
    TradeStatus,
    Unit,
    UnitCommand,
    Yields,
)

BARBARIAN_PLAYER = 63
UNKNOWN_OWNER = -1
DEFAULT_MAX_TURNS = 500
IMPASSABLE_FOR_LAND = ("ocean", "coast")
PRODUCIBLE = ("UNIT", "BUILDING")
REMOVABLE_FEATURES = ("forest", "jungle", "marsh")
DISTRICT_OFFERS = 3  # placements offered per district and city


@dataclass
class RawState:
    overview: Any
    units: list[Any]
    cities: list[Any]
    tech: Any
    diplomacy: list[Any] = field(default_factory=list)
    tiles: list[Any] = field(default_factory=list)
    production: dict[int, list[Any]] = field(default_factory=dict)
    blockers: list[tuple[str, str]] = field(default_factory=list)
    ready_units: list[int] = field(default_factory=list)
    game_over: Any | None = None
    policies: Any | None = None  # civ6-mcp's GovernmentStatus
    governments: list[tuple[str, bool]] = field(default_factory=list)  # (type, is_current)
    trade: Any | None = None  # civ6-mcp's TradeRouteStatus
    trade_destinations: dict[int, list[Any]] = field(default_factory=dict)  # unit_id -> options
    # city id -> district short name -> civ6-mcp DistrictPlacement list (best first)
    placements: dict[int, dict[str, list[Any]]] = field(default_factory=dict)


@dataclass
class Lookup:
    """Maps snapshot names back to civ6-mcp arguments."""

    production: dict[tuple[int, str], tuple[str, str]] = field(default_factory=dict)
    techs: dict[str, str] = field(default_factory=dict)
    civics: dict[str, str] = field(default_factory=dict)
    foreign_units: set[Coord] = field(default_factory=set)
    policies: dict[str, str] = field(default_factory=dict)
    governments: dict[str, str] = field(default_factory=dict)
    policy_kinds: dict[str, str] = field(default_factory=dict)  # policy -> slot type
    government: str | None = None  # the current government's short name
    # (trader unit id, target city id) -> destination plot (x, y), civ6-mcp's offset coordinates
    trade_targets: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    # (city id, short item name) -> (category, type name) of an item the city can buy with gold
    purchases: dict[tuple[int, str], tuple[str, str]] = field(default_factory=dict)
    # (city id, short district name) -> (category, type name) of a district with placements
    districts: dict[tuple[int, str], tuple[str, str]] = field(default_factory=dict)


def coord(obj: Any) -> Coord:
    return offset_to_axial(obj.x, obj.y)


def foreign_unit_id(c: Coord) -> int:
    x, y = axial_to_offset(c)
    return -(1 + y * 10_000 + x)


def _owner(owner_id: int) -> int | None:
    return None if owner_id is None or owner_id < 0 else owner_id


def _is_wonder(option: Any) -> bool:
    """A world wonder: a building that can't be bought with gold.

    civ6-mcp's production list has no wonder flag. Every ordinary building can be
    bought; wonders never can, and starting one without a tile fails (MISSING_COORDS).
    """
    return option.category == "BUILDING" and getattr(option, "gold_cost", 0) == -1


def _formation(unit_type: str) -> str | None:
    """The stacking class a unit takes up on its tile, or None for traders."""
    if unit_type == "trader":
        return None
    return "civilian" if unit_type in ("settler", "builder") else "military"


def _passable(tile: Tile) -> bool:
    return tile.terrain not in IMPASSABLE_FOR_LAND and "mountain" not in tile.terrain


def translate(raw: RawState, *, max_turns: int | None = None) -> tuple[Snapshot, Lookup]:
    ov = raw.overview
    look = Lookup()
    me = ov.player_id

    tiles: dict[Coord, Tile] = {}
    foreign: list[Unit] = []
    for t in raw.tiles:
        if getattr(t, "visibility", "visible") == "unexplored":
            continue
        c = coord(t)
        if c in tiles:
            continue
        visible = getattr(t, "visibility", "visible") == "visible"
        terrain = short(t.terrain) or "unknown"
        if getattr(t, "is_hills", False) and "hills" not in terrain:
            terrain += "_hills"
        tiles[c] = Tile(
            coord=c,
            terrain=terrain,
            feature=short(t.feature),
            resource=short(t.resource),
            river=bool(getattr(t, "is_river", False)),
            improvement=short(getattr(t, "improvement", None)),
            district=short(getattr(t, "district", None)),
            owner=_owner(t.owner_id),
            visible=visible,
        )
        for label in (getattr(t, "units", None) or []) if visible else []:
            kind = label.split()[-1]
            barbarian = label.lower().startswith("barbarian")
            foreign.append(
                Unit(
                    id=foreign_unit_id(c),
                    owner=BARBARIAN_PLAYER if barbarian else UNKNOWN_OWNER,
                    type=short(kind if kind.startswith("UNIT_") else "UNIT_" + kind) or kind,
                    coord=c,
                    moves_left=0,
                    max_moves=0,
                )
            )
            look.foreign_units.add(c)

    routed = {t.unit_id for t in getattr(raw.trade, "traders", ()) if t.on_route}
    units = tuple(
        Unit(
            id=u.unit_id,
            owner=me,
            type=short(u.unit_type) or u.unit_type,
            coord=coord(u),
            hp=round(100 * u.health / u.max_health) if u.max_health else 100,
            moves_left=int(u.moves_remaining),
            max_moves=int(u.max_moves),
            charges=int(getattr(u, "build_charges", 0) or 0),
            on_route=u.unit_id % 65536 in routed and "trader" in (short(u.unit_type) or ""),
        )
        for u in sorted(raw.units, key=lambda u: u.unit_id)
    ) + tuple(sorted(foreign, key=lambda u: u.id))

    costs = _purchase_costs(raw, look)
    cities = tuple(
        City(
            id=c.city_id,
            owner=me,
            name=c.name,
            coord=coord(c),
            population=c.population,
            yields=Yields(
                food=c.food,
                production=c.production,
                gold=c.gold,
                science=c.science,
                culture=c.culture,
                faith=c.faith,
            ),
            food_stored=getattr(c, "food_stored", 0.0),
            production=short(getattr(c, "currently_building", None)),
            districts=tuple(
                d
                for d in (short(x) for x in (getattr(c, "districts", None) or []))
                if d and d != "city_center"
            ),
            is_capital="BUILDING_PALACE" in (getattr(c, "buildings", None) or []),
            purchase_costs=costs.get(c.city_id, {}),
        )
        for c in sorted(raw.cities, key=lambda c: c.city_id)
    )

    tech = raw.tech
    for t in tech.available_techs:
        name = short(t.tech_type)
        assert name is not None  # a "NONE" tech would already crash on `sorted(look.techs)`
        look.techs[name] = t.tech_type
    for c in tech.available_civics:
        name = short(c.civic_type)
        assert name is not None  # likewise for civics
        look.civics[name] = c.civic_type
    tech_state = _research(tech.current_research, tech.available_techs, "tech_type")
    civic_state = _research(tech.current_civic, tech.available_civics, "civic_type")

    # civ6-mcp's overview ranks the majors we have met by score; it was read and then dropped.
    ranks = {r.player_id: r.score for r in (getattr(ov, "rankings", None) or [])}
    contacts = tuple(
        Contact(
            player_id=d.player_id,
            civ=d.civ_name,
            at_war=d.is_at_war,
            score=ranks.get(d.player_id),
        )
        for d in sorted(raw.diplomacy, key=lambda d: d.player_id)
        if d.has_met and d.player_id != me
    )

    player = Player(
        id=me,
        civ=ov.civ_name,
        leader=ov.leader_name,
        gold=ov.gold,
        yields=Yields(
            gold=ov.gold_per_turn,
            science=ov.science_yield,
            culture=ov.culture_yield,
        ),
        score=ov.score,
        era=getattr(ov, "era_name", None) or None,
    )

    for city_id, options in raw.production.items():
        for o in options:
            name = short(o.item_name)
            if o.category in PRODUCIBLE and name and not getattr(o, "is_repair", False):
                if _is_wonder(o):
                    continue  # needs a placement tile, which isn't wired for wonders yet
                look.production[(city_id, name)] = (o.category, o.item_name)

    _district_lookup(raw, look)
    government = _government(raw, look)
    policy_moves = _policy_actions(government, look)
    empty = {s.index for s in government.slots if s.policy is None}
    blockers = _blockers(raw, cities, any(m.slot in empty for m in policy_moves))
    trade = _trade_status(raw)
    legal = _legal(units, me, tiles, look, blockers, raw, government, policy_moves, cities, trade)
    limit = max_turns or getattr(ov, "max_turns", 0) or DEFAULT_MAX_TURNS
    done = raw.game_over is not None or ov.turn > limit

    snap = Snapshot(
        turn=ov.turn,
        max_turns=limit,
        player=player,
        cities=cities,
        units=units,
        tech=tech_state,
        civics=civic_state,
        government=government,
        trade=trade,
        contacts=contacts,
        tiles=tuple(tiles[c] for c in sorted(tiles, key=lambda c: (c.q, c.r))),
        blockers=blockers,
        legal_actions=() if done else legal,
        done=done,
    )
    return snap, look


def _district_lookup(raw: RawState, look: Lookup) -> None:
    """Remember the type of each district a city has placements for."""
    for city_id, by_name in raw.placements.items():
        for o in raw.production.get(city_id, ()):
            name = short(o.item_name)
            if o.category == "DISTRICT" and name in by_name and by_name[name]:
                look.districts[(city_id, name)] = (o.category, o.item_name)


def _district_actions(raw: RawState, look: Lookup) -> list[SetProduction]:
    """One ``SetProduction`` per top placement, best adjacency first."""
    out = []
    for city_id, name in sorted(look.districts):
        best = sorted(
            raw.placements[city_id][name],
            key=lambda p: (-int(getattr(p, "total_adjacency", 0)), p.x, p.y),
        )
        out += [
            SetProduction(city_id=city_id, item=name, at=offset_to_axial(p.x, p.y))
            for p in best[:DISTRICT_OFFERS]
        ]
    return out


def _purchase_costs(raw: RawState, look: Lookup) -> dict[int, dict[str, int]]:
    """Gold price of each unit or building a city can buy, from the production list the
    snapshot reads anyway (``gold_cost`` is -1 when the game will not sell the item)."""
    out: dict[int, dict[str, int]] = {}
    for city_id, options in raw.production.items():
        for o in options:
            name = short(o.item_name)
            cost = int(getattr(o, "gold_cost", -1) or -1)
            if (
                o.category in PRODUCIBLE
                and name
                and cost > 0
                and not getattr(o, "is_repair", False)
            ):
                out.setdefault(city_id, {})[name] = cost
                look.purchases[(city_id, name)] = (o.category, o.item_name)
    return out


def _trade_status(raw: RawState) -> TradeStatus:
    if raw.trade is None:
        return TradeStatus()
    return TradeStatus(capacity=int(raw.trade.capacity), used=int(raw.trade.active_count))


def _trade_routes(
    u: Unit, raw: RawState, look: Lookup, cities: tuple[City, ...], trade: TradeStatus
) -> list[MakeTradeRoute]:
    """One action per destination civ6-mcp offers an idle trader, while a slot is free.
    A destination that is one of our cities is named by its city id; any other city gets a
    negative id from its plot, as foreign units do."""
    if u.on_route or trade.used >= trade.capacity:
        return []
    own = {(c.coord.q, c.coord.r): c.id for c in cities}
    out = []
    for d in raw.trade_destinations.get(u.id, ()):
        target = offset_to_axial(d.x, d.y)
        city_id = own.get((target.q, target.r), foreign_unit_id(target))
        look.trade_targets[(u.id, city_id)] = (d.x, d.y)
        out.append(MakeTradeRoute(unit_id=u.id, target_city_id=city_id))
    return out


def _research(current: str, options: list[Any], type_field: str) -> ResearchState:
    available = tuple(short(getattr(o, type_field)) for o in options)
    now = next(
        (o for o in options if current in (o.name, getattr(o, type_field))),
        None,
    )
    if now is None:
        return ResearchState(current=short(current) if current else None, available=available)
    return ResearchState(
        current=short(getattr(now, type_field)),
        progress=now.cost * now.progress_pct / 100,
        cost=now.cost,
        available=available,
    )


def _government(raw: RawState, look: Lookup) -> Government:
    """Government, slots and policies from ``get_policies``. civ6-mcp lists only policies
    that fit a slot now, so ``unlocked`` is the slotted ones plus those."""
    status = raw.policies
    if status is None:
        return Government()
    slots = tuple(
        PolicySlot(
            index=s.slot_index,
            type=short(s.slot_type) or s.slot_type,
            policy=short(s.current_policy),
        )
        for s in status.slots
    )
    for p in status.available_policies:
        name = short(p.policy_type)
        if name is not None:
            look.policies[name] = p.policy_type
            look.policy_kinds[name] = short(p.slot_type) or "wildcard"
    for s in status.slots:
        if s.current_policy:
            name = short(s.current_policy)
            if name is not None:
                look.policies[name] = s.current_policy
    look.government = short(status.government_type)
    for kind, _ in raw.governments:
        name = short(kind)
        if name is not None:
            look.governments[name] = kind
    unlocked = tuple(
        dict.fromkeys(
            [s.policy for s in slots if s.policy]
            + [short(p.policy_type) for p in status.available_policies]
        )
    )
    others = tuple(short(k) for k, current in raw.governments if not current)
    return Government(current=look.government, slots=slots, unlocked=unlocked, available=others)


def _policy_actions(gov: Government, look: Lookup) -> list[SetPolicy]:
    """Put an unslotted policy in any slot of its type; wildcard slots take any type."""
    kinds = {p: _slot_kind(p, look) for p in gov.unlocked}
    held = {s.policy for s in gov.slots}
    return [
        SetPolicy(slot=s.index, policy=p)
        for s in gov.slots
        for p in gov.unlocked
        if p not in held and p != s.policy and s.type in (kinds[p], "wildcard")
    ]


def _slot_kind(policy: str, look: Lookup) -> str:
    return look.policy_kinds.get(policy, "wildcard")


def _blockers(
    raw: RawState, cities: tuple[City, ...], can_slot: bool = False
) -> tuple[Blocker, ...]:
    out: list[Blocker] = []
    for kind, message in raw.blockers:
        if kind == "ENDTURN_BLOCKING_UNITS":
            out += [
                Blocker(kind="unit_needs_orders", ref_id=uid, message=message)
                for uid in sorted(raw.ready_units)
            ] or [Blocker(kind="unit_needs_orders", message=message)]
        elif kind == "ENDTURN_BLOCKING_PRODUCTION":
            idle = [c for c in cities if c.production is None]
            out += [
                Blocker(kind="city_needs_production", ref_id=c.id, message=c.name) for c in idle
            ] or [Blocker(kind="city_needs_production", message=message)]
        elif kind == "ENDTURN_BLOCKING_RESEARCH":
            out.append(Blocker(kind="research_needed", message=message))
        elif kind == "ENDTURN_BLOCKING_CIVIC":
            out.append(Blocker(kind="civic_needed", message=message))
        elif kind == "ENDTURN_BLOCKING_FILL_CIVIC_SLOT" and can_slot:
            out.append(Blocker(kind="policy_needed", message=message or "fill a policy slot"))
        elif kind == "ENDTURN_BLOCKING_CONSIDER_GOVERNMENT_CHANGE":
            out.append(Blocker(kind="policy_needed", message=message or "consider a government"))
        else:
            label = kind.removeprefix("ENDTURN_BLOCKING_").lower()
            out.append(Blocker(kind="other", message=f"{label}: {message}" if message else label))
    return tuple(out)


def _legal(
    units: tuple[Unit, ...],
    me: int,
    tiles: dict[Coord, Tile],
    look: Lookup,
    blockers: tuple[Blocker, ...] = (),
    raw: RawState | None = None,
    government: Government | None = None,
    policy_moves: list[SetPolicy] | None = None,
    cities: tuple[City, ...] = (),
    trade: TradeStatus | None = None,
) -> tuple[Action, ...]:
    acts: list[Action] = []
    raw = raw or RawState(overview=None, units=[], cities=[], tech=None)
    improvements = {
        u.unit_id: tuple(short(i) for i in (getattr(u, "valid_improvements", None) or ()))
        for u in raw.units
    }
    # Civ VI allows one civilian and one military unit per tile; traders stack freely.
    taken: dict[str, set[Coord]] = {"civilian": set(), "military": set()}
    for u in units:
        kind = _formation(u.type)
        if u.owner == me and kind:
            taken[kind].add(u.coord)
    for u in units:
        if u.owner != me or u.moves_left <= 0:
            continue
        for n in neighbors(u.coord):
            tile = tiles.get(n)
            if tile is None or not _passable(tile):
                continue
            if n in look.foreign_units and u.type in ("settler", "builder", "trader"):
                continue
            kind = _formation(u.type)
            if kind and n in taken[kind]:
                continue
            if tile.owner not in (None, me):
                continue  # foreign borders are closed without open borders, which we never get
            acts.append(MoveUnit(unit_id=u.id, to=n))
        acts.append(UnitCommand(unit_id=u.id, command="skip"))
        if u.type not in ("settler", "builder", "trader", "scout"):
            acts.append(UnitCommand(unit_id=u.id, command="fortify"))
        if u.type == "settler":
            acts.append(UnitCommand(unit_id=u.id, command="found_city"))
        if u.type == "trader":
            acts += _trade_routes(u, raw, look, cities, trade or TradeStatus())
        if u.type == "builder" and u.charges > 0:
            here = tiles.get(u.coord)
            acts += [ImproveTile(unit_id=u.id, improvement=i) for i in improvements.get(u.id, ())]
            if here is not None and here.feature in REMOVABLE_FEATURES:
                acts.append(RemoveFeature(unit_id=u.id))
    for city_id, name in sorted(look.production):
        acts.append(SetProduction(city_id=city_id, item=name))
    acts += _district_actions(raw, look)
    gold = raw.overview.gold if raw.overview is not None else 0
    for c in cities:
        acts += [
            Purchase(city_id=c.id, item=item)
            for item, cost in sorted(c.purchase_costs.items())
            if cost <= gold
        ]
    acts += [SetResearch(tech=t) for t in sorted(look.techs)]
    acts += [SetCivic(civic=c) for c in sorted(look.civics)]
    acts += policy_moves or []
    if government is not None:
        acts += [SetGovernment(government=g) for g in government.available]
        considering = any(
            k == "ENDTURN_BLOCKING_CONSIDER_GOVERNMENT_CHANGE" for k, _ in raw.blockers
        )
        if considering and government.current:
            acts.append(SetGovernment(government=government.current or ""))
    # As in the fake game, end_turn is legal iff no blocker other than "other" stands.
    # "other" (pantheon, unknown kinds) has no matching action, so it never hides end_turn.
    if all(b.kind == "other" for b in blockers):
        acts.append(EndTurn())
    return tuple(acts)
