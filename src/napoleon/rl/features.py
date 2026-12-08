"""Hand features of (snapshot, action) pairs, so one policy scores a variable legal-action list.

Each legal action becomes a row ``phi``: features of the action itself, a global context
vector ``g``, and the action type crossed with ``g`` (so even a linear scorer can say "found
a city when there are no cities yet"). There is no fixed action vocabulary and masking is
free: only legal actions get rows, and the policy is a softmax over those rows.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence

import numpy as np

from napoleon.agents.greedy import DISTRICT_LIKES
from napoleon.hexgrid import distance, neighbors
from napoleon.schema import (
    Coord,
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
    Tile,
    UnitCommand,
)
from napoleon.sites import GOOD_SITE, MAX_VALUE, can_settle, site_value

# 2: site quality for found_city and moves; settlers steer to good sites. 3: v2's rows plus a
# block for builders, policies and governments, trade routes, purchases and district tiles.
# Checkpoints record their version; both stay loadable, and a v2 policy sees exactly v2's rows.
SUPPORTED_VERSIONS = (2, 3)
VERSION = 3  # the version new policies are trained on
TYPES = ("move_unit", "unit_command", "set_production", "set_research", "set_civic", "end_turn")
COMMANDS = ("fortify", "skip", "found_city")
# The vocabulary the shipped checkpoints were trained on. Builders, policies, improvements and
# the later techs are not in it, so their actions get the global features and no name feature:
# a neutral row, never a crash. Districts (set_production with a tile) are in that group:
# the shape stays, and every tile choice for a district looks alike to a trained policy.
NAMES = (
    "warrior",
    "settler",
    "monument",
    "granary",
    "library",
    "pottery",
    "mining",
    "writing",
    "bronze_working",
    "currency",
    "mathematics",
    "code_of_laws",
    "craftsmanship",
    "early_empire",
    "political_philosophy",
)
GOOD_TERRAIN = {"grassland", "plains", "hills"}
MIN_CITY_DISTANCE = 3

N_ACTION = len(TYPES) + len(COMMANDS) + 2 + 8 + len(NAMES) + 2
N_GLOBAL = 8
DIM_V2 = N_ACTION + N_GLOBAL + len(TYPES) * N_GLOBAL
STATE_DIM = N_GLOBAL + len(TYPES) + 2

# Version 3. The action types v2 leaves neutral, each with its own flag and its own cross with
# the global context. Names are the fake game's and civ6's; an unknown name sets no name flag.
TYPES_V3 = (
    "improve_tile",
    "remove_feature",
    "set_policy",
    "set_government",
    "make_trade_route",
    "purchase",
)
IMPROVEMENTS = ("farm", "mine", "quarry", "pasture", "plantation", "camp")
CHOPPABLE = ("woods", "rainforest", "marsh")
POLICIES = (
    "colonization",
    "discipline",
    "urban_planning",
    "tax_collection",
    "literacy",
    "diplomatic_service",
)
GOVERNMENTS = ("chiefdom", "oligarchy", "classical_republic")
# Items a city builds or buys: set_production and purchase share the one-hot.
ITEMS = (
    "warrior",
    "settler",
    "builder",
    "trader",
    "monument",
    "granary",
    "library",
    "market",
    "workshop",
    "campus",
    "commercial_hub",
    "industrial_zone",
)
# Column offsets inside the v3 block; the first len(TYPES_V3) columns are the type flags.
_O_IMPROVE = len(TYPES_V3)  # improvement name; then charges, resource, feature on the tile
_O_REMOVE = _O_IMPROVE + len(IMPROVEMENTS) + 3  # feature name; then has one, resource, city near
_O_POLICY = _O_REMOVE + len(CHOPPABLE) + 3  # policy name; then replaces one, empty slots, wildcard
_O_GOV = _O_POLICY + len(POLICIES) + 3  # government name; then is current
_O_ROUTE = _O_GOV + len(GOVERNMENTS) + 1  # distance, target capital, target size, free, origin size
_O_ITEM = _O_ROUTE + 5  # item name
_O_BUY = _O_ITEM + len(ITEMS)  # price, affordable, gold left, city size
_O_DISTRICT = (
    _O_BUY + 4
)  # has a tile, adjacency, relative, best offered, distance, displaces, river
N_EXTRA = _O_DISTRICT + 7
DIM_V3 = DIM_V2 + N_EXTRA + len(TYPES_V3) * N_GLOBAL
DIM = DIM_V3  # the latest version's width; ``dim(version)`` for the others


def dim(version: int) -> int:
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"unknown feature version {version}")
    return DIM_V2 if version == 2 else DIM_V3


def _delta(before: int, after: int) -> float:
    return max(-1.0, min(1.0, (before - after) / 3))


def _nearest(coord: Coord, others: Iterable[Coord]) -> int | None:
    return min((distance(coord, o) for o in others), default=None)


def _approach(src: Coord, dst: Coord, others: Collection[Coord]) -> float:
    """How much closer to the nearest of ``others`` (not empty) a move from src to dst gets."""
    return _delta(min(distance(src, o) for o in others), min(distance(dst, o) for o in others))


def _sites(snap: Snapshot, mine_cities: Sequence[Coord], terrain: dict[Coord, str]) -> set[Coord]:
    """Open city sites, only the good ones when any are known."""
    foreign = [t.coord for t in snap.tiles if t.owner not in (None, snap.player.id)]
    sites = {
        t.coord
        for t in snap.tiles
        if can_settle(t.terrain)
        and t.owner is None
        and all(distance(t.coord, c) >= MIN_CITY_DISTANCE for c in mine_cities)
        and all(distance(t.coord, f) >= 4 for f in foreign)
    }
    good = {c for c in sites if site_value(terrain, c) >= GOOD_SITE}
    return good or sites


def global_features(snap: Snapshot) -> np.ndarray:
    me = snap.player.id
    mine = [u for u in snap.units if u.owner == me]
    city_at = [c.coord for c in snap.cities if c.owner == me]
    enemies = [u.coord for u in snap.units if u.owner != me]
    near = any((_nearest(e, city_at + [u.coord for u in mine]) or 99) <= 4 for e in enemies)
    return np.array(
        [
            snap.turn / max(1, snap.max_turns),
            min(len(city_at), 6) / 4,
            min(len(mine), 8) / 6,
            min(snap.player.gold, 200) / 100,
            float(near),
            min(sum(b.kind != "other" for b in snap.blockers), 8) / 5,
            min(snap.player.score, 200) / 100,
            min(sum(u.type == "settler" for u in mine), 3) / 2,
        ]
    )


def step_features(snap: Snapshot, version: int = VERSION) -> tuple[np.ndarray, np.ndarray]:
    """``(phi, s)``: a row per legal action, and a state vector for the value baseline.

    ``version`` picks the feature set a policy was trained on (``dim(version)`` columns).
    """
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"unknown feature version {version}")
    me = snap.player.id
    g = global_features(snap)
    units = {u.id: u for u in snap.units if u.owner == me}
    cities = [c.coord for c in snap.cities if c.owner == me]
    enemies = [u.coord for u in snap.units if u.owner != me]
    enemy_set = set(enemies)
    tiles = {t.coord: t.terrain for t in snap.tiles}
    sites = (
        _sites(snap, cities, tiles) if any(u.type == "settler" for u in units.values()) else set()
    )
    name_ix = {n: i for i, n in enumerate(NAMES)}

    rows = np.zeros((len(snap.legal_actions), N_ACTION))
    type_ix = np.zeros(len(snap.legal_actions), dtype=int)
    base_cmd = len(TYPES)
    base_flags = base_cmd + len(COMMANDS)
    base_move = base_flags + 2
    base_name = base_move + 8
    base_site = base_name + len(NAMES)
    for i, a in enumerate(snap.legal_actions):
        row = rows[i]
        if a.type not in TYPES:  # a newer action type: neutral row, no type or cross features
            type_ix[i] = -1
            continue
        type_ix[i] = TYPES.index(a.type)
        row[type_ix[i]] = 1.0
        if isinstance(a, UnitCommand | MoveUnit):
            u = units.get(a.unit_id)
            if u is not None:
                row[base_flags] = u.type == "settler"
                row[base_flags + 1] = u.type == "warrior"
            if isinstance(a, UnitCommand):
                row[base_cmd + COMMANDS.index(a.command)] = 1.0
                if a.command == "found_city" and u is not None:
                    row[base_site] = min(site_value(tiles, u.coord) / MAX_VALUE, 1.0)
            elif u is not None:
                to = a.to
                row[base_move] = to in enemy_set
                if enemies:
                    row[base_move + 1] = _approach(u.coord, to, enemies)
                if cities:
                    row[base_move + 2] = _approach(u.coord, to, cities)
                if sites and u.type == "settler":
                    row[base_move + 3] = _approach(u.coord, to, sites)
                row[base_move + 4] = to not in tiles
                row[base_move + 5] = tiles.get(to) in GOOD_TERRAIN
                row[base_move + 6] = to in sites
                row[base_move + 7] = u.hp / 100
                if u.type == "settler":
                    row[base_site + 1] = min(site_value(tiles, to) / MAX_VALUE, 1.0)
        elif isinstance(a, SetProduction):
            if a.item in name_ix:
                row[base_name + name_ix[a.item]] = 1.0
        elif isinstance(a, SetResearch):
            if a.tech in name_ix:
                row[base_name + name_ix[a.tech]] = 1.0
        elif isinstance(a, SetCivic) and a.civic in name_ix:
            row[base_name + name_ix[a.civic]] = 1.0
    onehot = np.zeros((len(rows), len(TYPES)))
    known = type_ix >= 0
    onehot[known, type_ix[known]] = 1.0
    cross = (onehot[:, :, None] * g[None, None, :]).reshape(len(rows), -1)
    parts = [rows, np.broadcast_to(g, (len(rows), N_GLOBAL)), cross]
    if version >= 3:
        extra, kind = _extra_rows(snap)
        parts += [extra, (kind[:, :, None] * g[None, None, :]).reshape(len(rows), -1)]
    phi = np.concatenate(parts, axis=1)
    counts = np.bincount(type_ix[known], minlength=len(TYPES)) / max(1, len(rows))
    state = np.concatenate([g, counts, [min(len(rows), 60) / 60, 1.0]])
    return phi, state


def _onehot(row: np.ndarray, base: int, names: Sequence[str], name: str | None) -> None:
    if name in names:
        row[base + names.index(name)] = 1.0


def _adjacency(at: Coord, district: str, tiles: dict[Coord, Tile]) -> int:
    likes = DISTRICT_LIKES.get(district, frozenset())
    return sum(
        1
        for n in neighbors(at)
        if n in tiles and likes & {tiles[n].terrain, tiles[n].feature, tiles[n].improvement}
    )


def _extra_rows(snap: Snapshot) -> tuple[np.ndarray, np.ndarray]:
    """The version 3 block: ``(rows, kind)``, ``kind`` a one-hot of ``TYPES_V3`` per action.

    Columns for an action type are zero on every other row. A district placement is a
    ``set_production`` with a tile, so its columns sit in the district part of the block,
    next to the item flag.
    """
    me = snap.player.id
    units = {u.id: u for u in snap.units if u.owner == me}
    cities = {c.id: c for c in snap.cities if c.owner == me}
    tiles = {t.coord: t for t in snap.tiles}
    gold = snap.player.gold
    empty_slots = sum(s.policy is None for s in snap.government.slots)
    rows = np.zeros((len(snap.legal_actions), N_EXTRA))
    kind = np.zeros((len(snap.legal_actions), len(TYPES_V3)))
    offers: dict[tuple[int, str], int] = {}  # best adjacency among a city's offers of a district
    for i, a in enumerate(snap.legal_actions):
        if a.type in TYPES_V3:
            kind[i, TYPES_V3.index(a.type)] = 1.0
        if isinstance(a, SetProduction) and a.at is not None:
            key = (a.city_id, a.item)
            offers[key] = max(offers.get(key, 0), _adjacency(a.at, a.item, tiles))
    for i, a in enumerate(snap.legal_actions):
        row = rows[i]
        row[: len(TYPES_V3)] = kind[i]
        if isinstance(a, ImproveTile | RemoveFeature):
            u = units.get(a.unit_id)
            tile = tiles.get(u.coord) if u is not None else None
            if isinstance(a, ImproveTile):
                _onehot(row, _O_IMPROVE, IMPROVEMENTS, a.improvement)
                base = _O_IMPROVE + len(IMPROVEMENTS)
                row[base] = min(u.charges, 3) / 3 if u is not None else 0.0
                if tile is not None:
                    row[base + 1] = tile.resource is not None
                    row[base + 2] = tile.feature is not None
            else:
                base = _O_REMOVE + len(CHOPPABLE)
                if tile is not None:
                    _onehot(row, _O_REMOVE, CHOPPABLE, tile.feature)
                    row[base] = tile.feature is not None
                    row[base + 1] = tile.resource is not None
                    near = [c for c in cities.values() if distance(c.coord, tile.coord) <= 3]
                    row[base + 2] = any(c.production is not None for c in near)
        elif isinstance(a, SetPolicy):
            _onehot(row, _O_POLICY, POLICIES, a.policy)
            base = _O_POLICY + len(POLICIES)
            slot = next((s for s in snap.government.slots if s.index == a.slot), None)
            row[base] = slot is not None and slot.policy is not None
            row[base + 1] = min(empty_slots, 4) / 4
            row[base + 2] = slot is not None and slot.type == "wildcard"
        elif isinstance(a, SetGovernment):
            _onehot(row, _O_GOV, GOVERNMENTS, a.government)
            row[_O_GOV + len(GOVERNMENTS)] = a.government == snap.government.current
        elif isinstance(a, MakeTradeRoute):
            u = units.get(a.unit_id)
            target = next((c for c in snap.cities if c.id == a.target_city_id), None)
            origin = None
            if u is not None:
                origin = min(
                    cities.values(), key=lambda c: (distance(c.coord, u.coord), c.id), default=None
                )
            if target is not None and origin is not None:
                row[_O_ROUTE] = min(distance(origin.coord, target.coord), 12) / 12
                row[_O_ROUTE + 1] = target.is_capital
                row[_O_ROUTE + 2] = min(target.population, 10) / 10
                row[_O_ROUTE + 4] = min(origin.population, 10) / 10
            cap = snap.trade.capacity
            row[_O_ROUTE + 3] = (cap - snap.trade.used) / cap if cap > 0 else 0.0
        elif isinstance(a, Purchase):
            _onehot(row, _O_ITEM, ITEMS, a.item)
            city = cities.get(a.city_id)
            price = city.purchase_costs.get(a.item) if city is not None else None
            if price is not None:
                row[_O_BUY] = min(price, 400) / 200
                row[_O_BUY + 1] = price <= gold
                row[_O_BUY + 2] = max(-1.0, min(1.0, (gold - price) / 200))
            row[_O_BUY + 3] = min(city.population, 10) / 10 if city is not None else 0.0
        elif isinstance(a, SetProduction):
            _onehot(row, _O_ITEM, ITEMS, a.item)
            if a.at is not None:
                d = _O_DISTRICT
                tile = tiles.get(a.at)
                city = cities.get(a.city_id)
                adj = _adjacency(a.at, a.item, tiles)
                best = offers[(a.city_id, a.item)]
                row[d] = 1.0
                row[d + 1] = min(adj, 4) / 4
                row[d + 2] = (adj - best) / 4  # 0 at the best offered tile, negative below it
                row[d + 3] = adj == best
                if city is not None:
                    row[d + 4] = distance(city.coord, a.at) / 3
                if tile is not None:  # what the district displaces
                    row[d + 5] = tile.resource is not None or tile.feature is not None
                    row[d + 6] = tile.river
    return rows, kind
