"""How good a tile is for a city: the food and production it and its ring would give.

Used by the greedy agent and the RL features, so both can tell a grassland valley from a
desert. Terrain names follow the snapshot: the fake game's names, or civ6's short names
with an ``_hills`` suffix (hills add one production). Unknown tiles count as average land.
"""

from __future__ import annotations

from collections.abc import Collection

from napoleon.hexgrid import neighbors
from napoleon.schema import Coord, Snapshot

# food + production per tile, from the fake game's yield table
TERRAIN_VALUE = {
    "grassland": 2.0,
    "plains": 2.0,
    "hills": 2.0,
    "tundra": 1.0,
    "ocean": 1.0,
    "coast": 1.0,
    "lake": 1.0,
    "desert": 0.0,
    "snow": 0.0,
    "mountains": 0.0,
}
UNKNOWN_VALUE = 1.0
WATER = {"ocean", "coast", "lake"}


def can_settle(terrain: str) -> bool:
    """Land a city can stand on: not water and not a mountain (civ6 names them ``*_mountain``)."""
    return terrain not in WATER and "mountain" not in terrain


MAX_VALUE = 4.0
GOOD_SITE = 2.5  # a grassland or plains centre with ordinary land around it


def tile_value(terrain: str | None) -> float:
    if terrain is None:
        return UNKNOWN_VALUE
    base, hills = terrain, False
    if terrain.endswith("_hills"):
        base, hills = terrain[: -len("_hills")], True
    value = TERRAIN_VALUE.get(base, UNKNOWN_VALUE)
    return min(value + 1.0, 3.0) if hills else value


def site_value(terrain: dict[Coord, str], at: Coord) -> float:
    """Centre plus the mean of the ring, 0 (desert in desert) to 4 (grassland in grassland).

    With civ6's ``_hills`` names a tile can be worth 3, so the value can reach 6; clamp it
    when normalising by ``MAX_VALUE``."""
    ring = [tile_value(terrain.get(c)) for c in neighbors(at)]
    return tile_value(terrain.get(at)) + sum(ring) / len(ring)


def terrain_map(snap: Snapshot) -> dict[Coord, str]:
    return {t.coord: t.terrain for t in snap.tiles}


def land_steps(snap: Snapshot, start: Coord, avoid: Collection[Coord] = ()) -> dict[Coord, int]:
    """Steps from ``start`` to every known land tile reachable over known land.

    Water, mountains and foreign borders block; so do tiles in ``avoid``. Movement costs
    (hills, woods) are ignored: this picks a reachable target and a direction, not timing.
    """
    me = snap.player.id if getattr(snap, "player", None) is not None else None
    land = {
        t.coord
        for t in snap.tiles
        if can_settle(t.terrain) and getattr(t, "owner", None) in (None, me)
    } - set(avoid)
    land.add(start)
    steps = {start: 0}
    frontier = [start]
    while frontier:
        nxt = []
        for c in frontier:
            for n in neighbors(c):
                if n in land and n not in steps:
                    steps[n] = steps[c] + 1
                    nxt.append(n)
        frontier = nxt
    return steps
