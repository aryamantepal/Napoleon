"""Named setups for the fake game. See docs/fake-civbench.md for every approximation.

``default`` is the small game every test, probe and fingerprint uses. ``civbench`` is an
opt-in approximation of a CivBench game's scale: Civ VI Standard map size, one Pangaea-like
continent, the Standard number of players, a 330-turn horizon and Quick-speed pacing.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from napoleon.hexgrid import distance, within
from napoleon.schema import Coord


@dataclass(frozen=True)
class FakeSetup:
    name: str
    radius: int  # the map is a hex disc of this radius; its rim is ocean
    turns: int  # default turn limit
    rivals: int  # AI civilizations besides the player
    land_radius: int  # mean radius of the continent (civbench only)
    pace: float  # multiplier on tech, civic, production and growth costs
    tree_ends_game: bool  # finishing the whole tech tree ends the game (a fake-game victory)
    scenarios: tuple[str, ...]
    opt_in: tuple[str, ...] = ()  # playable by name, but left out of default lists and sweeps


DEFAULT = FakeSetup(
    name="default",
    radius=7,
    turns=100,
    rivals=1,
    land_radius=0,
    pace=1.0,
    tree_ends_game=True,
    scenarios=("default", "bad_opening", "skirmish"),
    opt_in=("snowball",),
)

# Civ VI Standard map: 106 x 66 = 6996 tiles; a hex disc of radius 48 has 7057. 8 players
# (7 rivals). A continent of mean radius 25 covers about 2300 tiles (measured), a third of
# the map, as a Standard Pangaea does. 330 turns is Quick speed's game length. pace 3.3 =
# 330 / 100: the default game is tuned so a greedy game spends its 100 turns on the tree, so
# every cost grows by the same factor as the horizon to keep costs relative to per-turn yields.
CIVBENCH = FakeSetup(
    name="civbench",
    radius=48,
    turns=330,
    rivals=7,
    land_radius=25,
    pace=3.3,
    tree_ends_game=False,
    scenarios=("default",),
)

SETUPS = {s.name: s for s in (DEFAULT, CIVBENCH)}


def get_setup(setup: str | FakeSetup) -> FakeSetup:
    if isinstance(setup, FakeSetup):
        return setup
    if setup not in SETUPS:
        raise ValueError(f"unknown setup {setup!r}; choose from {tuple(SETUPS)}")
    return SETUPS[setup]


def _xy(c: Coord) -> tuple[float, float]:
    return c.q + c.r / 2, c.r * math.sqrt(3) / 2


def from_xy(x: float, y: float) -> Coord:
    """The hex that contains the plane point (x, y), by cube rounding."""
    r = y * 2 / math.sqrt(3)
    q = x - r / 2
    rq, rr, rs = round(q), round(r), round(-q - r)
    dq, dr, ds = abs(rq - q), abs(rr - r), abs(rs - (-q - r))
    if dq > dr and dq > ds:
        rq = -rr - rs
    elif dr > ds:
        rr = -rq - rs
    return Coord(q=rq, r=rr)


def continent(setup: FakeSetup, rng: random.Random) -> set[Coord]:
    """Land tiles of one star-shaped continent, with a ragged coast, centred on the origin."""
    harmonics = [(k, 0.10 / (k - 1), rng.uniform(0, 2 * math.pi)) for k in range(2, 6)]
    land: set[Coord] = set()
    for c in within(Coord(q=0, r=0), setup.radius - 1):
        x, y = _xy(c)
        theta = math.atan2(y, x)
        edge = setup.land_radius * (1 + sum(a * math.cos(k * theta + p) for k, a, p in harmonics))
        if math.hypot(x, y) <= edge + rng.uniform(-0.8, 0.8):
            land.add(c)
    return land


def start_ring(setup: FakeSetup, rng: random.Random) -> list[Coord]:
    """One start per player, evenly spaced around the continent; the player's is first."""
    n = setup.rivals + 1
    offset = rng.uniform(0, 2 * math.pi)
    ring = 0.55 * setup.land_radius
    return [
        from_xy(
            ring * math.cos(offset + 2 * math.pi * i / n),
            ring * math.sin(offset + 2 * math.pi * i / n),
        )
        for i in range(n)
    ]


def min_start_gap(starts: list[Coord]) -> int:
    return min(distance(a, b) for i, a in enumerate(starts) for b in starts[i + 1 :])
