"""A small deterministic Civ-like game for building and testing without Civ VI.

It is not a Civ VI simulation. It keeps the parts of the shape that matter for the
adapter and the agents: a fogged hex map, units that move and found cities, cities that
grow and build, tech and civic trees, turn blockers, a rival, score and victory
progress. Same scenario and seed always give the same game.

Tiles can carry a feature (woods, rainforest, marsh), a resource and an improvement.
Builders build improvements and chop features; policies go in the slots of the current
government.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from napoleon.fake.setups import DEFAULT, FakeSetup, continent, get_setup, start_ring
from napoleon.hexgrid import distance, neighbors, within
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
    StepResult,
    Tile,
    TradeStatus,
    Unit,
    UnitCommand,
    Yields,
)

SCENARIOS = ("default", "bad_opening", "skirmish")
# Playable by name on the default setup, but not in any default scenario list or sweep.
OPT_IN_SCENARIOS = ("snowball",)

TERRAIN_YIELDS: dict[str, Yields] = {
    "grassland": Yields(food=2),
    "plains": Yields(food=1, production=1),
    "hills": Yields(production=2),
    "desert": Yields(),
    "tundra": Yields(food=1),
    "ocean": Yields(food=1, gold=1),
    "mountains": Yields(),
}
IMPASSABLE = {"ocean", "mountains"}
MOVE_COST = {"hills": 2}

UNIT_MOVES = {"settler": 2, "warrior": 2, "builder": 2, "trader": 2}

# Builders, tile features, resources and improvements. A builder works the tile it stands
# on, inside the player's borders, and is used up after BUILDER_CHARGES jobs.
BUILDER_CHARGES = 3
CHOP_PRODUCTION = 20  # one-time production for the nearest city when a feature is removed
OWN_RADIUS = 2  # tiles around a city that it owns, works and lets builders improve
# feature -> (share of eligible land, terrains it can sit on, yield bonus)
FEATURES: dict[str, tuple[float, frozenset[str], Yields]] = {
    "woods": (0.14, frozenset({"grassland", "plains", "tundra", "hills"}), Yields(production=1)),
    "rainforest": (0.05, frozenset({"grassland", "plains"}), Yields(food=1)),
    "marsh": (0.05, frozenset({"grassland"}), Yields(food=1)),
}
_FLAT = frozenset({"grassland", "plains"})
# resource -> (share, terrains, features it may sit under, yield bonus)
RESOURCES: dict[str, tuple[float, frozenset[str], frozenset[str | None], Yields]] = {
    "wheat": (0.05, _FLAT, frozenset({None}), Yields(food=1)),
    "cattle": (0.04, _FLAT, frozenset({None}), Yields(food=1)),
    "stone": (0.04, frozenset({"plains", "hills"}), frozenset({None}), Yields(production=1)),
    "sugar": (0.03, _FLAT, frozenset({None}), Yields(food=1)),
    "deer": (
        0.04,
        frozenset({"tundra", "plains"}),
        frozenset({None, "woods"}),
        Yields(production=1),
    ),
}
# improvement -> (yield bonus, tech needed, terrains, features it tolerates, resources it
# tolerates). A feature that is not tolerated has to be removed first.
IMPROVEMENTS: dict[
    str, tuple[Yields, str | None, frozenset[str], frozenset[str | None], frozenset[str | None]]
] = {
    "farm": (
        Yields(food=1),
        "pottery",
        frozenset({"grassland", "plains", "tundra"}),
        frozenset({None}),
        frozenset({None, "wheat"}),
    ),
    "mine": (
        Yields(production=2),
        "mining",
        frozenset({"hills"}),
        frozenset({None}),
        frozenset({None}),
    ),
    "quarry": (
        Yields(production=2),
        "mining",
        frozenset({"plains", "hills"}),
        frozenset({None}),
        frozenset({"stone"}),
    ),
    "pasture": (Yields(production=1), None, _FLAT, frozenset({None}), frozenset({"cattle"})),
    "plantation": (
        Yields(food=1, gold=1),
        "pottery",
        _FLAT,
        frozenset({None}),
        frozenset({"sugar"}),
    ),
    "camp": (
        Yields(production=1, gold=1),
        None,
        frozenset({"tundra", "plains"}),
        frozenset({None, "woods"}),
        frozenset({"deer"}),
    ),
}

# Trade routes. The ``currency`` tech unlocks traders and the first route slot; every third
# city (3rd, 6th, ...) adds a slot, standing in for markets and harbours. A trader that stands
# in or next to one of the player's cities can run a route from that city to any other city
# of the player's within TRADE_RANGE. For TRADE_ROUTE_TURNS turns the origin city gets
# TRADE_FOOD food and TRADE_PRODUCTION production, and TRADE_GOLD gold plus one per
# TRADE_GOLD_PER_DISTANCE tiles of distance. Then the trader is free: it stays where it is and
# can start another route. Only domestic routes exist in the fake game.
TRADE_TECH = "currency"
TRADE_RANGE = 8
TRADE_ROUTE_TURNS = 20
TRADE_FOOD = 2.0
TRADE_PRODUCTION = 1.0
TRADE_GOLD = 3.0
TRADE_GOLD_PER_DISTANCE = 3
CITIES_PER_EXTRA_ROUTE = 3

# Buying with gold. An item costs PURCHASE_COST_FACTOR times its production cost in gold, is
# finished at once (a unit appears, a building completes). Production progress stays in the
# city, but buying the item it is building clears the queue so the city asks for new orders.
# A city can buy once per turn. A settler still needs a city of
# population 2 and takes one pop; a unit needs a free tile in or beside the city.
PURCHASE_COST_FACTOR = 2

# Governments: name -> (slot types, civic that unlocks it). The player starts in chiefdom.
GOVERNMENTS: dict[str, tuple[tuple[str, ...], str | None]] = {
    "chiefdom": (("economic", "military"), None),
    "oligarchy": (("economic", "economic", "military"), "code_of_laws"),
    "classical_republic": (
        ("economic", "economic", "diplomatic", "wildcard"),
        "political_philosophy",
    ),
}
START_GOVERNMENT = "chiefdom"
# Policies: name -> (slot type, civic that unlocks it). A wildcard slot takes any type.
POLICIES: dict[str, tuple[str, str]] = {
    "colonization": ("economic", "code_of_laws"),  # settlers and builders build 50% faster
    "discipline": ("military", "code_of_laws"),  # warriors build 50% faster
    "urban_planning": ("economic", "craftsmanship"),  # +1 production per city
    "tax_collection": ("economic", "early_empire"),  # +2 gold per city
    "literacy": ("economic", "political_philosophy"),  # +25% science
    "diplomatic_service": ("diplomatic", "political_philosophy"),  # +1 culture per city
}

# item -> (cost, required tech or None)
PRODUCTION: dict[str, tuple[int, str | None]] = {
    "warrior": (30, None),
    "settler": (60, None),
    "builder": (30, None),
    "trader": (40, TRADE_TECH),
    "monument": (40, None),
    "granary": (50, "pottery"),
    "library": (60, "writing"),
    "market": (60, "currency"),
    "workshop": (60, "bronze_working"),
    "campus": (50, "writing"),
    "commercial_hub": (60, "currency"),
    "industrial_zone": (60, "bronze_working"),
}
BUILDINGS = {"monument", "granary", "library", "market", "workshop"}

# Districts take a tile: an owned, unimproved land tile that is not a city within
# DISTRICT_RADIUS of the city, with no other district. The tile gives up its own yield and
# the district gives 1 plus its adjacency count of its yield (science, gold or production).
# Some buildings need the district first. A placement is offered only at the DISTRICT_OFFERS
# best tiles of each district. A district counts a point of score, like a building.
DISTRICT_RADIUS = 3
DISTRICT_OFFERS = 2
# district -> (yield it produces, terrains or features or improvements that add adjacency)
DISTRICTS: dict[str, tuple[str, frozenset[str]]] = {
    "campus": ("science", frozenset({"mountains", "rainforest", "woods"})),
    "commercial_hub": ("gold", frozenset({"ocean", "farm", "plantation"})),
    "industrial_zone": ("production", frozenset({"hills", "mine", "quarry"})),
}
DISTRICT_BUILDING = {"library": "campus", "market": "commercial_hub", "workshop": "industrial_zone"}
MARKET_GOLD = 3.0
WORKSHOP_PRODUCTION = 2.0

# name -> (cost, prerequisites)
TECHS: dict[str, tuple[int, tuple[str, ...]]] = {
    "pottery": (20, ()),
    "mining": (20, ()),
    "writing": (35, ("pottery",)),
    "bronze_working": (35, ("mining",)),
    "currency": (50, ("writing",)),
    "mathematics": (60, ("currency", "bronze_working")),
    "masonry": (40, ()),
    "irrigation": (50, ("pottery",)),
    "astronomy": (80, ("mathematics",)),
    "construction": (90, ("masonry", "currency")),
    "education": (110, ("astronomy", "writing")),
    "engineering": (130, ("construction", "mathematics")),
}
CIVICS: dict[str, tuple[int, tuple[str, ...]]] = {
    "code_of_laws": (20, ()),
    "craftsmanship": (30, ("code_of_laws",)),
    "early_empire": (35, ("code_of_laws",)),
    "political_philosophy": (55, ("craftsmanship", "early_empire")),
}

# Combat. A unit attacks by moving onto an enemy unit's tile.
UNIT_STRENGTH = {"settler": 0, "warrior": 20, "builder": 0, "trader": 0}
FORTIFY_BONUS = 6
CITY_STRENGTH = 15
MAX_HP = 100
HEAL_PER_TURN = 10
BARBARIAN_FIRST_TURN = 8
BARBARIAN_EVERY = 10
MAX_BARBARIANS = 2
RIVAL_EXPANDS_EVERY = 20
# Snowball: the default start, but the rival founds a city every 5 turns instead of every 20,
# so an agent that ignores it falls behind on score (issue #55).
RIVAL_EXPANSION = {"snowball": 5}  # scenario -> turns between rival cities

# Skirmish: a city and three warriors against barbarian waves. Waves start on turn 2 and
# arrive every 3 turns, up to 4 alive at once; two barbarians are already camped near the
# city on turn 1. Each barbarian destroyed is worth KILL_POINTS of score, in skirmish only.
SKIRMISH_MAX_TURNS = 30
SKIRMISH_ESCORT = 3
SKIRMISH_CAMP = 2
KILL_POINTS = 3
# scenario -> (first wave turn, turns between waves, most barbarians alive)
WAVES = {"skirmish": (2, 3, 4)}
DEFAULT_WAVES = (BARBARIAN_FIRST_TURN, BARBARIAN_EVERY, MAX_BARBARIANS)

MIN_CITY_DISTANCE = 3
SIGHT = 2
RIVAL_CIVS = ("Rome", "Greece", "Egypt", "Persia", "China", "Aztec", "Kongo")
CITY_NAMES = ("Lutetia", "Massilia", "Lugdunum", "Burdigala", "Tolosa", "Arelate", "Nemausus")


def _scaled(
    spec: dict[str, tuple[int, tuple[str, ...]]], pace: float
) -> dict[str, tuple[int, tuple[str, ...]]]:
    """A tech or civic tree with every cost times ``pace``; the same object at pace 1."""
    if pace == 1.0:
        return spec
    return {n: (round(cost * pace), pre) for n, (cost, pre) in spec.items()}


@dataclass
class _Unit:
    id: int
    owner: int
    type: str
    coord: Coord
    moves_left: int
    fortified: bool = False
    skipped: bool = False
    hp: int = MAX_HP
    charges: int = 0
    route_origin: int = 0  # trader on a route: origin and target city ids, turns left
    route_target: int = 0
    route_left: int = 0


@dataclass
class _City:
    id: int
    owner: int
    name: str
    coord: Coord
    population: int = 1
    food_stored: float = 0.0
    production: str | None = None
    production_progress: float = 0.0
    buildings: set[str] = field(default_factory=set)
    districts: dict[str, Coord] = field(default_factory=dict)
    production_at: Coord | None = None
    is_capital: bool = False
    hp: int = MAX_HP


@dataclass
class _Tree:
    spec: dict[str, tuple[int, tuple[str, ...]]]
    completed: list[str] = field(default_factory=list)
    current: str | None = None
    progress: float = 0.0

    def available(self) -> list[str]:
        done = set(self.completed)
        return [n for n, (_, pre) in self.spec.items() if n not in done and set(pre) <= done]

    def state(self) -> ResearchState:
        cost = self.spec[self.current][0] if self.current else None
        return ResearchState(
            completed=tuple(self.completed),
            current=self.current,
            progress=self.progress,
            cost=cost,
            available=tuple(self.available()),
        )

    def add(self, points: float) -> str | None:
        """Add points; return the name of anything completed."""
        if self.current is None:
            return None
        self.progress += points
        cost = self.spec[self.current][0]
        if self.progress < cost:
            return None
        done = self.current
        self.completed.append(done)
        self.progress -= cost
        self.current = None
        return done


class FakeCivGame:
    """Implements ``GameBackend`` for one human-controlled player (id 0) and one rival."""

    PLAYER = 0
    RIVAL = 1
    BARBARIANS = 2

    def __init__(
        self,
        radius: int | None = None,
        max_turns: int | None = None,
        setup: str | FakeSetup = "default",
    ) -> None:
        """``setup="civbench"`` is the opt-in CivBench-scale game (docs/fake-civbench.md);
        its map size is fixed, ``max_turns`` may still change the horizon. The default setup
        is the small game, with ``radius`` 7 and ``max_turns`` 100 unless given."""
        self.setup = get_setup(setup)
        if self.setup.land_radius and radius is not None:
            raise ValueError(f"setup {self.setup.name!r} fixes the map radius")
        self.radius = self.setup.radius if radius is None else radius
        self.max_turns = self.setup.turns if max_turns is None else max_turns
        self._configured_turns = self.max_turns
        # Rival ids: the first is RIVAL; the rest take ids above BARBARIANS.
        self.rivals = [self.RIVAL, *range(self.BARBARIANS + 1, self.BARBARIANS + self.setup.rivals)]
        self._initialized = False

    # GameBackend -----------------------------------------------------------------

    def reset(self, scenario: str, seed: int) -> None:
        allowed = (*self.setup.scenarios, *self.setup.opt_in)
        if scenario not in allowed:
            raise ValueError(
                f"unknown scenario {scenario!r}; choose from {allowed}"
                + ("" if self.setup is DEFAULT else f" (setup {self.setup.name})")
            )
        self.scenario = scenario
        self._snapshot: Snapshot | None = None
        self.rng = random.Random(f"{scenario}:{seed}")
        self.turn = 1
        self.gold = 10.0 if scenario in ("default", "snowball") else 0.0
        self._bought: set[int] = set()  # cities that bought something this turn
        self.rival_scores = dict.fromkeys(self.rivals, 0)
        self.kills = 0
        self.max_turns = self._configured_turns
        if scenario == "skirmish":
            self.max_turns = min(self.max_turns, SKIRMISH_MAX_TURNS)
        self.met: set[int] = set()  # rivals whose capital the player has seen
        pace = self.setup.pace
        self.tech = _Tree(_scaled(TECHS, pace))
        self.civics = _Tree(_scaled(CIVICS, pace))
        self.government = START_GOVERNMENT
        self.policies: list[str | None] = [None] * len(GOVERNMENTS[START_GOVERNMENT][0])
        self.offered: set[str] = set()  # governments unlocked but not yet considered
        self.units: dict[int, _Unit] = {}
        self.cities: dict[int, _City] = {}
        self._next_id = 1
        self.terrain = self._generate_map()
        self._rings: dict[tuple[int, int, int], tuple[Coord, ...]] = {}
        self._tiles: dict[tuple, Tile] = {}
        self.revealed: set[Coord] = set()
        self._place_start()
        self.features: dict[Coord, str] = {}
        self.resources: dict[Coord, str] = {}
        self.improvements: dict[Coord, str] = {}
        self.districts: dict[Coord, str] = {}
        self._yield_cache: dict[Coord, tuple[float, float, float]] = {}
        self._place_features(seed)
        self._update_sight()
        self._initialized = True

    @property
    def _chop_gain(self) -> int:
        return round(CHOP_PRODUCTION * self.setup.pace)

    @property
    def rival_score(self) -> int:
        return self.rival_scores[self.RIVAL]

    def snapshot(self) -> Snapshot:
        """The current state. Cached until ``apply`` or ``reset``: a snapshot is immutable."""
        self._require()
        if self._snapshot is None:
            self._snapshot = self._build_snapshot()
        return self._snapshot

    def _build_snapshot(self) -> Snapshot:
        visible = self._visible()
        owners = self._owners()
        tiles = tuple(
            self._tile(c, owners.get(c), c in visible)
            for c in sorted(self.revealed, key=lambda c: (c.q, c.r))
        )
        cities = tuple(self._city_view(c) for c in self.cities.values() if c.owner == self.PLAYER)
        # Other players' units show only while in sight.
        units = tuple(
            Unit(
                id=u.id,
                owner=u.owner,
                type=u.type,
                coord=u.coord,
                hp=u.hp,
                moves_left=u.moves_left if u.owner == self.PLAYER else 0,
                max_moves=UNIT_MOVES[u.type],
                fortified=u.fortified,
                charges=u.charges,
                on_route=u.route_left > 0,
            )
            for u in sorted(self.units.values(), key=lambda u: u.id)
            if u.owner == self.PLAYER or u.coord in visible
        )
        contacts = tuple(
            Contact(player_id=r, civ=self._civ(r), score=self.rival_scores[r])
            for r in self.rivals
            if r in self.met
        )
        blockers = self._blockers()
        done = self._done()
        return Snapshot(
            turn=self.turn,
            max_turns=self.max_turns,
            player=Player(
                id=self.PLAYER,
                civ="France",
                leader="Napoleon",
                gold=self.gold,
                yields=self._empire_yields(),
                score=self.score(),
            ),
            cities=cities,
            units=units,
            tech=self.tech.state(),
            civics=self.civics.state(),
            government=self._government_view(),
            trade=TradeStatus(capacity=self._trade_capacity(), used=self._routes_used()),
            contacts=contacts,
            tiles=tiles,
            victory_progress={
                "science": len(self.tech.completed) / len(TECHS),
                "culture": len(self.civics.completed) / len(CIVICS),
            },
            blockers=blockers,
            legal_actions=() if done else self._legal_actions(blockers),
            done=done,
        )

    def apply(self, action: Action) -> StepResult:
        self._require()
        self._snapshot = None
        if isinstance(action, MoveUnit):
            return self._move(action)
        if isinstance(action, UnitCommand):
            return self._command(action)
        if isinstance(action, SetProduction):
            city = self.cities[action.city_id]
            city.production = action.item
            city.production_at = action.at
            return StepResult(ok=True, events=(f"{city.name} now building {action.item}",))
        if isinstance(action, ImproveTile):
            return self._improve(action)
        if isinstance(action, RemoveFeature):
            return self._chop(action)
        if isinstance(action, MakeTradeRoute):
            return self._make_route(action)
        if isinstance(action, Purchase):
            return self._purchase(action)
        if isinstance(action, SetPolicy):
            self.policies[action.slot] = action.policy
            self._yield_cache.clear()
            return StepResult(ok=True, events=(f"slotted {action.policy}",))
        if isinstance(action, SetGovernment):
            return self._set_government(action)
        if isinstance(action, SetResearch):
            self.tech.current = action.tech
            return StepResult(ok=True, events=(f"researching {action.tech}",))
        if isinstance(action, SetCivic):
            self.civics.current = action.civic
            return StepResult(ok=True, events=(f"developing {action.civic}",))
        if isinstance(action, EndTurn):
            return self._end_turn()
        raise TypeError(f"unhandled action {action!r}")  # pragma: no cover

    # Public helpers ----------------------------------------------------------------

    def score(self) -> int:
        pop = sum(c.population for c in self.cities.values() if c.owner == self.PLAYER)
        ncities = sum(1 for c in self.cities.values() if c.owner == self.PLAYER)
        buildings = sum(
            len(c.buildings) + len(c.districts)
            for c in self.cities.values()
            if c.owner == self.PLAYER
        )
        return (
            KILL_POINTS * self.kills * (self.scenario == "skirmish")
            + 5 * ncities
            + 2 * pop
            + 3 * len(self.tech.completed)
            + 2 * len(self.civics.completed)
            + buildings
        )

    # Map and setup -------------------------------------------------------------------

    def _generate_map(self) -> dict[Coord, str]:
        origin = Coord(q=0, r=0)
        land = ["grassland"] * 5 + ["plains"] * 4 + ["hills"] * 2 + ["desert", "tundra"]
        terrain: dict[Coord, str] = {}
        if self.setup.land_radius:
            ground = continent(self.setup, self.rng)
            for c in within(origin, self.radius):
                if c not in ground:
                    terrain[c] = "ocean"
                elif self.rng.random() < 0.06:
                    terrain[c] = "mountains"
                else:
                    terrain[c] = self.rng.choice(land)
            return terrain
        for c in within(origin, self.radius):
            if distance(c, origin) == self.radius:
                terrain[c] = "ocean"
            elif self.rng.random() < 0.06:
                terrain[c] = "mountains"
            else:
                terrain[c] = self.rng.choice(land)
        return terrain

    def _place_start(self) -> None:
        origin = Coord(q=0, r=0)
        if self.setup.land_radius:
            self._place_civbench_start()
            return
        rival_at = Coord(q=self.radius - 2, r=-(self.radius - 2))
        self.terrain[rival_at] = "plains"
        rival = self._new_city(self.RIVAL, rival_at, name="Carthage")
        rival.population = 3

        if self.scenario in ("default", "snowball"):
            start = origin
            for c in [start, *neighbors(start)]:
                if self.terrain[c] in IMPASSABLE:
                    self.terrain[c] = "plains"
            self.terrain[start] = "grassland"
            self._new_unit("settler", start)
            self._new_unit("warrior", neighbors(start)[0])
        elif self.scenario == "skirmish":
            start = origin
            for c in [start, *neighbors(start)]:
                if self.terrain[c] in IMPASSABLE:
                    self.terrain[c] = "plains"
            self.terrain[start] = "grassland"
            self._new_city(self.PLAYER, start)
            for n in neighbors(start)[:SKIRMISH_ESCORT]:
                self._new_unit("warrior", n)
            for _ in range(SKIRMISH_CAMP):
                spot = self._barbarian_spot()
                if spot is not None:
                    self._new_unit("warrior", spot, owner=self.BARBARIANS)
        else:
            # Bad opening: a lone settler on poor land near the edge, no escort, no gold.
            start = Coord(q=-(self.radius - 2), r=self.radius - 2)
            for c in within(start, 1):
                if c in self.terrain and self.terrain[c] != "ocean":
                    self.terrain[c] = self.rng.choice(["desert", "tundra", "desert"])
            self.terrain[start] = "desert"
            self._new_unit("settler", start)

    def _place_civbench_start(self) -> None:
        """One start per player, evenly spaced on a ring of the continent."""
        mine, *theirs = start_ring(self.setup, self.rng)
        for rid, at in zip(self.rivals, theirs, strict=True):
            self.terrain[at] = "plains"
            rival = self._new_city(rid, at, name=self._civ(rid))
            rival.population = 3
        for c in [mine, *neighbors(mine)]:
            if self.terrain[c] in IMPASSABLE:
                self.terrain[c] = "plains"
        self.terrain[mine] = "grassland"
        self._new_unit("settler", mine)
        self._new_unit("warrior", neighbors(mine)[0])

    @staticmethod
    def _civ(rival: int) -> str:
        """The rival's name: the first is Carthage, as in the small game."""
        if rival == FakeCivGame.RIVAL:
            return "Carthage"
        return RIVAL_CIVS[(rival - FakeCivGame.BARBARIANS - 1) % len(RIVAL_CIVS)]

    def _place_features(self, seed: int) -> None:
        """Scatter features and resources. Its own rng keeps the map and the game rng as
        they were before tiles had features, so old seeds still give the same game."""
        frng = random.Random(f"{self.scenario}:{seed}:features")
        busy = {u.coord for u in self.units.values()} | {c.coord for c in self.cities.values()}
        for c in sorted(self.terrain, key=lambda c: (c.q, c.r)):
            t = self.terrain[c]
            roll, res = frng.random(), frng.random()
            if t in IMPASSABLE or any(distance(c, b) <= 1 for b in busy):
                continue
            low = 0.0
            for name, (share, terrains, _) in FEATURES.items():
                if low <= roll < low + share and t in terrains:
                    self.features[c] = name
                low += share
            low = 0.0
            for name, (share, terrains, feats, _) in RESOURCES.items():
                if low <= res < low + share and t in terrains and self.features.get(c) in feats:
                    self.resources[c] = name
                low += share

    def _new_unit(self, kind: str, coord: Coord, owner: int = PLAYER) -> _Unit:
        unit = _Unit(id=self._take_id(), owner=owner, type=kind, coord=coord, moves_left=0)
        unit.moves_left = UNIT_MOVES[kind]
        if kind == "builder":
            unit.charges = BUILDER_CHARGES
        self.units[unit.id] = unit
        return unit

    def _new_city(self, owner: int, coord: Coord, name: str | None = None) -> _City:
        own = [c for c in self.cities.values() if c.owner == owner]
        if name is None:
            name = CITY_NAMES[len(own) % len(CITY_NAMES)]
        city = _City(id=self._take_id(), owner=owner, name=name, coord=coord, is_capital=not own)
        self.cities[city.id] = city
        return city

    def _remove(self, unit: _Unit) -> None:
        """Delete a unit; a barbarian that dies counts as a kill for the player."""
        del self.units[unit.id]
        if unit.owner == self.BARBARIANS:
            self.kills += 1

    def _take_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    # Views -----------------------------------------------------------------------------

    def _owners(self) -> dict[Coord, int]:
        """Tile -> owner for every tile near a city; the first city founded wins a tie."""
        owners: dict[Coord, int] = {}
        for city in self.cities.values():
            for c in self._ring(city.coord, OWN_RADIUS):
                owners.setdefault(c, city.owner)
        return owners

    def _tile(self, c: Coord, owner: int | None, visible: bool) -> Tile:
        """Tiles are immutable, so reuse them until a feature or improvement changes."""
        feature, improvement = self.features.get(c), self.improvements.get(c)
        district = self.districts.get(c)
        key = (c.q, c.r, owner, visible, feature, improvement, district)
        hit = self._tiles.get(key)
        if hit is None:
            hit = self._tiles[key] = Tile(
                coord=c,
                terrain=self.terrain[c],
                feature=feature,
                resource=self.resources.get(c),
                improvement=improvement,
                district=district,
                owner=owner,
                visible=visible,
            )
        return hit

    def _ring(self, center: Coord, radius: int) -> tuple[Coord, ...]:
        """On-map tiles within ``radius`` of ``center``, cached: the map's shape never changes."""
        key = (center.q, center.r, radius)
        hit = self._rings.get(key)
        if hit is None:
            hit = self._rings[key] = tuple(c for c in within(center, radius) if c in self.terrain)
        return hit

    def _visible(self) -> set[Coord]:
        eyes = [u.coord for u in self.units.values() if u.owner == self.PLAYER]
        eyes += [c.coord for c in self.cities.values() if c.owner == self.PLAYER]
        seen: set[Coord] = set()
        for e in eyes:
            seen.update(self._ring(e, SIGHT))
        return seen

    def _update_sight(self) -> None:
        seen = self._visible()
        self.revealed |= seen
        for city in self.cities.values():
            if city.is_capital and city.owner in self.rival_scores and city.coord in seen:
                self.met.add(city.owner)

    def _tile_yield(self, c: Coord) -> tuple[float, float, float]:
        """(food, production, gold) of a tile: terrain, feature, resource and improvement."""
        hit = self._yield_cache.get(c)
        if hit is None and c in self.districts:
            hit = self._yield_cache[c] = (0.0, 0.0, 0.0)
        if hit is None:
            parts = [TERRAIN_YIELDS[self.terrain[c]]]
            if c in self.features:
                parts.append(FEATURES[self.features[c]][2])
            if c in self.resources:
                parts.append(RESOURCES[self.resources[c]][3])
            if c in self.improvements:
                parts.append(IMPROVEMENTS[self.improvements[c]][0])
            hit = self._yield_cache[c] = (
                sum(y.food for y in parts),
                sum(y.production for y in parts),
                sum(y.gold for y in parts),
            )
        return hit

    def _slotted(self) -> set[str]:
        return {p for p in self.policies if p}

    def _city_yields(self, city: _City) -> Yields:
        center = TERRAIN_YIELDS[self.terrain[city.coord]]
        food, prod, gold = 2 + center.food, 1 + center.production, 2 + center.gold
        worked = sorted(
            (c for c in self._ring(city.coord, OWN_RADIUS) if c != city.coord),
            key=lambda c: -(self._tile_yield(c)[0] + self._tile_yield(c)[1]),
        )[: city.population]
        for c in worked:
            f, p, g = self._tile_yield(c)
            food, prod, gold = food + f, prod + p, gold + g
        if "granary" in city.buildings:
            food += 1
        science = 1 + 0.5 * city.population + (2 if "library" in city.buildings else 0)
        if "market" in city.buildings:
            gold += MARKET_GOLD
        if "workshop" in city.buildings:
            prod += WORKSHOP_PRODUCTION
        for district, at in city.districts.items():
            bonus = 1 + self._adjacency(district, at)
            kind = DISTRICTS[district][0]
            science += bonus if kind == "science" else 0
            gold += bonus if kind == "gold" else 0
            prod += bonus if kind == "production" else 0
        culture = 1 + (2 if "monument" in city.buildings else 0)
        slotted = self._slotted()
        prod += "urban_planning" in slotted
        gold += 2 * ("tax_collection" in slotted)
        science *= 1.25 if "literacy" in slotted else 1
        culture += "diplomatic_service" in slotted
        for u in self.units.values():
            if u.route_left > 0 and u.route_origin == city.id and u.owner == self.PLAYER:
                far = distance(city.coord, self.cities[u.route_target].coord)
                food += TRADE_FOOD
                prod += TRADE_PRODUCTION
                gold += TRADE_GOLD + far // TRADE_GOLD_PER_DISTANCE
        return Yields(food=food, production=prod, gold=gold, science=science, culture=culture)

    def _prod_mult(self, item: str) -> float:
        """Policy bonus to production toward ``item``."""
        slotted = self._slotted()
        if item in ("settler", "builder") and "colonization" in slotted:
            return 1.5
        if item == "warrior" and "discipline" in slotted:
            return 1.5
        return 1.0

    def _city_view(self, city: _City) -> City:
        cost = self._cost(city.production) if city.production else None
        return City(
            id=city.id,
            owner=city.owner,
            name=city.name,
            coord=city.coord,
            population=city.population,
            yields=self._city_yields(city),
            food_stored=city.food_stored,
            production=city.production,
            production_progress=city.production_progress,
            production_cost=cost,
            production_at=city.production_at,
            districts=tuple(sorted(city.districts)),
            is_capital=city.is_capital,
            hp=city.hp,
            purchase_costs={i: self._price(i) for i in self._purchasable(city)},
        )

    def _empire_yields(self) -> Yields:
        total = Yields()
        for city in self.cities.values():
            if city.owner != self.PLAYER:
                continue
            y = self._city_yields(city)
            total = Yields(
                food=total.food + y.food,
                production=total.production + y.production,
                gold=total.gold + y.gold,
                science=total.science + y.science,
                culture=total.culture + y.culture,
            )
        return total

    # Rules -------------------------------------------------------------------------------

    def _can_found(self, coord: Coord) -> bool:
        if self.terrain[coord] in IMPASSABLE:
            return False
        return all(distance(coord, c.coord) >= MIN_CITY_DISTANCE for c in self.cities.values())

    def _trade_capacity(self) -> int:
        if TRADE_TECH not in self.tech.completed:
            return 0
        mine = sum(1 for c in self.cities.values() if c.owner == self.PLAYER)
        return 1 + mine // CITIES_PER_EXTRA_ROUTE

    def _routes_used(self) -> int:
        return sum(1 for u in self.units.values() if u.owner == self.PLAYER and u.route_left > 0)

    def _trade_origin(self, u: _Unit) -> _City | None:
        """The player's city a free trader would start from: the one it stands in, else the
        nearest one next to it."""
        near = [
            c
            for c in self.cities.values()
            if c.owner == self.PLAYER and distance(c.coord, u.coord) <= 1
        ]
        return min(near, key=lambda c: (distance(c.coord, u.coord), c.id), default=None)

    def _trade_targets(self, u: _Unit) -> list[_City]:
        origin = self._trade_origin(u)
        if origin is None:
            return []
        return sorted(
            (
                c
                for c in self.cities.values()
                if c.owner == self.PLAYER
                and c.id != origin.id
                and distance(c.coord, origin.coord) <= TRADE_RANGE
            ),
            key=lambda c: c.id,
        )

    def _make_route(self, action: MakeTradeRoute) -> StepResult:
        u = self.units[action.unit_id]
        origin = self._trade_origin(u)
        assert origin is not None
        target = self.cities[action.target_city_id]
        u.route_origin, u.route_target, u.route_left = origin.id, target.id, TRADE_ROUTE_TURNS
        u.moves_left = 0
        u.fortified = False
        return StepResult(
            ok=True,
            events=(f"trader {u.id} started a trade route from {origin.name} to {target.name}",),
        )

    def _buildable(self, city: _City) -> list[str]:
        out = []
        for item, (_, tech) in PRODUCTION.items():
            if tech and tech not in self.tech.completed:
                continue
            if item in BUILDINGS and item in city.buildings:
                continue
            if item in DISTRICTS and item in city.districts:
                continue
            if item in DISTRICT_BUILDING and DISTRICT_BUILDING[item] not in city.districts:
                continue
            if item == "settler" and city.population < 2:
                continue
            out.append(item)
        return out

    def _price(self, item: str) -> int:
        return PURCHASE_COST_FACTOR * self._cost(item)

    def _cost(self, item: str) -> int:
        """Production cost of ``item``, scaled by the setup's pace (exact at pace 1)."""
        cost = PRODUCTION[item][0]
        return cost if self.setup.pace == 1.0 else round(cost * self.setup.pace)

    def _purchasable(self, city: _City) -> list[str]:
        """What the city could buy right now, affordable or not."""
        if city.owner != self.PLAYER or city.id in self._bought:
            return []
        room = self._spawn_spot(city) is not None
        return [i for i in self._buildable(city) if i in BUILDINGS or (i not in DISTRICTS and room)]

    def _purchase(self, action: Purchase) -> StepResult:
        city = self.cities[action.city_id]
        price = self._price(action.item)
        self.gold -= price
        self._bought.add(city.id)
        if city.production == action.item:
            city.production = None
        if action.item in BUILDINGS:
            city.buildings.add(action.item)
            self._yield_cache.clear()
            return StepResult(
                ok=True, events=(f"{city.name} bought {action.item} for {price} gold",)
            )
        if action.item == "settler":
            city.population = max(1, city.population - 1)
        spot = self._spawn_spot(city)
        assert spot is not None
        self._new_unit(action.item, spot)
        return StepResult(ok=True, events=(f"{city.name} bought {action.item} for {price} gold",))

    def _adjacency(self, district: str, at: Coord) -> int:
        """Neighbouring tiles whose terrain, feature or improvement suits the district."""
        likes = DISTRICTS[district][1]
        return sum(
            1
            for n in neighbors(at)
            if n in self.terrain
            and (
                self.terrain[n] in likes
                or self.features.get(n) in likes
                or self.improvements.get(n) in likes
            )
        )

    def _reserved_tiles(self, *, exclude: _City | None = None) -> set[Coord]:
        """Tiles held by districts currently under construction."""
        return {
            c.production_at
            for c in self.cities.values()
            if c is not exclude and c.production in DISTRICTS and c.production_at is not None
        }

    def _open_tiles(self, city: _City, *, exclude: _City | None = None) -> list[Coord]:
        """Tiles a district of the city could stand on."""
        owners = self._owners()
        taken = {c.coord for c in self.cities.values()} | self._reserved_tiles(exclude=exclude)
        return [
            c
            for c in self._ring(city.coord, DISTRICT_RADIUS)
            if owners.get(c) == city.owner
            and c not in taken
            and c not in self.districts
            and c not in self.improvements
            and c not in self.resources
            and self.terrain[c] not in IMPASSABLE
        ]

    def _district_tiles(self, city: _City, district: str) -> list[Coord]:
        """The best few tiles for ``district``, by adjacency, then the least yield given up."""
        return sorted(
            self._open_tiles(city),
            key=lambda c: (-self._adjacency(district, c), sum(self._tile_yield(c)), c.q, c.r),
        )[:DISTRICT_OFFERS]

    def _place_district(self, city: _City) -> str:
        item, at = city.production, city.production_at
        assert item is not None
        if at is None or at not in self._open_tiles(city, exclude=city):
            # Keep the progress so no production is lost if the chosen tile is unavailable.
            city.production_progress += self._cost(item)
            return f"{city.name} has no tile for its {item}; it waits"
        city.districts[item] = at
        self.districts[at] = item
        self.features.pop(at, None)
        self._yield_cache.clear()
        city.production = city.production_at = None
        return f"{city.name} built a {item} at ({at.q}, {at.r})"

    def _spawn_spot(self, city: _City) -> Coord | None:
        """The city tile if free, else a free passable neighbour, else None."""
        occupied = {u.coord for u in self.units.values()}
        if city.coord not in occupied:
            return city.coord
        free = [
            n
            for n in neighbors(city.coord)
            if n in self.terrain and self.terrain[n] not in IMPASSABLE and n not in occupied
        ]
        return free[0] if free else None

    def _blockers(self) -> tuple[Blocker, ...]:
        out: list[Blocker] = []
        for u in self.units.values():
            if u.owner == self.PLAYER and u.moves_left > 0 and not (u.fortified or u.skipped):
                out.append(
                    Blocker(kind="unit_needs_orders", ref_id=u.id, message=f"{u.type} {u.id}")
                )
        for c in self.cities.values():
            if c.owner == self.PLAYER and c.production is None:
                out.append(Blocker(kind="city_needs_production", ref_id=c.id, message=f"{c.name}"))
        if self.cities and self.tech.current is None and self.tech.available():
            out.append(Blocker(kind="research_needed", message="choose a tech"))
        if self.cities and self.civics.current is None and self.civics.available():
            out.append(Blocker(kind="civic_needed", message="choose a civic"))
        for slot, policy in enumerate(self.policies):
            if policy is None and self._fits(slot):
                kind = GOVERNMENTS[self.government][0][slot]
                out.append(
                    Blocker(kind="policy_needed", ref_id=slot, message=f"fill {kind} slot {slot}")
                )
        if self.offered:
            out.append(Blocker(kind="policy_needed", message="consider a new government"))
        return tuple(out)

    def _unlocked_policies(self) -> list[str]:
        done = set(self.civics.completed)
        return [p for p, (_, civic) in POLICIES.items() if civic in done]

    def _unlocked_governments(self) -> list[str]:
        done = set(self.civics.completed)
        return [g for g, (_, civic) in GOVERNMENTS.items() if civic is None or civic in done]

    def _fits(self, slot: int) -> list[str]:
        """Unlocked policies not yet slotted that slot ``slot`` accepts."""
        kind = GOVERNMENTS[self.government][0][slot]
        used = self._slotted()
        return [
            p
            for p in self._unlocked_policies()
            if p not in used and kind in (POLICIES[p][0], "wildcard")
        ]

    def _government_view(self) -> Government:
        kinds = GOVERNMENTS[self.government][0]
        return Government(
            current=self.government,
            slots=tuple(
                PolicySlot(index=i, type=k, policy=self.policies[i]) for i, k in enumerate(kinds)
            ),
            unlocked=tuple(self._unlocked_policies()),
            available=tuple(g for g in self._unlocked_governments() if g != self.government),
        )

    def _improvements_here(self, c: Coord) -> list[str]:
        if c in self.improvements or c in self.districts or c in self._reserved_tiles():
            return []
        terrain, feature = self.terrain[c], self.features.get(c)
        resource = self.resources.get(c)
        return [
            name
            for name, (_, tech, terrains, feats, ress) in IMPROVEMENTS.items()
            if (tech is None or tech in self.tech.completed)
            and terrain in terrains
            and feature in feats
            and resource in ress
        ]

    def _legal_actions(self, blockers: tuple[Blocker, ...]) -> tuple[Action, ...]:
        acts: list[Action] = []
        occupied = {u.coord for u in self.units.values()}
        enemies = {u.coord for u in self.units.values() if u.owner != self.PLAYER}
        foreign = {c.coord for c in self.cities.values() if c.owner != self.PLAYER}
        owners = self._owners()
        for u in sorted(self.units.values(), key=lambda u: u.id):
            if u.owner != self.PLAYER or u.moves_left <= 0:
                continue
            for n in neighbors(u.coord):
                if n not in self.terrain or self.terrain[n] in IMPASSABLE or n in foreign:
                    continue
                attack = n in enemies and UNIT_STRENGTH[u.type] > 0
                if attack or n not in occupied:
                    acts.append(MoveUnit(unit_id=u.id, to=n))
            acts.append(UnitCommand(unit_id=u.id, command="skip"))
            if u.type == "trader" and self._routes_used() < self._trade_capacity():
                acts += [
                    MakeTradeRoute(unit_id=u.id, target_city_id=c.id)
                    for c in self._trade_targets(u)
                ]
            if u.type == "warrior" and not u.fortified:
                acts.append(UnitCommand(unit_id=u.id, command="fortify"))
            if u.type == "settler" and self._can_found(u.coord):
                acts.append(UnitCommand(unit_id=u.id, command="found_city"))
            own_land = owners.get(u.coord) == self.PLAYER and self._city_at(u.coord) is None
            if u.type == "builder" and u.charges > 0 and own_land:
                acts += [
                    ImproveTile(unit_id=u.id, improvement=i)
                    for i in self._improvements_here(u.coord)
                ]
                if u.coord in self.features:
                    acts.append(RemoveFeature(unit_id=u.id))
        for c in sorted(self.cities.values(), key=lambda c: c.id):
            if c.owner != self.PLAYER:
                continue
            for item in self._buildable(c):
                if item in DISTRICTS:
                    acts += [
                        SetProduction(city_id=c.id, item=item, at=at)
                        for at in self._district_tiles(c, item)
                        if (item, at) != (c.production, c.production_at)
                    ]
                elif item != c.production:
                    acts.append(SetProduction(city_id=c.id, item=item))
            acts += [
                Purchase(city_id=c.id, item=item)
                for item in self._purchasable(c)
                if self._price(item) <= self.gold
            ]
        if self.cities:
            acts += [SetResearch(tech=t) for t in self.tech.available() if t != self.tech.current]
            acts += [SetCivic(civic=t) for t in self.civics.available() if t != self.civics.current]
            for slot, held in enumerate(self.policies):
                acts += [SetPolicy(slot=slot, policy=p) for p in self._fits(slot) if p != held]
            acts += [
                SetGovernment(government=g)
                for g in self._unlocked_governments()
                if g != self.government or self.offered
            ]
        if not blockers:
            acts.append(EndTurn())
        return tuple(acts)

    def _move(self, action: MoveUnit) -> StepResult:
        u = self.units[action.unit_id]
        target = self._unit_at(action.to)
        if target is not None and target.owner != u.owner:
            return StepResult(ok=True, events=tuple(self._attack(u, target)))
        u.coord = action.to
        u.moves_left = max(0, u.moves_left - MOVE_COST.get(self.terrain[action.to], 1))
        u.fortified = False
        before = set(self.met)
        self._update_sight()
        events = [f"{u.type} {u.id} moved to ({action.to.q}, {action.to.r})"]
        events += [f"met {self._civ(r)}" for r in self.rivals if r in self.met - before]
        return StepResult(ok=True, events=tuple(events))

    def _spend_charge(self, u: _Unit) -> None:
        u.charges -= 1
        u.moves_left = 0
        if u.charges <= 0:
            del self.units[u.id]

    def _improve(self, action: ImproveTile) -> StepResult:
        u = self.units[action.unit_id]
        self.improvements[u.coord] = action.improvement
        self._yield_cache.pop(u.coord, None)
        self._spend_charge(u)
        return StepResult(
            ok=True,
            events=(f"builder {u.id} built a {action.improvement} at ({u.coord.q}, {u.coord.r})",),
        )

    def _chop(self, action: RemoveFeature) -> StepResult:
        u = self.units[action.unit_id]
        feature = self.features.pop(u.coord)
        self._yield_cache.pop(u.coord, None)
        city = min(
            (c for c in self.cities.values() if c.owner == self.PLAYER),
            key=lambda c: (distance(c.coord, u.coord), c.id),
        )
        city.production_progress += self._chop_gain
        self._spend_charge(u)
        return StepResult(
            ok=True,
            events=(
                f"builder {u.id} cleared {feature}: {city.name} +{self._chop_gain} production",
            ),
        )

    def _set_government(self, action: SetGovernment) -> StepResult:
        self.offered.clear()
        if action.government == self.government:
            return StepResult(ok=True, events=(f"kept {self.government}",))
        old = [p for p in self.policies if p]
        self.government = action.government
        kinds = GOVERNMENTS[action.government][0]
        self.policies = [None] * len(kinds)
        # Cards that still fit move to the first free slot that takes them.
        for p in old:
            for i, k in enumerate(kinds):
                if self.policies[i] is None and k in (POLICIES[p][0], "wildcard"):
                    self.policies[i] = p
                    break
        self._yield_cache.clear()
        return StepResult(ok=True, events=(f"changed government to {action.government}",))

    def _unit_at(self, c: Coord) -> _Unit | None:
        return next((u for u in self.units.values() if u.coord == c), None)

    def _city_at(self, c: Coord) -> _City | None:
        return next((x for x in self.cities.values() if x.coord == c), None)

    def _damage(self, attack: float, defend: float) -> int:
        """Civ-style damage: about 30 at equal strength, scaled by the difference."""
        return max(1, round(30 * math.exp((attack - defend) / 25) * self.rng.uniform(0.8, 1.2)))

    def _attack(self, att: _Unit, dfn: _Unit) -> list[str]:
        """Unit-on-unit fight. The winner moves in if the defender dies."""
        assert att.owner != dfn.owner, "units never fight their own side"
        a = UNIT_STRENGTH[att.type] * (0.5 + att.hp / (2 * MAX_HP))
        d: float = UNIT_STRENGTH[dfn.type] + (FORTIFY_BONUS if dfn.fortified else 0)
        d *= 0.5 + dfn.hp / (2 * MAX_HP)
        events: list[str] = []
        att.moves_left = 0
        att.fortified = False
        if UNIT_STRENGTH[dfn.type] == 0:
            self._remove(dfn)
            att.coord = dfn.coord
            return [f"{self._label(att)} captured {self._label(dfn)}"]
        dfn.hp -= self._damage(a, d)
        att.hp -= self._damage(d, a)
        if dfn.hp <= 0:
            self._remove(dfn)
            events.append(f"{self._label(att)} destroyed {self._label(dfn)}")
            if att.hp > 0:
                att.coord = dfn.coord
        else:
            events.append(f"{self._label(att)} attacked {self._label(dfn)} ({dfn.hp} hp left)")
        if att.hp <= 0:
            self._remove(att)
            events.append(f"{self._label(att)} died attacking")
        self._update_sight()
        return events

    def _city_strength(self, city: _City) -> float:
        garrison = self._unit_at(city.coord)
        bonus = UNIT_STRENGTH[garrison.type] / 2 if garrison and garrison.owner == city.owner else 0
        return CITY_STRENGTH + 2 * city.population + bonus

    def _city_strikes(self) -> list[str]:
        """Each player city hits one adjacent barbarian, as cities do in Civ."""
        events: list[str] = []
        for city in [c for c in self.cities.values() if c.owner == self.PLAYER]:
            near = [
                u
                for u in self.units.values()
                if u.owner == self.BARBARIANS and distance(u.coord, city.coord) == 1
            ]
            if not near:
                continue
            b = min(near, key=lambda u: (u.hp, u.id))
            b.hp -= self._damage(self._city_strength(city), UNIT_STRENGTH[b.type])
            if b.hp <= 0:
                self._remove(b)
                events.append(f"{city.name} destroyed {self._label(b)}")
            else:
                events.append(f"{city.name} struck {self._label(b)} ({b.hp} hp left)")
        return events

    def _attack_city(self, att: _Unit, city: _City) -> list[str]:
        strength = self._city_strength(city)
        city.hp -= self._damage(UNIT_STRENGTH[att.type], strength)
        att.hp -= self._damage(strength, UNIT_STRENGTH[att.type])
        events = [f"{self._label(att)} attacked {city.name}"]
        if city.hp <= 0:
            city.population = max(1, city.population - 1)
            city.production_progress /= 2
            city.hp = MAX_HP // 2
            events.append(f"{city.name} was pillaged and shrank to {city.population}")
        if att.hp <= 0:
            self._remove(att)
            events.append(f"{self._label(att)} died at {city.name}")
        return events

    def _label(self, u: _Unit) -> str:
        who = {self.PLAYER: "", self.RIVAL: "Carthaginian ", self.BARBARIANS: "barbarian "}
        return f"{who.get(u.owner, 'rival ')}{u.type} {u.id}"

    def _barbarian_spot(self) -> Coord | None:
        """A free land tile 4 to 5 from the nearest player city, chosen with the game rng."""
        mine = [c for c in self.cities.values() if c.owner == self.PLAYER]
        if not mine:
            return None
        occupied = {u.coord for u in self.units.values()}
        spots = [
            c
            for c, t in self.terrain.items()
            if t not in IMPASSABLE
            and c not in occupied
            and self._city_at(c) is None
            and 4 <= min(distance(c, x.coord) for x in mine) <= 5
        ]
        return self.rng.choice(sorted(spots, key=lambda c: (c.q, c.r))) if spots else None

    def _barbarian_phase(self) -> list[str]:
        events = self._city_strikes()
        mine = [c for c in self.cities.values() if c.owner == self.PLAYER]
        first, every, most = WAVES.get(self.scenario, DEFAULT_WAVES)
        if (
            mine
            and sum(u.owner == self.BARBARIANS for u in self.units.values()) < most
            and self.turn >= first
            and (self.turn - first) % every == 0
        ):
            spot = self._barbarian_spot()
            if spot is not None:
                b = self._new_unit("warrior", spot, owner=self.BARBARIANS)
                events.append(f"barbarians appeared ({self._label(b)})")
        targets = [u.coord for u in self.units.values() if u.owner == self.PLAYER]
        targets += [c.coord for c in mine]
        for b in [u for u in self.units.values() if u.owner == self.BARBARIANS]:
            if not targets:
                break
            goal = min(targets, key=lambda t: (distance(b.coord, t), t.q, t.r))
            if distance(b.coord, goal) == 1:
                # A city shelters whatever stands in it, so a city tile is fought as a city.
                city = self._city_at(goal)
                unit = self._unit_at(goal)
                if city is not None:
                    events += self._attack_city(b, city)
                elif unit is not None and unit.owner != b.owner:
                    # Targets were taken at the start of the phase: another barbarian may have
                    # taken this tile since, and barbarians never fight each other.
                    events += self._attack(b, unit)
                continue
            occupied = {u.coord for u in self.units.values()}
            steps = [
                n
                for n in neighbors(b.coord)
                if n in self.terrain
                and self.terrain[n] not in IMPASSABLE
                and n not in occupied
                and self._city_at(n) is None
            ]
            if steps:
                b.coord = min(steps, key=lambda n: (distance(n, goal), n.q, n.r))
        return events

    def _rival_phase(self) -> list[str]:
        every = RIVAL_EXPANSION.get(self.scenario, RIVAL_EXPANDS_EVERY)
        if self.turn % every != 0:
            return []
        events: list[str] = []
        for rid in self.rivals:
            home = next(c for c in self.cities.values() if c.owner == rid and c.is_capital)
            spots = [
                c
                for c in within(home.coord, 4)
                if c in self.terrain and self._can_found(c) and self._unit_at(c) is None
            ]
            if not spots:
                continue
            spot = self.rng.choice(sorted(spots, key=lambda c: (c.q, c.r)))
            civ = self._civ(rid)
            self._new_city(rid, spot, name=f"{civ} {self.turn // every + 1}")
            self.rival_scores[rid] += 5
            if rid in self.met:
                events.append(f"{civ} founded a new city")
        return events

    def _command(self, action: UnitCommand) -> StepResult:
        u = self.units[action.unit_id]
        if action.command == "skip":
            u.skipped = True
            return StepResult(ok=True, events=(f"{u.type} {u.id} skips",))
        if action.command == "fortify":
            u.fortified = True
            return StepResult(ok=True, events=(f"{u.type} {u.id} fortified",))
        # found_city
        city = self._new_city(self.PLAYER, u.coord)
        del self.units[u.id]
        self._update_sight()
        return StepResult(ok=True, events=(f"founded {city.name}",))

    def _end_turn(self) -> StepResult:
        events: list[str] = []
        science = culture = gold = 0.0
        for city in [c for c in self.cities.values() if c.owner == self.PLAYER]:
            y = self._city_yields(city)
            science, culture, gold = science + y.science, culture + y.culture, gold + y.gold
            # Growth
            city.food_stored += y.food - 2 * city.population
            threshold = (15 + 8 * (city.population - 1)) * self.setup.pace
            if city.food_stored >= threshold:
                city.population += 1
                city.food_stored -= threshold
                events.append(f"{city.name} grew to {city.population}")
            elif city.food_stored < 0:
                city.food_stored = 0.0
            # Production
            if city.production:
                city.production_progress += y.production * self._prod_mult(city.production)
                cost = self._cost(city.production)
                if city.production_progress >= cost:
                    events.append(self._complete(city))
                    city.production_progress -= cost
        self.gold += gold
        if done := self.tech.add(science):
            events.append(f"discovered {done}")
        if done := self.civics.add(culture):
            events.append(f"adopted {done}")
            for g, (_, civic) in GOVERNMENTS.items():
                if civic == done:
                    self.offered.add(g)
                    events.append(f"{g} is available")
        # The rival grows on a fixed schedule so contact scores move.
        if self.turn % 2 == 0:
            for rid in self.rivals:
                self.rival_scores[rid] += 1
        events += self._barbarian_phase()
        events += self._rival_phase()
        for u in self.units.values():
            if u.route_left > 0:
                u.route_left -= 1
                if u.route_left == 0 and u.owner == self.PLAYER:
                    events.append(f"trader {u.id}'s trade route ended; it is free again")
            if u.fortified or u.moves_left == UNIT_MOVES[u.type]:
                u.hp = min(MAX_HP, u.hp + HEAL_PER_TURN)
            u.moves_left = 0 if u.route_left > 0 else UNIT_MOVES[u.type]
            u.skipped = False
        for city in self.cities.values():
            city.hp = min(MAX_HP, city.hp + HEAL_PER_TURN)
        self._bought.clear()
        self.turn += 1
        self._update_sight()
        over = self._done()
        if over:
            events.append("game over")
        return StepResult(ok=True, events=tuple(events), turn_ended=True, done=over)

    def _complete(self, city: _City) -> str:
        item = city.production
        assert item is not None
        if item in BUILDINGS:
            city.buildings.add(item)
            city.production = None
            return f"{city.name} built {item}"
        if item in DISTRICTS:
            return self._place_district(city)
        spot = self._spawn_spot(city)
        if spot is None:
            # Keep the progress so the unit appears once a tile frees up.
            city.production_progress += self._cost(item)
            return f"{city.name} finished {item} but had no room; it waits"
        if item == "settler":  # paid when the settler appears, so waiting for room is free
            city.population = max(1, city.population - 1)
        self._new_unit(item, spot)
        # Like Civ VI, the city asks for new orders after every item.
        city.production = None
        return f"{city.name} trained {item}"

    def _done(self) -> bool:
        tree_done = self.setup.tree_ends_game and len(self.tech.completed) == len(TECHS)
        return self.turn > self.max_turns or tree_done

    def _require(self) -> None:
        if not self._initialized:
            raise RuntimeError("call reset() first")
