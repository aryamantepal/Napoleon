"""A fixed-rule player for a wide game: many cities, builders on every city, policy cards.

It picks a victory goal (science by default) and leans research, civics and buildings
toward it. The rest is the same in every game: settle about six cities early, keep one or
two builders per city improving the best open tiles (and chopping features when a city is
building something big), fill every policy slot, keep a few warriors for barbarians, and keep
every trade route slot filled: build traders until the routes are full and send each idle
trader to the farthest of its own cities. Spare gold buys what production would otherwise
take turns to build (see ``_purchase``).
"""

from __future__ import annotations

import copy
from collections.abc import Collection

from napoleon.agents.base import Decision
from napoleon.hexgrid import distance, neighbors
from napoleon.schema import (
    Action,
    Coord,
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
    Tile,
    Unit,
    UnitCommand,
)
from napoleon.sites import GOOD_SITE, can_settle, land_steps, site_value, terrain_map

REACH = 4  # how far a settler on poor land will walk to a good site
PATIENCE = 4  # turns a settler looks for good land before it settles wherever it stands
# A refusal names a city we can't see within 3 tiles of the spot; keep this far from it.
REFUSED_RADIUS = 4
SPACING = 4  # Civ VI refuses a city within 3 tiles of another, so sites keep 4 apart
BUILDERS_PER_CITY = 1.5
WARRIORS_PER_TWO_CITIES = 1  # one guard per two cities, and at least one
RETRY_JOBS_AFTER = 8  # turns before a builder tries a tile where it found nothing to do
BIG_ITEM_COST = 50  # a city building something this dear is worth chopping for
CHOPPABLE = {"woods", "forest", "rainforest", "jungle", "marsh"}
FLAT = {"grassland", "grass", "plains", "tundra"}

# Gold stays in the bank as a cushion: RESERVE_BASE plus RESERVE_PER_CITY for each city. Only
# gold above it is spent, so an upkeep dip or a sudden need never finds the treasury empty.
RESERVE_BASE = 50
RESERVE_PER_CITY = 10

# Per victory goal: what to research and develop first, and what to build in cities.
GOALS: dict[str, dict[str, tuple[str, ...]]] = {
    "science": {
        "tech": (
            "pottery",
            "mining",
            "writing",
            "masonry",
            "currency",
            "irrigation",
            "bronze_working",
            "mathematics",
            "astronomy",
            "construction",
            "education",
            "engineering",
        ),
        "civic": ("code_of_laws", "craftsmanship", "early_empire", "political_philosophy"),
        "districts": ("campus", "commercial_hub"),
        "buildings": ("library", "market", "granary", "monument"),
    },
    "culture": {
        "tech": ("pottery", "mining", "writing", "currency", "masonry", "bronze_working"),
        "civic": ("code_of_laws", "early_empire", "craftsmanship", "political_philosophy"),
        "districts": ("commercial_hub", "campus"),
        "buildings": ("monument", "market", "library", "granary"),
    },
}
# What a district likes to sit beside (fake and civ6 names): terrain, feature or improvement.
# Campus: mountains and jungle, as in Civ VI. Commercial hub: water and farmland.
DISTRICT_LIKES: dict[str, frozenset[str]] = {
    "campus": frozenset({"mountains", "mountain", "rainforest", "jungle", "woods", "forest"}),
    "commercial_hub": frozenset({"ocean", "coast", "lake", "farm", "plantation"}),
    "industrial_zone": frozenset({"hills", "mine", "quarry"}),
}
# Buildings that need a district, so they follow it in the build order.
DISTRICT_BUILDINGS = {"campus": "library", "commercial_hub": "market"}
GOVERNMENT_RANK = ("classical_republic", "oligarchy", "monarchy", "chiefdom")
# Policy value while expanding, and once the cities are founded. Higher goes in first.
EXPANDING = {
    "colonization": 10,
    "urban_planning": 7,
    "discipline": 4,
    "tax_collection": 3,
    "literacy": 5,
    "diplomatic_service": 2,
}
SETTLED = {
    "literacy": 10,
    "urban_planning": 8,
    "tax_collection": 6,
    "diplomatic_service": 5,
    "discipline": 3,
    "colonization": 2,
}
# Improvement worth, best first; a resource improvement beats a plain mine or farm.
IMPROVEMENT_VALUE = {
    "plantation": 4,
    "quarry": 4,
    "camp": 4,
    "mine": 3.5,
    "pasture": 3.5,
    "farm": 3,
}


# Production items that are units (fake and civ6 names); everything else is a building.
UNIT_ITEMS = {
    "settler",
    "builder",
    "trader",
    "warrior",
    "scout",
    "slinger",
    "archer",
    "spearman",
    "horseman",
    "heavy_chariot",
    "galley",
    "quadrireme",
    "battering_ram",
    "siege_tower",
    "catapult",
    "swordsman",
    "aztec_eagle_warrior",
}
CIVILIAN_TYPES = {"settler", "builder", "trader", "missionary", "apostle", "inquisitor"}
UNKNOWN_OWNER = -1  # civ6: a foreign civ's unit seen without its owner (at peace unless at war)


def hostile(unit: Unit, me: int) -> bool:
    """A unit to fear: foreign, armed, and a barbarian or a known enemy owner.

    Civ6 snapshots give other civs' units owner -1; greedy never declares war, so those
    (scouts, galleys, missionaries) are neighbours, not threats. Fake-game foreign units
    all have real owners and stay hostile.
    """
    return unit.owner not in (me, UNKNOWN_OWNER) and unit.type not in CIVILIAN_TYPES


class GreedyAgent:
    name = "greedy"

    def __init__(self, max_cities: int = 6, goal: str = "science") -> None:
        if goal not in GOALS:
            raise ValueError(f"unknown goal {goal!r}; choose from {sorted(GOALS)}")
        self.max_cities = max_cities
        self.goal = goal
        self._seen: dict[int, int] = {}  # settler id -> first turn seen
        self._idle: dict[Coord, int] = {}  # tile -> turn a builder found nothing to do there
        self._tried: set[tuple[int, Coord]] = set()  # (settler, tile) where found_city was sent
        self._sent: set[tuple] = set()  # (turn, unit, from, to) of moves already sent
        self._held: set[tuple[int, int]] = set()  # (turn, unit) told to wait after a stuck move
        self._turn = 0
        self._refused: set[Coord] = set()  # tiles where found_city was refused as too close
        self._failed: set[tuple] = set()  # (turn, action) the game refused this turn

    def reset(self, seed: int) -> None:
        self._seen = {}
        self._idle = {}
        self._tried = set()
        self._sent = set()
        self._held = set()
        self._turn = 0
        self._refused = set()
        self._failed = set()

    def fork(self) -> GreedyAgent:
        """A copy to ask "what would you do?" without touching this agent's memory."""
        twin = copy.copy(self)
        for name, value in vars(self).items():
            if isinstance(value, set | dict):
                setattr(twin, name, value.copy())  # the members are immutable
        return twin

    def act(self, snap: Snapshot) -> Decision:
        if snap.turn < self._turn:  # a new game without reset()
            self._sent, self._held, self._refused = set(), set(), set()
        self._turn = snap.turn
        failed = {a for t, a in self._failed if t == snap.turn}
        if failed:  # don't ask again for what the game refused this turn
            # A refused policy means the policy screen is closed this turn: try no other.
            no_policy = any(isinstance(a, SetPolicy) for a in failed)
            legal = tuple(
                a
                for a in snap.legal_actions
                if a not in failed and not (no_policy and isinstance(a, SetPolicy))
            )
            snap = snap.model_copy(update={"legal_actions": legal})
        decision = self._choose(snap)
        a = decision.action
        if isinstance(a, MoveUnit):
            unit = next((u for u in snap.units if u.id == a.unit_id), None)
            key = (snap.turn, a.unit_id, unit.coord if unit else None, a.to)
            skip = UnitCommand(unit_id=a.unit_id, command="skip")
            held = (snap.turn, a.unit_id)
            if key in self._sent and held not in self._held and skip in snap.legal_actions:
                # The same move from the same tile this turn: it went nowhere last time.
                self._held.add(held)
                return Decision(skip, f"unit {a.unit_id} could not get through; waits a turn")
            self._sent.add(key)
        return decision

    def observe_result(self, decision: Decision, result: StepResult, nxt: Snapshot) -> None:
        """Remember refused actions for the turn, and tiles too close to a city we can't see."""
        a = decision.action
        if not result.ok and not isinstance(a, EndTurn):
            self._failed.add((nxt.turn, a))
        if (
            isinstance(a, UnitCommand)
            and a.command == "found_city"
            and not result.ok
            and "Too close" in (result.error or "")
        ):
            unit = next((u for u in nxt.units if u.id == a.unit_id), None)
            if unit is not None:
                self._refused.add(unit.coord)

    def _choose(self, snap: Snapshot) -> Decision:
        legal = set(snap.legal_actions)
        mine = [u for u in snap.units if u.owner == snap.player.id]
        enemies = {u.coord for u in snap.units if hostile(u, snap.player.id)}

        threats = [e for e in enemies if any(distance(e, c.coord) <= 4 for c in snap.cities)]
        for u in mine:
            if u.type != "warrior" or u.hp < 50:
                continue
            moves = [a for a in snap.legal_actions if isinstance(a, MoveUnit) and a.unit_id == u.id]
            for a in moves:
                if a.to in enemies:
                    return Decision(a, f"warrior {u.id} attacks an adjacent enemy")
            if threats and moves:
                target = min(threats, key=lambda e: distance(u.coord, e))
                best = min(moves, key=lambda a: distance(a.to, target))
                if distance(best.to, target) < distance(u.coord, target):
                    return Decision(best, f"warrior {u.id} closes on a threat near our cities")

        terrain = terrain_map(snap)
        for u in mine:
            found = UnitCommand(unit_id=u.id, command="found_city")
            # A settler still standing where it was told to found was refused: don't repeat.
            if (u.id, u.coord) in self._tried:
                continue
            if found in legal and self._settle_here(snap, terrain, u):
                self._tried.add((u.id, u.coord))
                return Decision(found, f"settler {u.id} can found a city here")

        for u in mine:
            if u.type == "settler" and u.moves_left > 0:
                moves = [
                    a
                    for a in snap.legal_actions
                    if isinstance(a, MoveUnit) and a.unit_id == u.id and a.to not in enemies
                ]
                if not moves:
                    continue
                site = self._site(snap, u.coord)
                if site is not None:
                    step = self._first_step(snap, u.coord, site, enemies)
                    if step is not None:
                        hop = next((a for a in moves if a.to == step), None)
                        if hop is not None:
                            return Decision(hop, f"settler {u.id} heads for a city site at {site}")
                    best = min(moves, key=lambda a: (distance(a.to, site), a.to.q, a.to.r))
                    if distance(best.to, site) < distance(u.coord, site):
                        return Decision(best, f"settler {u.id} heads for a city site at {site}")
                else:
                    best = max(moves, key=lambda a: self._room(snap, a))
                    return Decision(best, f"settler {u.id} moves away from existing cities")

        # Pending government and policy choices come before builders: they change what is worth
        # building and cost nothing.
        decision = self._government(snap, legal) or self._policies(snap, legal)
        if decision:
            return decision

        decision = self._traders(snap, mine)
        if decision:
            return decision

        decision = self._purchase(snap, legal)
        if decision:
            return decision

        waiting = {b.ref_id for b in snap.blockers if b.kind == "unit_needs_orders"}
        claimed: set[Coord] = set()
        for u in sorted((u for u in mine if u.type == "builder"), key=lambda u: u.id):
            if u.id in waiting:
                decision = self._builder(snap, legal, u, enemies, claimed)
                if decision:
                    return decision

        for b in snap.blockers:
            if b.kind == "unit_needs_orders":
                fortify = UnitCommand(unit_id=b.ref_id, command="fortify")
                if fortify in legal:
                    return Decision(fortify, f"unit {b.ref_id} guards")
                return Decision(UnitCommand(unit_id=b.ref_id, command="skip"), "nothing to do")
            if b.kind == "city_needs_production":
                assert b.ref_id is not None  # a missing city id would already fail in _production
                return Decision(self._production(snap, b.ref_id, legal), "keep the city busy")
            if b.kind == "research_needed":
                tech = self._pick(snap.tech.available, GOALS[self.goal]["tech"])
                return Decision(SetResearch(tech=tech), f"next tech toward {self.goal}")
            if b.kind == "civic_needed":
                civic = self._pick(snap.civics.available, GOALS[self.goal]["civic"])
                return Decision(SetCivic(civic=civic), f"next civic toward {self.goal}")

        decision = self._upgrade_policy(snap, legal)
        if decision:
            return decision
        return Decision(EndTurn(), "nothing left this turn")

    @staticmethod
    def _pick(available: tuple[str, ...], order: tuple[str, ...]) -> str:
        return min(available, key=lambda n: order.index(n) if n in order else len(order))

    # Settling ------------------------------------------------------------------------

    def _settle_here(self, snap: Snapshot, terrain: dict[Coord, str], u: Unit) -> bool:
        """Settle on good land, when out of patience, or when no good site is in reach."""
        if any(distance(u.coord, c.coord) < SPACING for c in snap.cities):
            return False
        waited = snap.turn - self._seen.setdefault(u.id, snap.turn)
        if site_value(terrain, u.coord) >= GOOD_SITE or waited >= PATIENCE:
            return True
        good = self._good_site(snap, u.coord)
        return good is None or distance(u.coord, good) > REACH

    def _site(self, snap: Snapshot, start: Coord) -> Coord | None:
        """The nearest good city site in reach, else the nearest site of any quality."""
        good = self._good_site(snap, start)
        if good is not None and distance(start, good) <= REACH:
            return good
        return self._any_site(snap, start)

    def _good_site(self, snap: Snapshot, start: Coord) -> Coord | None:
        terrain = terrain_map(snap)
        sites = [c for c in self._sites(snap) if site_value(terrain, c) >= GOOD_SITE]
        return self._nearest(snap, start, sites)

    def _any_site(self, snap: Snapshot, start: Coord) -> Coord | None:
        return self._nearest(snap, start, self._sites(snap))

    @staticmethod
    def _nearest(snap: Snapshot, start: Coord, sites: list[Coord]) -> Coord | None:
        """The site fewest steps away over known land; straight-line nearest if none is."""
        if not sites:
            return None
        walk = land_steps(snap, start)
        reachable = [c for c in sites if c in walk]
        if reachable:
            return min(reachable, key=lambda c: (walk[c], c.q, c.r))
        return min(sites, key=lambda c: (distance(start, c), c.q, c.r))

    @staticmethod
    def _first_step(
        snap: Snapshot, start: Coord, goal: Coord, avoid: Collection[Coord]
    ) -> Coord | None:
        """The neighbour of ``start`` on a shortest land path to ``goal``, if there is one."""
        back = land_steps(snap, goal, avoid=avoid)
        if start not in back:
            return None
        nexts = [n for n in neighbors(start) if n in back and back[n] < back[start]]
        return min(nexts, key=lambda n: (back[n], n.q, n.r)) if nexts else None

    def _sites(self, snap: Snapshot) -> list[Coord]:
        """Known tiles where a city could go, clear of everyone's land."""
        foreign = [t.coord for t in snap.tiles if t.owner not in (None, snap.player.id)]
        sites = [
            t.coord
            for t in snap.tiles
            if can_settle(t.terrain)
            and t.owner is None
            and all(distance(t.coord, c.coord) >= SPACING for c in snap.cities)
            and all(distance(t.coord, r) > REFUSED_RADIUS for r in self._refused)
            and all(distance(t.coord, f) >= 4 for f in foreign)
        ]
        return sites

    def _room(self, snap: Snapshot, move: MoveUnit) -> int:
        if not snap.cities:
            return 0
        return min(distance(move.to, c.coord) for c in snap.cities)

    # Builders ------------------------------------------------------------------------

    def _builder(
        self, snap: Snapshot, legal: set[Action], u: Unit, enemies: set[Coord], claimed: set[Coord]
    ) -> Decision | None:
        """Improve this tile, chop it for a city's big build, or walk to the next job."""
        here = next((t for t in snap.tiles if t.coord == u.coord), None)
        options = [a for a in snap.legal_actions if getattr(a, "unit_id", None) == u.id]
        improve = [a for a in options if isinstance(a, ImproveTile)]
        if improve:
            best = max(improve, key=lambda a: IMPROVEMENT_VALUE.get(a.improvement, 1))
            return Decision(best, f"builder {u.id} builds a {best.improvement} here")
        chop = RemoveFeature(unit_id=u.id)
        if chop in legal and self._chop_wanted(snap, u.coord):
            feature = here.feature if here else "feature"
            return Decision(chop, f"builder {u.id} clears {feature} for the city's big build")
        if here is not None and self._job_value(snap, here) > 0:
            self._idle[u.coord] = snap.turn  # a job here that the rules do not allow yet
        moves = [a for a in options if isinstance(a, MoveUnit) and a.to not in enemies]
        near_enemy = any(distance(u.coord, e) <= 2 for e in enemies)
        if near_enemy and moves and snap.cities:
            home = min((c.coord for c in snap.cities), key=lambda c: distance(c, u.coord))
            step = min(moves, key=lambda a: (distance(a.to, home), a.to.q, a.to.r))
            if distance(step.to, home) < distance(u.coord, home):
                return Decision(step, f"builder {u.id} retreats from an enemy")
        target = self._job(snap, u.coord, claimed)
        # Don't walk back into reach of the enemy it just fled, or it shuttles every turn.
        safe = [a for a in moves if all(distance(a.to, e) > 2 for e in enemies)]
        if target is not None and safe:
            claimed.add(target)
            step = min(safe, key=lambda a: (distance(a.to, target), a.to.q, a.to.r))
            if distance(step.to, target) < distance(u.coord, target):
                return Decision(step, f"builder {u.id} heads for a job at {target}")
        return None  # nothing to build: the unit gets a skip like any idle unit

    def _chop_wanted(self, snap: Snapshot, at: Coord) -> bool:
        """Chop when the nearest city is partway through something dear."""
        if not snap.cities:
            return False
        city = min(snap.cities, key=lambda c: (distance(c.coord, at), c.id))
        cost = city.production_cost or 0
        return cost >= BIG_ITEM_COST and city.production_progress < cost

    def _job_value(self, snap: Snapshot, tile: Tile) -> float:
        """How worth a builder's visit an owned, unimproved tile is, from what the snapshot
        shows. It is a guess: the legal actions say what the rules allow on arrival."""
        if tile.owner != snap.player.id or tile.improvement or not can_settle(tile.terrain):
            return 0.0
        if any(c.coord == tile.coord for c in snap.cities):
            return 0.0
        if tile.resource:
            return 4.0 if tile.feature is None or tile.feature not in CHOPPABLE else 3.0
        if tile.feature:
            if tile.feature in CHOPPABLE and self._chop_wanted(snap, tile.coord):
                return 2.0
            return 0.0
        if tile.terrain.endswith("hills"):
            return 3.5
        return 3.0 if tile.terrain in FLAT else 0.0

    def _job(self, snap: Snapshot, start: Coord, claimed: set) -> Coord | None:
        """The best open tile near our cities, preferring valuable ones that are close."""
        cities = [c.coord for c in snap.cities]
        best: tuple[float, Coord] | None = None
        for t in snap.tiles:
            if t.coord in claimed or snap.turn - self._idle.get(t.coord, -99) < RETRY_JOBS_AFTER:
                continue
            value = self._job_value(snap, t)
            if value <= 0 or min((distance(t.coord, c) for c in cities), default=9) > 3:
                continue
            score = value - 0.6 * distance(start, t.coord)
            if best is None or (score, -t.coord.q, -t.coord.r) > (best[0], -best[1].q, -best[1].r):
                best = (score, t.coord)
        return best[1] if best else None

    # Trade routes --------------------------------------------------------------------

    def _traders(self, snap: Snapshot, mine: list) -> Decision | None:
        """Start a route with every idle trader; walk one that is not at a city to the nearest."""
        if snap.trade.used >= snap.trade.capacity:
            return None
        idle = sorted(
            (u for u in mine if u.type == "trader" and not u.on_route), key=lambda u: u.id
        )
        for u in idle:
            coords = {c.id: c.coord for c in snap.cities}
            # Own cities only: foreign and city-state targets carry ids greedy can't place.
            routes = [
                a
                for a in snap.legal_actions
                if isinstance(a, MakeTradeRoute)
                and a.unit_id == u.id
                and a.target_city_id in coords
            ]
            if routes:

                def reach(
                    a: MakeTradeRoute, u: Unit = u, coords: dict[int, Coord] = coords
                ) -> tuple[int, int]:
                    return distance(u.coord, coords[a.target_city_id]), a.target_city_id

                best = max(routes, key=reach)
                return Decision(best, f"trader {u.id} opens a route to city {best.target_city_id}")
            moves = [a for a in snap.legal_actions if isinstance(a, MoveUnit) and a.unit_id == u.id]
            if moves and snap.cities:
                home = min((c.coord for c in snap.cities), key=lambda c: distance(c, u.coord))
                step = min(moves, key=lambda a: (distance(a.to, home), a.to.q, a.to.r))
                if distance(step.to, home) < distance(u.coord, home):
                    return Decision(step, f"trader {u.id} walks to a city to start a route")
        return None

    def _wants_trader(self, snap: Snapshot, city_id: int) -> bool:
        """Routes are not full yet: fewer traders (built or in the works) than route slots."""
        if len(snap.cities) < 2:
            return False
        traders = sum(1 for u in snap.units if u.owner == snap.player.id and u.type == "trader")
        building = sum(1 for c in snap.cities if c.production == "trader" and c.id != city_id)
        return traders + building < snap.trade.capacity

    # Gold ----------------------------------------------------------------------------

    def _purchase(self, snap: Snapshot, legal: set) -> Decision | None:
        """Spend gold above the reserve. Settlers first while expanding, then builders when
        they are short, then a trader while routes are not full, then the goal's buildings."""
        reserve = RESERVE_BASE + RESERVE_PER_CITY * len(snap.cities)
        spare = snap.player.gold - reserve
        if spare <= 0:
            return None
        mine = [u for u in snap.units if u.owner == snap.player.id]
        builders = sum(1 for u in mine if u.type == "builder")
        short_builders = builders < min(
            BUILDERS_PER_CITY * len(snap.cities), self._jobs_left(snap) + 1
        )
        expanding = self._expanding(snap)
        for item, wanted in (
            ("settler", expanding),
            ("builder", short_builders),
            ("trader", True),
            *((b, True) for b in GOALS[self.goal]["buildings"]),
        ):
            if not wanted:
                continue
            for city in sorted(snap.cities, key=lambda c: c.id):
                if item == "settler" and city.population < 2:
                    continue
                if item == "trader" and not self._wants_trader(snap, city.id):
                    continue
                cost = city.purchase_costs.get(item)
                buy = Purchase(city_id=city.id, item=item)
                if cost is not None and cost <= spare and buy in legal:
                    return Decision(buy, f"buy {item} in {city.name} for {cost} gold")
        return None

    # Government and policies ---------------------------------------------------------

    def _government(self, snap: Snapshot, legal: set) -> Decision | None:
        """Answer a government-change blocker: take the best government on offer."""
        keep = SetGovernment(government=snap.government.current or "")
        if keep not in legal:
            return None
        options = [a for a in snap.legal_actions if isinstance(a, SetGovernment)]
        best = min(options, key=lambda a: self._gov_rank(a.government))
        return Decision(best, f"take {best.government}: the best government on offer")

    @staticmethod
    def _gov_rank(name: str) -> int:
        return GOVERNMENT_RANK.index(name) if name in GOVERNMENT_RANK else len(GOVERNMENT_RANK)

    def _expanding(self, snap: Snapshot) -> bool:
        settlers = sum(1 for u in snap.units if u.owner == snap.player.id and u.type == "settler")
        return len(snap.cities) + settlers < self.max_cities and bool(self._sites(snap))

    def _value(self, snap: Snapshot, policy: str) -> int:
        return (EXPANDING if self._expanding(snap) else SETTLED).get(policy, 1)

    def _policies(self, snap: Snapshot, legal: set) -> Decision | None:
        """Fill an empty slot with the policy worth most right now."""
        empty = {s.index for s in snap.government.slots if s.policy is None}
        fills = [a for a in snap.legal_actions if isinstance(a, SetPolicy) and a.slot in empty]
        if not fills:
            return None
        best = max(fills, key=lambda a: (self._value(snap, a.policy), -a.slot))
        mode = "expansion" if self._expanding(snap) else "science and economy"
        return Decision(best, f"slot {best.slot} gets {best.policy} for {mode}")

    def _upgrade_policy(self, snap: Snapshot, legal: set) -> Decision | None:
        """Swap in a better card once one is unlocked, like literacy once the cities are founded."""
        held = {s.index: s.policy for s in snap.government.slots}
        best = None
        for a in snap.legal_actions:
            if not isinstance(a, SetPolicy):
                continue
            current = held.get(a.slot)
            if current is None:
                continue
            gain = self._value(snap, a.policy) - self._value(snap, current)
            if gain > 0 and (best is None or gain > best[0]):
                best = (gain, a)
        if best is None:
            return None
        a = best[1]
        return Decision(a, f"swap {held[a.slot]} for {a.policy}: worth more now")

    # Production ----------------------------------------------------------------------

    def _jobs_left(self, snap: Snapshot) -> int:
        return sum(
            1
            for t in snap.tiles
            if self._job_value(snap, t) >= 3
            and snap.turn - self._idle.get(t.coord, -99) >= RETRY_JOBS_AFTER
        )

    def _build_order(self) -> list[str]:
        """The goal's districts, each followed by its building, then the other buildings."""
        goal = GOALS[self.goal]
        order: list[str] = []
        for district in goal["districts"]:
            order.append(district)
            if district in DISTRICT_BUILDINGS:
                order.append(DISTRICT_BUILDINGS[district])
        return order + [b for b in goal["buildings"] if b not in order]

    def _district(self, snap: Snapshot, city_id: int, district: str) -> SetProduction | None:
        """Start ``district`` on the offered tile that sits beside the most it likes."""
        tiles = {t.coord: t for t in snap.tiles}
        options = [
            a
            for a in snap.legal_actions
            if isinstance(a, SetProduction)
            and a.city_id == city_id
            and a.item == district
            and a.at is not None
        ]
        if not options:
            return None
        likes = DISTRICT_LIKES.get(district, frozenset())

        def rank(a: SetProduction) -> tuple[int, int, int]:
            at = a.at
            assert at is not None  # options hold only placements
            adjacency = sum(
                1
                for n in neighbors(at)
                if n in tiles and likes & {tiles[n].terrain, tiles[n].feature, tiles[n].improvement}
            )
            return adjacency, -at.q, -at.r

        return max(options, key=rank)

    def _production(self, snap: Snapshot, city_id: int, legal: set[Action]) -> SetProduction:
        city = next(c for c in snap.cities if c.id == city_id)
        mine = [u for u in snap.units if u.owner == snap.player.id]
        warriors = sum(1 for u in mine if u.type == "warrior")
        builders = sum(1 for u in mine if u.type == "builder")
        guards = max(1, len(snap.cities) * WARRIORS_PER_TWO_CITIES // 2)
        wanted = []
        if warriors < guards:
            wanted.append("warrior")
        if self._expanding(snap) and city.population >= 2:
            wanted.append("settler")
        if self._wants_trader(snap, city_id):
            wanted.append("trader")
        if builders < min(BUILDERS_PER_CITY * len(snap.cities), self._jobs_left(snap) + 1):
            wanted.append("builder")
        wanted += self._build_order()
        # Then any other building or wonder before more units: an idle city that keeps
        # turning out builders ends up with more builders than jobs.
        wanted += sorted(
            a.item
            for a in snap.legal_actions
            if isinstance(a, SetProduction) and a.city_id == city_id and a.item not in UNIT_ITEMS
        )
        wanted += ["builder", "warrior"]
        for item in wanted:
            if item in DISTRICT_LIKES:
                placed = self._district(snap, city_id, item)
                if placed is not None:
                    return placed
                continue
            action = SetProduction(city_id=city_id, item=item)
            if action in legal:
                return action
        return next(
            a for a in snap.legal_actions if isinstance(a, SetProduction) and a.city_id == city_id
        )
