"""A small stand-in for civ6-mcp, for tests and dry runs without the game.

``ScriptedSource`` returns objects with the same fields as civ6-mcp's dataclasses
(``GameOverview``, ``UnitInfo``, ``CityInfo``, ``TileInfo``, ``TechCivicStatus``,
``ProductionOption``) and answers actions with civ6-mcp-style result text. It plays a
tiny, rule-light opening: units move, settlers found cities, research and production
get set, buildings, improvements and policies add city yields, and turns end. It is not a
game; it exercises the translation and the action mapping end to end.
"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace as NS

from napoleon.civ6.coords import offset_to_axial
from napoleon.hexgrid import distance

PLAYER = 0
START = (10, 10)
MAP_W, MAP_H = 24, 20

TECHS = [("Pottery", "TECHNOLOGY_POTTERY", 25), ("Mining", "TECHNOLOGY_MINING", 25)]
CIVICS = [("Code of Laws", "CIVIC_CODE_OF_LAWS", 20)]
PRODUCTION = [
    ("UNIT", "UNIT_WARRIOR", 40),
    ("UNIT", "UNIT_SETTLER", 80),
    ("UNIT", "UNIT_BUILDER", 50),
    ("BUILDING", "BUILDING_MONUMENT", 60),
    ("DISTRICT", "DISTRICT_CAMPUS", 54),
]


# Policies by slot type; the government changes at GOVERNMENT_TURN.
POLICIES = [
    ("POLICY_DISCIPLINE", "Discipline", "SLOT_MILITARY"),
    ("POLICY_URBAN_PLANNING", "Urban Planning", "SLOT_ECONOMIC"),
    ("POLICY_GOD_KING", "God King", "SLOT_ECONOMIC"),
]
GOVERNMENTS = {
    "GOVERNMENT_CHIEFDOM": ("Chiefdom", ["SLOT_ECONOMIC", "SLOT_MILITARY"]),
    "GOVERNMENT_OLIGARCHY": ("Oligarchy", ["SLOT_ECONOMIC", "SLOT_ECONOMIC", "SLOT_MILITARY"]),
}
GOVERNMENT_TURN = 6
BUILDER_CHARGES = 3
PURCHASE_FACTOR = 2  # gold price of an item, per point of production cost
START_GOLD = 10.0
TRADE_CAPACITY = 1  # route slots the scripted player has
TRADE_TURNS = 10  # turns a route runs before its trader is free again
SIGHT = 2  # tiles a unit or a city sees, one more from a hill (with ``fog=True``)

# What a city gains, per building, improvement on its land, or slotted policy.
BUILDING_YIELDS = {"BUILDING_MONUMENT": ("culture", 2.0)}
IMPROVEMENT_YIELDS = {"IMPROVEMENT_FARM": ("food", 1.0), "IMPROVEMENT_MINE": ("production", 1.0)}
POLICY_YIELDS = {"POLICY_URBAN_PLANNING": ("production", 1.0)}


def _feature(x: int, y: int) -> str | None:
    """Forests on some flat land, never on the start tile."""
    if (x, y) == START:
        return None
    flat = _terrain(x, y) in ("TERRAIN_GRASS", "TERRAIN_PLAINS")
    return "FEATURE_FOREST" if flat and (x * 5 + y * 2) % 9 == 0 else None


def _terrain(x: int, y: int) -> str:
    if x in (0, MAP_W - 1) or y in (0, MAP_H - 1):
        return "TERRAIN_OCEAN"
    if (x * 7 + y * 3) % 11 == 0:
        return "TERRAIN_GRASS_MOUNTAIN"
    return ("TERRAIN_GRASS", "TERRAIN_PLAINS", "TERRAIN_PLAINS_HILLS")[(x + 2 * y) % 3]


def _sight(x: int, y: int) -> int:
    return SIGHT + _terrain(x, y).endswith("HILLS")


def _hex_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    return distance(offset_to_axial(*a), offset_to_axial(*b))


class ScriptedSource:
    """``fog=True`` hides what no unit or city sees, as the game does: a map read lists only
    tiles seen at some point, marks those out of sight now ``revealed``, and shows foreign
    units only on tiles in sight. Without it every tile is always in sight."""

    def __init__(
        self, barbarian_at: tuple[int, int] | None = (12, 9), *, fog: bool = False
    ) -> None:
        self.calls: list[tuple] = []
        self._barbarian_at = barbarian_at
        self.fog = fog
        self.revealed: set[tuple[int, int]] = set()
        self.saves = {"napoleon_default": "default"}
        self.advisor_calls: list[tuple[int, str]] = []
        self.district_target: dict[int, tuple[int, int]] = {}
        self.district_tiles: dict[tuple[int, int], str] = {}
        self.advisor_error: str | None = None  # make get_district_advisor raise (base game)
        self.loaded: str | None = None

    # Lifecycle -------------------------------------------------------------------

    async def load_game_save(self, save_name: str) -> str:
        self.calls.append(("load_game_save", save_name))
        if save_name not in self.saves:
            return f"Error: save {save_name!r} not found"
        self.loaded = save_name
        self.turn = 1
        self.units = {
            65537: NS(
                unit_id=65537,
                unit_index=1,
                name="Settler",
                unit_type="UNIT_SETTLER",
                x=START[0],
                y=START[1],
                moves_remaining=2.0,
                max_moves=2.0,
                health=100,
                max_health=100,
                combat_strength=0,
                build_charges=0,
                valid_improvements=[],
            ),
            65538: NS(
                unit_id=65538,
                unit_index=2,
                name="Warrior",
                unit_type="UNIT_WARRIOR",
                x=START[0] + 1,
                y=START[1],
                moves_remaining=2.0,
                max_moves=2.0,
                health=100,
                max_health=100,
                combat_strength=20,
                build_charges=0,
                valid_improvements=[],
            ),
        }
        self.cities: dict[int, NS] = {}
        self.research: str | None = None
        self.civic: str | None = None
        self.orders: set[int] = set()
        self.improved: dict[tuple[int, int], str] = {}
        self.cleared: set[tuple[int, int]] = set()
        self.government = "GOVERNMENT_CHIEFDOM"
        self.slots: list[str | None] = [None, None]
        self.considered = False
        self.trade_capacity = TRADE_CAPACITY
        self.gold = START_GOLD
        self.routes: dict[int, tuple[int, int, int]] = {}  # trader index -> (x, y, turns left)
        self._next_unit = 3
        self.revealed = set()
        self._look()
        return f"Loaded {save_name}"

    # Reads -----------------------------------------------------------------------

    async def get_game_overview(self) -> NS:
        return NS(
            turn=self.turn,
            player_id=PLAYER,
            civ_name="France",
            leader_name="Catherine",
            gold=self.gold,
            gold_per_turn=2.0,
            science_yield=1.5,
            culture_yield=1.0,
            faith=0.0,
            current_research=self._name(self.research, TECHS),
            current_civic=self._name(self.civic, CIVICS),
            num_cities=len(self.cities),
            num_units=len(self.units),
            score=len(self.cities) * 5,
            era_name="Ancient Era",
            max_turns=0,
        )

    async def get_units(self) -> list[NS]:
        for u in self.units.values():
            if u.unit_type == "UNIT_BUILDER":
                u.valid_improvements = self._valid_improvements(u)
        # Copies, as civ6-mcp builds new dataclasses on every read: a caller that keeps an
        # earlier read must not see later actions in it.
        return deepcopy(list(self.units.values()))

    def _feature_at(self, x: int, y: int) -> str | None:
        return None if (x, y) in self.cleared else _feature(x, y)

    def _valid_improvements(self, u: NS) -> list[str]:
        if u.moves_remaining <= 0 or self._owner(u.x, u.y) != PLAYER:
            return []
        if (u.x, u.y) in self.improved or self._feature_at(u.x, u.y):
            return []
        if any((c.x, c.y) == (u.x, u.y) for c in self.cities.values()):
            return []
        terrain = _terrain(u.x, u.y)
        if terrain.endswith("HILLS"):
            return ["IMPROVEMENT_MINE"]
        return [] if "MOUNTAIN" in terrain or "OCEAN" in terrain else ["IMPROVEMENT_FARM"]

    async def get_cities(self) -> tuple[list[NS], list[str]]:
        cities = deepcopy(list(self.cities.values()))
        for c in cities:
            for field, amount in self._bonuses(c):
                setattr(c, field, getattr(c, field) + amount)
        return cities, []

    def _bonuses(self, city: NS) -> list[tuple[str, float]]:
        """Yields a city gains from its buildings, its improved land and the slotted policies.
        ``self.cities`` keeps the base yields; reads add these on top."""
        out = [BUILDING_YIELDS[b] for b in city.buildings if b in BUILDING_YIELDS]
        out += [
            IMPROVEMENT_YIELDS[i]
            for (x, y), i in self.improved.items()
            if i in IMPROVEMENT_YIELDS and abs(city.x - x) <= 1 and abs(city.y - y) <= 1
        ]
        out += [POLICY_YIELDS[p] for p in self.slots if p in POLICY_YIELDS]
        return out

    async def get_tech_civics(self) -> NS:
        def opts(rows: list[tuple[str, str, int]], field: str) -> list[NS]:
            return [
                NS(
                    name=n,
                    **{field: t},
                    cost=c,
                    progress_pct=0,
                    turns=10,
                    boosted=False,
                    boost_desc="",
                )
                for n, t, c in rows
            ]

        return NS(
            current_research=self._name(self.research, TECHS) or "None",
            current_research_turns=0,
            current_civic=self._name(self.civic, CIVICS) or "None",
            current_civic_turns=0,
            available_techs=opts(TECHS, "tech_type"),
            available_civics=opts(CIVICS, "civic_type"),
        )

    async def get_diplomacy(self) -> list[NS]:
        return [
            NS(
                player_id=1,
                civ_name="Rome",
                leader_name="Trajan",
                has_met=self.turn > 1,
                is_at_war=False,
            )
        ]

    def _in_sight(self) -> set[tuple[int, int]]:
        """Tiles a unit or a city of the player sees now (every tile without fog)."""
        if not self.fog:
            return {(x, y) for x in range(MAP_W) for y in range(MAP_H)}
        eyes = {(u.x, u.y) for u in self.units.values()} | {
            (c.x, c.y) for c in self.cities.values()
        }
        out = set()
        for ex, ey in eyes:
            s = _sight(ex, ey)
            for y in range(max(0, ey - s), min(MAP_H, ey + s + 1)):
                for x in range(max(0, ex - s), min(MAP_W, ex + s + 1)):
                    if _hex_distance((ex, ey), (x, y)) <= s:
                        out.add((x, y))
        return out

    def _look(self) -> set[tuple[int, int]]:
        """Reveal what is in sight now; return it."""
        seen = self._in_sight()
        self.revealed |= seen
        return seen

    async def get_map_area(self, center_x: int, center_y: int, radius: int = 2) -> list[NS]:
        # Like civ6-mcp's query: a square of offset coordinates, not a hex.
        seen = self._look()
        out = []
        for y in range(center_y - radius, center_y + radius + 1):
            for x in range(center_x - radius, center_x + radius + 1):
                if not (0 <= x < MAP_W and 0 <= y < MAP_H) or (x, y) not in self.revealed:
                    continue
                visible = (x, y) in seen
                units = ["Barbarian WARRIOR"] if visible and (x, y) == self._barbarian_at else None
                out.append(
                    NS(
                        x=x,
                        y=y,
                        terrain=_terrain(x, y),
                        feature=self._feature_at(x, y),
                        resource=None,
                        is_hills=_terrain(x, y).endswith("HILLS"),
                        is_river=x == 9,
                        is_coastal=False,
                        improvement=self.improved.get((x, y)),
                        district=self.district_tiles.get((x, y)),
                        owner_id=self._owner(x, y),
                        visibility="visible" if visible else "revealed",
                        units=units,
                    )
                )
        return out

    async def list_city_production(self, city_id: int) -> list[NS]:
        return [
            NS(
                category=c,
                item_name=n,
                cost=k,
                turns=5,
                gold_cost=PURCHASE_FACTOR * k if c in ("UNIT", "BUILDING") else -1,
            )
            for c, n, k in PRODUCTION
            if n not in self.cities[city_id].districts and n not in self.cities[city_id].buildings
        ]

    async def check_game_over(self) -> None:
        return None

    async def end_turn_blockers(self) -> list[tuple[str, str]]:
        out = []
        if await self.ready_unit_ids():
            out.append(("ENDTURN_BLOCKING_UNITS", "A unit needs orders"))
        if any(c.currently_building == "NONE" for c in self.cities.values()):
            out.append(("ENDTURN_BLOCKING_PRODUCTION", "Choose production"))
        if self.cities and self.research is None:
            out.append(("ENDTURN_BLOCKING_RESEARCH", "Choose research"))
        if self.cities and self.civic is None:
            out.append(("ENDTURN_BLOCKING_CIVIC", "Choose a civic"))
        if self.cities and any(self._fits(i) for i, p in enumerate(self.slots) if p is None):
            out.append(("ENDTURN_BLOCKING_FILL_CIVIC_SLOT", "Fill Policy Slot"))
        if self.cities and self.turn >= GOVERNMENT_TURN and not self.considered:
            out.append(
                ("ENDTURN_BLOCKING_CONSIDER_GOVERNMENT_CHANGE", "Consider Changing Governments")
            )
        if self.turn == 3:
            out.append(("ENDTURN_BLOCKING_PANTHEON", "Choose a pantheon"))
        return out

    def _slot_types(self) -> list[str]:
        return GOVERNMENTS[self.government][1]

    def _fits(self, slot: int) -> list[tuple[str, str, str]]:
        kind = self._slot_types()[slot]
        return [p for p in POLICIES if p[0] not in self.slots and kind in (p[2], "SLOT_WILDCARD")]

    async def get_trade_routes(self) -> NS:
        traders = [
            NS(unit_id=i, on_route=True, route_dest="Paris", is_domestic=True)
            for i in sorted(self.routes)
        ]
        for u in self.units.values():
            if u.unit_type == "UNIT_TRADER" and u.unit_index not in self.routes:
                # Like the live game: TraderInfo carries the full unit id, not the index.
                traders.append(NS(unit_id=u.unit_id, x=u.x, y=u.y, has_moves=True, on_route=False))
        return NS(
            capacity=self.trade_capacity,
            active_count=len(self.routes),
            traders=traders,
            ghost_count=0,
        )

    async def get_trade_destinations(self, unit_index: int) -> list[NS]:
        u = self._by_index(unit_index)
        if u is None or not self._city_at(u.x, u.y):
            return []
        return [
            NS(city_name=c.name, owner_name="Domestic", x=c.x, y=c.y, is_domestic=True)
            for c in self.cities.values()
            if (c.x, c.y) != (u.x, u.y)
        ]

    async def get_policies(self) -> NS:
        name, kinds = GOVERNMENTS[self.government]
        slots = [
            NS(
                slot_index=i,
                slot_type=k,
                current_policy=self.slots[i],
                current_policy_name=self.slots[i],
            )
            for i, k in enumerate(kinds)
        ]
        avail = {p for i in range(len(kinds)) for p in self._fits(i)}
        return NS(
            government_name=name,
            government_type=self.government,
            slots=slots,
            available_policies=[
                NS(policy_type=t, name=n, description="", slot_type=k)
                for t, n, k in POLICIES
                if (t, n, k) in avail
            ],
        )

    async def available_governments(self) -> list[tuple[str, bool]]:
        out = [("GOVERNMENT_CHIEFDOM", self.government == "GOVERNMENT_CHIEFDOM")]
        if self.turn >= GOVERNMENT_TURN:
            out.append(("GOVERNMENT_OLIGARCHY", self.government == "GOVERNMENT_OLIGARCHY"))
        return out

    async def ready_unit_ids(self) -> list[int]:
        return [
            uid for uid, u in self.units.items() if u.moves_remaining > 0 and uid not in self.orders
        ]

    # Actions ---------------------------------------------------------------------

    async def move_unit(self, unit_index: int, target_x: int, target_y: int) -> str:
        self.calls.append(("move_unit", unit_index, target_x, target_y))
        u = self._by_index(unit_index)
        if u is None:
            return "Error: no such unit"
        if u.moves_remaining <= 0:
            return "Error: NO_MOVES|Unit has no movement points remaining this turn."
        if "MOUNTAIN" in _terrain(target_x, target_y):
            return "Error: CANNOT_MOVE|Impassable"
        u.x, u.y = target_x, target_y
        u.moves_remaining -= 1
        self._look()
        return f"MOVING_TO|{target_x},{target_y}"

    async def attack_unit(self, unit_index: int, target_x: int, target_y: int) -> str:
        self.calls.append(("attack_unit", unit_index, target_x, target_y))
        u = self._by_index(unit_index)
        if u is None or (target_x, target_y) != self._barbarian_at:
            return f"Error: NO_ENEMY|No hostile unit at ({target_x},{target_y})"
        u.moves_remaining = 0
        u.health -= 20
        self._barbarian_at = None
        return "Attack resolved: barbarian warrior destroyed"

    async def found_city(self, unit_index: int) -> str:
        self.calls.append(("found_city", unit_index))
        u = self._by_index(unit_index)
        if u is None or u.unit_type != "UNIT_SETTLER":
            return "Error: CANNOT_FOUND|Only settlers can found cities"
        del self.units[u.unit_id]
        cid = 131072 + len(self.cities)
        self.cities[cid] = NS(
            city_id=cid,
            name="Paris",
            x=u.x,
            y=u.y,
            population=1,
            food=2.0,
            production=2.0,
            gold=5.0,
            science=1.5,
            culture=1.0,
            faith=0.0,
            housing=5.0,
            amenities=0,
            turns_to_grow=10,
            food_stored=0.0,
            currently_building="NONE",
            buildings=["BUILDING_PALACE"],
            districts=["DISTRICT_CITY_CENTER"],
        )
        return f"FOUNDED|{u.x},{u.y}"

    async def fortify_unit(self, unit_index: int) -> str:
        self.calls.append(("fortify_unit", unit_index))
        u = self._by_index(unit_index)
        assert u is not None  # an unknown index has always crashed here
        self.orders.add(u.unit_id)
        return "FORTIFIED"

    async def skip_unit(self, unit_index: int) -> str:
        self.calls.append(("skip_unit", unit_index))
        u = self._by_index(unit_index)
        assert u is not None  # an unknown index has always crashed here
        self.orders.add(u.unit_id)
        return "SKIPPED"

    async def get_district_advisor(self, city_id: int, district_type: str) -> list[NS] | str:
        """Free land within two tiles of the city, ranked by mountains beside it."""
        self.advisor_calls.append((city_id, district_type))
        if self.advisor_error:
            raise RuntimeError(self.advisor_error)
        city = self.cities[city_id]
        out = []
        for y in range(city.y - 2, city.y + 3):
            for x in range(city.x - 2, city.x + 3):
                if (x, y) == (city.x, city.y) or not (0 < x < MAP_W - 1 and 0 < y < MAP_H - 1):
                    continue
                if "MOUNTAIN" in _terrain(x, y) or (x, y) in self.improved:
                    continue
                mountains = sum(
                    "MOUNTAIN" in _terrain(nx, ny)
                    for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
                )
                out.append(
                    NS(
                        x=x,
                        y=y,
                        adjacency={"science": mountains},
                        total_adjacency=mountains,
                        terrain_desc=_terrain(x, y),
                    )
                )
        out.sort(key=lambda p: (-p.total_adjacency, p.x, p.y))
        return out or "ERR:NO_TILES|No valid placement tiles found"

    async def set_city_production(
        self,
        city_id: int,
        item_type: str,
        item_name: str,
        target_x: int | None = None,
        target_y: int | None = None,
    ) -> str:
        if target_x is None:
            self.calls.append(("set_city_production", city_id, item_type, item_name))
        else:
            self.calls.append(
                ("set_city_production", city_id, item_type, item_name, target_x, target_y)
            )
        if item_type == "DISTRICT" and target_x is None:
            return "Error: ERR:MISSING_COORDS|a district needs target_x and target_y"
        self.cities[city_id].currently_building = item_name
        if target_x is not None and target_y is not None:
            self.district_target[city_id] = (target_x, target_y)
        return f"PRODUCING|{item_name}"

    async def purchase_item(
        self, city_id: int, item_type: str, item_name: str, yield_type: str = "YIELD_GOLD"
    ) -> str:
        self.calls.append(("purchase_item", city_id, item_type, item_name, yield_type))
        price = {n: PURCHASE_FACTOR * k for c, n, k in PRODUCTION if c in ("UNIT", "BUILDING")}
        city = self.cities.get(city_id)
        if city is None or item_name not in price:
            return f"Error: ERR:ITEM_NOT_FOUND|{item_name}"
        if self.gold < price[item_name]:
            return f"Error: ERR:CANNOT_PURCHASE|need {price[item_name]} gold, have {self.gold}"
        self.gold -= price[item_name]
        if item_type == "BUILDING":
            city.buildings.append(item_name)
        else:
            unit = self.give_builder(city.x, city.y)
            unit.unit_type, unit.name = item_name, item_name.removeprefix("UNIT_").title()
        return f"OK:PURCHASED|{item_name}|cost={price[item_name]}"

    async def make_trade_route(self, unit_index: int, target_x: int, target_y: int) -> str:
        self.calls.append(("make_trade_route", unit_index, target_x, target_y))
        u = self._by_index(unit_index)
        if u is None or u.unit_type != "UNIT_TRADER":
            return "Error: ERR:UNIT_NOT_FOUND"
        if u.moves_remaining <= 0:
            return "Error: ERR:NO_MOVES|Trader has no moves remaining"
        if self._city_at(target_x, target_y) is None:
            return f"Error: ERR:NO_CITY|No city at ({target_x},{target_y})"
        if len(self.routes) >= self.trade_capacity:
            return "Error: ERR:CAPACITY_FULL|Trade routes at capacity"
        if (target_x, target_y) == (u.x, u.y) or not self._city_at(u.x, u.y):
            return f"Error: ERR:CANNOT_START_ROUTE|no route to ({target_x},{target_y})"
        self.routes[unit_index] = (target_x, target_y, TRADE_TURNS)
        u.moves_remaining = 0
        return f"OK:TRADE_ROUTE_STARTED|to Paris at ({target_x},{target_y})"

    async def set_research(self, tech_name: str) -> str:
        self.calls.append(("set_research", tech_name))
        if tech_name not in {t for _, t, _ in TECHS}:
            return f"Error: unknown tech {tech_name}"
        self.research = tech_name
        return f"RESEARCHING|{tech_name}"

    async def improve_tile(self, unit_index: int, improvement_name: str) -> str:
        self.calls.append(("improve_tile", unit_index, improvement_name))
        u = self._by_index(unit_index)
        if u is None or improvement_name not in self._valid_improvements(u):
            return f"Error: CANNOT_IMPROVE|{improvement_name} cannot be built here"
        self.improved[(u.x, u.y)] = improvement_name
        self._spend(u)
        return f"OK:IMPROVING|{improvement_name}|{u.x},{u.y}"

    async def remove_feature(self, unit_index: int) -> str:
        self.calls.append(("remove_feature", unit_index))
        u = self._by_index(unit_index)
        if u is None or u.unit_type != "UNIT_BUILDER" or u.moves_remaining <= 0:
            return "Error: NO_MOVES|Builder has no moves remaining this turn"
        if not self._feature_at(u.x, u.y):
            return f"Error: NO_FEATURE|No feature on tile ({u.x},{u.y}) to remove"
        self.cleared.add((u.x, u.y))
        self._spend(u)
        return f"OK:REMOVING_FEATURE|FEATURE_FOREST at {u.x},{u.y}"

    def _spend(self, u: NS) -> None:
        u.build_charges -= 1
        u.moves_remaining = 0
        if u.build_charges <= 0:
            del self.units[u.unit_id]

    async def set_policies(self, assignments: dict[int, str]) -> str:
        self.calls.append(("set_policies", dict(assignments)))
        for slot, policy in assignments.items():
            if slot >= len(self.slots):
                return f"Error: ERR:CANNOT_SLOT|no slot {slot}"
            if not any(p[0] == policy and p in self._fits(slot) for p in POLICIES):
                return f"Error: ERR:CANNOT_SLOT|{policy} rejected for slot {slot}"
        for slot, policy in assignments.items():
            self.slots[slot] = policy
        return "OK:POLICIES_SET"

    async def change_government(self, government_type: str) -> str:
        self.calls.append(("change_government", government_type))
        if government_type not in GOVERNMENTS or government_type == self.government:
            return f"Error: ERR:GOV_LOCKED|{government_type}"
        if government_type == "GOVERNMENT_OLIGARCHY" and self.turn < GOVERNMENT_TURN:
            return f"Error: ERR:GOV_LOCKED|{government_type} is not unlocked"
        self.government = government_type
        self.slots = [None] * len(GOVERNMENTS[government_type][1])
        self.considered = True
        return f"OK:GOVERNMENT_CHANGED|{government_type}"

    async def consider_government_change(self) -> str:
        self.calls.append(("consider_government_change",))
        self.considered = True
        return "OK:GOVERNMENT_CHANGE_CONSIDERED"

    async def set_civic(self, civic_name: str) -> str:
        self.calls.append(("set_civic", civic_name))
        self.civic = civic_name
        return f"PROGRESSING|{civic_name}"

    async def end_turn(self) -> str:
        self.calls.append(("end_turn",))
        hard = [b for b in await self.end_turn_blockers() if b[0] != "ENDTURN_BLOCKING_PANTHEON"]
        if hard:
            return "Error: cannot end turn: " + "; ".join(m for _, m in hard)
        for c in self.cities.values():
            if c.currently_building == "UNIT_BUILDER":
                self.give_builder(c.x, c.y)
                c.currently_building = "NONE"
            elif c.currently_building.startswith("DISTRICT_") and c.city_id in self.district_target:
                at = self.district_target.pop(c.city_id)
                self.district_tiles[at] = c.currently_building
                c.districts.append(c.currently_building)
                c.currently_building = "NONE"
        self.turn += 1
        self.orders.clear()
        self.routes = {i: (x, y, left - 1) for i, (x, y, left) in self.routes.items() if left > 1}
        for u in self.units.values():
            u.moves_remaining = 0.0 if u.unit_index in self.routes else u.max_moves
        return f"Turn {self.turn - 1} ended. Now turn {self.turn}."

    def give_builder(self, x: int, y: int) -> NS:
        """Add a builder with full charges at plot (x, y)."""
        uid = 65536 + self._next_unit
        builder = NS(
            unit_id=uid,
            unit_index=self._next_unit,
            name="Builder",
            unit_type="UNIT_BUILDER",
            x=x,
            y=y,
            moves_remaining=2.0,
            max_moves=2.0,
            health=100,
            max_health=100,
            combat_strength=0,
            build_charges=BUILDER_CHARGES,
            valid_improvements=[],
        )
        self.units[uid] = builder
        self._next_unit += 1
        return builder

    def give_trader(self, x: int, y: int) -> NS:
        """Add a trader at plot (x, y)."""
        uid = 65536 + self._next_unit
        trader = NS(
            unit_id=uid,
            unit_index=self._next_unit,
            name="Trader",
            unit_type="UNIT_TRADER",
            x=x,
            y=y,
            moves_remaining=2.0,
            max_moves=2.0,
            health=100,
            max_health=100,
            combat_strength=0,
            build_charges=0,
            valid_improvements=[],
        )
        self.units[uid] = trader
        self._next_unit += 1
        return trader

    def _city_at(self, x: int, y: int) -> NS | None:
        return next((c for c in self.cities.values() if (c.x, c.y) == (x, y)), None)

    # Helpers ---------------------------------------------------------------------

    def _by_index(self, index: int) -> NS | None:
        return next((u for u in self.units.values() if u.unit_index == index), None)

    def _owner(self, x: int, y: int) -> int:
        for c in self.cities.values():
            if abs(c.x - x) <= 1 and abs(c.y - y) <= 1:
                return PLAYER
        return -1

    @staticmethod
    def _name(type_name: str | None, rows: list[tuple[str, str, int]]) -> str | None:
        return next((n for n, t, _ in rows if t == type_name), None)
