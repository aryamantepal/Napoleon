"""Turn snapshot and action schema.

This is the contract between a game backend and every agent. The fake game emits it
today; the civ6-mcp structured layer will emit the same shape for real Civ VI.

Coordinates are axial hex coordinates ``(q, r)``. ``units`` holds the player's own
units and any other unit in sight, so check ``Unit.owner``. A ``MoveUnit`` onto an enemy
unit's tile is an attack. Only tiles the player has revealed appear in a snapshot, and
``Tile.visible`` says whether the player sees the tile this turn (``False`` means it is
remembered from an earlier turn, under fog).

Builders (``Unit.charges`` says how many jobs they have left) build a tile improvement or
remove a feature on the tile they stand on. Policy cards go in the government's slots
(``Snapshot.government``); an empty slot that an unlocked policy fits, or a government
change on offer, is a ``policy_needed`` blocker.

Traders (``Unit.type == "trader"``, built once the tech or civic that unlocks them is in)
run trade routes. ``Snapshot.trade`` says how many routes the player can run and how many
are running; a trader standing in a city, with a free slot, can ``MakeTradeRoute`` to a
destination city. A trader on a route has ``Unit.on_route`` set. An empty slot is lost
income, so keep ``used`` at ``capacity``. Older run files (schema 0.4 and earlier) have none
of these fields and load with their defaults.

Gold (``Player.gold``) buys what a city could build: ``Purchase`` finishes the item at once.
``City.purchase_costs`` gives the gold price of each item a city can buy this turn, and a
``Purchase`` is legal only when the player can afford it (one per city per turn in the fake
game). Run files older than schema 0.6 have no ``purchase_costs`` and load with none.

Districts (campus, commercial hub, ...) take a tile. ``SetProduction.at`` names the tile for a
district item; every other item leaves it unset. A district's buildings (library needs a
campus) are offered only once the city has the district. ``City.districts`` lists the
districts a city has, ``City.production_at`` the tile of the district in the works, and
``Tile.district`` marks a tile that holds one. A district placement is only offered at the few
best tiles. Run files older than schema 0.7 have none of these and load with their defaults.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

# The schema a run file's header records; a reader refuses a file with a newer one
# (``napoleon.recording``). 0.8: step lines can carry a snapshot ``delta``.
SCHEMA_VERSION = "0.8"
# What a snapshot records: the schema version at which the snapshot's own shape last changed.
# Snapshot hashes include it, so bumping it moves every probe's fingerprint: bump it (to
# SCHEMA_VERSION) only with a change to the snapshot.
SNAPSHOT_SCHEMA_VERSION = "0.7"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Coord(_Model):
    q: int
    r: int

    # Coords are dict keys and set members all over the game loop; pydantic's generic
    # __eq__/__hash__ were most of a snapshot's cost. Same semantics, plain tuples.
    def __eq__(self, other: object) -> bool:
        if other.__class__ is not Coord:
            return NotImplemented
        return self.q == other.q and self.r == other.r

    def __hash__(self) -> int:
        return hash((self.q, self.r))


class Yields(_Model):
    food: float = 0.0
    production: float = 0.0
    gold: float = 0.0
    science: float = 0.0
    culture: float = 0.0
    faith: float = 0.0


class Tile(_Model):
    coord: Coord
    terrain: str
    feature: str | None = None
    resource: str | None = None
    river: bool = False
    improvement: str | None = None
    district: str | None = None
    owner: int | None = None
    visible: bool = True


class Unit(_Model):
    id: int
    owner: int
    type: str
    coord: Coord
    hp: int = 100
    moves_left: int
    max_moves: int
    fortified: bool = False
    charges: int = 0  # builder jobs left; 0 for every other unit
    on_route: bool = False  # a trader running a trade route


class City(_Model):
    id: int
    owner: int
    name: str
    coord: Coord
    population: int
    yields: Yields
    food_stored: float = 0.0
    production: str | None = None
    production_progress: float = 0.0
    production_cost: float | None = None
    production_at: Coord | None = None  # tile of the district in production
    districts: tuple[str, ...] = ()
    is_capital: bool = False
    hp: int = 100
    purchase_costs: dict[str, int] = Field(default_factory=dict)  # item -> gold price now


class ResearchState(_Model):
    """Progress on the tech tree or the civic tree."""

    completed: tuple[str, ...] = ()
    current: str | None = None
    progress: float = 0.0
    cost: float | None = None
    available: tuple[str, ...] = ()


class Contact(_Model):
    player_id: int
    civ: str
    at_war: bool = False
    score: int | None = None


class Player(_Model):
    id: int
    civ: str
    leader: str | None = None
    gold: float = 0.0
    yields: Yields = Yields()
    score: int = 0
    era: str | None = None


class PolicySlot(_Model):
    """One government slot. ``type`` is military, economic, diplomatic or wildcard."""

    index: int
    type: str
    policy: str | None = None


class Government(_Model):
    """The player's government and policy cards.

    ``unlocked`` lists the policies that can be slotted now or already are; a wildcard slot
    takes any type. ``available`` lists other governments the player can switch to.
    """

    current: str | None = None
    slots: tuple[PolicySlot, ...] = ()
    unlocked: tuple[str, ...] = ()
    available: tuple[str, ...] = ()


class TradeStatus(_Model):
    """Trade route slots: ``capacity`` the player may run, ``used`` of them running."""

    capacity: int = 0
    used: int = 0


BlockerKind = Literal[
    "unit_needs_orders",
    "city_needs_production",
    "research_needed",
    "civic_needed",
    "policy_needed",
    "other",
]


class Blocker(_Model):
    """Something the player must resolve before the turn can end.

    ``other`` covers what real Civ VI can ask for that the typed actions can't answer, such
    as a pantheon or a governor. It never stops ``EndTurn`` in ``CivEnv``; the backend
    either clears it or refuses the end of turn with a reason.
    """

    kind: BlockerKind  # policy_needed: empty policy slot, or a government change to consider
    ref_id: int | None = None
    message: str = ""


# Actions -----------------------------------------------------------------------------


class MoveUnit(_Model):
    type: Literal["move_unit"] = "move_unit"
    unit_id: int
    to: Coord


UnitCommandName = Literal["fortify", "skip", "found_city"]


class UnitCommand(_Model):
    type: Literal["unit_command"] = "unit_command"
    unit_id: int
    command: UnitCommandName


class SetProduction(_Model):
    type: Literal["set_production"] = "set_production"
    city_id: int
    item: str
    at: Coord | None = None  # the tile, for a district item


class ImproveTile(_Model):
    """A builder builds ``improvement`` (farm, mine, ...) on the tile it stands on."""

    type: Literal["improve_tile"] = "improve_tile"
    unit_id: int
    improvement: str


class RemoveFeature(_Model):
    """A builder removes the feature (woods, rainforest, marsh) from its tile. The nearest
    city gets a one-time production bonus."""

    type: Literal["remove_feature"] = "remove_feature"
    unit_id: int


class SetPolicy(_Model):
    """Put ``policy`` in government slot ``slot`` (replacing what is there)."""

    type: Literal["set_policy"] = "set_policy"
    slot: int
    policy: str


class SetGovernment(_Model):
    """Switch to ``government``. Naming the current government keeps it and clears a
    pending government-change blocker."""

    type: Literal["set_government"] = "set_government"
    government: str


class MakeTradeRoute(_Model):
    """A trader standing in one of the player's cities starts a route to ``target_city_id``.
    The route pays the origin city gold (and food and production) until it ends."""

    type: Literal["make_trade_route"] = "make_trade_route"
    unit_id: int
    target_city_id: int


class Purchase(_Model):
    """Buy ``item`` in the city with gold: the unit appears or the building completes now."""

    type: Literal["purchase"] = "purchase"
    city_id: int
    item: str


class SetResearch(_Model):
    type: Literal["set_research"] = "set_research"
    tech: str


class SetCivic(_Model):
    type: Literal["set_civic"] = "set_civic"
    civic: str


class EndTurn(_Model):
    type: Literal["end_turn"] = "end_turn"


Action = Annotated[
    MoveUnit
    | UnitCommand
    | SetProduction
    | ImproveTile
    | RemoveFeature
    | SetPolicy
    | SetGovernment
    | MakeTradeRoute
    | Purchase
    | SetResearch
    | SetCivic
    | EndTurn,
    Field(discriminator="type"),
]

ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)


def parse_action(data: dict | str) -> Action:
    """Parse an action from a dict or a JSON string. Raises ``pydantic.ValidationError``."""
    if isinstance(data, str):
        return ACTION_ADAPTER.validate_json(data)
    return ACTION_ADAPTER.validate_python(data)


# Snapshot and results ----------------------------------------------------------------


class Snapshot(_Model):
    """Everything one player can see at one decision point."""

    schema_version: str = SNAPSHOT_SCHEMA_VERSION
    turn: int
    max_turns: int
    player: Player
    cities: tuple[City, ...] = ()
    units: tuple[Unit, ...] = ()
    tech: ResearchState = ResearchState()
    civics: ResearchState = ResearchState()
    government: Government = Government()
    trade: TradeStatus = TradeStatus()
    contacts: tuple[Contact, ...] = ()
    tiles: tuple[Tile, ...] = ()
    victory_progress: dict[str, float] = Field(default_factory=dict)
    blockers: tuple[Blocker, ...] = ()
    legal_actions: tuple[Action, ...] = ()
    done: bool = False


class StepResult(_Model):
    """What happened when an action was applied."""

    ok: bool
    error: str | None = None
    events: tuple[str, ...] = ()
    turn_ended: bool = False
    done: bool = False


def snapshot_json_schema() -> dict:
    """JSON Schema for ``Snapshot``, for backends written in other languages."""
    return Snapshot.model_json_schema()
