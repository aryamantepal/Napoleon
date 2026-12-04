"""What ``Civ6Backend`` needs from civ6-mcp.

The read and action methods have the names and arguments of civ6-mcp's ``GameState``,
so a ``GameState`` covers most of this as is. Results are civ6-mcp's dataclasses, read
by attribute, so the tests can stand in plain objects with the same fields.

Districts take a tile. ``get_district_advisor(city_id, district_type)`` lists the valid
tiles (``x``, ``y``, ``total_adjacency``, best first) or returns an error string, and
``set_city_production`` takes ``target_x`` and ``target_y`` for a district.

``list_city_production`` options carry ``gold_cost`` (-1 when not for sale), which is where
purchase prices come from, and ``purchase_item`` buys one.

The trade route methods (``get_trade_routes``, ``get_trade_destinations`` and
``make_trade_route``) are civ6-mcp's own.

Four methods are not on ``GameState``: ``end_turn_blockers``, ``ready_unit_ids``,
``available_governments`` and ``consider_government_change``. ``napoleon.civ6.live`` adds
them with small Lua queries (the last two reuse civ6-mcp's own Lua).

Action methods return civ6-mcp's result text. Text starting ``Error``, ``ERR`` or
``FAILED`` means the game refused the action. ``end_turn`` reports a turn that did not
end in its own words, listed in ``REFUSALS``.
"""

from __future__ import annotations

from typing import Any, Protocol


class Civ6Source(Protocol):
    # Reads (civ6-mcp GameState) ------------------------------------------------------
    async def get_game_overview(self) -> Any: ...
    async def get_units(self) -> list[Any]: ...
    async def get_cities(self) -> tuple[list[Any], list[str]]: ...
    async def get_tech_civics(self) -> Any: ...
    async def get_diplomacy(self) -> list[Any]: ...
    async def get_map_area(self, center_x: int, center_y: int, radius: int = 2) -> list[Any]: ...
    async def list_city_production(self, city_id: int) -> list[Any]: ...
    async def check_game_over(self) -> Any | None: ...
    async def get_trade_routes(self) -> Any:
        """``capacity``, ``active_count`` and ``traders`` (``unit_id`` is the unit index)."""
        ...

    async def get_trade_destinations(self, unit_index: int) -> list[Any]:
        """Cities a trader standing in a city can route to: offset ``x`` and ``y``."""
        ...

    async def get_district_advisor(self, city_id: int, district_type: str) -> list[Any] | str:
        """Valid placement tiles for a district, or an error string (``ERR:...``)."""
        ...

    async def get_policies(self) -> Any:
        """Government status: ``government_type``, ``slots`` and ``available_policies``."""
        ...

    # Reads Napoleon adds -------------------------------------------------------------
    async def end_turn_blockers(self) -> list[tuple[str, str]]:
        """``(ENDTURN_BLOCKING_*, message)`` pairs, empty when the turn can end."""
        ...

    async def ready_unit_ids(self) -> list[int]:
        """Composite ids of the player's units that still want orders this turn."""
        ...

    async def available_governments(self) -> list[tuple[str, bool]]:
        """``(GOVERNMENT_*, is_current)`` for every unlocked government."""
        ...

    async def consider_government_change(self) -> str:
        """Dismiss ``ENDTURN_BLOCKING_CONSIDER_GOVERNMENT_CHANGE`` without changing."""
        ...

    # Actions (civ6-mcp GameState) ----------------------------------------------------
    async def load_game_save(self, save_name: str) -> str: ...
    async def move_unit(self, unit_index: int, target_x: int, target_y: int) -> str: ...
    async def attack_unit(self, unit_index: int, target_x: int, target_y: int) -> str: ...
    async def found_city(self, unit_index: int) -> str: ...
    async def fortify_unit(self, unit_index: int) -> str: ...
    async def skip_unit(self, unit_index: int) -> str: ...
    async def set_city_production(
        self,
        city_id: int,
        item_type: str,
        item_name: str,
        target_x: int | None = None,
        target_y: int | None = None,
    ) -> str: ...
    async def set_research(self, tech_name: str) -> str: ...
    async def set_civic(self, civic_name: str) -> str: ...
    async def improve_tile(self, unit_index: int, improvement_name: str) -> str: ...
    async def remove_feature(self, unit_index: int) -> str: ...
    async def set_policies(self, assignments: dict[int, str]) -> str: ...
    async def change_government(self, government_type: str) -> str: ...
    async def make_trade_route(self, unit_index: int, target_x: int, target_y: int) -> str: ...
    async def purchase_item(
        self, city_id: int, item_type: str, item_name: str, yield_type: str = "YIELD_GOLD"
    ) -> str: ...
    async def end_turn(self) -> str: ...


REFUSALS = (
    "Error",
    "ERR",
    "FAILED",
    "End turn blocked",
    "End turn requested (turn is still",
    "RUN ABORTED",
    "Cannot end turn",
)


def is_error(result: str) -> bool:
    return result.lstrip().startswith(REFUSALS)


def unit_index(unit_id: int) -> int:
    """civ6-mcp's per-player unit index from a composite unit id."""
    return unit_id % 65536
