"""Strategy stances: a short stated strategy added to an LLM agent's prompt.

The texts only promise what the fake game supports: warriors and settlers, combat by moving
onto an enemy unit's tile (barbarians), a rival civilisation whose score grows, a tech and a
civic tree, and the production items warrior, settler, monument, granary and library.
"""

from __future__ import annotations

STANCES: dict[str, str] = {
    "none": "",
    "aggressive": (
        "Play for military strength. Keep several warriors alive and build more when a city is "
        "idle.\n"
        "Hunt barbarians: move a warrior onto a barbarian unit's tile to attack it, and fortify "
        "damaged warriors so they heal.\n"
        "Move warriors toward threats near your cities, and keep the capital defended.\n"
        "Research mining and bronze_working before the economy techs."
    ),
    "science": (
        "Play for research. Always have a tech and a civic being researched.\n"
        "Research pottery then writing, and build a library as soon as writing is done.\n"
        "Grow your cities and keep them producing buildings; build a warrior only to answer a "
        "barbarian nearby.\n"
        "Aim to finish the tech tree before the game ends."
    ),
    "expansion": (
        "Play for territory. Build settlers early and often, and keep every city producing "
        "them until there is no good land left.\n"
        "Found many cities on good land, with a few tiles between them, and move each new settler "
        "to a founding site at once.\n"
        "Build a warrior or two to escort and guard new cities against barbarians.\n"
        "Research pottery early so cities grow faster."
    ),
}

STANCE_NAMES = tuple(STANCES)


def stance_text(name: str) -> str:
    """The strategy text for ``name``; empty for ``none``. Raises ``ValueError`` if unknown."""
    try:
        return STANCES[name]
    except KeyError:
        raise ValueError(f"unknown stance {name!r}; choose from {list(STANCES)}") from None


def stance_section(name: str) -> str:
    """A system-prompt section for ``name``, or an empty string for ``none``."""
    text = stance_text(name)
    return f"\n\n# Stance\n{text}" if text else ""
