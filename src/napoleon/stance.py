"""Strategy stances: a short stated strategy added to an LLM agent's prompt.

The texts only promise what the fake game supports: warriors, settlers and builders, combat by
moving onto an enemy unit's tile (barbarians), tile improvements and chopping, a rival
civilisation whose score grows, a tech and a civic tree, government policy slots, and the
production items warrior, settler, builder, monument, granary and library.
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
        "Play wide. Build settlers early and often, and keep every city producing them until "
        "there is no good land left; aim for six or more cities.\n"
        "Found cities on good land, with a few tiles between them, and move each new settler to a "
        "founding site at once.\n"
        "Build one or two builders per city. Have them improve the best tiles near your cities "
        "(farms and mines first) and chop woods when a city is building a settler.\n"
        "Slot the colonization policy first so settlers and builders come faster, and fill every "
        "other policy slot as soon as one opens.\n"
        "Build a warrior or two to guard new cities against barbarians, and research pottery "
        "early so cities grow and farms are possible, then mining."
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
