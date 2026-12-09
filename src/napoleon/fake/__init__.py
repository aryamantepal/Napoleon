"""A small deterministic Civ-like game for tests and offline development."""

from napoleon.fake.game import OPT_IN_SCENARIOS, SCENARIOS, FakeCivGame
from napoleon.fake.setups import CIVBENCH, DEFAULT, SETUPS, FakeSetup

__all__ = [
    "CIVBENCH",
    "DEFAULT",
    "SCENARIOS",
    "SETUPS",
    "FakeCivGame",
    "FakeSetup",
    "OPT_IN_SCENARIOS",
]
