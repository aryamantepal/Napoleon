"""Hypothesis profiles. ``default`` keeps the whole suite fast; ``HYPOTHESIS_PROFILE=deep``
runs far more examples, with fresh random inputs each time."""

import os

from hypothesis import HealthCheck, settings

_common = {
    "deadline": None,
    "suppress_health_check": [HealthCheck.too_slow, HealthCheck.data_too_large],
}
# default: a fixed example sequence (derandomize), so CI never flakes on a rare input.
settings.register_profile("default", max_examples=20, derandomize=True, **_common)
settings.register_profile("ci", parent=settings.get_profile("default"))
settings.register_profile("deep", max_examples=400, derandomize=False, **_common)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
