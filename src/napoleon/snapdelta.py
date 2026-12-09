"""Snapshot deltas for run files: a step's snapshot as the changes since the previous step's.

A delta works on the JSON form of a snapshot (``Snapshot.model_dump(mode="json")``) and is
itself JSON. A top-level field that is unchanged is left out. A changed list field (``tiles``,
``units``, ``cities``, ``contacts``, ``blockers``, ``legal_actions``; their items are all
objects) becomes a list of ops that rebuilds the new list from the old one in order: ``[start,
count]`` copies ``old[start:start + count]`` and an object is a new or changed item. Any other
changed field holds its whole new value. ``{"$full": snapshot}`` stands for a delta with no
base, for a run resumed from a file that did not store the previous snapshot.
"""

from __future__ import annotations

import json
from typing import Any

Dump = dict[str, Any]
Delta = dict[str, Any]

FULL = "$full"


def diff(old: Dump, new: Dump) -> Delta:
    """The delta that turns ``old`` into ``new`` (both from the same model, so same keys)."""
    delta: Delta = {}
    for key, value in new.items():
        before = old.get(key)
        if before == value:
            continue
        delta[key] = _diff_list(before, value) if isinstance(value, list) else value
    return delta


def apply(old: Dump, delta: Delta) -> Dump:
    """The snapshot dump ``delta`` produces from ``old`` (``old`` is not changed)."""
    if FULL in delta:
        return dict(delta[FULL])
    new = dict(old)
    for key, value in delta.items():
        if isinstance(old.get(key), list):
            value = _apply_list(old[key], value)
        new[key] = value
    return new


def _key(item: Any) -> str:
    return json.dumps(item, separators=(",", ":"))


def _diff_list(old: Any, new: list[Any]) -> list[Any]:
    if not isinstance(old, list):
        old = []
    ops: list[Any] = []
    index: dict[str, int] | None = None  # old item -> first position, built on first miss
    pos = 0  # where the next item is expected in ``old`` (a changed item replaces in place)
    for item in new:
        at: int | None
        if pos < len(old) and old[pos] == item:
            at = pos
        else:
            if index is None:
                index = {}
                for j, o in enumerate(old):
                    index.setdefault(_key(o), j)
            at = index.get(_key(item))
        if at is None:
            ops.append(item)
            pos += 1
            continue
        last = ops[-1] if ops else None
        if isinstance(last, list) and last[0] + last[1] == at:
            last[1] += 1
        else:
            ops.append([at, 1])
        pos = at + 1
    return ops


def _apply_list(old: list[Any], ops: list[Any]) -> list[Any]:
    out: list[Any] = []
    for op in ops:
        if isinstance(op, list):
            start, count = op
            out.extend(old[start : start + count])
        else:
            out.append(op)
    return out
