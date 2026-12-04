"""First-session checks for the Civ VI backend, run against a live game.

``docs/civ6-live-setup.md`` lists six assumptions only the real game can confirm. Each
function here tests one and returns a ``CheckResult``: pass, fail or skip, a reason and
the raw evidence. A check that raises is recorded as a fail and the rest still run.

The checks take a ``Civ6Backend`` and a ``Lua`` runner, an async function from Lua text
to the lines it printed (``LiveSource.run_lua``). Tests pass the scripted stand-in and a
fake runner.

Checks 2 and 4 and ending turns change the game. Run them on a throwaway save.
"""

from __future__ import annotations

import json
import statistics
import time
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from napoleon.civ6.backend import Civ6Backend
from napoleon.civ6.coords import offset_to_axial
from napoleon.civ6.source import is_error, unit_index
from napoleon.civ6.translate import BARBARIAN_PLAYER
from napoleon.env import CivEnv
from napoleon.hexgrid import distance
from napoleon.schema import Coord, MoveUnit

PASS, FAIL, SKIP = "pass", "fail", "skip"

Lua = Callable[..., Awaitable[list[str]]]  # (code, *, core=False) -> printed lines

KNOWN_BLOCKERS = {
    "ENDTURN_BLOCKING_UNITS",
    "ENDTURN_BLOCKING_PRODUCTION",
    "ENDTURN_BLOCKING_RESEARCH",
    "ENDTURN_BLOCKING_CIVIC",
    "ENDTURN_BLOCKING_FILL_CIVIC_SLOT",
    "ENDTURN_BLOCKING_CONSIDER_GOVERNMENT_CHANGE",
}
NON_FORTIFY = ("SETTLER", "BUILDER", "WORKER", "TRADER", "GREAT_", "MISSIONARY", "APOSTLE")
SNAPSHOT_RUNS = 5
SLOW_SNAPSHOT_MS = 2000.0
STEPS_PER_TURN = 200


@dataclass
class CheckResult:
    name: str
    status: str
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class Options:
    allow_orders: bool = False  # check 2 fortifies and skips units
    turns: int = 0  # check 3 ends this many turns; 0 only observes
    allow_attack: bool = False  # check 4 attacks a barbarian


# 1. Coordinates ---------------------------------------------------------------------


def even_r_to_axial(x: int, y: int) -> Coord:
    return Coord(q=x - (y + (y & 1)) // 2, r=y)


def _layouts(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    odd = distance(offset_to_axial(*a), offset_to_axial(*b))
    even = distance(even_r_to_axial(*a), even_r_to_axial(*b))
    return odd, even


def coordinate_pairs(cx: int, cy: int) -> list[tuple[int, int, int, int]]:
    """Plot pairs around ``(cx, cy)`` on odd and even rows, mostly where the layouts disagree."""
    disagree: list[tuple[int, int, int, int]] = []
    agree: list[tuple[int, int, int, int]] = []
    for y1 in (cy, cy + 1):
        for dx in range(-2, 3):
            for dy in range(-3, 4):
                a, b = (cx, y1), (cx + dx, y1 + dy)
                if a == b:
                    continue
                odd, even = _layouts(a, b)
                (disagree if odd != even else agree).append((*a, *b))
    picked = disagree[::3][:8] + agree[::5][:4]
    return picked


def check_coordinates(backend: Civ6Backend, lua: Lua, opts: Options) -> CheckResult:
    size = backend.run(lua('local w, h = Map.GetGridSize(); print("SIZE|" .. w .. "|" .. h)'))
    row = next((ln.split("|") for ln in size if ln.startswith("SIZE|")), None)
    if row is None:
        return CheckResult("coordinates", FAIL, "Map.GetGridSize returned no size", {"lines": size})
    width, height = int(row[1]), int(row[2])
    pairs = coordinate_pairs(width // 2, height // 2)
    table = ",".join("{{{},{},{},{}}}".format(*p) for p in pairs)
    code = (
        f"local pairs_ = {{{table}}}\n"
        "for _, p in ipairs(pairs_) do\n"
        '  print("DIST|" .. p[1] .. "|" .. p[2] .. "|" .. p[3] .. "|" .. p[4] .. "|"'
        " .. Map.GetPlotDistance(p[1], p[2], p[3], p[4]))\n"
        "end"
    )
    lines = backend.run(lua(code))
    rows = []
    for ln in lines:
        if ln.startswith("DIST|"):
            x1, y1, x2, y2, game = (int(v) for v in ln.split("|")[1:])
            odd, even = _layouts((x1, y1), (x2, y2))
            rows.append({"a": [x1, y1], "b": [x2, y2], "game": game, "odd_r": odd, "even_r": even})
    if not rows:
        return CheckResult("coordinates", FAIL, "no distances came back", {"lines": lines})
    odd_ok = all(r["game"] == r["odd_r"] for r in rows)
    even_ok = all(r["game"] == r["even_r"] for r in rows)
    verdict = "odd-r" if odd_ok and not even_ok else "even-r" if even_ok and not odd_ok else None
    evidence = {
        "grid": [width, height],
        "pairs": rows,
        "odd_r_matches": odd_ok,
        "even_r_matches": even_ok,
    }
    if odd_ok:
        return CheckResult(
            "coordinates",
            PASS,
            f"odd-r matches Map.GetPlotDistance on all {len(rows)} pairs",
            evidence,
        )
    if verdict == "even-r":
        reason = "even-r matches, odd-r does not: switch coords.py to even-r"
    else:
        reason = "neither odd-r nor even-r matches every pair; inspect the pairs"
    return CheckResult("coordinates", FAIL, reason, evidence)


# 2. Ready units ---------------------------------------------------------------------


def check_ready_units(backend: Civ6Backend, lua: Lua, opts: Options) -> CheckResult:
    if not opts.allow_orders:
        return CheckResult(
            "ready_units", SKIP, "gives orders to units; pass --allow-orders to run it"
        )
    source = backend.source
    ready = backend.run(source.ready_unit_ids())
    types = {u.unit_id: u.unit_type for u in backend.run(source.get_units())}
    movable = [uid for uid in ready if uid in types]
    military = [u for u in movable if not any(t in types[u] for t in NON_FORTIFY)]
    actions: list[dict[str, Any]] = []
    ordered: list[int] = []

    def order(kind: str, uid: int | None) -> None:
        if uid is None:
            actions.append({"action": kind, "unit_id": None, "note": "no suitable unit"})
            return
        call = source.fortify_unit if kind == "fortify" else source.skip_unit
        result = backend.run(call(unit_index(uid)))
        ok = not is_error(result)
        actions.append(
            {"action": kind, "unit_id": uid, "type": types[uid], "result": result, "ok": ok}
        )
        if ok:
            ordered.append(uid)

    fortify_id = military[0] if military else None
    skip_id = next((u for u in movable if u != fortify_id), None)
    order("fortify", fortify_id)
    order("skip", skip_id)
    if not ordered:
        return CheckResult(
            "ready_units",
            SKIP,
            "no unit could be fortified or skipped",
            {"ready_before": ready, "actions": actions},
        )
    after = backend.run(source.ready_unit_ids())
    still = [u for u in ordered if u in after]
    evidence = {"ready_before": ready, "ready_after": after, "actions": actions}
    if still:
        return CheckResult(
            "ready_units", FAIL, f"units {still} still listed as ready after orders", evidence
        )
    note = "" if len(ordered) == 2 else " (only one order was possible)"
    return CheckResult(
        "ready_units", PASS, f"{len(ordered)} ordered unit(s) left ready_unit_ids(){note}", evidence
    )


# 3. Blocker names -------------------------------------------------------------------


def check_blockers(backend: Civ6Backend, lua: Lua, opts: Options) -> CheckResult:
    from napoleon.agents.greedy import GreedyAgent

    seen: dict[str, str] = {}
    log: list[dict[str, Any]] = []

    def observe(turn: int) -> None:
        pairs = backend.run(backend.source.end_turn_blockers())
        log.append({"turn": turn, "blockers": [list(p) for p in pairs]})
        for kind, message in pairs:
            seen.setdefault(kind, message)

    snap = backend.snapshot()
    observe(snap.turn)
    stuck = None
    if opts.turns > 0:
        env = CivEnv(backend)
        env.attach()
        agent = GreedyAgent()
        agent.reset(0)
        target = snap.turn + opts.turns
        steps = 0
        while snap.turn < target and not snap.done:
            turn = snap.turn
            decision = agent.act(snap)
            snap, _ = env.step(decision.action)
            steps += 1
            if snap.turn != turn:
                steps = 0
                observe(snap.turn)
            elif steps >= STEPS_PER_TURN:
                stuck = f"turn {turn} did not end after {STEPS_PER_TURN} steps"
                break
            else:
                observe(snap.turn)
    flagged = sorted(k for k in seen if k not in KNOWN_BLOCKERS)
    evidence = {
        "types_seen": {k: seen[k] for k in sorted(seen)},
        "flagged_as_other": flagged,
        "turns_ended": opts.turns,
        "log": log,
    }
    if stuck:
        return CheckResult("blockers", FAIL, stuck, evidence)
    scope = f"{opts.turns} turn(s) ended" if opts.turns else "current turn only, no turns ended"
    flag = f"; map to other: {', '.join(flagged)}" if flagged else "; none map to other"
    return CheckResult("blockers", PASS, f"{len(seen)} type(s) seen ({scope}){flag}", evidence)


# 4. Attack --------------------------------------------------------------------------


def check_attack(backend: Civ6Backend, lua: Lua, opts: Options) -> CheckResult:
    if not opts.allow_attack:
        return CheckResult("attack", SKIP, "attacks a barbarian; pass --allow-attack to run it")
    backend.refresh()
    snap = backend.snapshot()
    mine = [u for u in snap.units if u.owner == snap.player.id and u.type == "warrior"]
    barbs = [u for u in snap.units if u.owner == BARBARIAN_PLAYER]
    pair = next(
        (
            (w, b)
            for w in mine
            for b in barbs
            if w.moves_left > 0 and distance(w.coord, b.coord) == 1
        ),
        None,
    )
    if pair is None:
        return CheckResult(
            "attack",
            SKIP,
            "no warrior with moves is adjacent to a barbarian",
            {"warriors": len(mine), "barbarians": len(barbs)},
        )
    warrior, barb = pair
    result = backend.apply(MoveUnit(unit_id=warrior.id, to=barb.coord))
    after = backend.snapshot()
    target = next((u for u in after.units if u.coord == barb.coord and u.owner == barb.owner), None)
    me = next((u for u in after.units if u.id == warrior.id), None)
    evidence = {
        "warrior": warrior.id,
        "target": {"coord": barb.coord.model_dump(), "hp": barb.hp},
        "result": result.model_dump(),
        "target_after": None if target is None else {"hp": target.hp},
        "warrior_hp": [warrior.hp, None if me is None else me.hp],
    }
    if not result.ok:
        return CheckResult("attack", FAIL, f"MoveUnit attack was refused: {result.error}", evidence)
    if target is None or target.hp != barb.hp:
        how = "gone from its tile" if target is None else f"hp {barb.hp} -> {target.hp}"
        return CheckResult("attack", PASS, f"barbarian {how} after the attack", evidence)
    # Foreign hp is not read (tile labels only), so a barbarian that survives looks unchanged;
    # damage to our own warrior still shows that combat happened.
    if me is None or me.hp < warrior.hp:
        how = "was lost" if me is None else f"hp {warrior.hp} -> {me.hp}"
        return CheckResult("attack", PASS, f"combat happened: our warrior {how}", evidence)
    return CheckResult("attack", FAIL, "barbarian unchanged after the attack", evidence)


# 5. Snapshot cost -------------------------------------------------------------------


def check_snapshot_cost(backend: Civ6Backend, lua: Lua, opts: Options) -> CheckResult:
    times: list[float] = []
    snap = None
    for _ in range(SNAPSHOT_RUNS):
        backend.refresh()
        start = time.perf_counter()
        snap = backend.snapshot()
        times.append((time.perf_counter() - start) * 1000)
    assert snap is not None
    mine = sum(1 for u in snap.units if u.owner == snap.player.id)
    mean = statistics.fmean(times)
    evidence = {
        "runs_ms": [round(t, 1) for t in times],
        "mean_ms": round(mean, 1),
        "max_ms": round(max(times), 1),
        "units": mine,
        "cities": len(snap.cities),
        "tiles": len(snap.tiles),
        "ms_per_unit_or_city": round(mean / max(1, mine + len(snap.cities)), 1),
    }
    text = f"mean {mean:.0f} ms, max {max(times):.0f} ms, {mine} units, {len(snap.cities)} cities"
    if mean > SLOW_SNAPSHOT_MS:
        return CheckResult(
            "snapshot_cost", FAIL, f"{text}: slow, use civ6-mcp's strategic map read", evidence
        )
    return CheckResult("snapshot_cost", PASS, text, evidence)


# 6. Fog -----------------------------------------------------------------------------


def check_fog(backend: Civ6Backend, lua: Lua, opts: Options) -> CheckResult:
    from napoleon.civ6.coords import axial_to_offset

    backend.refresh()
    snap = backend.snapshot()
    foreign = [u for u in snap.units if u.owner != snap.player.id]
    if not foreign:
        return CheckResult("fog", SKIP, "no foreign units in the snapshot to check")
    plots = sorted({axial_to_offset(u.coord) for u in foreign})
    table = ",".join("{{{},{}}}".format(*p) for p in plots)
    code = (
        "local vis = PlayersVisibility[Game.GetLocalPlayer()]\n"
        f"for _, p in ipairs({{{table}}}) do\n"
        '  print("VIS|" .. p[1] .. "|" .. p[2] .. "|" .. (vis:IsVisible(p[1], p[2]) and 1 or 0))\n'
        "end"
    )
    lines: list[str] = []
    errors: list[str] = []
    for core in (True, False):  # civ6-mcp reads visibility in GameCore; InGame as a fallback
        try:
            lines = backend.run(lua(code, core=core))
        except Exception as exc:
            errors.append(f"core={core}: {exc}")
            continue
        if any(ln.startswith("VIS|") for ln in lines):
            break
    rows = [ln.split("|") for ln in lines if ln.startswith("VIS|")]
    evidence = {
        "foreign_units": [
            {"id": u.id, "owner": u.owner, "type": u.type, "plot": list(axial_to_offset(u.coord))}
            for u in foreign
        ],
        "visibility": [[int(r[1]), int(r[2]), int(r[3])] for r in rows],
        "errors": errors,
    }
    if not rows:
        return CheckResult(
            "fog", FAIL, "visibility query returned nothing", evidence | {"lines": lines}
        )
    hidden = [[int(r[1]), int(r[2])] for r in rows if r[3] != "1"]
    if hidden:
        return CheckResult("fog", FAIL, f"foreign units on hidden plots {hidden}", evidence)
    return CheckResult(
        "fog", PASS, f"all {len(foreign)} foreign unit(s) are on visible plots", evidence
    )


CHECKS: tuple[Callable[[Civ6Backend, Lua, Options], CheckResult], ...] = (
    check_coordinates,
    check_ready_units,
    check_blockers,
    check_attack,
    check_snapshot_cost,
    check_fog,
)


def _run_all(backend: Civ6Backend, lua: Lua, opts: Options) -> list[CheckResult]:
    results = []
    for check in CHECKS:
        name = check.__name__.removeprefix("check_")
        try:
            results.append(check(backend, lua, opts))
        except Exception as exc:
            results.append(
                CheckResult(
                    name,
                    FAIL,
                    f"raised {type(exc).__name__}: {exc}",
                    {"traceback": traceback.format_exc()},
                )
            )
        backend.refresh()
    return results


def run_checks(backend: Civ6Backend, lua: Lua, opts: Options | None = None) -> list[CheckResult]:
    """Run all six checks against the game ``backend`` is already connected to."""
    backend.attach()
    return _run_all(backend, lua, opts or Options())


# Report -----------------------------------------------------------------------------


def to_markdown(results: list[CheckResult], opts: Options) -> str:
    counts = {s: sum(r.status == s for r in results) for s in (PASS, FAIL, SKIP)}
    lines = [
        "# civ6-check report",
        "",
        f"{counts[PASS]} passed, {counts[FAIL]} failed, {counts[SKIP]} skipped.",
        "",
        "Run on a throwaway save: checks 2 and 4 and `--turns` change the game. "
        f"Options: allow_orders={opts.allow_orders}, turns={opts.turns}, "
        f"allow_attack={opts.allow_attack}.",
        "",
        "| Check | Result | Reason |",
        "|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r.name} | {r.status.upper()} | {r.reason.replace('|', '/')} |")
    for r in results:
        lines += ["", f"## {r.name}: {r.status}", "", r.reason, "", "```json"]
        lines += [json.dumps(r.evidence, indent=2, default=str), "```"]
    return "\n".join(lines) + "\n"


def write_report(results: list[CheckResult], opts: Options, out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    text = to_markdown(results, opts)
    (out / "report.md").write_text(text)
    (out / "report.json").write_text(
        json.dumps(
            {"options": asdict(opts), "results": [asdict(r) for r in results]},
            indent=2,
            default=str,
        )
    )
    return text


def exit_code(results: list[CheckResult]) -> int:
    return 1 if any(r.status == FAIL for r in results) else 0
