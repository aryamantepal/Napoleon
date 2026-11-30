"""``napoleon civ6-check`` against the scripted stand-in and a fake Lua runner."""

import json
import re

from napoleon import cli
from napoleon.civ6 import check
from napoleon.civ6.backend import Civ6Backend
from napoleon.civ6.check import FAIL, PASS, SKIP, Options
from napoleon.civ6.coords import axial_to_offset
from napoleon.civ6.scripted import ScriptedSource


class FakeLua:
    """Answers the check scripts like a game with the given hex layout and visibility."""

    def __init__(self, layout="odd", visible=True, size=(40, 24)):
        self.layout, self.visible, self.size = layout, visible, size
        self.core_calls: list[bool] = []

    async def __call__(self, code, *, core=False):
        self.core_calls.append(core)
        if "GetGridSize" in code:
            return [f"SIZE|{self.size[0]}|{self.size[1]}"]
        if "GetPlotDistance" in code:
            convert = check.offset_to_axial if self.layout == "odd" else check.even_r_to_axial
            out = []
            for m in re.finditer(r"\{(\d+),(\d+),(\d+),(\d+)\}", code):
                x1, y1, x2, y2 = map(int, m.groups())
                d = check.distance(convert(x1, y1), convert(x2, y2))
                out.append(f"DIST|{x1}|{y1}|{x2}|{y2}|{d}")
            return out
        if "IsVisible" in code:
            return [
                f"VIS|{m[0]}|{m[1]}|{int(self.visible)}"
                for m in re.findall(r"\{(\d+),(\d+)\}", code)
            ]
        raise AssertionError(code)


def make(barbarian_at=(12, 9)):
    source = ScriptedSource(barbarian_at=barbarian_at)
    backend = Civ6Backend(source, {"default": "napoleon_default"}, max_turns=12)
    backend.reset("default", 0)
    return backend, source


def run(fn, backend, lua=None, **opts):
    backend.attach()
    return fn(backend, lua or FakeLua(), Options(**opts))


def test_coordinate_pairs_cover_both_rows_and_disagreeing_layouts():
    pairs = check.coordinate_pairs(20, 12)
    assert {p[1] % 2 for p in pairs} == {0, 1}
    assert any(len({*check._layouts(p[:2], p[2:])}) == 2 for p in pairs), (
        "needs pairs where odd-r and even-r disagree"
    )


def test_coordinates_pass_when_the_game_is_odd_r():
    r = run(check.check_coordinates, make()[0], FakeLua("odd"))
    assert r.status == PASS and r.evidence["odd_r_matches"]


def test_coordinates_fail_names_even_r():
    r = run(check.check_coordinates, make()[0], FakeLua("even"))
    assert r.status == FAIL and "even-r" in r.reason and r.evidence["even_r_matches"]


def test_coordinates_fail_without_a_grid_size():
    class NoSize(FakeLua):
        async def __call__(self, code, *, core=False):
            return []

    assert run(check.check_coordinates, make()[0], NoSize()).status == FAIL


def test_ready_units_skip_without_opt_in():
    backend, source = make()
    r = run(check.check_ready_units, backend)
    assert r.status == SKIP and not source.orders


def test_ready_units_pass_after_fortify_and_skip():
    backend, source = make()
    r = run(check.check_ready_units, backend, allow_orders=True)
    assert r.status == PASS
    assert [a["action"] for a in r.evidence["actions"]] == ["fortify", "skip"]
    assert r.evidence["ready_after"] == []
    assert ("fortify_unit", 2) in source.calls and ("skip_unit", 1) in source.calls


def test_ready_units_fail_when_units_stay_ready():
    backend, source = make()

    async def still_ready():
        return [65537, 65538]

    source.ready_unit_ids = still_ready
    r = run(check.check_ready_units, backend, allow_orders=True)
    assert r.status == FAIL and "still listed" in r.reason


def test_ready_units_skip_when_orders_are_refused():
    backend, source = make()

    async def refuse(i):
        return "Error: nope"

    source.fortify_unit = source.skip_unit = refuse
    assert run(check.check_ready_units, backend, allow_orders=True).status == SKIP


def test_blockers_observe_only_ends_no_turn():
    backend, source = make()
    r = run(check.check_blockers, backend)
    assert r.status == PASS and "ENDTURN_BLOCKING_UNITS" in r.evidence["types_seen"]
    assert ("end_turn",) not in source.calls and source.turn == 1


def test_blockers_flag_names_that_map_to_other():
    backend, source = make()
    r = run(check.check_blockers, backend, turns=3)
    assert source.turn >= 4
    assert r.status == PASS
    assert r.evidence["flagged_as_other"] == ["ENDTURN_BLOCKING_PANTHEON"]
    assert "ENDTURN_BLOCKING_PANTHEON" in r.reason


def test_blockers_fail_when_the_turn_will_not_end():
    backend, source = make()

    async def never() -> str:
        return "End turn blocked: something"

    source.end_turn = never
    r = run(check.check_blockers, backend, turns=1)
    assert r.status == FAIL and "did not end" in r.reason


def test_attack_skip_without_flag_or_adjacent_barbarian():
    backend, source = make()
    assert run(check.check_attack, backend).status == SKIP
    r = run(check.check_attack, backend, allow_attack=True)
    assert r.status == SKIP and "adjacent" in r.reason
    assert not any(c[0] == "attack_unit" for c in source.calls)


def test_attack_pass_when_the_barbarian_is_gone():
    backend, source = make(barbarian_at=(11, 9))
    r = run(check.check_attack, backend, allow_attack=True)
    assert r.status == PASS and r.evidence["result"]["ok"]
    assert ("attack_unit", 2, 11, 9) in source.calls


def test_attack_fail_when_nothing_changes():
    backend, source = make(barbarian_at=(11, 9))

    async def noop(i, x, y):
        return "Attack resolved"

    source.attack_unit = noop
    r = run(check.check_attack, backend, allow_attack=True)
    assert r.status == FAIL and "unchanged" in r.reason


def test_attack_pass_when_the_barbarian_survives_but_our_warrior_is_hurt():
    backend, source = make(barbarian_at=(11, 9))

    async def trade_blows(i, x, y):
        source._by_index(i).health -= 30
        return "Attack resolved"

    source.attack_unit = trade_blows
    r = run(check.check_attack, backend, allow_attack=True)
    assert r.status == PASS and "combat happened" in r.reason


def test_attack_fail_when_refused():
    backend, source = make(barbarian_at=(11, 9))

    async def refuse(i, x, y):
        return "Error: NO_ENEMY"

    source.attack_unit = refuse
    assert run(check.check_attack, backend, allow_attack=True).status == FAIL


def test_snapshot_cost_reports_timing_and_counts():
    r = run(check.check_snapshot_cost, make()[0])
    assert r.status == PASS
    assert len(r.evidence["runs_ms"]) == check.SNAPSHOT_RUNS
    assert r.evidence["units"] == 2 and r.evidence["cities"] == 0


def test_snapshot_cost_fails_when_slow(monkeypatch):
    monkeypatch.setattr(check, "SLOW_SNAPSHOT_MS", -1.0)
    assert run(check.check_snapshot_cost, make()[0]).status == FAIL


def test_fog_pass_fail_and_skip():
    backend, _ = make()
    lua = FakeLua(visible=True)
    r = run(check.check_fog, backend, lua)
    assert r.status == PASS and lua.core_calls == [True]
    assert r.evidence["foreign_units"][0]["plot"] == [12, 9]
    assert run(check.check_fog, backend, FakeLua(visible=False)).status == FAIL
    assert run(check.check_fog, make(barbarian_at=None)[0], FakeLua()).status == SKIP


def test_fog_falls_back_to_the_ingame_state():
    class OnlyInGame(FakeLua):
        async def __call__(self, code, *, core=False):
            if core:
                raise ConnectionError("no PlayersVisibility")
            return await super().__call__(code, core=core)

    r = run(check.check_fog, make()[0], OnlyInGame())
    assert r.status == PASS and r.evidence["errors"]


def test_a_raising_check_does_not_stop_the_rest():
    backend, _ = make()

    class Boom(FakeLua):
        async def __call__(self, code, *, core=False):
            if "GetGridSize" in code:
                raise RuntimeError("lua died")
            return await super().__call__(code, core=core)

    results = check.run_checks(backend, Boom(), Options())
    assert [r.name for r in results] == [
        "coordinates",
        "ready_units",
        "blockers",
        "attack",
        "snapshot_cost",
        "fog",
    ]
    assert results[0].status == FAIL and "lua died" in results[0].reason
    assert "traceback" in results[0].evidence
    assert [r.status for r in results[1:]] == [SKIP, PASS, SKIP, PASS, PASS]
    assert check.exit_code(results) == 1


def test_report_files_and_exit_code(tmp_path):
    backend, _ = make()
    opts = Options()
    results = check.run_checks(backend, FakeLua(), opts)
    text = check.write_report(results, opts, tmp_path / "out")
    assert check.exit_code(results) == 0
    assert "| coordinates | PASS |" in text and "throwaway save" in text
    assert (tmp_path / "out" / "report.md").read_text() == text
    data = json.loads((tmp_path / "out" / "report.json").read_text())
    assert [r["name"] for r in data["results"]][0] == "coordinates"
    assert data["results"][0]["evidence"]["pairs"]


def test_cli_runs_checks_and_writes_report(tmp_path, monkeypatch, capsys):
    backend, _ = make()
    backend.source.run_lua = FakeLua()
    monkeypatch.setattr("napoleon.civ6.live.connect", lambda saves, port=4318: backend)
    out = tmp_path / "rep"
    code = cli.main(["civ6-check", "--out", str(out), "--allow-orders"])
    assert code == 0
    assert "civ6-check report" in capsys.readouterr().out
    assert (out / "report.json").exists()


def test_axial_round_trip_used_by_fog_plots():
    from napoleon.civ6.coords import offset_to_axial

    assert axial_to_offset(offset_to_axial(12, 9)) == (12, 9)
