"""The checks and run header behind scripts/live-run.sh, against a fake machine.

No test connects to Civ VI or needs civ6-mcp: the game read, the process table and the git
state are all replaced through ``System``.
"""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from napoleon.civ6.preflight import (
    CIVBENCH,
    CIVBENCH_SCENARIOS,
    GAME_SEED_KEY,
    GameFacts,
    Options,
    Proc,
    Runner,
    System,
    evaluate,
    expected_settings,
    git_state,
    gpu_status,
    has_listener,
    main,
    ollama_digest,
    ollama_root,
    own_pids,
    parse_command,
    parse_header,
    parse_lsof_clients,
    parse_ollama_ps,
    parse_probe,
    parse_ps,
    parse_swap_mb,
    preflight,
    render_header,
    tuner_holders,
    wait_for_gpu,
)

GOOD_LINES = [
    "DIFFICULTY|DIFFICULTY_PRINCE",
    "MAPSCRIPT|Pangaea.lua",
    "MAPSIZE|MAPSIZE_STANDARD",
    "GRID|84x54",
    "SPEED|GAMESPEED_QUICK",
    "TURNLIMIT|330",
    "TURN|1",
    "CIV|CIVILIZATION_BABYLON",
    "LEADER|LEADER_HAMMURABI",
    f"SEED|{GAME_SEED_KEY}|123456",
    "SEED|MapConfiguration.RANDOM_SEED|?",
    "SEED|MapConfiguration.MAP_SEED|777",
]
GOOD = parse_probe(GOOD_LINES)


def with_lines(**changes: str) -> GameFacts:
    keys = {"difficulty": "DIFFICULTY", "map_script": "MAPSCRIPT", "map_size": "MAPSIZE"}
    keys |= {"speed": "SPEED", "turn_limit": "TURNLIMIT", "turn": "TURN"}
    lines = [ln for ln in GOOD_LINES if ln.split("|")[0] not in {keys[k] for k in changes}]
    return parse_probe(lines + [f"{keys[k]}|{v}" for k, v in changes.items()])


# --- the game's answer -------------------------------------------------------------------


def test_probe_lines_become_facts_with_seeds():
    assert GOOD.difficulty == "DIFFICULTY_PRINCE" and GOOD.map_size == "MAPSIZE_STANDARD"
    assert GOOD.grid == "84x54" and GOOD.civ == "CIVILIZATION_BABYLON"
    assert GOOD.game_seed == "123456"
    assert GOOD.map_seed == "777"  # the first map key that answered, skipping the "?" one
    assert GOOD.known


def test_failed_reads_stay_unknown_and_junk_lines_are_ignored():
    facts = parse_probe(["DIFFICULTY|?", "something else", "SEED|MapConfiguration.MAP_SEED|?"])
    assert facts.difficulty == "?" and facts.map_seed == "?" and facts.game_seed == "?"
    assert not facts.known
    assert not parse_probe([]).known


def test_the_probe_lua_prints_every_key_it_is_parsed_for():
    from napoleon.civ6.preflight import _PROBE_KEYS, PROBE_LUA

    for key in _PROBE_KEYS:
        assert f'say("{key}"' in PROBE_LUA
    assert PROBE_LUA.strip().endswith('print("---END---")')


# --- the settings rules --------------------------------------------------------------------


def statuses(facts: GameFacts, turns: int = 330) -> dict[str, str]:
    return {c.name: c.status for c in evaluate(facts, CIVBENCH, napoleon_turns=turns).checks}


def test_matching_settings_pass_without_warnings():
    result = evaluate(GOOD, CIVBENCH, napoleon_turns=330)
    assert not result.mismatches and result.warnings == ()
    assert set(statuses(GOOD).values()) == {"ok"}


@pytest.mark.parametrize(
    ("changes", "name"),
    [
        ({"difficulty": "DIFFICULTY_KING"}, "difficulty"),
        ({"map_script": "Continents.lua"}, "map_script"),
        ({"map_size": "MAPSIZE_SMALL"}, "map_size"),
        ({"speed": "GAMESPEED_STANDARD"}, "speed"),
        ({"turn_limit": "500"}, "turn_limit"),
    ],
)
def test_a_different_setting_is_a_mismatch(changes: dict[str, str], name: str):
    result = evaluate(with_lines(**changes), CIVBENCH, napoleon_turns=330)
    assert [c.name for c in result.mismatches] == [name]


def test_civbench_scenarios_are_chosen_by_name_and_others_get_the_general_settings():
    assert set(CIVBENCH_SCENARIOS) == {"ground_control", "snowflake", "cry_havoc"}
    assert expected_settings("default") == CIVBENCH
    gc = expected_settings("ground_control")
    assert gc.leader == "LEADER_HAMMURABI"
    assert gc.difficulty == CIVBENCH.difficulty and gc.map_size == CIVBENCH.map_size
    havoc = expected_settings("cry_havoc")
    assert (havoc.difficulty, havoc.map_size) == ("DIFFICULTY_IMMORTAL", "MAPSIZE_TINY")


def test_a_scenario_checks_the_leader_too():
    gc = CIVBENCH_SCENARIOS["ground_control"]
    assert not evaluate(GOOD, gc, napoleon_turns=330).mismatches
    other = parse_probe([*GOOD_LINES, "LEADER|LEADER_GILGAMESH"])
    assert [c.name for c in evaluate(other, gc, napoleon_turns=330).mismatches] == ["leader"]
    # The general settings take any leader.
    assert not evaluate(other, CIVBENCH, napoleon_turns=330).mismatches


SNOWFLAKE_LINES = [
    "DIFFICULTY|DIFFICULTY_KING",
    "MAPSCRIPT|Whatever.lua",
    "MAPSIZE|MAPSIZE_SMALL",
    "SPEED|GAMESPEED_QUICK",
    "TURNLIMIT|330",
    "TURN|1",
    "LEADER|LEADER_SEONDEOK",
]


def test_snowflakes_unknown_map_script_is_reported_but_never_a_mismatch():
    result = evaluate(
        parse_probe(SNOWFLAKE_LINES), CIVBENCH_SCENARIOS["snowflake"], napoleon_turns=330
    )
    assert not result.mismatches
    assert {c.name: c.status for c in result.checks}["map_script"] == "unknown"
    assert len(result.warnings) == 1 and "whatever" in result.warnings[0]
    pangaea = parse_probe([*SNOWFLAKE_LINES, "DIFFICULTY|DIFFICULTY_PRINCE"])
    result = evaluate(pangaea, CIVBENCH_SCENARIOS["snowflake"], napoleon_turns=330)
    assert [c.name for c in result.mismatches] == ["difficulty"]


def test_map_script_matches_whatever_the_path_and_case():
    for raw in ("Pangaea", "pangaea.lua", "Maps/Pangaea.lua", "C:\\x\\PANGAEA.LUA"):
        assert statuses(with_lines(map_script=raw))["map_script"] == "ok"


def test_unknown_reads_warn_but_never_mismatch():
    result = evaluate(parse_probe(["TURN|1"]), CIVBENCH, napoleon_turns=330)
    assert not result.mismatches
    assert len(result.warnings) == 5 and "difficulty could not be read" in result.warnings[0]


def test_no_turn_limit_in_the_game_is_a_warning_not_a_mismatch():
    result = evaluate(with_lines(turn_limit="0"), CIVBENCH, napoleon_turns=330)
    assert not result.mismatches
    assert any("no turn limit" in w for w in result.warnings)


def test_attaching_mid_game_warns_and_a_start_past_the_limit_is_a_mismatch():
    assert evaluate(with_lines(turn="1"), CIVBENCH, napoleon_turns=330).warnings == ()
    mid = evaluate(with_lines(turn="85"), CIVBENCH, napoleon_turns=330)
    assert not mid.mismatches and any("mid-game" in w and "85" in w for w in mid.warnings)
    late = evaluate(with_lines(turn="330"), CIVBENCH, napoleon_turns=330)
    assert [c.name for c in late.mismatches] == ["start_turn"]


def test_napoleons_own_turn_limit_must_match_too():
    assert [c.name for c in evaluate(GOOD, CIVBENCH, napoleon_turns=100).mismatches] == [
        "napoleon_turns"
    ]


# --- processes, ports and the GPU --------------------------------------------------------


PS = """\
    1     0 /sbin/launchd
  100     1 /Applications/Terminal.app/Contents/MacOS/Terminal
  200   100 -zsh
  300   200 bash scripts/live-run.sh greedy
  310   300 /v/py -m napoleon.civ6.preflight -- /v/py -m napoleon.cli run --backend civ6
  400     1 /v/bin/python -m napoleon.cli run --backend civ6 --attach --agent greedy --turns 330
  410   400 caffeinate -i /v/bin/python -m napoleon.cli run --backend civ6 --attach
  420     1 /v/bin/napoleon run --backend=civ6 --agent mastaba
  430     1 /v/bin/python -m napoleon.cli run --backend fake --agent greedy
  440     1 /v/bin/python -m napoleon.cli run --backend civ6-scripted --agent greedy
  450     1 /v/bin/napoleon civ6-check --turns 5
  500     1 /v/bin/civ-mcp
  510     1 /v/bin/python -m civ_mcp
  520     1 uv --directory /x/civ6-mcp run civ-mcp
  600     1 /opt/FireTuner/FireTuner.exe
  700   200 grep civ6-mcp FireTuner napoleon run --backend civ6
  800     1 /v/bin/python -m experiments.run experiments/opus/x
  810     1 /v/bin/python -m napoleon.cli finetune sft --out a
  820     1 /v/bin/python -m mlx_lm.lora --model m
"""


def test_ps_output_parses_and_own_ancestry_is_found():
    procs = parse_ps(PS)
    assert len(procs) == 19 and procs[0] == Proc(1, 0, "/sbin/launchd")
    assert own_pids(procs, 310) == {310, 300, 200, 100, 1}


def test_live_napoleon_mcp_servers_and_firetuner_hold_the_tuner():
    procs = parse_ps(PS)
    holders = tuner_holders(procs, own_pids(procs, 310))
    assert set(holders) == {400, 410, 420, 450, 500, 510, 520, 600}
    assert holders[450] == "napoleon run against Civ VI"
    assert holders[500] == "civ6-mcp MCP server"
    assert holders[600] == "FireTuner"


def test_paths_and_files_that_only_name_civ6_mcp_or_firetuner_are_not_holders():
    procs = parse_ps(
        "  10 1 uv --directory /Users/x/src/civ6-mcp run pytest -q\n"
        "  11 1 /usr/bin/python3 /x/firetuner_notes.py\n"
        "  12 1 /usr/bin/python3 /x/.venv/bin/civ-mcp\n"
        "  13 1 uvx civ6-mcp\n"
        "  14 1 wine /games/FireTuner.exe\n"
    )
    assert set(tuner_holders(procs, set())) == {12, 13, 14}


def test_this_script_and_its_own_preflight_are_never_listed():
    procs = parse_ps(PS)
    assert 310 in tuner_holders(procs, set())  # it would match, were it not skipped
    assert 310 not in tuner_holders(procs, own_pids(procs, 310))


LSOF_CLIENTS = """\
COMMAND     PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME
Civ6_Exe   9001 me    40u  IPv4 0x1      0t0  TCP 127.0.0.1:4318 (LISTEN)
Civ6_Exe   9001 me    41u  IPv4 0x2      0t0  TCP 127.0.0.1:4318->127.0.0.1:51000 (ESTABLISHED)
python3.1  7777 me    5u   IPv4 0x3      0t0  TCP 127.0.0.1:51000->127.0.0.1:4318 (ESTABLISHED)
"""


def test_lsof_clients_leave_out_the_game_itself():
    assert parse_lsof_clients(LSOF_CLIENTS) == {7777: "python3.1 connected to the tuner port"}
    assert parse_lsof_clients("") == {}


def test_lsof_clients_leave_out_the_steam_child_process():
    # lsof cuts Civ6_Exe_Child to 9 characters.
    text = (
        "COMMAND     PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\n"
        "Civ6_Exe_ 78415 me  112u  IPv4 0x1      0t0  TCP 127.0.0.1:4318 (LISTEN)\n"
    )
    assert parse_lsof_clients(text) == {}


def test_a_listener_is_any_line_after_the_header():
    assert has_listener(LSOF_CLIENTS)
    assert not has_listener("")
    assert not has_listener("COMMAND PID USER\n")


OLLAMA_PS = """\
NAME        ID            SIZE    PROCESSOR  CONTEXT  UNTIL
qwen3:8b    500a1f067a9f  6.9 GB  100% GPU   4096     4 minutes from now
"""
SWAP = "vm.swapusage: total = 4096.00M  used = 3072.50M  free = 1023.50M  (encrypted)"


def test_ollama_ps_and_swap_parse():
    assert parse_ollama_ps(OLLAMA_PS) == ["qwen3:8b"]
    assert parse_ollama_ps("NAME ID SIZE PROCESSOR UNTIL\n") == []
    assert parse_swap_mb(SWAP) == 3072.5
    assert parse_swap_mb("vm.swapusage: total = 1.00G  used = 1.50G  free = 0.00M") == 1536.0
    assert parse_swap_mb("") is None


def test_gpu_is_busy_for_a_loaded_model_or_an_experiment_but_swap_only_warns():
    procs = parse_ps(PS)
    busy, warnings = gpu_status(ollama_ps=OLLAMA_PS, procs=procs, swap=SWAP, skip={310, 300})
    text = " ".join(busy)
    assert "qwen3:8b" in text and "pid 800" in text and "pid 810" in text and "pid 820" in text
    assert len(busy) == 4 and "swap" in warnings[0]
    free, quiet = gpu_status(ollama_ps="NAME\n", procs=[], swap="", skip=set())
    assert free == [] and quiet == []


def test_gpu_wait_polls_until_free_and_gives_up_when_told_or_out_of_time():
    answers = [["busy"], ["busy"], []]
    said: list[str] = []
    slept: list[float] = []
    assert wait_for_gpu(
        lambda: answers.pop(0),
        wait=True,
        limit_s=100,
        interval_s=10,
        say=said.append,
        sleep=slept.append,
    )
    assert slept == [10, 10] and any("waiting 10 s" in s for s in said)
    assert not wait_for_gpu(
        lambda: ["busy"],
        wait=False,
        limit_s=100,
        interval_s=10,
        say=said.append,
        sleep=slept.append,
    )
    ticks = iter(range(0, 1000, 60))
    assert not wait_for_gpu(
        lambda: ["busy"],
        wait=True,
        limit_s=100,
        interval_s=60,
        say=said.append,
        sleep=slept.append,
        clock=lambda: float(next(ticks)),
    )


# --- ollama and git ------------------------------------------------------------------------


TAGS = json.dumps(
    {"models": [{"name": "qwen3:8b", "digest": "abc123"}, {"name": "llama3:latest", "digest": "d"}]}
).encode()


def test_ollama_digest_and_root():
    assert ollama_digest(TAGS, "qwen3:8b") == "abc123"
    assert ollama_digest(TAGS, "llama3") == "d"  # a bare name means :latest
    assert ollama_digest(TAGS, "qwen3:14b") is None
    assert ollama_root("http://localhost:11434/v1") == "http://localhost:11434"
    assert ollama_root("http://h:1/v1/") == "http://h:1"


def fake_git(dirty: str = "", head: str = "a" * 40) -> Runner:
    def run(cmd: Sequence[str]) -> str:
        if "status" in cmd:
            return dirty
        return head + "\n" if "HEAD" in cmd and "--abbrev-ref" not in cmd else "main\n"

    return run


def test_git_state_reports_the_commit_and_modified_tracked_files():
    clean = git_state(fake_git(), Path("."))
    assert clean.hash == "a" * 40 and clean.branch == "main" and not clean.dirty
    dirty = git_state(fake_git(" M src/a.py\nM  b.py\n"), Path("."))
    assert dirty.dirty and dirty.dirty_files == ("src/a.py", "b.py")
    # The run imports from src/, so an untracked file there counts; one elsewhere does not.
    new = git_state(fake_git("?? src/napoleon/x.py\n?? notes.txt\n"), Path("."))
    assert new.dirty and new.dirty_files == ("src/napoleon/x.py",)
    assert not git_state(fake_git("?? notes.txt\n"), Path(".")).dirty
    with pytest.raises(RuntimeError):
        git_state(fake_git(head=""), Path("."))


# --- the whole preflight, on a fake machine ------------------------------------------------


class Machine:
    """A fake Mac: its process table, ports, git checkout, Ollama and Civ VI."""

    def __init__(self) -> None:
        self.civ_pids = "9001\n"
        self.listening = True
        self.ps = "    1     0 /sbin/launchd\n 5000 1 /bin/zsh\n"
        self.clients = ""
        self.dirty = ""
        self.ollama_ps = "NAME ID SIZE PROCESSOR UNTIL\n"
        self.swap = "vm.swapusage: total = 2048.00M  used = 10.00M  free = 2038.00M"
        self.tags = TAGS
        self.game: list[str] | Exception = GOOD_LINES
        self.reads = 0
        self.sleeps: list[float] = []
        self.ps_after_polls: dict[int, str] = {}
        self.polls = 0

    def run(self, cmd: Sequence[str]) -> str:
        name = cmd[0]
        if name == "git":
            return fake_git(self.dirty)(cmd)
        if name == "pgrep":
            return self.civ_pids
        if name == "lsof":
            if "-sTCP:LISTEN" in cmd:
                return LSOF_CLIENTS if self.listening else ""
            return self.clients
        if name == "ps":
            self.polls += 1
            return self.ps_after_polls.get(self.polls, self.ps)
        if name == "ollama":
            return self.ollama_ps if self.polls < 3 else "NAME\n"
        if name == "sysctl":
            return self.swap
        raise AssertionError(f"unexpected command {cmd}")

    def read_game(self, host: str, port: int) -> list[str]:
        self.reads += 1
        assert (host, port) == ("127.0.0.1", 4318)
        if isinstance(self.game, Exception):
            raise self.game
        return self.game

    def system(self) -> System:
        return System(
            run=self.run,
            http_get=lambda url: self.tags,
            read_game=self.read_game,
            sleep=self.sleeps.append,
            clock=lambda: 0.0,
            now=lambda: datetime(2026, 12, 6, 12, 0, tzinfo=UTC),
            pid=5000,
        )


def command(agent: str = "greedy", *extra: str) -> list[str]:
    model = ["--model", "qwen3:8b"] if agent == "mastaba" else []
    return [
        "/v/bin/python", "-m", "napoleon.cli", "run", "--backend", "civ6", "--attach",
        "--agent", agent, "--turns", "330", *model, "--out", f"runs/{agent}/x.jsonl", *extra,
    ]  # fmt: skip


def go(
    machine: Machine, agent: str = "greedy", extra: Sequence[str] = (), **opts: object
) -> tuple[bool, dict, list[str]]:
    said: list[str] = []
    cmd = command(agent, *extra)
    options = Options(agent=agent, repo=Path("/repo"), src=Path("/repo/src"), **opts)
    ok, header = preflight(options, parse_command(cmd), cmd, machine.system(), said.append)
    return ok, header, said


def test_a_good_greedy_setup_passes_and_the_game_connection_is_used_once():
    m = Machine()
    ok, header, said = go(m)
    assert ok and m.reads == 1
    assert m.sleeps == [1.0]  # the tuner gets a moment to free its connection
    assert not any(s.startswith("[FAIL]") for s in said)
    assert header["agent"] == "greedy" and header["model"] == "none"
    assert header["model_digest"] is None and header["overrides"] == []
    assert header["settings"]["game"]["difficulty"] == "DIFFICULTY_PRINCE"
    assert header["seeds"] == {
        "napoleon": 0,
        "game": "123456",
        "map": "777",
        "probed": dict(GOOD.seeds),
    }
    assert header["commit"] == {
        "hash": "a" * 40,
        "branch": "main",
        "dirty": False,
        "dirty_files": [],
    }
    assert header["command"].startswith("PYTHONPATH=/repo/src /v/bin/python -m napoleon.cli run")
    assert "--agent greedy --turns 330" in header["command"]
    assert header["started_utc"] == "2026-12-06T12:00:00Z"


@pytest.mark.parametrize(
    ("scenario", "leader", "difficulty", "size"),
    [
        ("ground_control", "LEADER_HAMMURABI", "DIFFICULTY_PRINCE", "MAPSIZE_STANDARD"),
        ("cry_havoc", "LEADER_GILGAMESH", "DIFFICULTY_IMMORTAL", "MAPSIZE_TINY"),
        ("snowflake", "LEADER_SEONDEOK", "DIFFICULTY_KING", "MAPSIZE_SMALL"),
    ],
)
def test_the_commands_civbench_scenario_sets_what_the_game_is_checked_against(
    scenario: str, leader: str, difficulty: str, size: str
):
    m = Machine()
    ok, header, said = go(m, extra=["--scenario", scenario])
    assert f"[info] checking the game against CivBench's {scenario} scenario" in said
    assert header["settings"]["scenario"] == scenario
    assert header["settings"]["expected"]["leader"] == leader
    # GOOD is a Ground Control game: the other two scenarios refuse it.
    assert ok == (scenario == "ground_control")
    m.game = [
        f"DIFFICULTY|{difficulty}",
        "MAPSCRIPT|Pangaea.lua",
        f"MAPSIZE|{size}",
        "SPEED|GAMESPEED_QUICK",
        "TURNLIMIT|330",
        "TURN|1",
        f"LEADER|{leader}",
    ]
    ok, header, said = go(m, extra=["--scenario", scenario])
    assert ok, said
    if scenario == "snowflake":
        assert header["settings"]["checks"]["map_script"] == "unknown"


def test_civ_not_running_or_port_closed_stops_before_connecting():
    m = Machine()
    m.civ_pids, m.listening = "", False
    ok, header, said = go(m)
    assert not ok and m.reads == 0
    fails = [s for s in said if s.startswith("[FAIL]")]
    assert any("not running" in s for s in fails) and any("4318 is not open" in s for s in fails)


def test_a_dry_run_reports_a_missing_game_as_info_and_never_connects():
    m = Machine()
    m.civ_pids, m.listening = "", False
    ok, header, said = go(m, dry_run=True)
    assert ok and m.reads == 0 and header["dry_run"] is True
    assert any("dry run: a live run would stop here" in s for s in said)
    assert header["settings"]["checks"]["napoleon_turns"] == "ok"
    assert header["settings"]["game"]["difficulty"] == "?"


def test_a_dry_run_still_fails_on_a_dirty_tree_or_a_wrong_turn_limit():
    m = Machine()
    m.dirty = " M src/napoleon/cli.py\n"
    assert not go(m, dry_run=True)[0]
    ok, _, said = go(Machine(), extra=["--turns", "100"], dry_run=True)
    assert not ok and any("napoleon_turns" in s for s in said)


def test_another_tuner_holder_stops_the_run_and_lists_its_pid():
    m = Machine()
    m.ps += " 6000 1 /v/bin/python -m napoleon.cli run --backend civ6 --attach\n"
    m.clients = LSOF_CLIENTS
    ok, _, said = go(m)
    assert not ok and m.reads == 0
    failure = next(s for s in said if "hold the tuner connection" in s)
    assert "pid 6000" in failure and "pid 7777" in failure


def test_a_game_setting_mismatch_stops_unless_overridden_and_then_is_recorded():
    m = Machine()
    m.game = [ln for ln in GOOD_LINES if not ln.startswith("DIFFICULTY")] + [
        "DIFFICULTY|DIFFICULTY_DEITY"
    ]
    ok, _, said = go(m)
    assert not ok and any(
        "difficulty: wanted DIFFICULTY_PRINCE, game has DIFFICULTY_DEITY" in s for s in said
    )
    ok, header, _ = go(m, allow_mismatch=True)
    assert ok and header["overrides"] == ["allow_mismatch:difficulty"]
    assert header["settings"]["checks"]["difficulty"] == "mismatch"


def test_a_mid_game_attach_is_a_warning_recorded_in_the_header():
    m = Machine()
    m.game = [ln for ln in GOOD_LINES if not ln.startswith("TURN|")] + ["TURN|85"]
    ok, header, _ = go(m)
    assert ok and any("mid-game" in w for w in header["warnings"])
    assert header["settings"]["game"]["turn"] == "85"


def test_a_dirty_tree_is_refused_unless_allowed_and_then_recorded():
    m = Machine()
    m.dirty = " M src/napoleon/cli.py\n"
    ok, _, said = go(m)
    assert not ok and any("differs from commit" in s for s in said)
    ok, header, _ = go(m, allow_dirty=True)
    assert ok and header["overrides"] == ["allow_dirty"]
    assert header["commit"]["dirty"] and header["commit"]["dirty_files"] == ["src/napoleon/cli.py"]


def test_a_failed_attach_stops_the_run_with_the_reason():
    m = Machine()
    m.game = ConnectionError("Cannot connect to Civ 6 at 127.0.0.1:4318")
    ok, _, said = go(m)
    assert not ok and any("cannot attach" in s and "ConnectionError" in s for s in said)
    m.game = []
    ok, _, said = go(m)
    assert not ok and any("none of the reads came back" in s for s in said)


def test_mastaba_records_the_model_digest_and_waits_for_the_gpu():
    m = Machine()
    m.ollama_ps = OLLAMA_PS  # busy until the third poll
    ok, header, said = go(m, agent="mastaba", poll_s=5.0)
    assert ok
    assert header["model"] == "qwen3:8b" and header["model_digest"] == "abc123"
    assert header["llm_base_url"] == "http://localhost:11434/v1"
    assert any(s.startswith("GPU busy: ollama has a model loaded") for s in said)
    assert 5.0 in m.sleeps
    assert "--model qwen3:8b" in header["command"]


def test_mastaba_with_no_wait_stops_on_a_busy_gpu():
    m = Machine()
    m.ollama_ps = OLLAMA_PS
    ok, _, said = go(m, agent="mastaba", wait=False)
    assert not ok and any("the GPU is busy" in s for s in said)


def test_mastaba_stops_if_the_model_is_not_pulled_or_ollama_is_down():
    m = Machine()
    m.tags = json.dumps({"models": []}).encode()
    ok, _, said = go(m, agent="mastaba")
    assert not ok and any("not pulled" in s and "ollama pull qwen3:8b" in s for s in said)

    def down(url: str) -> bytes:
        raise OSError("connection refused")

    system = m.system()
    system.http_get = down
    cmd = command("mastaba")
    said = []
    ok, _ = preflight(
        Options(agent="mastaba", repo=Path("/repo")), parse_command(cmd), cmd, system, said.append
    )
    assert not ok and any("cannot reach Ollama" in s for s in said)


def test_after_a_gpu_wait_the_game_is_checked_and_read_again_for_the_header():
    m = Machine()
    m.ollama_ps = OLLAMA_PS  # busy until the third poll
    later = [ln for ln in GOOD_LINES if not ln.startswith("TURN|")] + ["TURN|2"]
    reads = iter([GOOD_LINES, later])

    def read_game(host: str, port: int) -> list[str]:
        m.reads += 1
        return next(reads)

    system = m.system()
    system.read_game = read_game
    cmd = command("mastaba")
    said: list[str] = []
    options = Options(agent="mastaba", repo=Path("/repo"), poll_s=5.0)
    ok, header = preflight(options, parse_command(cmd), cmd, system, said.append)
    assert ok and m.reads == 2
    assert header["settings"]["game"]["turn"] == "2"  # the second read, as the run starts
    assert any("checking the game again" in s for s in said)


def test_a_tuner_holder_that_appears_during_the_gpu_wait_stops_the_run():
    m = Machine()
    m.ollama_ps = OLLAMA_PS  # busy until the third poll
    m.ps_after_polls = {4: m.ps + " 6000 1 /v/bin/python -m napoleon.cli run --backend civ6\n"}
    ok, _, said = go(m, agent="mastaba", poll_s=5.0)
    assert not ok and m.reads == 1
    assert any("hold the tuner connection" in s and "pid 6000" in s for s in said)


def test_the_gpu_is_not_waited_on_while_the_game_setup_is_wrong():
    m = Machine()
    m.ollama_ps = OLLAMA_PS
    m.civ_pids = ""
    ok, _, said = go(m, agent="mastaba")
    assert not ok and not any("waiting" in s for s in said)


def test_the_run_command_must_be_a_civ6_attach_run():
    with pytest.raises(ValueError, match="--backend civ6 --attach"):
        parse_command(["python", "-m", "napoleon.cli", "run", "--backend", "fake"])


# --- the header ----------------------------------------------------------------------------


def test_the_header_survives_a_round_trip_through_a_log_file():
    m = Machine()
    _, header, _ = go(m, agent="mastaba")
    text = render_header(header)
    lines = text.splitlines()
    assert lines[0].startswith("# --- napoleon run header") and lines[-1].startswith("# --- end")
    assert all(line.startswith("#") for line in lines)
    log = text + "napoleon output follows\n{}\n"
    assert parse_header(log) == header


def test_main_writes_the_header_first_and_refuses_to_overwrite_a_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    m = Machine()
    log = tmp_path / "runs" / "baseline" / "greedy-x.log"
    out = str(log.with_suffix(".jsonl"))
    argv = ["--agent", "greedy", "--log", str(log), "--repo", "/repo", "--"]
    argv += command("greedy", "--out", out)
    assert main(argv, m.system()) == 0
    header = parse_header(log.read_text())
    assert header["agent"] == "greedy" and header["dry_run"] is False
    assert log.read_text().startswith("# --- napoleon run header")
    with pytest.raises(FileExistsError):
        main(argv, m.system())


def test_main_writes_no_log_when_a_check_fails_or_on_a_dry_run(tmp_path: Path):
    log = tmp_path / "x.log"
    base = ["--agent", "greedy", "--log", str(log), "--repo", "/repo"]
    run = command("greedy", "--out", str(tmp_path / "x.jsonl"))
    broken = Machine()
    broken.civ_pids = ""
    assert main([*base, "--", *run], broken.system()) == 1
    assert main([*base, "--dry-run", "--", *run], Machine().system()) == 0
    assert not log.exists()


def test_main_refuses_a_command_whose_agent_or_run_file_is_not_the_scripts(tmp_path: Path):
    log = tmp_path / "greedy-x.log"
    base = ["--agent", "greedy", "--log", str(log), "--repo", "/repo", "--dry-run", "--"]
    out = ["--out", str(log.with_suffix(".jsonl"))]
    with pytest.raises(SystemExit):  # an extra --agent would run mastaba under greedy's header
        main([*base, *command("greedy", *out, "--agent", "mastaba")], Machine().system())
    with pytest.raises(SystemExit):  # an extra --out would part the run file from its log
        main([*base, *command("greedy", "--out", "/tmp/elsewhere.jsonl")], Machine().system())
    assert main([*base, *command("greedy", *out)], Machine().system()) == 0


def test_parse_command_reads_the_flags_napoleon_will_use():
    args = parse_command(command("mastaba"))
    assert args.agent == "mastaba" and args.model == "qwen3:8b" and args.turns == 330
    assert args.seed == 0 and args.port == 4318 and args.attach


def test_preflight_continue_checks_run_file_turn_and_appends_to_existing_log(tmp_path: Path):
    from napoleon.agents import GreedyAgent
    from napoleon.env import CivEnv
    from napoleon.fake import FakeCivGame
    from napoleon.runner import run_game

    log = tmp_path / "greedy-x.log"
    run_file = tmp_path / "greedy-x.jsonl"
    log.write_text("# earlier run\n", encoding="utf-8")

    # An unfinished run file at turn > 1.
    env = CivEnv(FakeCivGame(max_turns=20))
    run_game(env, GreedyAgent(), run_file, backend="fake", seed=0, max_steps=20)
    stopped_turn = env.observe().turn
    assert stopped_turn > 1

    cmd = [
        "/v/bin/python",
        "-m",
        "napoleon.cli",
        "run",
        "--backend",
        "civ6",
        "--attach",
        "--agent",
        "greedy",
        "--turns",
        "330",
        "--continue",
        str(run_file),
    ]
    base = ["--agent", "greedy", "--log", str(log), "--repo", "/repo", "--"]

    # Game turn behind the recorded run fails preflight.
    behind = Machine()
    behind.game = [ln for ln in GOOD_LINES if not ln.startswith("TURN|")] + ["TURN|1"]
    assert main([*base, *cmd], behind.system()) == 1

    # Game turn equal to recorded turn passes and appends the header to the existing log.
    m = Machine()
    m.game = [ln for ln in GOOD_LINES if not ln.startswith("TURN|")] + [f"TURN|{stopped_turn}"]
    assert main([*base, *cmd], m.system()) == 0
    text = log.read_text(encoding="utf-8")
    assert text.startswith("# earlier run\n")
    assert parse_header(text)["continue"] is True
    assert parse_header(text)["run_file"] == str(run_file)

    # A finished run file (footer reason == done) fails preflight.
    run_game(env, GreedyAgent(), run_file, backend="fake", seed=0, continue_run=True)
    assert main([*base, *cmd], m.system()) == 1
