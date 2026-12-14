"""Checks and the run header for a live Civ VI run, driven by ``scripts/live-run.sh``.

The script runs ``python -m napoleon.civ6.preflight`` before it starts ``napoleon run``. This
module checks that the game is up and attachable, that its settings are the ones the run
claims (CivBench's Prince, Pangaea, Standard, Quick, 330 turns, or one of its three scenarios
when the command names it with ``--scenario``), that nothing else holds the
single FireTuner connection, that the commit is clean and, for an LLM agent, that the shared
GPU is free. It then writes the run header that goes at the top of the run log.

Everything that touches the machine goes through ``System``, so the rules are tested with
fakes. The live path (``read_game``) imports civ6-mcp lazily and has not run against the base
game yet: every read in ``PROBE_LUA`` is wrapped in ``pcall`` and prints ``?`` when it fails.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

UNKNOWN = "?"
HEADER_START = "# --- napoleon run header (json) ---"
HEADER_END = "# --- end run header ---"
HEADER_VERSION = 1

# Expected GPU-sharing thresholds: swap is reported above this, never waited on, because
# swap lingers long after the load that caused it is gone.
SWAP_WARN_MB = 2048.0


@dataclass(frozen=True)
class Settings:
    """What a run claims to be. Type names, not localized labels, so the game's language
    does not matter."""

    difficulty: str
    map_script: str | None  # lowercase script name without the .lua; None: not known yet
    map_size: str
    speed: str
    turn_limit: int
    leader: str | None = None  # None: any leader


CIVBENCH = Settings(
    difficulty="DIFFICULTY_PRINCE",
    map_script="pangaea",
    map_size="MAPSIZE_STANDARD",
    speed="GAMESPEED_QUICK",
    turn_limit=330,
)

# CivBench's three scenarios (civ6-mcp's evals/scenarios.py at b7b07ea), checked when the napoleon
# command has ``--scenario NAME``. The leaders are the type names in civ6-mcp's saves; the leader
# stands in for the civilization, whose type name (Babylon's is CIVILIZATION_BABYLON_STK in the
# save) has not been read from a live game.
CIVBENCH_SCENARIOS: dict[str, Settings] = {
    "ground_control": Settings(
        difficulty="DIFFICULTY_PRINCE",
        map_script="pangaea",
        map_size="MAPSIZE_STANDARD",
        speed="GAMESPEED_QUICK",
        turn_limit=330,
        leader="LEADER_HAMMURABI",
    ),
    # TODO(#96): the Six-Armed Snowflake map script's file name is not in 0B_SNOWFLAKE's
    # readable strings and no live game has loaded it, so map_script is not checked yet. Load
    # the save, read MAPSCRIPT from the run header, and put it here. Snowflake also enables
    # domination victory only, which nothing checks yet.
    "snowflake": Settings(
        difficulty="DIFFICULTY_KING",
        map_script=None,
        map_size="MAPSIZE_SMALL",
        speed="GAMESPEED_QUICK",
        turn_limit=330,
        leader="LEADER_SEONDEOK",
    ),
    "cry_havoc": Settings(
        difficulty="DIFFICULTY_IMMORTAL",
        map_script="pangaea",
        map_size="MAPSIZE_TINY",
        speed="GAMESPEED_QUICK",
        turn_limit=330,
        leader="LEADER_GILGAMESH",
    ),
}


def expected_settings(scenario: str) -> Settings:
    """What a run of ``scenario`` must be played on: a CivBench scenario's own settings, or
    CivBench's general ones for any other scenario name."""
    return CIVBENCH_SCENARIOS.get(scenario, CIVBENCH)


# Run in the InGame state (civ6-mcp's execute_write), which has Locale, GameInfo and the
# configuration tables. It only reads. Each value is read on its own so one bad API prints
# "?" instead of losing the rest. The map seed's key name is not known for sure, so several
# are tried and all are recorded.
PROBE_LUA = """
local me = Game.GetLocalPlayer()
local function say(key, fn)
    local ok, v = pcall(fn)
    if not ok or v == nil then v = "?" end
    print(key .. "|" .. tostring(v))
end
say("DIFFICULTY", function()
    local hash = PlayerConfigurations[me]:GetHandicapTypeID()
    for d in GameInfo.Difficulties() do
        if GameConfiguration.MakeHash(d.DifficultyType) == hash then return d.DifficultyType end
    end
end)
say("MAPSCRIPT", function() return MapConfiguration.GetScript() end)
say("MAPSIZE", function()
    local w, h = Map.GetGridSize()
    for row in GameInfo.Maps() do
        if row.GridWidth == w and row.GridHeight == h then return row.MapSizeType end
    end
end)
say("GRID", function() local w, h = Map.GetGridSize() return w .. "x" .. h end)
say("SPEED", function() return GameInfo.GameSpeeds[Game.GetGameSpeedType()].GameSpeedType end)
say("TURNLIMIT", function() return GameConfiguration.GetValue("GAME_MAX_TURNS") end)
say("TURN", function() return Game.GetCurrentGameTurn() end)
say("CIV", function() return PlayerConfigurations[me]:GetCivilizationTypeName() end)
say("LEADER", function() return PlayerConfigurations[me]:GetLeaderTypeName() end)
say("SEED|GameConfiguration.GAME_SYNC_RANDOM_SEED", function()
    return GameConfiguration.GetValue("GAME_SYNC_RANDOM_SEED")
end)
say("SEED|MapConfiguration.RANDOM_SEED", function()
    return MapConfiguration.GetValue("RANDOM_SEED")
end)
say("SEED|MapConfiguration.MAP_SEED", function()
    return MapConfiguration.GetValue("MAP_SEED")
end)
say("SEED|GameConfiguration.MAP_SYNC_RANDOM_SEED", function()
    return GameConfiguration.GetValue("MAP_SYNC_RANDOM_SEED")
end)
print("---END---")
"""

GAME_SEED_KEY = "GameConfiguration.GAME_SYNC_RANDOM_SEED"


@dataclass(frozen=True)
class GameFacts:
    """Settings read from the game. ``?`` marks a read that failed."""

    difficulty: str = UNKNOWN
    map_script: str = UNKNOWN
    map_size: str = UNKNOWN
    grid: str = UNKNOWN
    speed: str = UNKNOWN
    turn_limit: str = UNKNOWN
    turn: str = UNKNOWN
    civ: str = UNKNOWN
    leader: str = UNKNOWN
    seeds: Mapping[str, str] = field(default_factory=dict)

    @property
    def known(self) -> bool:
        """True if any read came back."""
        values = [getattr(self, name) for name in _PROBE_KEYS.values()] + list(self.seeds.values())
        return any(v != UNKNOWN for v in values)

    @property
    def game_seed(self) -> str:
        return self.seeds.get(GAME_SEED_KEY, UNKNOWN)

    @property
    def map_seed(self) -> str:
        """The first map seed key that answered, or ``?``."""
        for key, value in self.seeds.items():
            if key != GAME_SEED_KEY and value != UNKNOWN:
                return value
        return UNKNOWN


_PROBE_KEYS = {
    "DIFFICULTY": "difficulty",
    "MAPSCRIPT": "map_script",
    "MAPSIZE": "map_size",
    "GRID": "grid",
    "SPEED": "speed",
    "TURNLIMIT": "turn_limit",
    "TURN": "turn",
    "CIV": "civ",
    "LEADER": "leader",
}


def parse_probe(lines: Sequence[str]) -> GameFacts:
    """Parse the ``KEY|value`` lines ``PROBE_LUA`` prints. Unknown lines are ignored."""
    values: dict[str, str] = {}
    seeds: dict[str, str] = {}
    for line in lines:
        head, _, rest = line.strip().partition("|")
        if head == "SEED":
            label, _, value = rest.partition("|")
            seeds[label] = value or UNKNOWN
        elif head in _PROBE_KEYS:
            values[_PROBE_KEYS[head]] = rest or UNKNOWN
    return GameFacts(seeds=seeds, **values)


def _script_name(raw: str) -> str:
    name = raw.replace("\\", "/").rsplit("/", 1)[-1]
    return name.lower().removesuffix(".lua")


def _int(raw: str) -> int | None:
    try:
        return int(float(raw))
    except ValueError:
        return None


@dataclass(frozen=True)
class Check:
    name: str
    expected: str
    actual: str
    status: Literal["ok", "mismatch", "unknown"]


@dataclass(frozen=True)
class Evaluation:
    checks: tuple[Check, ...]
    warnings: tuple[str, ...]

    @property
    def mismatches(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if c.status == "mismatch")


def evaluate(facts: GameFacts, expected: Settings, *, napoleon_turns: int) -> Evaluation:
    """Compare the game with the expected settings.

    A definite difference is a mismatch. A read that failed is unknown and only a warning.
    ``napoleon_turns`` is the absolute turn napoleon stops at.
    """
    checks: list[Check] = []
    warnings: list[str] = []

    def add(name: str, want: str, got: str, same: bool) -> None:
        status: Literal["ok", "mismatch", "unknown"]
        status = "unknown" if got == UNKNOWN else ("ok" if same else "mismatch")
        checks.append(Check(name, want, got, status))

    add(
        "difficulty", expected.difficulty, facts.difficulty, facts.difficulty == expected.difficulty
    )
    got_script = facts.map_script if facts.map_script == UNKNOWN else _script_name(facts.map_script)
    if expected.map_script is None:
        checks.append(Check("map_script", UNKNOWN, got_script, "unknown"))
        warnings.append(
            f"map_script is not checked: this scenario's script name is not known yet (the "
            f"game has {got_script}; record it in CIVBENCH_SCENARIOS)"
        )
    else:
        add("map_script", expected.map_script, got_script, got_script == expected.map_script)
    add("map_size", expected.map_size, facts.map_size, facts.map_size == expected.map_size)
    add("speed", expected.speed, facts.speed, facts.speed == expected.speed)
    if expected.leader is not None:
        add("leader", expected.leader, facts.leader, facts.leader == expected.leader)

    limit = _int(facts.turn_limit)
    if limit is None or limit == 0:
        checks.append(Check("turn_limit", str(expected.turn_limit), facts.turn_limit, "unknown"))
        if limit == 0:
            warnings.append(
                "the game sets no turn limit (GAME_MAX_TURNS is 0): it ends at the speed's own "
                f"length, and napoleon stops at turn {napoleon_turns}"
            )
    else:
        add("turn_limit", str(expected.turn_limit), str(limit), limit == expected.turn_limit)

    same = napoleon_turns == expected.turn_limit
    checks.append(
        Check(
            "napoleon_turns",
            str(expected.turn_limit),
            str(napoleon_turns),
            "ok" if same else "mismatch",
        )
    )

    turn = _int(facts.turn)
    if turn is not None and turn >= napoleon_turns:
        checks.append(Check("start_turn", f"below {napoleon_turns}", str(turn), "mismatch"))
    elif turn is not None and turn > 1:
        warnings.append(f"attaching mid-game: the game is at turn {turn}, not turn 1")
    for check in checks:
        if check.status == "unknown" and check.expected != UNKNOWN:
            warnings.append(
                f"{check.name} could not be read from the game; wanted {check.expected}"
            )
    return Evaluation(tuple(checks), tuple(warnings))


# --- processes -------------------------------------------------------------------------


@dataclass(frozen=True)
class Proc:
    pid: int
    ppid: int
    command: str


def parse_ps(text: str) -> list[Proc]:
    """Parse ``ps -axo pid=,ppid=,command=``."""
    procs = []
    for line in text.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            procs.append(Proc(int(parts[0]), int(parts[1]), parts[2]))
    return procs


def own_pids(procs: Sequence[Proc], pid: int) -> set[int]:
    """``pid`` and every ancestor of it, so the check never lists the script itself."""
    by_pid = {p.pid: p for p in procs}
    out = {pid}
    while pid in by_pid and by_pid[pid].ppid not in out and by_pid[pid].ppid > 0:
        pid = by_pid[pid].ppid
        out.add(pid)
    return out


_TOOLS = {"grep", "ugrep", "rg", "pgrep", "ps", "lsof", "tail", "less", "cat", "vim", "nano", "ssh"}


def _tokens(command: str) -> list[str]:
    return command.split()


def _runs_napoleon_live(tokens: list[str]) -> bool:
    """True for ``napoleon run --backend civ6 ...`` and ``napoleon civ6-check``."""
    for i, tok in enumerate(tokens):
        is_cli = os.path.basename(tok) == "napoleon" or (
            tok == "napoleon.cli" and tokens[i - 1 : i] == ["-m"]
        )
        if not is_cli:
            continue
        rest = tokens[i + 1 :]
        if rest[:1] == ["civ6-check"]:
            return True
        if rest[:1] == ["run"]:
            joined = " ".join(rest)
            return bool(re.search(r"--backend[ =]civ6(\s|$)", joined))
    return False


def _is_mcp_server(tokens: list[str]) -> bool:
    """civ6-mcp's server as the program run (``civ-mcp``, ``uv run civ-mcp``, ``uvx
    civ6-mcp``, ``python -m civ_mcp``), not a path that merely names its checkout."""
    for i, tok in enumerate(tokens):
        prev = os.path.basename(tokens[i - 1]) if i else ""
        launcher = i == 0 or prev in {"run", "exec", "uvx", "pipx"} or prev.startswith("python")
        if os.path.basename(tok) in {"civ-mcp", "civ6-mcp"} and launcher:
            return True
        if tok in {"civ_mcp", "civ_mcp.server"} and prev == "-m":
            return True
    return False


def _is_firetuner(tokens: list[str]) -> bool:
    return os.path.basename(tokens[0]).lower().startswith("firetuner") or any(
        t.lower().endswith("firetuner.exe") for t in tokens
    )


def tuner_holders(procs: Sequence[Proc], skip: set[int]) -> dict[int, str]:
    """Processes that probably hold the single FireTuner connection, by pid."""
    found: dict[int, str] = {}
    for proc in procs:
        tokens = _tokens(proc.command)
        if proc.pid in skip or not tokens or os.path.basename(tokens[0]) in _TOOLS:
            continue
        if _runs_napoleon_live(tokens):
            found[proc.pid] = "napoleon run against Civ VI"
        elif _is_mcp_server(tokens):
            found[proc.pid] = "civ6-mcp MCP server"
        elif _is_firetuner(tokens):
            found[proc.pid] = "FireTuner"
    return found


# The game's process: Civ6_Exe, or Civ6_Exe_Child when Steam launches it.
GAME_PROCESS = "Civ6_Exe(_Child)?"


def parse_lsof_clients(text: str, *, skip_prefix: str = "Civ6_Exe") -> dict[int, str]:
    """Pids with a TCP connection to the tuner port, from ``lsof -nP -iTCP:<port>``,
    leaving out the game itself. lsof cuts command names to 9 characters, so
    Civ6_Exe_Child shows as ``Civ6_Exe_``: match the game by prefix."""
    found: dict[int, str] = {}
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit() and not parts[0].startswith(skip_prefix):
            found[int(parts[1])] = f"{parts[0]} connected to the tuner port"
    return found


def has_listener(lsof_text: str) -> bool:
    return len(lsof_text.strip().splitlines()) > 1


# --- the shared GPU --------------------------------------------------------------------

_GPU_PROCESS = re.compile(r"experiments\.run|napoleon(?:\.cli)?\s+finetune|mlx_lm")


def parse_ollama_ps(text: str) -> list[str]:
    """Names of the models Ollama has loaded, from ``ollama ps``."""
    return [line.split()[0] for line in text.splitlines()[1:] if line.split()]


def parse_swap_mb(text: str) -> float | None:
    """Swap in use, from ``sysctl vm.swapusage``, in megabytes."""
    match = re.search(r"used = ([\d.]+)([MG])", text)
    if not match:
        return None
    return float(match[1]) * (1024.0 if match[2] == "G" else 1.0)


def gpu_status(
    *, ollama_ps: str, procs: Sequence[Proc], swap: str, skip: set[int]
) -> tuple[list[str], list[str]]:
    """What keeps the GPU busy, and what only deserves a warning."""
    busy: list[str] = []
    warnings: list[str] = []
    loaded = parse_ollama_ps(ollama_ps)
    if loaded:
        busy.append("ollama has a model loaded: " + ", ".join(loaded) + " (unloads when idle)")
    for proc in procs:
        tokens = _tokens(proc.command)
        if proc.pid in skip or not tokens or os.path.basename(tokens[0]) in _TOOLS:
            continue
        if _GPU_PROCESS.search(proc.command):
            busy.append(f"pid {proc.pid} is running {proc.command[:80]}")
    swap_mb = parse_swap_mb(swap)
    if swap_mb is not None and swap_mb > SWAP_WARN_MB:
        warnings.append(f"swap in use is {swap_mb:.0f} MB (over {SWAP_WARN_MB:.0f} MB)")
    return busy, warnings


def wait_for_gpu(
    poll: Callable[[], list[str]],
    *,
    wait: bool,
    limit_s: float,
    interval_s: float,
    say: Callable[[str], None],
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Poll until nothing is busy. False if busy and not waiting, or the wait limit passes."""
    start = clock()
    while True:
        busy = poll()
        if not busy:
            return True
        for reason in busy:
            say(f"GPU busy: {reason}")
        if not wait or clock() - start + interval_s > limit_s:
            return False
        say(f"waiting {interval_s:.0f} s for the GPU (Ctrl-C to give up)")
        sleep(interval_s)


# --- ollama ----------------------------------------------------------------------------


def ollama_root(base_url: str) -> str:
    """Ollama's own API root from its OpenAI-compatible base URL (``.../v1``)."""
    return base_url.rstrip("/").removesuffix("/v1")


def ollama_digest(tags: bytes, model: str) -> str | None:
    """The digest of ``model`` in a ``/api/tags`` reply, or None if it is not pulled."""
    data = json.loads(tags)
    names = [model] if ":" in model else [model, f"{model}:latest"]
    for entry in data.get("models", []):
        if entry.get("name") in names or entry.get("model") in names:
            return str(entry.get("digest", UNKNOWN))
    return None


# --- git -------------------------------------------------------------------------------


@dataclass(frozen=True)
class CommitInfo:
    hash: str
    branch: str
    dirty: bool
    dirty_files: tuple[str, ...]


Runner = Callable[[Sequence[str]], str]


def git_state(run: Runner, repo: Path) -> CommitInfo:
    """The checkout's commit, and the files that differ from it: modified tracked files, and
    untracked files under src/, which the run would import."""
    git = ["git", "-C", str(repo)]
    commit = run([*git, "rev-parse", "HEAD"]).strip()
    if not commit:
        raise RuntimeError(f"{repo} is not a git checkout")
    branch = run([*git, "rev-parse", "--abbrev-ref", "HEAD"]).strip()
    status = run([*git, "status", "--porcelain", "--untracked-files=all"])
    files = tuple(
        line[3:]
        for line in status.splitlines()
        if line.strip() and (not line.startswith("??") or line[3:].startswith("src/"))
    )
    return CommitInfo(commit, branch, bool(files), files)


# --- the header ------------------------------------------------------------------------


def make_header(
    *,
    agent: str,
    model: str,
    base_url: str | None,
    model_digest: str | None,
    command: str,
    run_args: argparse.Namespace,
    expected: Settings,
    facts: GameFacts,
    evaluation: Evaluation | None,
    commit: CommitInfo,
    overrides: Sequence[str],
    civ6_mcp: str,
    started: datetime,
    dry_run: bool,
    checkpoint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The run header: one JSON-able dict, written at the top of the run log."""
    header: dict[str, Any] = {
        "header_version": HEADER_VERSION,
        "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run": dry_run,
        "command": command,
        "run_file": str(run_args.continue_run or run_args.out),
        "agent": agent,
        "model": model,
        "model_digest": model_digest,
        "llm_base_url": base_url,
        "settings": {
            "scenario": run_args.scenario,
            "expected": asdict(expected),
            "game": {k: v for k, v in asdict(facts).items() if k != "seeds"},
            "napoleon_turns": run_args.turns,
            "checks": {c.name: c.status for c in evaluation.checks} if evaluation else None,
        },
        "seeds": {
            "napoleon": run_args.seed,
            "game": facts.game_seed,
            "map": facts.map_seed,
            "probed": dict(facts.seeds),
        },
        "warnings": list(evaluation.warnings) if evaluation else [],
        "overrides": list(overrides),
        "commit": asdict(commit) | {"dirty_files": list(commit.dirty_files)},
        "civ6_mcp": civ6_mcp,
        "python": platform.python_version(),
        "host": platform.node(),
    }
    if checkpoint is not None:
        header["checkpoint"] = dict(checkpoint)
    if run_args.continue_run is not None:
        header["continue"] = True
    return header


def render_header(header: Mapping[str, Any]) -> str:
    """The header as ``# `` comment lines between two marker lines."""
    body = json.dumps(header, indent=2).splitlines()
    return "\n".join([HEADER_START, *(f"# {line}" for line in body), HEADER_END]) + "\n"


def parse_header(text: str) -> dict[str, Any]:
    """Read the header back from the top of a run log."""
    lines = text.splitlines()
    start = lines.index(HEADER_START)
    end = lines.index(HEADER_END, start)
    body = "\n".join(line.removeprefix("# ") for line in lines[start + 1 : end])
    parsed: dict[str, Any] = json.loads(body)
    return parsed


# --- the machine -----------------------------------------------------------------------


def _run(cmd: Sequence[str]) -> str:
    """Stdout of ``cmd``, whatever its exit code (lsof and pgrep exit 1 on no match)."""
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return done.stdout


def _http_get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=5) as reply:  # noqa: S310 - a local URL
        data: bytes = reply.read()
    return data


def read_game(host: str, port: int) -> list[str]:
    """Connect with civ6-mcp, run the probe, disconnect. The tuner allows one connection,
    so this must be closed before napoleon connects."""
    from civ_mcp.connection import GameConnection

    async def go() -> list[str]:
        conn = GameConnection(host=host, port=port)
        await conn.connect()
        try:
            lines: list[str] = await conn.execute_write(PROBE_LUA, timeout=15.0)
            return lines
        finally:
            await conn.disconnect()

    return asyncio.run(go())


def civ6_mcp_version() -> str:
    """The installed civ6-mcp version and, when pip recorded it, the commit."""
    try:
        dist = metadata.distribution("civ6-mcp")
    except metadata.PackageNotFoundError:
        return UNKNOWN
    commit = ""
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        commit = direct.get("vcs_info", {}).get("commit_id", "")
    except (ValueError, OSError):
        pass
    return f"{dist.version} ({commit})" if commit else dist.version


@dataclass
class System:
    """Everything that touches the machine, replaceable in tests."""

    run: Runner = _run
    http_get: Callable[[str], bytes] = _http_get
    read_game: Callable[[str, int], list[str]] = read_game
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    pid: int = field(default_factory=os.getpid)


# --- the run ---------------------------------------------------------------------------


@dataclass
class Options:
    agent: str
    dry_run: bool = False
    allow_mismatch: bool = False
    allow_dirty: bool = False
    wait: bool = True
    wait_limit_min: float = 720.0
    poll_s: float = 60.0
    repo: Path = Path(".")
    src: Path = Path("src")
    expected: Settings | None = None  # None: from the command's --scenario (expected_settings)


def checkpoint_info(path: Path) -> dict[str, Any]:
    """An rl checkpoint's path and sha256, for the run header. Raises OSError or ValueError if
    it is missing or cannot be loaded (including one trained with other features)."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    from napoleon.rl.policy import Policy

    _, meta = Policy.load(path)
    return {"path": str(path), "sha256": digest, "kind": meta.get("kind")}


def resolve_model(agent: str, run_args: argparse.Namespace) -> tuple[str, str | None]:
    """The model name and endpoint a run will use. Greedy uses none."""
    from napoleon.llm import DEFAULT_BASE_URL, DEFAULT_MODEL

    if agent in ("greedy", "rl"):  # no LLM, so no Ollama check and no GPU wait
        return "none", None
    model = run_args.model or os.environ.get("NAPOLEON_LLM_MODEL") or DEFAULT_MODEL
    base = run_args.base_url or os.environ.get("NAPOLEON_LLM_BASE_URL") or DEFAULT_BASE_URL
    return model, base


def preflight(
    opts: Options,
    run_args: argparse.Namespace,
    cmd: Sequence[str],
    system: System,
    say: Callable[[str], None],
) -> tuple[bool, dict[str, Any]]:
    """Run every check. Returns whether the run may start and the header for its log."""
    failures: list[str] = []
    overrides: list[str] = []
    live = not opts.dry_run
    expected = opts.expected or expected_settings(run_args.scenario)
    if opts.expected is None and run_args.scenario in CIVBENCH_SCENARIOS:
        say(f"[info] checking the game against CivBench's {run_args.scenario} scenario")

    def fail(text: str) -> None:
        failures.append(text)
        say(f"[FAIL] {text}")

    def ok(text: str) -> None:
        say(f"[ ok ] {text}")

    def warn(text: str) -> None:
        say(f"[warn] {text}")

    def game_only(text: str) -> None:
        """A check that needs the game: a failure in a dry run, which cannot expect one."""
        if live:
            fail(text)
        else:
            say(f"[info] {text} (dry run: a live run would stop here)")

    # The commit.
    commit = git_state(system.run, opts.repo)
    if commit.dirty and not opts.allow_dirty:
        shown = ", ".join(commit.dirty_files[:5])
        fail(
            f"the checkout differs from commit {commit.hash[:12]} ({shown}); commit or remove "
            "them, or pass --allow-dirty"
        )
    elif commit.dirty:
        warn(f"running with modified files, recorded in the header: {commit.dirty_files}")
        overrides.append("allow_dirty")
    else:
        ok(f"commit {commit.hash[:12]} on {commit.branch}, clean")

    # Civ VI, the tuner port and whatever else holds the one tuner connection.
    port = run_args.port

    def machine_checks() -> bool:
        """Report each check. True if one stops the game from being read."""
        failures_before = len(failures)
        running = system.run(["pgrep", "-x", GAME_PROCESS]).split()
        if running:
            ok(f"Civ VI is running (pid {', '.join(running)})")
        else:
            game_only(
                "Civ VI is not running (no Civ6_Exe or Civ6_Exe_Child process). Open it and "
                "start the game"
            )
        listening = has_listener(system.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"]))
        if listening:
            ok(f"FireTuner port {port} is open on this Mac")
        else:
            game_only(
                f"FireTuner port {port} is not open (it opens only during a match, and needs "
                "EnableTuner 1 in AppOptions.txt)"
            )
        procs = parse_ps(system.run(["ps", "-axo", "pid=,ppid=,command="]))
        skip = own_pids(procs, system.pid) | {int(pid) for pid in running if pid.isdigit()}
        holders = tuner_holders(procs, skip)
        holders |= {
            pid: why
            for pid, why in parse_lsof_clients(system.run(["lsof", "-nP", f"-iTCP:{port}"])).items()
            if pid not in skip
        }
        if holders:
            listed = "; ".join(f"pid {pid}: {why}" for pid, why in sorted(holders.items()))
            fail(f"something else may hold the tuner connection ({listed}). Stop it yourself")
        else:
            ok("no other napoleon run, civ6-mcp server or FireTuner found")
        return len(failures) > failures_before

    game_blocked = machine_checks()

    # The LLM and the shared GPU (Mastaba).
    model, base_url = resolve_model(opts.agent, run_args)
    digest: str | None = None
    if base_url is not None:
        try:
            digest = ollama_digest(system.http_get(ollama_root(base_url) + "/api/tags"), model)
        except (OSError, ValueError) as exc:
            fail(f"cannot reach Ollama at {ollama_root(base_url)}: {exc}")
        else:
            if digest is None:
                fail(f"model {model} is not pulled (run: ollama pull {model})")
            else:
                ok(f"model {model} is pulled (digest {digest[:12]})")

    def gpu_poll() -> list[str]:
        ps = parse_ps(system.run(["ps", "-axo", "pid=,ppid=,command="]))
        busy, warnings = gpu_status(
            ollama_ps=system.run(["ollama", "ps"]),
            procs=ps,
            swap=system.run(["sysctl", "vm.swapusage"]),
            skip=own_pids(ps, system.pid),
        )
        for text in warnings:
            warn(text)
        return busy

    if base_url is not None and opts.dry_run:  # a live run waits later, after the game checks
        busy = gpu_poll()
        if busy:
            say("[info] GPU busy: " + "; ".join(busy) + " (a live run would wait)")
        else:
            ok("the GPU looks free")

    # The rl checkpoint: it must load now, not hours into a run, and the header names it.
    checkpoint: dict[str, Any] | None = None
    if opts.agent == "rl":
        if run_args.checkpoint is None:
            fail("the rl agent needs --checkpoint models/x.npz")
        else:
            try:
                checkpoint = checkpoint_info(Path(run_args.checkpoint))
            except (OSError, ValueError, ImportError, KeyError) as exc:
                fail(f"cannot load the rl checkpoint {run_args.checkpoint}: {exc}")
            else:
                ok(f"checkpoint {checkpoint['path']} loads (sha256 {checkpoint['sha256'][:12]})")

    # --continue: verify the existing run file is unfinished before waiting or attaching.
    resume = None
    if run_args.continue_run is not None:
        from napoleon.recording import inspect_resume

        try:
            resume = inspect_resume(run_args.continue_run)
        except (OSError, ValueError) as exc:
            fail(f"cannot continue {run_args.continue_run}: {exc}")
        else:
            at = f" (turn {resume.expected_turn})" if resume.expected_turn is not None else ""
            ok(f"continuing {run_args.continue_run} from step {resume.next_step}{at}")

    # The game: attachable, and the settings.
    def report(evaluation: Evaluation) -> None:
        for check in evaluation.checks:
            line = f"{check.name}: wanted {check.expected}, game has {check.actual}"
            if check.status == "ok":
                ok(line)
            elif check.status == "mismatch" and opts.allow_mismatch:
                warn(f"{line} (--allow-mismatch)")
                overrides.append(f"allow_mismatch:{check.name}")
            elif check.status == "mismatch":
                fail(line + ". Fix the game, or pass --allow-mismatch")
        for text in evaluation.warnings:
            warn(text)

    def read_settings() -> tuple[GameFacts, Evaluation | None]:
        facts = GameFacts()
        if live and not game_blocked:
            try:
                facts = parse_probe(system.read_game("127.0.0.1", port))
            except Exception as exc:  # any failure to attach stops the run, whatever its type
                fail(f"cannot attach to the game: {type(exc).__name__}: {exc}")
            else:
                if facts.known:
                    ok("attached, read the game's settings, and disconnected")
                    system.sleep(1.0)  # let the tuner free its one connection
                else:
                    fail("the game answered but none of the reads came back (is a match loaded?)")
        elif not live:
            say("[info] game settings not read (dry run)")
        evaluation = None
        if facts.known or not live:
            evaluation = evaluate(facts, expected, napoleon_turns=run_args.turns)
            report(evaluation)
        if resume is not None and resume.expected_turn is not None:
            turn = _int(facts.turn)
            if turn is not None and turn < resume.expected_turn:
                fail(f"live game is at turn {turn}, before recorded turn {resume.expected_turn}")
            elif turn is not None and turn > resume.expected_turn:
                warn(
                    f"live game is at turn {turn}, ahead of recorded turn "
                    f"{resume.expected_turn} (a gap marker will be recorded)"
                )
        return facts, evaluation

    facts, evaluation = read_settings()

    # Last, the GPU wait, so a bad game setup does not cost hours of waiting first. After a
    # wait, the game may have changed or another program may hold the tuner, so the checks
    # and the read run again, and the header describes the game as the run starts.
    if live and not failures and base_url is not None:
        slept: list[float] = []

        def nap(seconds: float) -> None:
            slept.append(seconds)
            system.sleep(seconds)

        free = wait_for_gpu(
            gpu_poll,
            wait=opts.wait,
            limit_s=opts.wait_limit_min * 60,
            interval_s=opts.poll_s,
            say=say,
            sleep=nap,
            clock=system.clock,
        )
        if not free:
            fail("the GPU is busy (the wait was off or ran out)")
        else:
            ok("the GPU is free")
            if slept:
                say(f"[info] waited {sum(slept) / 60:.0f} min: checking the game again")
                game_blocked = machine_checks()
                facts, evaluation = read_settings()

    header = make_header(
        agent=opts.agent,
        model=model,
        base_url=base_url,
        model_digest=digest,
        command=f"PYTHONPATH={shlex.quote(str(opts.src))} {shlex.join(cmd)}",
        run_args=run_args,
        expected=expected,
        facts=facts,
        evaluation=evaluation,
        commit=commit,
        overrides=list(dict.fromkeys(overrides)),
        civ6_mcp=civ6_mcp_version(),
        started=system.now(),
        dry_run=opts.dry_run,
        checkpoint=checkpoint,
    )
    return not failures, header


def parse_command(cmd: Sequence[str]) -> argparse.Namespace:
    """Parse the napoleon command with napoleon's own parser, so the header holds what the
    run will really use. The command is ``python -m napoleon.cli run ...``."""
    from napoleon.cli import build_parser

    args = build_parser().parse_args(list(cmd[cmd.index("napoleon.cli") + 1 :]))
    if args.command != "run" or args.backend != "civ6" or not args.attach:
        raise ValueError("expected `run --backend civ6 --attach`")
    return args


def main(argv: Sequence[str] | None = None, system: System | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if "--" in raw:
        split = raw.index("--")
        raw, cmd = raw[:split], raw[split + 1 :]
    parser = argparse.ArgumentParser(
        prog="python -m napoleon.civ6.preflight",
        description="Checks before a live run, then the header for its log. Put the napoleon "
        "command after `--`.",
    )
    parser.add_argument("--agent", choices=["greedy", "mastaba", "rl"], required=True)
    parser.add_argument("--log", type=Path, required=True, help="run log; the header goes first")
    parser.add_argument("--repo", type=Path, default=Path("."), help="the checkout to run from")
    parser.add_argument("--dry-run", action="store_true", help="no game, no log, no waiting")
    parser.add_argument("--allow-mismatch", action="store_true", help="run on other settings")
    parser.add_argument("--allow-dirty", action="store_true", help="run with modified files")
    parser.add_argument("--no-wait", action="store_true", help="exit if the GPU is busy")
    parser.add_argument("--wait-limit-min", type=float, default=720.0)
    parser.add_argument("--poll-s", type=float, default=60.0, help="seconds between GPU polls")
    args = parser.parse_args(raw)
    if "napoleon.cli" not in cmd:
        parser.error("put the napoleon command after `--`")
    try:
        run_args = parse_command(cmd)
    except ValueError as exc:
        parser.error(str(exc))
    except SystemExit:
        return 2
    if run_args.agent != args.agent:
        parser.error(f"the napoleon command runs --agent {run_args.agent}, not {args.agent}")
    if (
        run_args.continue_run is not None
        and run_args.out is not None
        and Path(run_args.out).resolve() != Path(run_args.continue_run).resolve()
    ):
        parser.error("--out and --continue must name the same file")
    run_file = run_args.continue_run or run_args.out
    if run_file is None or Path(run_file).with_suffix(".log") != args.log:
        parser.error(f"the run file {run_file} must sit beside the log {args.log}")
    opts = Options(
        agent=args.agent,
        dry_run=args.dry_run,
        allow_mismatch=args.allow_mismatch,
        allow_dirty=args.allow_dirty,
        wait=not args.no_wait,
        wait_limit_min=args.wait_limit_min,
        poll_s=args.poll_s,
        repo=args.repo,
        src=args.repo / "src",
    )

    def say(text: str) -> None:
        print(text, flush=True)

    passed, header = preflight(opts, run_args, cmd, system or System(), say)
    text = render_header(header)
    if args.dry_run:
        say("\nrun header (a dry run writes no log):\n" + text)
        say("command:\n  " + header["command"])
        say(f"log would be {args.log}")
        return 0 if passed else 1
    if not passed:
        say("\npreflight failed: not starting the run.")
        return 1
    args.log.parent.mkdir(parents=True, exist_ok=True)
    if run_args.continue_run is not None:
        with args.log.open("a", encoding="utf-8") as fh:
            if args.log.stat().st_size > 0:
                fh.write("\n")
            fh.write(text)
    else:
        with args.log.open("x", encoding="utf-8") as fh:
            fh.write(text)
    say(f"\nrun header written to {args.log}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
