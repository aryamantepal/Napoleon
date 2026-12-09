"""Behaviour fingerprints: a hash of what an agent does on a fixed set of short games.

A probe is an agent plus `napoleon run` flags. Its fingerprint hashes every prompt the agent
sends, every action it returns with its reasoning, the game's answer, and the final snapshot,
over ``PROBE_GAMES`` for ``PROBE_TURNS`` turns (a probe may set its own ``turns``). LLM agents
talk to ``ProbeClient``, a deterministic stand-in model, so a fingerprint needs no model server
and changes exactly when the agent's prompts or its handling of replies change. For an LLM
agent a different prompt is different behaviour, so that is the right notion of "changed".

``sprt/fingerprints.json`` holds the fingerprint of every probe in ``PROBES`` at the current
code. A test checks the file is current, and ``napoleon gate`` requires an SPRT
(``napoleon sprt``) for every probe a pull request changes or adds. See ``docs/sprt.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from napoleon.agents.base import Agent, Decision
from napoleon.llm import LLMResponse, Message
from napoleon.schema import EndTurn, SetProduction, SetResearch, Snapshot
from napoleon.usage import Usage

LOCK_PATH = Path("sprt/fingerprints.json")
LOCK_FORMAT = "napoleon-fingerprints"

# Games on every scenario, long enough to reach late-game code (rival expansion, barbarian
# waves) and everything an option switches on (turn logs, stances, demonstrations, end-of-game
# reflection, scheduled refinements). Shorter games missed real changes. A probe whose
# behaviour only shows later sets ``Probe.turns``.
PROBE_GAMES: tuple[tuple[str, int], ...] = (
    ("default", 0),
    ("bad_opening", 0),
    ("skirmish", 0),
    ("default", 1),
)
PROBE_TURNS = 60
PROBE_MAX_STEPS = 1200

END_TURN = '{"type":"end_turn"}'
PLAN_MARK = '"orders": [<action>'  # a turn-plan prompt (agents.turnplan) shows its reply shape


@dataclass(frozen=True)
class Probe:
    """An agent configuration whose behaviour is locked: ``napoleon run --agent A *args``."""

    name: str
    agent: str
    args: tuple[str, ...] = ()
    # Turns per probe game when the default is too short to show a change in this agent.
    turns: int | None = None

    @property
    def game_turns(self) -> int:
        return self.turns if self.turns is not None else PROBE_TURNS

    @property
    def flags(self) -> frozenset[str]:
        """The options this probe switches on, as names (``--turn-log`` gives ``turn_log``)."""
        return frozenset(a[2:].replace("-", "_") for a in self.args if a.startswith("--"))


# The engine probe plays EnginePolicy, which lives here and not in napoleon.agents, so its
# fingerprint moves only when the game does (napoleon.gate treats that as an engine change).
ENGINE = "engine"

# The engine probe, then one probe per agent in its default configuration, and one per
# prompting condition on the agent it was built for. A new opt-in behaviour adds a probe here.
# Greedy plays 90 turns: it builds builders and districts first, so its other buildings (and
# their order) start after turn 60. At 90 turns, reversing the science goal's buildings or
# swapping its last two (granary and monument) changes 3 of the 4 games. Swapping library and
# market, or market and granary, changes nothing at any length: the campus and commercial hub
# fix when the library and market come, and greedy never buys either. No probe plays the
# culture goal (the CLI has no --goal). The engine probe keeps the default length.
# The turnplan probes use ProbeClient's plan replies (three plans of legal actions, or one), so
# they run the candidate scorer (agents.planscore) and a change to it moves the fingerprint.
GREEDY_TURNS = 90
PROBES: tuple[Probe, ...] = (
    Probe(ENGINE, ENGINE),
    Probe("random", "random"),
    Probe("greedy", "greedy", turns=GREEDY_TURNS),
    Probe("rl-ppo", "rl", ("--checkpoint", "models/ppo.npz")),
    Probe("rl-q", "rl", ("--checkpoint", "models/q.npz")),
    Probe("direct", "direct"),
    Probe("direct+turn_log", "direct", ("--turn-log",)),
    Probe("direct+no_cot", "direct", ("--no-cot",)),
    Probe("direct+shots", "direct", ("--shots", "3")),
    Probe("direct+stance", "direct", ("--stance", "aggressive")),
    Probe("react", "react"),
    Probe("reflexion", "reflexion"),
    Probe("voyager", "voyager"),
    Probe("voyager+turn_log", "voyager", ("--turn-log",)),
    Probe("continual", "continual"),
    Probe("turnplan", "turnplan"),
    Probe("turnplan+candidates", "turnplan", ("--candidates", "3")),
)
BY_NAME = {p.name: p for p in PROBES}


def get_probe(name: str) -> Probe:
    try:
        return BY_NAME[name]
    except KeyError:
        raise ValueError(f"unknown probe {name!r}; choose from {sorted(BY_NAME)}") from None


class ProbeClient:
    """A deterministic stand-in model that records a hash of every request.

    Its policy is simple and total: on a prompt that lists legal actions it ends the turn when
    that is legal and otherwise tries each legal action once per turn, in order; on a ReAct
    prompt without the list it calls ``list_options`` first; anything else gets a small JSON
    object with a note, which agents treat as an unusable or empty reply. A turn-plan prompt
    (the turnplan agent's) gets three plans of legal actions, or one plan when it asks for one.
    """

    model = "probe"

    def __init__(self) -> None:
        self.requests: list[str] = []
        self._turn: str | None = None
        self._tried: list[str] = []

    def complete(self, messages: list[Message], *, max_tokens: int = 1024) -> LLMResponse:
        blob = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        self.requests.append(hashlib.sha256(blob.encode()).hexdigest())
        text = self._reply(messages)
        usage = Usage(calls=1, input_tokens=max(1, len(blob) // 4), output_tokens=len(text) // 4)
        return LLMResponse(text, usage)

    def _reply(self, messages: list[Message]) -> str:
        last = messages[-1]["content"] if messages else ""
        lines = [ln for ln in last.splitlines() if ln.startswith('{"type"')]
        system = messages[0]["content"] if messages else ""
        if lines and PLAN_MARK in system:
            return self._plans(lines, '{"plans"' in system)
        if not lines:
            if "list_options" in system and not last.startswith("Observation"):
                return json.dumps({"thought": "look", "tool": "list_options", "args": {}})
            return json.dumps({"thought": "probe", "note": "probe"})
        turn = next(
            (
                ln
                for m in reversed(messages)
                for ln in m["content"].splitlines()
                if ln.startswith("Turn ")
            ),
            "",
        )
        if turn != self._turn:
            self._turn, self._tried = turn, []
        fresh = [ln for ln in lines if ln not in self._tried] or lines
        choice = END_TURN if END_TURN in lines else fresh[0]
        self._tried.append(choice)
        return json.dumps({"thought": "probe", "reasoning": "probe", "action": json.loads(choice)})

    @staticmethod
    def _plans(lines: list[str], several: bool) -> str:
        """Plans of legal actions that differ in order and content: the first four, the last
        four, and the first two followed by a repeat (the scorer prefers the first two)."""
        acts = [json.loads(ln) for ln in lines if ln != END_TURN]
        plans = [
            {"goal": "first", "orders": acts[:4]},
            {"goal": "last", "orders": acts[-4:]},
            {"goal": "repeat", "orders": [*acts[:2], *acts[:1]]},
        ]
        return json.dumps({"plans": plans} if several else plans[0])


class EnginePolicy:
    """A fixed, seeded random legal policy: ends the turn half the time it may, keeps
    in-progress production and research, and prefers districts when offered."""

    name = ENGINE

    def __init__(self) -> None:
        self._rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self._rng = random.Random(f"engine-probe:{seed}")

    def act(self, snapshot: Snapshot) -> Decision:
        legal = list(snapshot.legal_actions)
        if EndTurn() in legal and self._rng.random() < 0.5:
            return Decision(EndTurn())
        busy = {c.id for c in snapshot.cities if c.production is not None}
        pool = [
            a
            for a in legal
            if not (isinstance(a, SetProduction) and a.city_id in busy)
            and not (isinstance(a, SetResearch) and snapshot.tech.current is not None)
        ] or legal
        districts = [a for a in pool if isinstance(a, SetProduction) and a.at is not None]
        if districts:
            return Decision(self._rng.choice(districts))
        return Decision(self._rng.choice(pool))


def probe_args(probe: Probe, workdir: Path) -> argparse.Namespace:
    """The parsed `napoleon run` arguments for ``probe``, with its files kept in ``workdir``."""
    from napoleon.cli import build_parser

    args = build_parser().parse_args(["run", "--agent", probe.agent, *probe.args])
    args.memory = workdir / "memory.jsonl"
    args.skills = workdir / "skills.json"
    return args


def build_probe_agent(probe: Probe, client: ProbeClient, workdir: Path) -> Agent:
    from napoleon.cli import build_agent

    if probe.agent == ENGINE:
        return EnginePolicy()
    return build_agent(probe_args(probe, workdir), client=client)


def _canonical_run(path: Path, requests: list[str]) -> bytes:
    """The behaviour in a run file: what was asked, done and answered, without timing."""
    from napoleon.recording import load_run, snapshot_hash

    run = load_run(path)
    rows: list[object] = [run.header.scenario, run.header.seed]
    for s in run.steps:
        action = s.action.model_dump(mode="json") if s.action is not None else s.raw_action
        rows.append(
            [
                s.snapshot_hash,
                action,
                s.reasoning,
                s.result.model_dump(mode="json"),
                s.agent_events,
            ]
        )
    if run.footer is not None:
        rows.append([snapshot_hash(run.footer.final_snapshot), run.footer.reason])
    rows.append(requests)
    return json.dumps(rows, sort_keys=True, ensure_ascii=False, default=str).encode()


def fingerprint(probe: Probe, root: Path | None = None) -> str:
    """The behaviour fingerprint of ``probe`` at the code that is imported.

    ``root`` is the directory relative paths in the probe's flags resolve against (the
    repository root; default: the current directory)."""
    import os

    from napoleon.env import CivEnv
    from napoleon.fake import FakeCivGame
    from napoleon.runner import run_game

    digest = hashlib.sha256()
    old = Path.cwd()
    if root is not None:
        os.chdir(root)
    try:
        for scenario, seed in PROBE_GAMES:
            with tempfile.TemporaryDirectory(prefix="napoleon-probe-") as tmp:
                work = Path(tmp)
                client = ProbeClient()
                agent = build_probe_agent(probe, client, work)
                out = work / "run.jsonl"
                env = CivEnv(FakeCivGame(max_turns=probe.game_turns))
                run_game(
                    env,
                    agent,
                    out,
                    backend="fake",
                    scenario=scenario,
                    seed=seed,
                    max_steps=PROBE_MAX_STEPS,
                )
                digest.update(_canonical_run(out, client.requests))
    finally:
        os.chdir(old)
    return digest.hexdigest()[:16]


def fingerprints(names: Iterable[str] | None = None, root: Path | None = None) -> dict[str, str]:
    chosen = [get_probe(n) for n in names] if names is not None else list(PROBES)
    return {p.name: fingerprint(p, root) for p in chosen}


def lock_data(prints: dict[str, str]) -> dict[str, object]:
    return {
        "format": LOCK_FORMAT,
        "version": 1,
        "games": [list(g) for g in PROBE_GAMES],
        "turns": PROBE_TURNS,
        "max_steps": PROBE_MAX_STEPS,
        "probes": {
            name: {
                "agent": BY_NAME[name].agent,
                "args": list(BY_NAME[name].args),
                **({"turns": BY_NAME[name].turns} if BY_NAME[name].turns is not None else {}),
                "fingerprint": fp,
            }
            for name, fp in sorted(prints.items())
        },
    }


def parse_lock(text: str) -> dict[str, dict[str, object]]:
    """The ``probes`` table of a lock file: name -> {agent, args, fingerprint}, and ``turns``
    for a probe that plays more than the default."""
    data = json.loads(text)
    if not isinstance(data, dict) or data.get("format") != LOCK_FORMAT:
        raise ValueError("not a napoleon fingerprint lock")
    probes = data.get("probes")
    if not isinstance(probes, dict):
        raise ValueError("lock has no probes table")
    return probes


def read_lock(path: Path = LOCK_PATH) -> dict[str, dict[str, object]]:
    return parse_lock(path.read_text(encoding="utf-8"))


def write_lock(prints: dict[str, str], path: Path = LOCK_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock_data(prints), indent=2) + "\n", encoding="utf-8")
