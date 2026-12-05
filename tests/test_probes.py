"""Behaviour fingerprints: the lock is current, fingerprints are deterministic across
processes, and they move when (and only when) what an agent sends or does moves."""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from support import new_env, play_random

from napoleon.agents.prompting import direct_messages, parse_reply
from napoleon.probes import (
    ENGINE,
    LOCK_PATH,
    PROBES,
    Probe,
    ProbeClient,
    fingerprint,
    fingerprints,
    get_probe,
    lock_data,
    parse_lock,
)

ROOT = Path(__file__).resolve().parents[1]


def test_the_lock_is_current():
    """sprt/fingerprints.json must match the code. If this fails you changed how an agent
    behaves: run `napoleon fingerprint --write`, then an SPRT for each changed or new probe
    (`napoleon sprt`, see docs/sprt.md), and commit both. CI's behaviour gate checks the SPRT."""
    lock = parse_lock((ROOT / LOCK_PATH).read_text(encoding="utf-8"))
    actual = fingerprints(root=ROOT)
    stale = {
        n: (lock.get(n, {}).get("fingerprint"), actual.get(n))
        for n in set(lock) | set(actual)
        if lock.get(n, {}).get("fingerprint") != actual.get(n)
    }
    assert not stale, f"behaviour changed for {sorted(stale)}; see this test's docstring"


def test_every_probe_has_a_unique_name_and_a_known_agent():
    from napoleon.agents import AGENTS

    names = [p.name for p in PROBES]
    assert len(names) == len(set(names))
    assert all(p.agent in AGENTS or p.name == p.agent == ENGINE for p in PROBES)
    with pytest.raises(ValueError):
        get_probe("no-such-probe")


def test_probe_flags_name_the_options_switched_on():
    assert Probe("x", "direct", ("--turn-log", "--shots", "3")).flags == {"turn_log", "shots"}
    assert Probe("x", "greedy").flags == frozenset()


def _subprocess_prints(names, hash_seed):
    code = (
        "import json, sys\n"
        "from napoleon.probes import fingerprints\n"
        "print(json.dumps(fingerprints(sys.argv[1:])))\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed), "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-c", code, *names],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_fingerprints_do_not_depend_on_the_hash_seed():
    """Every probe, in two processes with different PYTHONHASHSEED: set and dict orders keyed
    by strings must never leak into prompts or choices."""
    from concurrent.futures import ThreadPoolExecutor

    names = [p.name for p in PROBES]
    with ThreadPoolExecutor(2) as pool:
        one, two = pool.map(lambda s: _subprocess_prints(names, s), (1, 2))
    assert one == two


def test_a_prompt_change_changes_the_fingerprint(monkeypatch):
    import napoleon.agents.prompting as prompting

    probe = get_probe("direct")
    before = fingerprint(probe, ROOT)
    monkeypatch.setattr(prompting, "SYSTEM_PROMPT", prompting.SYSTEM_PROMPT + " ")
    assert fingerprint(probe, ROOT) != before


def test_a_policy_change_changes_the_fingerprint(monkeypatch):
    from napoleon.agents import greedy

    probe = get_probe("greedy")
    before = fingerprint(probe, ROOT)
    # Greedy builds builders before buildings now, so its probe games may never reach a
    # building; the order it researches in shows from the first turn.
    order = greedy.GOALS["science"]["tech"]
    monkeypatch.setitem(greedy.GOALS["science"], "tech", tuple(reversed(order)))
    assert fingerprint(probe, ROOT) != before


def test_the_engine_probe_moves_with_the_game_and_not_with_agents(monkeypatch):
    import napoleon.agents.prompting as prompting
    import napoleon.fake.game as game
    from napoleon.agents import greedy

    probe = get_probe(ENGINE)
    before = fingerprint(probe, ROOT)
    monkeypatch.setattr(greedy, "REACH", 1)
    monkeypatch.setattr(prompting, "SYSTEM_PROMPT", prompting.SYSTEM_PROMPT + " ")
    assert fingerprint(probe, ROOT) == before
    monkeypatch.setattr(game, "HEAL_PER_TURN", game.HEAL_PER_TURN + 1)
    assert fingerprint(probe, ROOT) != before


def test_an_unrelated_probe_does_not_move(monkeypatch):
    import napoleon.agents.prompting as prompting

    before = fingerprint(get_probe("greedy"), ROOT)
    monkeypatch.setattr(prompting, "SYSTEM_PROMPT", prompting.SYSTEM_PROMPT + " ")
    assert fingerprint(get_probe("greedy"), ROOT) == before


def test_lock_data_round_trips():
    prints = {p.name: f"{i:016x}" for i, p in enumerate(PROBES)}
    table = parse_lock(json.dumps(lock_data(prints)))
    assert {n: e["fingerprint"] for n, e in table.items()} == prints
    assert all(table[p.name]["agent"] == p.agent for p in PROBES)
    with pytest.raises(ValueError):
        parse_lock('{"format": "something-else"}')


@given(st.sampled_from(["default", "bad_opening", "skirmish"]), st.integers(0, 500), st.data())
def test_probe_client_always_answers_with_a_legal_action(scenario, seed, data):
    """Whatever the game state, the stand-in model's reply to a direct prompt parses to an
    action from that prompt's legal list."""
    env = new_env(max_turns=6)
    snap = env.reset(scenario, seed)
    steps = data.draw(st.integers(0, 40))
    for _, _, after, _ in play_random(env, snap, random.Random(seed), max_steps=steps):
        snap = after
    if snap.done:
        return
    client = ProbeClient()
    reply = client.complete(direct_messages(snap))
    parsed = parse_reply(reply.text)
    assert parsed.action in snap.legal_actions
    assert len(client.requests) == 1
