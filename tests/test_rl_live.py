"""The rl agent on the live path: a shipped checkpoint plays a whole game on the scripted civ6
stand-in, and `scripts/live-run.sh rl` checks and records the checkpoint."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")  # the rl extra

from test_civ6 import _connect_scripted  # noqa: E402
from test_civ6_preflight import Machine, go  # noqa: E402

from napoleon.cli import main  # noqa: E402
from napoleon.recording import load_run  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "models" / "ppo.npz"


def test_the_shipped_checkpoint_plays_a_full_scripted_civ6_game(monkeypatch, tmp_path):
    """What a live night runs, minus the game: `run --backend civ6 --agent rl` to the last turn,
    every step accepted by the game, the run file closed with reason "done". Sampled, as PPO
    is trained: its argmax loops on equal moves and never ends the game (docs/rl.md)."""
    _connect_scripted(monkeypatch)
    out = tmp_path / "rl.jsonl"
    argv = ["run", "--backend", "civ6", "--agent", "rl", "--checkpoint", str(CHECKPOINT)]
    assert main([*argv, "--sample", "--turns", "30", "--out", str(out)]) == 0
    run = load_run(out)
    assert run.footer is not None and run.footer.reason == "done"
    assert run.header.agent == "rl"
    assert run.footer.final_snapshot.turn >= 30
    # The policy was trained on the fake game and plays this one badly (it often ends the turn
    # while blocked); the game refuses those and moves on. Anything else refused is a bug.
    refused = {s.result.error for s in run.steps if not s.result.ok}
    assert all(e and e.startswith("turn is blocked") for e in refused), refused


def test_preflight_records_the_checkpoint_path_and_sha256(tmp_path):
    ckpt = tmp_path / "x.npz"
    shutil.copy(CHECKPOINT, ckpt)
    ok, header, said = go(Machine(), "rl", ["--checkpoint", str(ckpt)])
    assert ok, said
    assert header["agent"] == "rl" and header["model"] == "none"
    assert header["llm_base_url"] is None  # no Ollama check, no GPU wait
    assert header["checkpoint"]["path"] == str(ckpt)
    assert header["checkpoint"]["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert not any("GPU" in s for s in said)


def test_preflight_refuses_a_missing_or_unreadable_checkpoint(tmp_path):
    ok, _, said = go(Machine(), "rl", ["--checkpoint", str(tmp_path / "nope.npz")])
    assert not ok and any("cannot load the rl checkpoint" in s for s in said)
    junk = tmp_path / "junk.npz"
    junk.write_bytes(b"not a checkpoint")
    ok, _, said = go(Machine(), "rl", ["--checkpoint", str(junk)])
    assert not ok and any("cannot load the rl checkpoint" in s for s in said)
    ok, _, said = go(Machine(), "rl")
    assert not ok and any("needs --checkpoint" in s for s in said)


def _script(*args, cwd):
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "NAPOLEON_PYTHON": sys.executable}
    return subprocess.run(
        ["bash", str(ROOT / "scripts" / "live-run.sh"), *args],
        capture_output=True, text=True, cwd=cwd, env=env, check=False, timeout=120,
    )  # fmt: skip


def test_live_run_script_needs_a_checkpoint_for_rl(tmp_path):
    done = _script("rl", "--dry-run", cwd=tmp_path)
    assert done.returncode == 2 and "needs --checkpoint" in done.stderr


def test_live_run_script_dry_run_for_rl_shows_the_header(tmp_path):
    pytest.importorskip("civ_mcp")
    done = _script(
        "rl", "--dry-run", "--allow-dirty", "--checkpoint", str(CHECKPOINT), cwd=tmp_path
    )
    assert done.returncode == 0, done.stdout + done.stderr
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    assert digest in done.stdout and "runs/rl/rl-" in done.stdout
    assert "--agent rl" in done.stdout and str(CHECKPOINT) in done.stdout
