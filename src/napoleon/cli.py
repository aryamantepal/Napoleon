"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from napoleon import __version__
from napoleon.agents import AGENTS, LLM_AGENTS
from napoleon.agents.base import Agent
from napoleon.agents.factory import make_agent
from napoleon.backend import GameBackend
from napoleon.fake import OPT_IN_SCENARIOS, SCENARIOS, SETUPS
from napoleon.llm import API_KEY_ENV, DEFAULT_BASE_URL, DEFAULT_MODEL, LLMClient, LLMError
from napoleon.match import STEPS_PER_TURN
from napoleon.stance import STANCE_NAMES

if TYPE_CHECKING:
    from napoleon.metrics import RunMetrics


def _add_llm_options(parser: argparse.ArgumentParser) -> None:
    """Options for building an LLM agent, shared by ``run`` and ``sweep``."""
    llm = parser.add_argument_group("LLM agents", "for any agent that talks to a model")
    llm.add_argument("--model", default=None, help=f"default {DEFAULT_MODEL}")
    llm.add_argument(
        "--base-url",
        default=None,
        help=f"OpenAI-compatible endpoint (default {DEFAULT_BASE_URL}, Ollama)",
    )
    llm.add_argument(
        "--api-key-env",
        default=API_KEY_ENV,
        metavar="NAME",
        help=f"environment variable holding the API key, if the endpoint needs one "
        f"(default {API_KEY_ENV})",
    )
    llm.add_argument("--temperature", type=float, default=0.2)
    llm.add_argument("--max-retries", type=int, default=2, help="retries on unusable output")
    llm.add_argument("--max-tokens", type=int, default=2048, help="per model call")
    llm.add_argument("--max-inner-steps", type=int, default=None, help="react: lookups per step")
    llm.add_argument(
        "--no-think",
        action="store_true",
        help="turn off Qwen3 thinking (reasoning_effort none, plus /no_think)",
    )
    llm.add_argument(
        "--cot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="ask for a short reasoning before the action (default); --no-cot asks for the "
        "action alone. Unrelated to --no-think, which controls the model's own thinking.",
    )
    llm.add_argument(
        "--demos",
        type=Path,
        default=None,
        metavar="FILE",
        help="few-shot demonstrations (JSONL from `napoleon demos`); default: greedy play "
        "on fake-game seeds 1000+",
    )
    llm.add_argument(
        "--turn-log",
        action="store_true",
        help="direct, voyager: show the agent the actions it chose so far this turn",
    )
    llm.add_argument("--json-mode", action="store_true", help="send response_format=json_object")
    llm.add_argument("--price-in", type=float, default=0.0, help="USD per million input tokens")
    llm.add_argument("--price-out", type=float, default=0.0, help="USD per million output tokens")
    llm.add_argument("--base", choices=["direct", "react"], default=None, help="reflexion: player")
    llm.add_argument("--max-reflections", type=int, default=None, help="reflexion: lessons shown")
    llm.add_argument(
        "--checkpoint", type=Path, default=None, help="rl: policy file from `napoleon train`"
    )
    llm.add_argument(
        "--sample",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="rl: sample actions from the policy, or --no-sample for argmax "
        "(default: sample for ppo checkpoints, argmax for q)",
    )
    llm.add_argument("--no-verify", action="store_true", help="voyager: store skills untested")
    llm.add_argument(
        "--advisor-every", type=int, default=None, help="mastaba: turns between plans (5)"
    )
    llm.add_argument(
        "--turn-tokens",
        type=int,
        default=None,
        help="mastaba: cap on the tokens a turn's LLM calls may use (10000)",
    )
    llm.add_argument(
        "--no-batch",
        action="store_true",
        help="mastaba: one LLM call per worker instead of one per turn",
    )
    llm.add_argument(
        "--max-repairs",
        type=int,
        default=None,
        help="turnplan: LLM repairs of illegal orders per turn before greedy fallback (10)",
    )
    cont = parser.add_argument_group("continual harness", "for --agent continual")
    cont.add_argument(
        "--bootstrap-from",
        type=Path,
        default=None,
        metavar="DIR",
        help="start from a saved harness (a .harness directory); frozen unless --bootstrap-update",
    )
    cont.add_argument("--bootstrap-update", action="store_true", help="keep refining it")
    cont.add_argument("--refine-warmup", type=int, default=None, help="first refinement (25)")
    cont.add_argument("--refine-every", type=int, default=None, help="steps between them (25)")
    cont.add_argument("--refine-until", type=int, default=None, help="go slow after step (200)")
    cont.add_argument("--refine-late-every", type=int, default=None, help="late interval (100)")
    cont.add_argument("--max-prompt-chars", type=int, default=None, help="strategy cap (4000)")
    cont.add_argument("--max-tool-calls", type=int, default=None, help="tool calls per step (4)")
    cont.add_argument("--no-rollback", action="store_true", help="never roll back a refinement")
    cont.add_argument(
        "--rollback-illegal-delta",
        type=float,
        default=None,
        help="roll back if the illegal-action rate rises by this much (0.15)",
    )
    cont.add_argument(
        "--rollback-score-margin",
        type=float,
        default=None,
        help="roll back if score gain per turn falls by this fraction (0.5)",
    )


def _at_least_one(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="napoleon", description=__doc__)
    parser.add_argument("--version", action="version", version=f"napoleon {__version__}")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="play one game and record it")
    run.add_argument("--agent", choices=sorted(AGENTS), default="greedy")
    run.add_argument(
        "--backend",
        choices=["fake", "civ6", "civ6-scripted"],
        default="fake",
        help="fake game, real Civ VI through civ6-mcp, or civ6-mcp's scripted stand-in",
    )
    run.add_argument(
        "--save",
        action="append",
        default=[],
        metavar="SCENARIO=SAVE",
        help="civ6 only: the save to load for a scenario (repeatable); defaults in "
        "napoleon.civ6.DEFAULT_SAVES, including CivBench's ground_control, snowflake and cry_havoc",
    )
    run.add_argument("--port", type=int, default=4318, help="civ6 only: FireTuner port")
    run.add_argument(
        "--attach",
        action="store_true",
        help="civ6 only: play on from the game already open instead of loading a save",
    )
    run.add_argument(
        "--incremental",
        action="store_true",
        help="civ6 only: after an action, re-read only what it can have changed instead of the "
        "whole game (docs/civ6-live-setup.md, 'Snapshot cost')",
    )
    run.add_argument(
        "--verify-incremental",
        nargs="?",
        const="log",
        choices=["log", "raise"],
        default=None,
        metavar="log|raise",
        help="civ6 only: implies --incremental, and also does the full read after every action "
        "and compares; on a difference log it and play on with the full read (default), or raise",
    )
    run.add_argument(
        "--profile-reads",
        action="store_true",
        help="civ6 only: print the time of every game read and action as PROFILE lines "
        "(also on with NAPOLEON_PROFILE_READS=1); python -m napoleon.civ6.profile LOG sums them",
    )
    run.add_argument(
        "--continue",
        dest="continue_run",
        type=Path,
        default=None,
        metavar="RUN",
        help="resume an unfinished run into the same RUN.jsonl file (with --backend civ6 --attach)",
    )
    run.add_argument(
        "--scenario",
        default="default",
        help=f"fake game: one of {', '.join(SCENARIOS)}, or {', '.join(OPT_IN_SCENARIOS)} "
        "(a rival that expands fast); civ6: a scenario with a save",
    )
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--setup",
        choices=sorted(SETUPS),
        default="default",
        help="fake game only: 'civbench' is a CivBench-scale game (Standard map, 7 rivals, "
        "330 turns, Quick pacing; docs/fake-civbench.md)",
    )
    run.add_argument(
        "--turns",
        type=int,
        default=None,
        help="turn limit (default 100; 330 for --setup civbench)",
    )
    run.add_argument(
        "--max-steps",
        type=int,
        default=100_000,
        help="stop after this many steps even if the game is not over (default: no limit)",
    )
    run.add_argument(
        "--steps-per-turn",
        type=_at_least_one,
        default=None,
        metavar="N",
        help="end a turn the agent has not ended within N steps, and go on (default: no limit)",
    )
    run.add_argument(
        "--out", type=Path, default=None, help="run file (default runs/<agent>-<seed>.jsonl)"
    )
    _add_llm_options(run)
    run.add_argument(
        "--shots", type=int, default=0, help="few-shot demonstrations per prompt (0 = zero-shot)"
    )

    run.add_argument(
        "--stance",
        choices=STANCE_NAMES,
        default="none",
        help="a stated strategy added to the prompt (continual: the starting strategy)",
    )

    refl = run.add_argument_group("episodes and memory")
    refl.add_argument("--episodes", type=int, default=1, help="games to play in a row")
    refl.add_argument(
        "--vary-seed",
        action="store_true",
        help="episode N uses seed+N-1 (default: every episode replays the same seed)",
    )
    refl.add_argument(
        "--memory",
        type=Path,
        default=None,
        help="reflexion: reflection file (default runs/memory/reflexion.jsonl)",
    )
    refl.add_argument(
        "--clear-memory", action="store_true", help="reflexion: start with no lessons"
    )

    sk = run.add_argument_group("skills")
    sk.add_argument(
        "--skills",
        type=Path,
        default=None,
        help="voyager: skill library file (default runs/skills/library.json)",
    )
    sk.add_argument("--clear-skills", action="store_true", help="voyager: start with no skills")
    sk.add_argument(
        "--lessons",
        type=Path,
        default=None,
        metavar="DIR",
        help="direct, react, turnplan: put lessons from this library (e.g. skills/) in the "
        "prompt each turn; the run header records the library version (docs/lessons.md)",
    )
    sk.add_argument("--lessons-k", type=int, default=3, help="lessons shown per decision")

    c6 = sub.add_parser(
        "civ6-check",
        help="check the Civ VI backend's assumptions against a running game",
        description=(
            "Connects to a running Civ VI and runs the first-session checks. Load a throwaway "
            "save first: --allow-orders, --allow-attack and --turns change the game."
        ),
    )
    c6.add_argument("--port", type=int, default=4318, help="FireTuner port")
    c6.add_argument("--allow-orders", action="store_true", help="fortify and skip a unit (check 2)")
    c6.add_argument("--allow-attack", action="store_true", help="attack an adjacent barbarian")
    c6.add_argument(
        "--turns",
        type=int,
        default=0,
        help="end this many turns with the greedy agent while collecting blockers (default 0)",
    )
    c6.add_argument("--out", type=Path, default=Path("runs/civ6-check"))

    sweep = sub.add_parser(
        "sweep", help="run an agents x scenarios x seeds matrix and write comparison tables"
    )
    sweep.add_argument("--agents", nargs="+", choices=sorted(AGENTS), required=True)
    sweep.add_argument(
        "--scenarios",
        nargs="+",
        choices=(*SCENARIOS, *OPT_IN_SCENARIOS),
        default=["default", "bad_opening"],
    )
    sweep.add_argument(
        "--seeds", nargs="+", default=["0", "1", "2"], help="seeds, or ranges like 0-4"
    )
    sweep.add_argument("--turns", type=int, default=50)
    sweep.add_argument("--out", type=Path, default=Path("runs/sweep"))
    sweep.add_argument("--workers", type=int, default=1, help="cells to run in parallel threads")
    sweep.add_argument(
        "--episodes", type=int, default=1, help="games per cell (for learning agents)"
    )
    sweep.add_argument("--max-steps", type=int, default=100_000, help="per game")
    sweep.add_argument(
        "--resume", action="store_true", help="skip cells whose run files are already complete"
    )
    _add_llm_options(sweep)
    sweep.add_argument(
        "--shots",
        nargs="+",
        type=int,
        default=[0],
        help="few-shot counts to compare, for example 0 3 (LLM agents only)",
    )
    sweep.add_argument(
        "--stances",
        nargs="+",
        choices=STANCE_NAMES,
        default=["none"],
        help="strategy stances to compare, for example none aggressive (LLM agents only)",
    )
    sweep.add_argument(
        "--rag-k",
        type=int,
        default=10,
        metavar="K",
        help="K of RAG@K in the summary: turns a diary intent has to be carried out (10)",
    )

    demos = sub.add_parser(
        "demos", help="write a few-shot demonstration file from greedy play or recorded runs"
    )
    demos.add_argument("--out", type=Path, required=True)
    demos.add_argument(
        "--from",
        dest="sources",
        type=Path,
        nargs="*",
        default=[],
        help="finished fake-game run files to replay (default: roll greedy out on --seeds)",
    )
    demos.add_argument("--seeds", nargs="+", default=["1000-1005"], help="for the greedy rollout")
    demos.add_argument("--turns", type=int, default=40)

    train = sub.add_parser(
        "train", help="train an RL policy on the fake game (numpy only; needs the [rl] extra)"
    )
    train.add_argument("--agent", choices=["ppo", "q"], default="ppo")
    train.add_argument("--episodes", type=int, default=1000)
    train.add_argument(
        "--scenario", nargs="+", choices=SCENARIOS, default=["default", "bad_opening"]
    )
    train.add_argument("--turns", type=int, default=30, help="game length while training")
    train.add_argument("--eval-turns", type=int, default=50, help="game length for evaluation")
    train.add_argument("--eval-seeds", nargs="+", default=["0-4"], help="held-out seeds")
    train.add_argument("--eval-every", type=int, default=64, help="episodes between evaluations")
    train.add_argument("--seed", type=int, default=0, help="initialisation and sampling seed")
    train.add_argument("--hidden", type=int, default=32, help="ppo: hidden units; 0 is linear")
    train.add_argument(
        "--features", type=int, choices=[2, 3], default=3, help="feature version (default 3)"
    )
    train.add_argument("--lr", type=float, default=None)
    train.add_argument("--batch-episodes", type=int, default=16, help="ppo: games per update")
    train.add_argument("--out", type=Path, default=Path("models/ppo.npz"))
    train.add_argument("--curve", type=Path, default=None, help="default: <out>.curve.csv")
    train.add_argument(
        "--plot", type=Path, default=None, help="learning-curve SVG, default: <out>.curve.svg"
    )
    train.add_argument(
        "--workers", type=int, default=1,
        help="ppo: rollout processes (0: all but two cores); results do not depend on it",
    )  # fmt: skip
    train.add_argument(
        "--rivals", default=None, metavar="MIX",
        help="train against greedy and/or random rivals, e.g. greedy=2,random=1: the terminal "
        "reward is per point of margin over the rival's score on the same game",
    )  # fmt: skip
    train.add_argument(
        "--eval-every-updates", type=int, default=None,
        help="ppo: evaluate on the held-out seeds every N updates (instead of --eval-every)",
    )  # fmt: skip
    train.add_argument(
        "--checkpoint-dir", type=Path, default=None,
        help="write resumable state and policy-<games>.npz here",
    )  # fmt: skip
    train.add_argument(
        "--checkpoint-every", type=int, default=10, help="updates between checkpoints"
    )
    train.add_argument(
        "--resume", action="store_true", help="continue from --checkpoint-dir/state.npz"
    )
    train.add_argument("--setup", default=None, help="fake-game setup, if the engine has one")

    ft = sub.add_parser(
        "finetune", help="LoRA-tune a small local model with MLX: sft, dagger, eval, data"
    )
    fsub = ft.add_subparsers(dest="finetune_command", required=True)

    def student_options(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--model", default=None, help="MLX model (default mlx-community/Qwen3-1.7B-4bit)"
        )
        p.add_argument(
            "--no-cot", dest="cot", action="store_false", help="targets without reasoning"
        )
        p.add_argument("--iters", type=int, default=None, help="LoRA training iterations")
        p.add_argument("--batch-size", type=int, default=None)
        p.add_argument("--lr", type=float, default=None, help="LoRA learning rate")
        p.add_argument("--num-layers", type=int, default=None, help="layers given LoRA adapters")
        p.add_argument("--max-seq-length", type=int, default=None)

    def teacher_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--teacher", choices=["greedy", "rl", "llm"], default="greedy")
        p.add_argument("--teacher-checkpoint", type=Path, default=None, help="rl teacher's .npz")
        p.add_argument("--teacher-model", default="qwen3.8:27b-mlx", help="llm teacher, on Ollama")
        p.add_argument("--teacher-base-url", default=None, help=f"default {DEFAULT_BASE_URL}")

    f_data = fsub.add_parser("data", help="write chat-format train/valid JSONL, no training")
    f_data.add_argument("--out", type=Path, required=True)
    f_data.add_argument("--from", dest="sources", type=Path, nargs="*", default=[])
    f_data.add_argument("--seeds", nargs="+", default=["2000-2007"])
    f_data.add_argument("--turns", type=int, default=40)
    f_data.add_argument("--no-cot", dest="cot", action="store_false")
    teacher_options(f_data)

    f_sft = fsub.add_parser("sft", help="supervised fine-tuning (behavior cloning from a teacher)")
    f_sft.add_argument(
        "--from",
        dest="sources",
        type=Path,
        nargs="*",
        default=[],
        help="finished fake-game run files to learn from (default: fresh greedy games)",
    )
    f_sft.add_argument("--out", type=Path, required=True, help="adapter directory")
    f_sft.add_argument(
        "--seeds", nargs="+", default=["2000-2007"], help="seeds for fresh greedy games"
    )
    f_sft.add_argument("--turns", type=int, default=40)
    f_sft.add_argument("--dry-run", action="store_true", help="build the data, print the command")
    student_options(f_sft)
    teacher_options(f_sft)

    f_dag = fsub.add_parser("dagger", help="roll out the student, relabel bad windows, soft SFT")
    f_dag.add_argument("--out", type=Path, required=True)
    f_dag.add_argument(
        "--adapter", type=Path, default=None, help="start from this adapter (an sft result)"
    )
    f_dag.add_argument("--iterations", type=int, default=3)
    f_dag.add_argument("--steps-per-iter", type=int, default=48)
    f_dag.add_argument("--window", type=int, default=8, help="steps per scored window")
    f_dag.add_argument(
        "--bad-below", type=float, default=0.75, help="relabel windows scoring below"
    )
    f_dag.add_argument("--turns", type=int, default=30)
    student_options(f_dag)
    teacher_options(f_dag)

    f_eval = fsub.add_parser("eval", help="score a student on held-out seeds")
    f_eval.add_argument("--adapter", type=Path, default=None, help="omit for the base model")
    f_eval.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=["default"])
    f_eval.add_argument("--seeds", nargs="+", default=["0-1"])
    f_eval.add_argument("--turns", type=int, default=12)
    f_eval.add_argument("--max-steps", type=int, default=120)
    f_eval.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="student sampling temperature (0 = greedy decoding)",
    )
    f_eval.add_argument("--out", type=Path, default=Path("runs/finetune-eval"))
    f_eval.add_argument("--label", default=None)
    student_options(f_eval)

    report = sub.add_parser("report", help="aggregate the run files in a directory into tables")
    report.add_argument("path", type=Path)
    report.add_argument("--out", type=Path, default=None, help="default: the same directory")
    report.add_argument(
        "--rag-k",
        "--followthrough-window",
        dest="rag_k",
        type=int,
        default=10,
        metavar="K",
        help="K of RAG@K: turns a diary intent has to be carried out (default 10; CivBench "
        "also reports 5 and 20)",
    )

    metrics = sub.add_parser("metrics", help="print metrics for a recorded run")
    metrics.add_argument("path", type=Path)
    metrics.add_argument(
        "--rag-k",
        "--followthrough-window",
        dest="rag_k",
        type=int,
        default=10,
        metavar="K",
        help="K of RAG@K (default 10)",
    )

    compare = sub.add_parser("compare", help="overlay several run files on one HTML page")
    compare.add_argument("paths", type=Path, nargs="+")
    compare.add_argument("--html", type=Path, default=Path("compare.html"))

    cl = sub.add_parser(
        "compare-live", help="compare one live run with fake-game runs of the same agent, by turn"
    )
    cl.add_argument("live", type=Path, help="run file written with --backend civ6")
    cl.add_argument("fake", type=Path, nargs="+", help="one or more fake-game run files")
    cl.add_argument("--csv", type=Path, default=None, help="also write the per-turn table as CSV")
    cl.add_argument("--html", type=Path, default=None, help="also write a page with line charts")

    replay = sub.add_parser("replay", help="turn a run file into a replay JSON and HTML page")
    replay.add_argument("path", type=Path)
    replay.add_argument("--out", type=Path, default=None, help="default: <run>.replay.json")
    replay.add_argument("--html", type=Path, default=None, help="default: <run>.replay.html")
    replay.add_argument("--no-html", action="store_true")

    clip = sub.add_parser(
        "clip", help="turn a run file into a GIF (or MP4 with ffmpeg), one frame per turn"
    )
    clip.add_argument("path", type=Path)
    clip.add_argument(
        "--out", type=Path, default=None, help="default: <run>.gif; .mp4 needs ffmpeg"
    )
    clip.add_argument("--turns", default=None, metavar="A-B", help="only these turns, for 50-80")
    clip.add_argument("--fps", type=float, default=8.0, help="frames (turns) per second")

    fp = sub.add_parser(
        "fingerprint",
        help="hash each probe's behaviour (agent + flags) on fixed games; see docs/sprt.md",
    )
    fp.add_argument("--probe", nargs="+", default=None, help="probes to hash (default: all)")
    fp.add_argument("--write", action="store_true", help="update sprt/fingerprints.json")
    fp.add_argument(
        "--check", action="store_true", help="exit 1 if sprt/fingerprints.json is not current"
    )

    sprt = sub.add_parser(
        "sprt",
        help="play two probes on the same games until a sequential test decides",
        description=(
            "Plays --new and --base (probes from `napoleon fingerprint`) on the same fake "
            "games and runs a sequential probability ratio test on wins, draws and losses "
            "by final score. See docs/sprt.md."
        ),
    )
    sprt.add_argument("--new", required=True, metavar="PROBE", help="the changed behaviour")
    sprt.add_argument("--base", required=True, metavar="PROBE", help="what it is compared with")
    sprt.add_argument(
        "--base-ref",
        default=None,
        metavar="REF",
        help="play the base side at this git ref (a change to existing behaviour)",
    )
    sprt.add_argument(
        "--kind",
        choices=["gainer", "non-regression", "ablation"],
        required=True,
        help="gainer: is it better; non-regression: is it no worse; ablation: measure a new "
        "opt-in behaviour against the configuration without it",
    )
    sprt.add_argument("--elo0", type=float, default=None, help="H0 (default by kind)")
    sprt.add_argument("--elo1", type=float, default=None, help="H1 (default by kind)")
    sprt.add_argument("--alpha", type=float, default=0.1, help="false H1 rate (default 0.1)")
    sprt.add_argument("--beta", type=float, default=0.1, help="false H0 rate (default 0.1)")
    sprt.add_argument("--max-games", type=int, default=100)
    sprt.add_argument(
        "--scenarios", nargs="+", choices=SCENARIOS, default=["default", "bad_opening"]
    )
    sprt.add_argument("--seed", type=int, default=0, help="first seed; seeds count up")
    sprt.add_argument(
        "--turns",
        type=int,
        default=None,
        help="turn limit (default: the longer Probe.turns of the two probes)",
    )
    sprt.add_argument(
        "--steps-per-turn",
        type=_at_least_one,
        default=STEPS_PER_TURN,
        metavar="N",
        help="the runner ends a turn still open after N steps, and the game goes on "
        f"(default {STEPS_PER_TURN})",
    )
    sprt.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="per game (default steps-per-turn x turns, so games end on the turn limit)",
    )
    sprt.add_argument("--workers", type=int, default=1, help="games in parallel threads")
    sprt.add_argument("--runs", type=Path, default=None, help="run files (default runs/sprt/...)")
    sprt.add_argument("--out", type=Path, default=None, help="report (default sprt/reports/...)")
    sprt.add_argument("--resume", action="store_true", help="reuse finished games in --runs")
    model = sprt.add_argument_group(
        "model", "for LLM probes; every other option that changes play belongs to the probe"
    )
    model.add_argument("--model", default=None, help=f"default {DEFAULT_MODEL}")
    model.add_argument("--base-url", default=None, help=f"default {DEFAULT_BASE_URL}")
    model.add_argument("--api-key-env", default=API_KEY_ENV, metavar="NAME")
    model.add_argument("--temperature", type=float, default=0.2)
    model.add_argument("--no-think", action="store_true", help="turn off Qwen3 thinking")
    model.add_argument("--json-mode", action="store_true")
    model.add_argument("--price-in", type=float, default=0.0)
    model.add_argument("--price-out", type=float, default=0.0)

    gate = sub.add_parser(
        "gate", help="check that every behaviour change in this branch has a passing SPRT"
    )
    gate.add_argument("--base-ref", default="origin/main", help="what the branch is compared with")
    gate.add_argument("--summary", type=Path, default=None, help="also append markdown here")
    gate.add_argument(
        "--waive",
        metavar="REASON",
        default=None,
        help="first record a maintainer waiver for this branch's engine change (docs/sprt.md)",
    )
    _add_lessons_parser(sub)
    return parser


def _add_lessons_parser(sub: Any) -> None:
    ls = sub.add_parser(
        "lessons",
        help="post-game review into a versioned lesson library, its score log, and export",
        description="Learn from live games without training. See docs/lessons.md.",
    )
    lsub = ls.add_subparsers(dest="lessons_command", required=True)

    def lib(p: argparse.ArgumentParser) -> None:
        p.add_argument("--dir", type=Path, default=Path("skills"), help="library (default skills/)")

    rv = lsub.add_parser("review", help="an LLM reads a run and adds 1-3 lessons as a new version")
    rv.add_argument("run", type=Path)
    rv.add_argument("--dry-run", action="store_true", help="print the lessons, store nothing")
    rv.add_argument("--digest", action="store_true", help="print the digest and stop (no LLM)")
    lib(rv)
    _add_llm_options(rv)

    lg = lsub.add_parser("log", help="add finished runs to the score log of their library version")
    lg.add_argument("runs", type=Path, nargs="+")
    lg.add_argument(
        "--version", default=None, help="for runs played without --lessons (v0000: baseline)"
    )
    lib(lg)

    st = lsub.add_parser("status", help="score per library version, every game, keep or revert")
    st.add_argument("--turn", type=int, default=100, help="score read at this turn (default 100)")
    st.add_argument("--scenario", default=None, help="further filter: games on this scenario")
    st.add_argument(
        "--backend",
        default=None,
        help="compare only games on this backend (fake, civ6, or all to pool them); "
        "default: the backend of the latest logged game",
    )
    st.add_argument("--min-games", type=int, default=3)
    st.add_argument("--json", action="store_true")
    lib(st)

    sh = lsub.add_parser("show", help="the lessons of a version (default: current)")
    sh.add_argument("--version", default=None)
    lib(sh)

    rb = lsub.add_parser("rollback", help="publish a new version without VERSION's lessons")
    rb.add_argument("version")
    rb.add_argument("--reason", default="")
    lib(rb)

    ex = lsub.add_parser("export", help="(snapshot, plan, outcome) JSONL for later fine-tuning")
    ex.add_argument("runs", type=Path, nargs="+")
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--format", choices=["raw", "sft", "kto"], default="raw")
    ex.add_argument("--horizon", type=int, default=10, help="turns ahead for a turn's outcome")


def _lessons(args: argparse.Namespace) -> int:
    from napoleon.lessons import scores
    from napoleon.lessons.export import export
    from napoleon.lessons.library import LessonLibrary, LibraryError
    from napoleon.lessons.review import ReviewError, digest_run, render_digest, review_run
    from napoleon.recording import load_run

    cmd = args.lessons_command
    try:
        if cmd == "export":
            print(json.dumps(export(args.runs, args.out, args.format, args.horizon)))
            return 0
        library = LessonLibrary(args.dir)
        if cmd == "review":
            run = load_run(args.run)
            if args.digest:
                print(render_digest(digest_run(run)))
                return 0
            review = review_run(run, build_client(args), max_tokens=args.max_tokens)
            out: dict[str, Any] = {
                "run_id": review.digest.run_id,
                "lessons": [lesson.model_dump(mode="json") for lesson in review.lessons],
                "llm_calls": review.usage.calls,
            }
            if not args.dry_run:
                v = library.add(review.lessons, note=f"review of {args.run}")
                out |= {"version": v.version, "parent": v.parent}
            print(json.dumps(out, indent=2))
            return 0
        if cmd == "log":
            for path in args.runs:
                e = scores.log_run(library, load_run(path), path, args.version)
                print(
                    json.dumps({"run_id": e.run_id, "version": e.version, "score_at": e.score_at})
                )
            return 0
        if cmd == "status":
            data = scores.status(library, args.turn, args.scenario, args.min_games, args.backend)
            print(json.dumps(data, indent=2) if args.json else scores.render_status(data), end="")
            return 0
        if cmd == "show":
            name = args.version or library.current
            v = library.version(name)
            print(
                json.dumps(
                    v.model_dump(mode="json")
                    | {
                        "texts": [
                            lesson.model_dump(mode="json") for lesson in library.lessons(name)
                        ]
                    },
                    indent=2,
                )
            )
            return 0
        v = library.rollback(args.version, args.reason)  # rollback
        print(json.dumps(v.model_dump(mode="json"), indent=2))
        return 0
    except (LibraryError, ReviewError, LLMError, ValueError, OSError) as exc:
        print(f"napoleon: {exc}", file=sys.stderr)
        return 2


def main(argv: list[str] | None = None) -> int:
    from napoleon.recording import NewerSchemaError

    try:
        return _main(argv)
    except NewerSchemaError as exc:  # any command that reads a run file
        print(f"napoleon: {exc}", file=sys.stderr)
        return 2


def _main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        from napoleon.env import CivEnv
        from napoleon.fake import FakeCivGame
        from napoleon.recording import inspect_resume
        from napoleon.runner import STUCK_LIMIT, run_episodes, run_game

        if args.setup != "default" and args.backend != "fake":
            print("napoleon: --setup applies to the fake backend only", file=sys.stderr)
            return 2
        setup = SETUPS[args.setup]
        if args.setup != "default" and args.scenario not in setup.scenarios:
            print(
                f"napoleon: setup {args.setup} has only the scenarios {', '.join(setup.scenarios)}",
                file=sys.stderr,
            )
            return 2
        if args.turns is None:
            args.turns = setup.turns
        if args.continue_run is not None:
            if args.episodes > 1:
                print("napoleon: --continue cannot be used with --episodes > 1", file=sys.stderr)
                return 2
            if args.out is not None and args.out.resolve() != args.continue_run.resolve():
                print(
                    "napoleon: --out and --continue must name the same file, or omit --out",
                    file=sys.stderr,
                )
                return 2
            try:
                inspect_resume(args.continue_run)
            except (OSError, ValueError) as exc:
                print(f"napoleon: {exc}", file=sys.stderr)
                return 2
            if args.backend != "civ6":
                print(
                    "napoleon: --continue requires --backend civ6 --attach "
                    "(there is no live game to attach to)",
                    file=sys.stderr,
                )
                return 2
            if not args.attach:
                print("napoleon: --continue requires --attach", file=sys.stderr)
                return 2
        profile_reads = args.profile_reads or os.environ.get("NAPOLEON_PROFILE_READS") == "1"
        if args.backend == "fake" and (args.incremental or args.verify_incremental):
            print("napoleon: --incremental applies to the civ6 backends only", file=sys.stderr)
            return 2
        tag = "" if args.setup == "default" else f"{args.setup}-"
        name = f"{args.backend}-{tag}{args.agent}-{args.scenario}-{args.seed}.jsonl"
        out = args.continue_run or args.out or Path("runs") / name
        backend: GameBackend
        if args.backend == "fake":
            try:
                backend = FakeCivGame(max_turns=args.turns, setup=args.setup)
            except ValueError as exc:
                print(f"napoleon: {exc}", file=sys.stderr)
                return 2
        else:
            from napoleon.civ6 import DEFAULT_SAVES, Civ6Backend

            saves = dict(s.split("=", 1) for s in args.save)
            if args.backend == "civ6":
                from napoleon.civ6.live import connect

                saves = {**DEFAULT_SAVES, **saves}
                # Only the options that were asked for, so a plain run calls connect() as before.
                options: dict[str, Any] = {}
                if args.incremental:
                    options["incremental"] = True
                if args.verify_incremental:
                    options["verify"] = args.verify_incremental
                if profile_reads:
                    options["profile_reads"] = True
                backend = connect(
                    saves, port=args.port, max_turns=args.turns, attach=args.attach, **options
                )
            else:
                from napoleon.civ6.profile import ReadProfiler
                from napoleon.civ6.scripted import ScriptedSource

                saves = saves or {args.scenario: "napoleon_default"}
                profiler = ReadProfiler() if profile_reads else None
                backend = Civ6Backend(
                    profiler.wrap(ScriptedSource()) if profiler else ScriptedSource(),
                    saves,
                    max_turns=args.turns,
                    incremental=args.incremental,
                    verify=args.verify_incremental,
                    profiler=profiler,
                )
        env = CivEnv(backend)
        try:
            agent = build_agent(args)
            if args.episodes > 1:
                seeds = [args.seed + (i if args.vary_seed else 0) for i in range(args.episodes)]
                results = run_episodes(
                    env,
                    agent,
                    out.parent,
                    backend=args.backend,
                    stem=out.stem,
                    scenario=args.scenario,
                    seeds=seeds,
                    max_steps=args.max_steps,
                    steps_per_turn=args.steps_per_turn,
                )
                rows = [
                    _summary(m)
                    | {
                        "episode": n,
                        "seed": s,
                        "run_file": str(out.parent / f"{out.stem}-ep{n}.jsonl"),
                    }
                    for n, (m, s) in enumerate(zip(results, seeds, strict=True), 1)
                ]
                print(json.dumps({"episodes": rows}, indent=2))
                return 0
            m = run_game(
                env,
                agent,
                out,
                backend=args.backend,
                scenario=args.scenario,
                seed=args.seed,
                max_steps=args.max_steps,
                # Live games run unattended for hours: don't let one refused action loop forever.
                stuck_limit=STUCK_LIMIT if args.backend == "civ6" else None,
                steps_per_turn=args.steps_per_turn,
                continue_run=args.continue_run is not None,
            )
        except (LLMError, ValueError, OSError) as exc:
            print(f"napoleon: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(_summary(m) | {"run_file": str(out)}, indent=2))
        return 0
    if args.command == "civ6-check":
        return _civ6_check(args)
    if args.command == "sweep":
        return _sweep(args)
    if args.command == "train":
        return _train(args)
    if args.command == "finetune":
        from napoleon.finetune.cli import run as finetune_run

        return finetune_run(args)
    if args.command == "demos":
        from napoleon.fewshot import DEMO_SCENARIOS, demos_from_run, greedy_demos, save_demos
        from napoleon.sweep import parse_seeds

        if args.sources:
            found = [d for p in args.sources for d in demos_from_run(p)]
        else:
            found = greedy_demos(parse_seeds(args.seeds), DEMO_SCENARIOS, args.turns)
        save_demos(found, args.out)
        print(json.dumps({"demos": len(found), "out": str(args.out)}))
        return 0
    if args.command == "report":
        from napoleon.sweep import write_report

        summary, out = write_report(args.path, args.out, args.rag_k)
        print((out / "summary.md").read_text(encoding="utf-8"))
        return 0 if summary else 1
    if args.command == "metrics":
        from napoleon.metrics import compute_metrics
        from napoleon.recording import load_run

        metrics = compute_metrics(load_run(args.path), args.rag_k)
        print(json.dumps(_summary(metrics), indent=2))
        return 0
    if args.command == "compare":
        from napoleon.replay import write_compare

        try:
            data = write_compare(args.paths, args.html)
        except ValueError as exc:  # a run with no snapshots, or a file that is not a run
            print(f"napoleon: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"runs": len(data["runs"]), "html": str(args.html)}))
        return 0
    if args.command == "compare-live":
        from napoleon.compare_live import render_text, write_compare_live

        try:
            data = write_compare_live(args.live, args.fake, args.csv, args.html)
        except (ValueError, OSError) as exc:  # no snapshots, not a run file, or unreadable
            print(f"napoleon: {exc}", file=sys.stderr)
            return 2
        print(render_text(data), end="")
        return 0
    if args.command == "replay":
        from napoleon.replay import write_replay

        stem = args.path.with_suffix("")
        out = args.out or stem.with_suffix(".replay.json")
        html = None if args.no_html else (args.html or stem.with_suffix(".replay.html"))
        replay = write_replay(args.path, out, html)
        files = {"replay": str(out)} | ({"html": str(html)} if html else {})
        print(json.dumps({"turns": len(replay["frames"]), "steps": len(replay["steps"])} | files))
        return 0
    if args.command == "clip":
        from napoleon.clip import parse_turns, write_clip

        out = args.out or args.path.with_suffix(".gif")
        try:
            turns = parse_turns(args.turns) if args.turns else (None, None)
            info = write_clip(args.path, out, turns, args.fps)
        except (ValueError, OSError) as exc:  # bad range, no Pillow or ffmpeg, not a run file
            print(f"napoleon: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(info))
        return 0
    if args.command == "lessons":
        return _lessons(args)
    if args.command == "fingerprint":
        return _fingerprint(args)
    if args.command == "sprt":
        return _sprt(args)
    if args.command == "gate":
        from napoleon.gate import render, run_gate, write_waiver

        if args.waive is not None:
            try:
                path = write_waiver(args.base_ref, args.waive)
            except ValueError as exc:
                print(f"napoleon: {exc}", file=sys.stderr)
                return 1
            print(f"wrote {path}; commit it")
        verdict = run_gate(args.base_ref)
        text = render(verdict, args.base_ref)
        print(text)
        if args.summary is not None:
            with args.summary.open("a", encoding="utf-8") as fh:
                fh.write(text)
        return 0 if verdict.ok else 1
    build_parser().print_help()
    return 0


# Default SPRT bounds by kind: wide, because LLM games are slow; the gate allows no wider.
SPRT_BOUNDS = {"gainer": (0.0, 200.0), "ablation": (0.0, 200.0), "non-regression": (-200.0, 0.0)}


def _fingerprint(args: argparse.Namespace) -> int:
    from napoleon.probes import LOCK_PATH, fingerprints, read_lock, write_lock

    prints = fingerprints(args.probe)
    if args.check:
        lock = read_lock() if LOCK_PATH.exists() else {}
        stale: dict[str, tuple[str, str | None]] = {
            n: (str(lock.get(n, {}).get("fingerprint")), fp)
            for n, fp in prints.items()
            if str(lock.get(n, {}).get("fingerprint")) != fp
        }
        stale |= {n: (str(lock[n].get("fingerprint")), None) for n in lock if n not in prints}
        if args.probe is None and stale:
            for n, (old, new) in sorted(stale.items()):
                print(f"{n}: lock {old}, code {new}", file=sys.stderr)
            print("napoleon: run `napoleon fingerprint --write`", file=sys.stderr)
            return 1
    if args.write:
        if args.probe is not None:
            print("napoleon: --write needs every probe; drop --probe", file=sys.stderr)
            return 2
        write_lock(prints)
    print(json.dumps(prints, indent=2))
    return 0


def _sprt(args: argparse.Namespace) -> int:
    from napoleon.match import (
        LocalSide,
        RefSide,
        client_flags,
        default_report_path,
        game_settings,
        run_match,
    )
    from napoleon.probes import get_probe
    from napoleon.sprt import SPRT, GameRow

    try:
        new_probe, base_probe = get_probe(args.new), get_probe(args.base)
        lo, hi = SPRT_BOUNDS[args.kind]
        test = SPRT(
            lo if args.elo0 is None else args.elo0,
            hi if args.elo1 is None else args.elo1,
            args.alpha,
            args.beta,
        )
    except ValueError as exc:
        print(f"napoleon: {exc}", file=sys.stderr)
        return 2
    flags = client_flags(args)
    new = LocalSide(new_probe, flags)
    base: LocalSide | RefSide = (
        RefSide(base_probe, flags, args.base_ref, Path("."))
        if args.base_ref
        else LocalSide(base_probe, flags)
    )
    uses_model = new_probe.agent in LLM_AGENTS or base_probe.agent in LLM_AGENTS
    model = (
        {
            "model": args.model or DEFAULT_MODEL,
            "base_url": args.base_url or DEFAULT_BASE_URL,
            "temperature": args.temperature,
            "no_think": args.no_think,
        }
        if uses_model
        else {}
    )
    report_path = args.out or default_report_path(args.new, args.base, args.base_ref)
    runs = args.runs or Path("runs/sprt") / report_path.stem

    def show(row: GameRow) -> None:
        print(
            f"game {row.game}: {row.scenario} seed {row.seed}  new {row.new_score} "
            f"base {row.base_score}  {row.outcome}  LLR {row.llr:+.3f} "
            f"[{test.lower:.3f}, {test.upper:.3f}]  ended: new {row.new_ended} "
            f"T{row.new_turns} ({row.new_forced} forced), base {row.base_ended} "
            f"T{row.base_turns} ({row.base_forced} forced)",
            file=sys.stderr,
            flush=True,
        )

    try:
        report = run_match(
            new,
            base,
            test,
            kind=args.kind,
            scenarios=args.scenarios,
            seed=args.seed,
            game=game_settings(
                new_probe, base_probe, args.turns, args.max_steps, args.steps_per_turn
            ),
            max_games=args.max_games,
            runs_dir=runs,
            report_path=report_path,
            model=model,
            workers=args.workers,
            resume=args.resume,
            on_game=show,
        )
    except (LLMError, RuntimeError, ValueError) as exc:
        print(f"napoleon: {exc}", file=sys.stderr)
        return 2
    finally:
        if isinstance(base, RefSide):
            base.close()
    s = report.summary
    print(json.dumps({"report": str(report_path)} | s.model_dump(), indent=2))
    return 0


def build_client(args: argparse.Namespace) -> LLMClient:
    from napoleon.llm import make_client
    from napoleon.usage import Pricing

    return make_client(
        args.model,
        args.base_url,
        args.api_key_env,
        temperature=args.temperature,
        pricing=Pricing(input_per_mtok=args.price_in, output_per_mtok=args.price_out),
        no_think=args.no_think,
        json_mode=args.json_mode,
    )


def _continual_options(args: argparse.Namespace) -> dict[str, Any]:
    from napoleon.harness import Limits
    from napoleon.refiner import RollbackPolicy, Schedule

    def given(**kw: Any) -> dict[str, Any]:
        return {k: v for k, v in kw.items() if v is not None}

    sched = given(
        warmup=args.refine_warmup,
        interval=args.refine_every,
        until=args.refine_until,
        late_interval=args.refine_late_every,
    )
    roll = given(illegal_delta=args.rollback_illegal_delta, score_margin=args.rollback_score_margin)
    return {
        "schedule": Schedule(**sched),
        "rollback": RollbackPolicy(enabled=not args.no_rollback, **roll),
        "limits": Limits(**given(max_prompt_chars=args.max_prompt_chars)),
        "bootstrap_from": args.bootstrap_from,
        "bootstrap_update": args.bootstrap_update,
        "max_tool_calls": args.max_tool_calls,
    }


def _agent_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        **_continual_options(args),
        "max_retries": args.max_retries,
        "max_tokens": args.max_tokens,
        "cot": args.cot,
        "turn_log": args.turn_log or None,
        "demos": args.demos,
        "shots": args.shots if isinstance(args.shots, int) else None,
        "stance": args.stance if isinstance(getattr(args, "stance", None), str) else None,
        "max_inner_steps": args.max_inner_steps,
        "checkpoint": args.checkpoint,
        "sample": args.sample,
        "base": args.base,
        "max_reflections": args.max_reflections,
        "verify": False if args.no_verify else None,
        "advisor_every": args.advisor_every,
        "turn_tokens": args.turn_tokens,
        "max_repairs": args.max_repairs,
        "batch": False if args.no_batch else None,
    }


def _civ6_check(args: argparse.Namespace) -> int:
    from napoleon.civ6.check import Options, exit_code, run_checks, write_report
    from napoleon.civ6.live import connect

    print(
        "civ6-check: load a throwaway save first; the options below change the game.",
        file=sys.stderr,
    )
    backend = connect({}, port=args.port)
    opts = Options(allow_orders=args.allow_orders, turns=args.turns, allow_attack=args.allow_attack)
    # connect() returns a live source, whose run_lua the Civ6Source protocol does not declare
    results = run_checks(backend, backend.source.run_lua, opts)  # type: ignore[attr-defined]
    print(write_report(results, opts, args.out))
    return exit_code(results)


def build_agent(args: argparse.Namespace, client: LLMClient | None = None) -> Agent:
    """Make the agent a ``run`` command asked for, with an LLM client where it needs one.

    ``client`` replaces the one the arguments describe (fingerprints use a stand-in model)."""
    if args.agent not in LLM_AGENTS:
        if getattr(args, "lessons", None) is not None:
            raise ValueError(f"--lessons needs an LLM agent; {args.agent} has no prompt")
        return make_agent(args.agent, checkpoint=args.checkpoint, sample=args.sample)
    hook = None
    if getattr(args, "lessons", None) is not None:
        from napoleon.lessons.library import LessonHook, LessonLibrary

        hook = LessonHook(LessonLibrary(args.lessons), k=args.lessons_k)
    agent = make_agent(
        args.agent,
        client if client is not None else build_client(args),
        memory_path=args.memory,
        skills_path=args.skills,
        **_agent_options(args),
        **({"lessons": hook} if hook is not None and args.agent == "turnplan" else {}),
    )
    if args.clear_memory and hasattr(agent, "memory"):
        agent.memory.clear()
    if args.clear_skills and hasattr(agent, "library"):
        agent.library.clear()
    if hook is not None and args.agent != "turnplan":
        from napoleon.lessons.library import LessonAgent

        return LessonAgent(agent, hook)
    return agent


def _train(args: argparse.Namespace) -> int:
    try:
        from napoleon.rl.train import PPOConfig, parse_rival_mix, train, write_curve
    except ImportError:
        print("napoleon: training needs numpy: pip install -e '.[rl]'", file=sys.stderr)
        return 2
    from napoleon.sweep import parse_seeds

    cfg = PPOConfig(
        hidden=args.hidden,
        batch_episodes=args.batch_episodes,
        **({"lr": args.lr} if args.lr else {}),
    )
    curve = args.curve or args.out.with_suffix(".curve.csv")
    plot = args.plot or args.out.with_suffix(".curve.svg")
    try:
        rivals = parse_rival_mix(args.rivals) if args.rivals else None
        result = train(
            args.agent,
            args.episodes,
            args.scenario,
            turns=args.turns,
            eval_turns=args.eval_turns,
            eval_seeds=parse_seeds(args.eval_seeds),
            eval_every=args.eval_every,
            eval_every_updates=args.eval_every_updates,
            seed=args.seed,
            cfg=cfg,
            alpha=args.lr or 0.003,
            log=lambda line: print(line, file=sys.stderr, flush=True),
            workers=args.workers,
            rivals=rivals,
            setup=args.setup,
            feature_version=args.features,
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_every=args.checkpoint_every,
            resume=args.resume,
            curve_path=curve,
            plot_path=plot,
        )
    except ValueError as exc:
        print(f"napoleon: {exc}", file=sys.stderr)
        return 2
    meta = {
        "kind": args.agent,
        "episodes": args.episodes,
        "seed": args.seed,
        "scenarios": args.scenario,
        "train_turns": args.turns,
        "train_seed_base": 10_000,
        "config": cfg.model_dump(),
        "rivals": rivals,
        "setup": args.setup,
    }
    result.policy.save(args.out, meta)
    write_curve(result.curve, curve)
    summary = {
        "checkpoint": str(args.out),
        "curve": str(curve),
        "plot": str(plot),
        "episodes_per_second": round(result.episodes_per_second, 2),
        "final": result.curve[-1],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _sweep(args: argparse.Namespace) -> int:
    from napoleon.sweep import Cell, CellResult, parse_seeds, run_sweep, write_report

    out: Path = args.out
    client = build_client(args) if LLM_AGENTS & set(args.agents) else None

    def factory(cell: Cell) -> Agent:
        # Learning agents get their own memory and skill files per cell, so cells never share
        # lessons and can run in parallel.
        tag = f"{cell.agent}-{cell.stem}"  # the stem carries scenario, seed, shots and stance
        agent = make_agent(
            cell.agent,
            client,
            memory_path=out / "memory" / f"{tag}.jsonl",
            skills_path=out / "skills" / f"{tag}.json",
            **{**_agent_options(args), "shots": cell.shots, "stance": cell.stance},
        )
        if hasattr(agent, "memory"):
            agent.memory.clear()
        if hasattr(agent, "library"):
            agent.library.clear()
        return agent

    def progress(result: CellResult) -> None:
        c = result.cell
        state = (
            "skipped" if result.skipped else f"error: {result.error}" if result.error else "done"
        )
        print(
            f"[{c.agent} {c.scenario} seed {c.seed} shots {c.shots} stance {c.stance}] {state}",
            file=sys.stderr,
        )

    results = run_sweep(
        args.agents,
        args.scenarios,
        parse_seeds(args.seeds),
        out,
        factory,
        turns=args.turns,
        episodes=args.episodes,
        workers=args.workers,
        max_steps=args.max_steps,
        resume=args.resume,
        on_done=progress,
        shots=args.shots,
        stances=args.stances,
    )
    summary, _ = write_report(out, window=args.rag_k)
    print((out / "summary.md").read_text(encoding="utf-8"))
    failed = [r for r in results if r.error]
    for r in failed:
        print(f"napoleon: {r.cell}: {r.error}", file=sys.stderr)
    return 1 if failed or not summary else 0


def _summary(m: RunMetrics) -> dict[str, Any]:
    return {
        "turns_played": m.turns_played,
        "steps": m.steps,
        "failed_steps": m.failed_steps,
        "final_score": m.final_score,
        "cities": int(m.cities_by_turn[-1][1]),
        "population": int(m.population_by_turn[-1][1]),
        "techs": int(m.techs_by_turn[-1][1]),
        "victory_progress": m.final_victory_progress,
        "llm_calls": m.llm_calls,
        "input_tokens": m.input_tokens,
        "output_tokens": m.output_tokens,
        "cost_usd": round(m.cost_usd, 6),
        "followthrough": None if m.followthrough is None else m.followthrough.summary(),
        "rival_check": None if m.rival_check is None else m.rival_check.summary(),
    }


if __name__ == "__main__":
    raise SystemExit(main())
