"""Train policies on the fake game: PPO and a linear Q-learning baseline.

Reward (per agent step, documented in docs/rl.md):

    r_t = score_scale * (score_{t+1} - score_t) - step_cost
    plus, on the last step, terminal_per_point * final_score if the game finished,
    or -truncation_penalty if the step cap ended the episode first.

Score only moves when the game moves (a city is founded, a turn ends), so the score term is
"score delta per turn" spread over the steps that caused it. The step cost keeps the policy
from shuffling units without ending the turn, and the terminal term puts extra weight on
how the game ends.

Training episode ``i`` uses seed ``TRAIN_SEED_BASE + i``, never repeated and far from the
seeds anyone evaluates on (``0`` up), so evaluation seeds are never trained on.

Scale (issue #80). Rollouts run in worker processes (``workers``). Each episode samples with
its own generator, ``default_rng([seed, i])``, and a batch is played with the policy as it was
before the update, so a run gives the same numbers for any worker count, and a run resumed
from its checkpoint continues exactly as the uninterrupted run would have. ``rivals`` (a mix
such as ``{"greedy": 1, "random": 1}``) plays a greedy or random agent on each training game's
scenario and seed, and the terminal reward is then per point of *margin* over that rival, not
per point of score. The fake game's own rival is scripted and has no agent to swap. The game
setup and the feature version are parameters (``setup``, ``feature_version``) so a new setup
or feature set plugs in without changing this file.
"""

from __future__ import annotations

import csv
import json
import multiprocessing
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from napoleon.agents.base import Agent
from napoleon.agents.greedy import GreedyAgent
from napoleon.agents.random_agent import RandomAgent
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.rl import features as F
from napoleon.rl.policy import Adam, Policy, segment_softmax

TRAIN_SEED_BASE = 10_000


class Reward(BaseModel):
    score_scale: float = 0.1
    step_cost: float = 0.01
    terminal_per_point: float = 0.05
    truncation_penalty: float = 2.0


@dataclass
class Episode:
    phis: list[np.ndarray] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)
    chosen: list[int] = field(default_factory=list)
    logps: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    final_score: int = 0
    truncated: bool = False
    rival_score: int | None = None

    @property
    def ret(self) -> float:
        return float(sum(self.rewards))


def play(
    policy: Policy,
    scenario: str,
    seed: int,
    turns: int,
    rng: np.random.Generator,
    reward: Reward,
    *,
    max_steps: int,
    epsilon: float | None = None,
    rival_score: int | None = None,
    setup: str | None = None,
) -> Episode:
    """One game. Actions are sampled from the policy; with ``epsilon`` set (Q-learning) they
    are epsilon-greedy on the scores instead. With ``rival_score`` the terminal reward is per
    point of margin over it."""
    env = CivEnv(make_game(turns, setup))
    snap = env.reset(scenario, seed)
    ep = Episode()
    for _ in range(max_steps):
        if snap.done:
            break
        phi, state = F.step_features(snap, policy.version)
        logp, p = segment_softmax(policy.logits(phi), np.array([0]), np.zeros(len(phi), dtype=int))
        if epsilon is None:
            a = int(rng.choice(len(p), p=p))
        else:
            a = int(rng.integers(len(phi))) if rng.random() < epsilon else int(np.argmax(p))
        nxt, _ = env.step(snap.legal_actions[a])
        r = reward.score_scale * (nxt.player.score - snap.player.score) - reward.step_cost
        if nxt.done:
            margin = nxt.player.score - (rival_score or 0)
            r += reward.terminal_per_point * margin
        ep.phis.append(phi)
        ep.states.append(state)
        ep.chosen.append(a)
        ep.logps.append(float(logp[a]))
        ep.rewards.append(r)
        snap = nxt
    if not snap.done:
        ep.truncated = True
        ep.rewards[-1] -= reward.truncation_penalty
    ep.final_score = snap.player.score
    ep.rival_score = rival_score
    return ep


# Evaluation ------------------------------------------------------------------------------


def make_game(turns: int, setup: str | None = None) -> FakeCivGame:
    """A fake game; ``setup`` (None: the default) names a game setup, e.g. ``civbench``."""
    return (
        FakeCivGame(max_turns=turns) if setup is None else FakeCivGame(max_turns=turns, setup=setup)
    )


def play_agent(agent: Agent, scenario: str, seed: int, turns: int, setup: str | None = None) -> int:
    """Final score of one game played by ``agent`` (capped at 15 agent steps per turn)."""
    env = CivEnv(make_game(turns, setup))
    agent.reset(seed)
    snap, steps = env.reset(scenario, seed), 0
    while not snap.done and steps < turns * 15:
        snap, _ = env.step(agent.act(snap).action)
        steps += 1
    return snap.player.score


def evaluate(
    make_agent: Callable[[], Agent],
    scenarios: Sequence[str],
    seeds: Sequence[int],
    turns: int,
    setup: str | None = None,
) -> dict[str, float]:
    """Mean final score per scenario for an agent, one fresh agent per game."""
    return {
        scenario: float(np.mean([play_agent(make_agent(), scenario, seed, turns, setup)
                                 for seed in seeds]))
        for scenario in scenarios
    }  # fmt: skip


# PPO -------------------------------------------------------------------------------------


def gae(
    rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    adv, last = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        nxt = values[t + 1] if t + 1 < len(rewards) else 0.0
        delta = rewards[t] + gamma * nxt - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values


class PPOConfig(BaseModel):
    hidden: int = 32
    lr: float = 3e-3
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    epochs: int = 4
    batch_episodes: int = 16
    target_kl: float = 0.03


def ppo_update(policy: Policy, opt: Adam, episodes: list[Episode], cfg: PPOConfig) -> dict:
    advs, rets = [], []
    for ep in episodes:
        values = policy.value(np.array(ep.states))
        a, r = gae(np.array(ep.rewards), values, cfg.gamma, cfg.lam)
        advs.append(a)
        rets.append(r)
    adv, ret = np.concatenate(advs), np.concatenate(rets)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    phi = np.concatenate([p for ep in episodes for p in ep.phis])
    counts = np.array([len(p) for ep in episodes for p in ep.phis])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    seg = np.repeat(np.arange(len(counts)), counts)
    chosen = starts + np.array([c for ep in episodes for c in ep.chosen])
    old = np.array([lp for ep in episodes for lp in ep.logps])
    states = np.concatenate([ep.states for ep in episodes])
    n = len(counts)
    onehot = np.zeros(len(phi))
    onehot[chosen] = 1.0
    info = {}
    for _ in range(cfg.epochs):
        z, h = policy._forward(phi)
        logp_all, p = segment_softmax(z, starts, seg)
        logp = logp_all[chosen]
        ratio = np.exp(logp - old)
        active = ((adv >= 0) & (ratio < 1 + cfg.clip)) | ((adv < 0) & (ratio > 1 - cfg.clip))
        ent = -np.add.reduceat(p * logp_all, starts)
        g_lp = -adv * ratio * active / n
        dz = g_lp[seg] * (onehot - p) + (cfg.entropy / n) * p * (logp_all + ent[seg])
        grads = policy.backward_logits(phi, h, dz)
        v, vh = policy._value_forward(states)
        grads |= policy.backward_value(states, vh, cfg.value_coef * (v - ret) / n)
        opt.step(policy.params, grads)
        kl = float(np.mean(old - logp))
        info = {
            "kl": kl,
            "entropy": float(ent.mean()),
            "value_loss": float(np.mean((v - ret) ** 2)),
        }
        if kl > cfg.target_kl:
            break
    return info


# Rivals ----------------------------------------------------------------------------------

RIVALS = ("greedy", "random")


def parse_rival_mix(text: str) -> dict[str, float]:
    """``"greedy=2,random=1"``, or ``"greedy,random"`` for equal weights."""
    mix: dict[str, float] = {}
    for part in (t.strip() for t in text.split(",")):
        if not part:
            continue
        name, _, weight = part.partition("=")
        if name not in RIVALS:
            raise ValueError(f"unknown rival {name!r}: choose from {', '.join(RIVALS)}")
        mix[name] = float(weight) if weight else 1.0
        if mix[name] <= 0:
            raise ValueError(f"rival weight for {name} must be positive")
    if not mix:
        raise ValueError("an empty rival mix")
    return mix


def pick_rival(mix: dict[str, float], seed: int, i: int) -> str:
    """The rival for training episode ``i``: a seeded draw from the mix."""
    names = sorted(mix)
    weights = np.array([mix[n] for n in names])
    return names[
        int(np.random.default_rng([seed, i, 1]).choice(len(names), p=weights / weights.sum()))
    ]


def make_rival(name: str) -> Agent:
    return GreedyAgent() if name == "greedy" else RandomAgent()


# Rollout and evaluation tasks, run in this process or in workers ----------------------------


@dataclass
class _Task:
    params: dict[str, np.ndarray]
    hidden: int
    value_hidden: int
    version: int
    scenario: str
    seed: int
    rng_key: tuple[int, int]
    turns: int
    max_steps: int
    reward: Reward
    rival: str | None
    epsilon: float | None
    setup: str | None


def _policy(params: dict[str, np.ndarray], hidden: int, value_hidden: int, version: int) -> Policy:
    policy = Policy(hidden, value_hidden, version=version)
    policy.params = params
    return policy


def _rollout(t: _Task) -> Episode:
    rival_score = (
        play_agent(make_rival(t.rival), t.scenario, t.seed, t.turns, t.setup) if t.rival else None
    )
    return play(
        _policy(t.params, t.hidden, t.value_hidden, t.version), t.scenario, t.seed, t.turns,
        np.random.default_rng(list(t.rng_key)), t.reward,
        max_steps=t.max_steps, epsilon=t.epsilon, rival_score=rival_score, setup=t.setup,
    )  # fmt: skip


@dataclass
class _EvalTask:
    params: dict[str, np.ndarray]
    hidden: int
    value_hidden: int
    version: int
    sample: bool
    scenario: str
    seed: int
    turns: int
    setup: str | None
    baseline: str | None  # play this rival instead of the policy


def _eval_game(t: _EvalTask) -> int:
    from napoleon.agents.rl import RLAgent

    agent: Agent = (
        make_rival(t.baseline)
        if t.baseline
        else RLAgent(policy=_policy(t.params, t.hidden, t.value_hidden, t.version), sample=t.sample)
    )
    return play_agent(agent, t.scenario, t.seed, t.turns, t.setup)


class _Runner:
    """``map`` in this process (``workers`` 1) or across a pool of spawned workers."""

    def __init__(self, workers: int) -> None:
        self.pool = None
        if workers > 1:
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                os.environ.setdefault(var, "1")  # one BLAS thread per worker, not one per core
            self.pool = multiprocessing.get_context("spawn").Pool(workers)

    def map(self, fn: Callable[[Any], Any], tasks: Sequence[Any]) -> list[Any]:
        if self.pool is None:
            return [fn(t) for t in tasks]
        return list(self.pool.map(fn, tasks, chunksize=1))

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


def resolve_workers(workers: int, batch: int) -> int:
    """Workers to use: at most the batch, and never the last two cores (0 asks for the most)."""
    cap = max(1, (os.cpu_count() or 2) - 2)
    return max(1, min(workers if workers > 0 else cap, cap, batch))


def _evaluate_pool(
    run: _Runner,
    policy: Policy,
    scenarios: Sequence[str],
    seeds: Sequence[int],
    turns: int,
    setup: str | None,
    *,
    sample: bool,
    baseline: str | None = None,
) -> dict[str, float]:
    tasks = [
        _EvalTask(
            policy.params,
            policy.hidden,
            policy.value_hidden,
            policy.version,
            sample,
            sc,
            sd,
            turns,
            setup,
            baseline,
        )
        for sc in scenarios
        for sd in seeds
    ]
    scores = run.map(_eval_game, tasks)
    n = len(seeds)
    return {sc: float(np.mean(scores[i * n : (i + 1) * n])) for i, sc in enumerate(scenarios)}


# Checkpoints and resume --------------------------------------------------------------------

STATE_FILE = "state.npz"


def save_state(directory: Path, policy: Policy, opt: Adam, meta: dict[str, Any]) -> None:
    """Everything a resumed run needs: weights, Adam moments, progress and the curve so far.
    Written to a temporary name and renamed, so a run killed mid-write keeps the last one."""
    directory.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {"meta": np.array(json.dumps({**meta, "adam_t": opt.t}))}
    for name, group in (("p", policy.params), ("m", opt.m), ("v", opt.v)):
        arrays |= {f"{name}.{k}": v for k, v in group.items()}
    tmp = directory / "state.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, directory / STATE_FILE)


def load_state(directory: Path, policy: Policy, opt: Adam) -> dict[str, Any] | None:
    path = directory / STATE_FILE
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        meta: dict[str, Any] = json.loads(str(data["meta"]))
        for k in policy.params:
            policy.params[k] = data[f"p.{k}"]
            opt.m[k], opt.v[k] = data[f"m.{k}"], data[f"v.{k}"]
    opt.t = meta["adam_t"]
    return meta


# Training loops --------------------------------------------------------------------------


@dataclass
class TrainResult:
    policy: Policy
    curve: list[dict]
    seconds: float
    trained: int = 0  # games played by this call (a resumed run skips the earlier ones)

    @property
    def episodes_per_second(self) -> float:
        return self.trained / self.seconds if self.seconds else 0.0


def _log_row(
    done: int, eps: Sequence[Episode], evals: dict[str, float], extra: dict[str, float]
) -> dict[str, float]:
    row = {
        "episodes": done,
        "train_return": round(float(np.mean([e.ret for e in eps])), 4),
        "train_score": round(float(np.mean([e.final_score for e in eps])), 2),
        "truncated": round(float(np.mean([e.truncated for e in eps])), 3),
        "eval_mean": round(float(np.mean(list(evals.values()))), 2),
        **{f"eval_{s}": round(v, 2) for s, v in evals.items()},
        **extra,
    }
    margins = [e.final_score - e.rival_score for e in eps if e.rival_score is not None]
    if margins:
        row["train_margin"] = round(float(np.mean(margins)), 2)
    return row


def train(
    agent: str,
    episodes: int,
    scenarios: Sequence[str],
    *,
    turns: int = 30,
    eval_turns: int = 50,
    eval_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    eval_every: int = 64,
    eval_every_updates: int | None = None,
    seed: int = 0,
    cfg: PPOConfig | None = None,
    reward: Reward | None = None,
    max_steps_per_turn: int = 12,
    alpha: float = 0.003,
    log: Callable[[str], None] | None = None,
    workers: int = 1,
    rivals: dict[str, float] | None = None,
    setup: str | None = None,
    feature_version: int = F.VERSION,
    checkpoint_dir: str | Path | None = None,
    checkpoint_every: int = 10,
    resume: bool = False,
    curve_path: str | Path | None = None,
    plot_path: str | Path | None = None,
) -> TrainResult:
    """Train ``agent`` ('ppo' or 'q') for ``episodes`` games. Returns the policy and a curve.

    ``workers`` plays a PPO batch's games in that many processes (0: as many as leave two cores
    free); the result does not depend on it. ``eval_every_updates`` evaluates every N PPO
    updates on the held-out seeds, instead of every ``eval_every`` games. With
    ``checkpoint_dir`` a resumable ``state.npz`` and a ``policy-<games>.npz`` are written every
    ``checkpoint_every`` updates and at the end; ``resume`` continues from ``state.npz`` if the
    settings match. ``curve_path`` and ``plot_path`` are rewritten at every evaluation.
    """
    if max(eval_seeds) >= TRAIN_SEED_BASE:
        raise ValueError(f"eval seeds must stay below the training seeds ({TRAIN_SEED_BASE})")
    if resume and checkpoint_dir is None:
        raise ValueError("resume needs a checkpoint_dir")
    cfg, reward = cfg or PPOConfig(), reward or Reward()
    ckpt = Path(checkpoint_dir) if checkpoint_dir is not None else None
    policy = Policy(
        cfg.hidden if agent == "ppo" else 0,
        rng=np.random.default_rng(seed),
        version=feature_version,
    )
    opt = Adam(policy.params, cfg.lr)
    batch = cfg.batch_episodes if agent == "ppo" else 1
    sample = agent == "ppo"
    settings: dict[str, Any] = json.loads(
        json.dumps(
            {
                "agent": agent, "scenarios": list(scenarios), "turns": turns,
                "eval_turns": eval_turns, "eval_seeds": list(eval_seeds), "seed": seed,
                "cfg": cfg.model_dump(), "reward": reward.model_dump(),
                "max_steps_per_turn": max_steps_per_turn, "alpha": alpha, "rivals": rivals,
                "setup": setup, "feature_version": feature_version,
            }
        )
    )  # fmt: skip
    done = updates = 0
    curve: list[dict] = []
    offset, baseline = 0.0, None
    state = load_state(ckpt, policy, opt) if resume and ckpt else None
    if state is not None:
        if state["settings"] != settings:
            changed = sorted(k for k in settings if state["settings"].get(k) != settings[k])
            raise ValueError(f"cannot resume: settings differ from the checkpoint ({changed})")
        done, updates, curve = state["done"], state["updates"], state["curve"]
        offset, baseline = state["seconds"], state["baseline"]
        if log:
            log(f"resumed from {ckpt}: {done} games, {updates} updates")
    elif resume and log:
        log(f"no checkpoint in {ckpt}: starting fresh")

    def write_outputs() -> None:
        if curve_path:
            write_curve(curve, curve_path)
        if plot_path:
            write_curve_svg(curve, plot_path)

    def checkpoint() -> None:
        if ckpt is None:
            return
        meta = {"kind": agent, "episodes": done, "seed": seed, "scenarios": list(scenarios),
                "train_turns": turns, "train_seed_base": TRAIN_SEED_BASE,
                "config": cfg.model_dump(), "rivals": rivals, "setup": setup}  # fmt: skip
        policy.save(ckpt / f"policy-{done}.npz", meta)
        save_state(ckpt, policy, opt, {"settings": settings, "done": done, "updates": updates,
                                       "curve": curve, "baseline": baseline,
                                       "seconds": offset + time.time() - start})  # fmt: skip

    start, trained = time.time(), 0
    run = _Runner(resolve_workers(workers, batch))
    try:
        if baseline is None:
            base = _evaluate_pool(run, policy, scenarios, eval_seeds, eval_turns, setup,
                                  sample=sample, baseline="greedy")  # fmt: skip
            baseline = round(float(np.mean(list(base.values()))), 2)
        while done < episodes:
            n = min(batch, episodes - done)
            tasks = []
            for j in range(n):
                i = done + j
                eps_seed = TRAIN_SEED_BASE + i
                epsilon = max(0.02, 0.3 * (1 - i / max(1, episodes))) if agent == "q" else None
                tasks.append(_Task(
                    policy.params, policy.hidden, policy.value_hidden, policy.version,
                    scenarios[i % len(scenarios)], eps_seed, (seed, i), turns,
                    turns * max_steps_per_turn, reward,
                    pick_rival(rivals, seed, i) if rivals else None, epsilon, setup,
                ))  # fmt: skip
            eps: list[Episode] = run.map(_rollout, tasks)
            if agent == "q":
                q_update(policy, eps[0], cfg.gamma, alpha)
            extra = ppo_update(policy, opt, eps, cfg) if agent == "ppo" else {}
            before, done, trained, updates = done, done + n, trained + n, updates + 1
            if eval_every_updates:
                due = updates % eval_every_updates == 0
            else:
                due = done // eval_every > before // eval_every
            if due or done >= episodes:
                evals = _evaluate_pool(run, policy, scenarios, eval_seeds, eval_turns, setup,
                                       sample=sample)  # fmt: skip
                row = _log_row(done, eps, evals, {k: round(v, 4) for k, v in extra.items()})
                row["updates"] = updates
                row["greedy_mean"] = baseline
                row["seconds"] = round(offset + time.time() - start, 1)
                curve.append(row)
                write_outputs()
                if log:
                    log(" ".join(f"{k}={v}" for k, v in row.items()))
            if ckpt is not None and (updates % checkpoint_every == 0 or done >= episodes):
                checkpoint()
    finally:
        run.close()
    return TrainResult(policy, curve, time.time() - start, trained)


def q_update(policy: Policy, ep: Episode, gamma: float, alpha: float) -> None:
    """One semi-gradient Q-learning sweep over an episode (Q is linear in the features)."""
    w = policy.params["w"]
    for t, (phi, a, r) in enumerate(zip(ep.phis, ep.chosen, ep.rewards, strict=True)):
        last = t + 1 == len(ep.phis)
        target = r if last else r + gamma * float(np.max(ep.phis[t + 1] @ w))
        w += alpha * (target - float(phi[a] @ w)) * phi[a]


def write_curve(curve: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in curve for k in row))
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(curve)


CURVE_SERIES = (
    ("eval_mean", "held-out eval score", "#1f77b4"),
    ("train_score", "train score (last batch)", "#ff7f0e"),
    ("greedy_mean", "greedy on the eval seeds", "#7f7f7f"),
)


def write_curve_svg(curve: list[dict], path: str | Path) -> None:
    """A dependency-free line plot of the learning curve (score against games trained)."""
    series = [(k, label, color) for k, label, color in CURVE_SERIES if any(k in r for r in curve)]
    w, h, left, right, top, bottom = 720, 400, 60, 20, 20, 60
    xs = [float(r["episodes"]) for r in curve] or [0.0, 1.0]
    values = [float(r[k]) for r in curve for k, _, _ in series if k in r] or [0.0, 1.0]
    x0, x1 = min(xs), max(xs) if max(xs) > min(xs) else min(xs) + 1
    y0, y1 = min(values), max(values) if max(values) > min(values) else min(values) + 1
    pad = (y1 - y0) * 0.08
    y0, y1 = y0 - pad, y1 + pad

    def px(x: float) -> float:
        return left + (x - x0) / (x1 - x0) * (w - left - right)

    def py(y: float) -> float:
        return h - bottom - (y - y0) / (y1 - y0) * (h - top - bottom)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        'font-family="sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
        f'<line x1="{left}" y1="{h - bottom}" x2="{w - right}" y2="{h - bottom}" stroke="black"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{h - bottom}" stroke="black"/>',
    ]
    for t in range(5):
        x, y = x0 + (x1 - x0) * t / 4, y0 + (y1 - y0) * t / 4
        out.append(
            f'<text x="{px(x):.1f}" y="{h - bottom + 16}" text-anchor="middle">{x:.0f}</text>'
        )
        out.append(f'<text x="{left - 6}" y="{py(y) + 4:.1f}" text-anchor="end">{y:.1f}</text>')
        out.append(
            f'<line x1="{left}" y1="{py(y):.1f}" x2="{w - right}" y2="{py(y):.1f}" stroke="#eee"/>'
        )
    out.append(
        f'<text x="{(left + w - right) / 2}" y="{h - bottom + 36}" '
        'text-anchor="middle">games trained</text>'
    )
    out.append(
        f'<text x="14" y="{h / 2}" transform="rotate(-90 14 {h / 2})" '
        'text-anchor="middle">final score</text>'
    )
    for n, (key, label, color) in enumerate(series):
        pts = [(px(float(r["episodes"])), py(float(r[key]))) for r in curve if key in r]
        if len(pts) > 1:
            line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            out.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2"/>')
        out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>' for x, y in pts]
        ly = h - 16 - 0 + 0
        lx = left + n * 200
        out.append(f'<rect x="{lx}" y="{ly - 9}" width="10" height="10" fill="{color}"/>')
        out.append(f'<text x="{lx + 14}" y="{ly}">{label}</text>')
    out.append("</svg>")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")
