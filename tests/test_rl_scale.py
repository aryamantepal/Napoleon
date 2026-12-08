"""Training at scale: parallel rollouts, rival mix, checkpoints and resume, curve outputs."""

import json
import os

import pytest

np = pytest.importorskip("numpy")  # the rl extra

from napoleon.cli import main  # noqa: E402
from napoleon.rl import features as F  # noqa: E402
from napoleon.rl import train as T  # noqa: E402

SMALL = dict(turns=3, eval_turns=3, eval_seeds=[0, 1], cfg=T.PPOConfig(batch_episodes=2, hidden=4))


def fit(episodes, **kw):
    return T.train("ppo", episodes, ["default", "bad_opening"], **{**SMALL, **kw})


def same_policy(a, b):
    return all(np.array_equal(a.params[k], b.params[k]) for k in a.params)


def numbers(curve):
    return [{k: v for k, v in row.items() if k != "seconds"} for row in curve]


def test_workers_never_change_the_result():
    serial = fit(4, eval_every=2)
    parallel = fit(4, eval_every=2, workers=2)
    assert same_policy(serial.policy, parallel.policy)
    assert numbers(serial.curve) == numbers(parallel.curve)


def test_a_resumed_run_matches_the_uninterrupted_one(tmp_path):
    full = fit(6, eval_every_updates=1)
    ckpt = tmp_path / "ck"
    first = fit(4, eval_every_updates=1, checkpoint_dir=ckpt, checkpoint_every=1)
    assert (ckpt / "state.npz").exists() and (ckpt / "policy-4.npz").exists()
    assert first.trained == 4
    resumed = fit(6, eval_every_updates=1, checkpoint_dir=ckpt, resume=True)
    assert resumed.trained == 2  # only the games after the checkpoint
    assert same_policy(full.policy, resumed.policy)
    assert numbers(full.curve) == numbers(resumed.curve)
    assert (ckpt / "policy-6.npz").exists()


def test_resume_refuses_other_settings_and_starts_fresh_without_a_checkpoint(tmp_path):
    ckpt = tmp_path / "ck"
    said: list[str] = []
    fresh = fit(2, checkpoint_dir=ckpt, resume=True, log=said.append)
    assert fresh.trained == 2 and any("starting fresh" in s for s in said)
    with pytest.raises(ValueError, match=r"cannot resume.*seed"):
        fit(4, checkpoint_dir=ckpt, resume=True, seed=1)
    with pytest.raises(ValueError, match="checkpoint_dir"):
        fit(2, resume=True)


def test_checkpoints_load_as_agents(tmp_path):
    from napoleon.agents.factory import make_agent

    fit(2, checkpoint_dir=tmp_path, eval_every=99)
    agent = make_agent("rl", checkpoint=tmp_path / "policy-2.npz")
    agent.reset(0)
    assert agent.config()["kind"] == "ppo"


def test_curve_csv_and_svg_are_written_at_every_evaluation(tmp_path):
    csv_path, svg_path = tmp_path / "c.csv", tmp_path / "c.svg"
    fit(4, eval_every_updates=1, curve_path=csv_path, plot_path=svg_path)
    rows = csv_path.read_text().splitlines()
    assert rows[0].startswith("episodes,") and len(rows) == 3
    assert "updates" in rows[0] and "greedy_mean" in rows[0]
    svg = svg_path.read_text()
    assert (
        svg.startswith("<svg") and svg.count("<polyline") == 3 and svg.rstrip().endswith("</svg>")
    )


def test_svg_handles_one_point_and_no_points(tmp_path):
    T.write_curve_svg([{"episodes": 8, "eval_mean": 3.0}], tmp_path / "a.svg")
    T.write_curve_svg([], tmp_path / "b.svg")
    assert "<circle" in (tmp_path / "a.svg").read_text()


def test_rival_mix_parsing_and_choice():
    assert T.parse_rival_mix("greedy,random") == {"greedy": 1.0, "random": 1.0}
    assert T.parse_rival_mix("greedy=3, random=1") == {"greedy": 3.0, "random": 1.0}
    for bad in ("", "gready", "greedy=0", "greedy=-1"):
        with pytest.raises(ValueError):
            T.parse_rival_mix(bad)
    mix = {"greedy": 1.0, "random": 1.0}
    picks = [T.pick_rival(mix, 0, i) for i in range(40)]
    assert picks == [T.pick_rival(mix, 0, i) for i in range(40)] and set(picks) == set(mix)
    assert T.pick_rival({"random": 1.0}, 5, 3) == "random"


def test_rivals_change_the_terminal_reward_to_a_margin():
    r = T.Reward(score_scale=0.0, step_cost=0.0, terminal_per_point=1.0, truncation_penalty=0.0)
    pol = T.Policy(0)
    plain = T.play(pol, "default", 3, 3, np.random.default_rng(0), r, max_steps=2000)
    versus = T.play(
        pol, "default", 3, 3, np.random.default_rng(0), r, max_steps=2000, rival_score=40
    )
    assert plain.ret == pytest.approx(plain.final_score)
    assert versus.ret == pytest.approx(versus.final_score - 40) and versus.rival_score == 40


def test_training_with_rivals_logs_the_margin_and_is_deterministic():
    mix = {"greedy": 1.0, "random": 1.0}
    a = fit(4, eval_every=2, rivals=mix)
    b = fit(4, eval_every=2, rivals=mix, workers=2)
    assert "train_margin" in a.curve[0]
    assert numbers(a.curve) == numbers(b.curve) and same_policy(a.policy, b.policy)
    assert not same_policy(a.policy, fit(4, eval_every=2).policy)  # the reward really differs


def test_rival_games_use_training_seeds_only(monkeypatch):
    seen = []
    real = T.play_agent
    monkeypatch.setattr(
        T, "play_agent", lambda a, sc, seed, *r: (seen.append(seed), real(a, sc, seed, *r))[1]
    )
    fit(2, eval_every=99, rivals={"random": 1.0})
    training = [s for s in seen if s >= T.TRAIN_SEED_BASE]
    assert training == [T.TRAIN_SEED_BASE, T.TRAIN_SEED_BASE + 1]
    assert all(
        s < T.TRAIN_SEED_BASE for s in seen if s not in training
    )  # greedy baseline: eval seeds


def test_worker_count_never_takes_the_last_two_cores():
    cores = os.cpu_count() or 2
    assert T.resolve_workers(0, 1000) == max(1, cores - 2)
    assert T.resolve_workers(1000, 1000) == max(1, cores - 2)
    assert T.resolve_workers(8, 3) <= 3 and T.resolve_workers(1, 16) == 1


def test_feature_version_and_setup_are_parameters():
    for version in F.SUPPORTED_VERSIONS:
        result = fit(2, feature_version=version, eval_every=99, workers=2)
        assert result.policy.version == version
    assert T.make_game(5).max_turns == 5
    assert T.make_game(5, "civbench").setup.name == "civbench"


def test_cli_train_on_the_civbench_setup(tmp_path, capsys):
    out = tmp_path / "cb.npz"
    code = main([
        "train", "--setup", "civbench", "--scenario", "default", "--episodes", "4",
        "--turns", "3", "--eval-turns", "3", "--eval-seeds", "0-1", "--eval-every-updates", "1",
        "--batch-episodes", "2", "--hidden", "4", "--features", "3", "--workers", "2",
        "--rivals", "greedy", "--out", str(out),
    ])  # fmt: skip
    assert code == 0
    assert json.loads(capsys.readouterr().out)["final"]["episodes"] == 4
    from napoleon.rl.policy import Policy

    _, meta = Policy.load(out)
    assert meta["setup"] == "civbench" and meta["feature_version"] == 3


def test_cli_train_with_rivals_checkpoints_and_resume(tmp_path, capsys):
    out, ckpt = tmp_path / "m.npz", tmp_path / "ck"
    args = [
        "train", "--episodes", "4", "--turns", "3", "--eval-turns", "3", "--eval-seeds", "0-1",
        "--eval-every-updates", "1", "--batch-episodes", "2", "--hidden", "4", "--workers", "2",
        "--rivals", "greedy=1,random=1", "--checkpoint-dir", str(ckpt), "--checkpoint-every", "1",
        "--out", str(out),
    ]  # fmt: skip
    assert main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["final"]["episodes"] == 4 and "episodes_per_second" in first
    assert out.exists() and out.with_suffix(".curve.csv").exists()
    assert out.with_suffix(".curve.svg").read_text().startswith("<svg")
    assert main([*args, "--resume"]) == 0  # already done: nothing left to train
    assert json.loads(capsys.readouterr().out)["final"]["episodes"] == 4
    assert main([*args, "--resume", "--seed", "3"]) == 2
    assert main([*args[:-2], "--rivals", "nope", "--out", str(out)]) == 2
