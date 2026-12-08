"""Feature version 3: the actions v2 gives a neutral row get rows that tell them apart, and
v2 (the shipped checkpoints) is untouched."""

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")  # the rl extra

from napoleon.agents import RLAgent  # noqa: E402
from napoleon.agents.greedy import GreedyAgent  # noqa: E402
from napoleon.env import CivEnv  # noqa: E402
from napoleon.fake import FakeCivGame  # noqa: E402
from napoleon.rl import features as F  # noqa: E402
from napoleon.rl.policy import Policy  # noqa: E402
from napoleon.schema import SetProduction  # noqa: E402

MODELS = Path(__file__).resolve().parent.parent / "models"
NEW_TYPES = set(F.TYPES_V3)


def _snapshots(seeds=(0, 1, 2, 3), turns=150):
    for seed in seeds:
        env = CivEnv(FakeCivGame(max_turns=turns))
        snap = env.reset(seed=seed)
        agent = GreedyAgent()
        agent.reset(seed)
        for _ in range(2500):
            if snap.done:
                break
            yield snap
            snap, _ = env.step(agent.act(snap).action)


@pytest.fixture(scope="module")
def rows_by_kind() -> dict[str, list]:
    """The v3 block of rows collected from greedy games, keyed by what the action is."""
    out: dict[str, list] = {}
    for n, snap in enumerate(_snapshots()):
        if n % 3:
            continue
        phi, _ = F.step_features(snap, 3)
        block = phi[:, F.DIM_V2 : F.DIM_V2 + F.N_EXTRA]
        for a, row in zip(snap.legal_actions, block, strict=True):
            kind = a.type + (":at" if isinstance(a, SetProduction) and a.at else "")
            out.setdefault(kind, []).append(row)
    return out


def test_v3_extends_v2_without_changing_it():
    for n, snap in enumerate(_snapshots(seeds=(0, 1), turns=80)):
        if n % 5:
            continue
        v2, s2 = F.step_features(snap, 2)
        v3, s3 = F.step_features(snap, 3)
        assert v2.shape == (len(snap.legal_actions), F.DIM_V2) and v3.shape[1] == F.DIM_V3
        assert np.array_equal(s2, s3)
        assert np.array_equal(v3[:, : F.DIM_V2], v2)  # the v2 columns of a v3 row are the v2 row
        assert np.isfinite(v3).all()


def test_default_is_the_latest_version_and_dims_agree():
    assert F.VERSION == 3 and F.DIM == F.DIM_V3 == F.dim(3) and F.dim(2) == F.DIM_V2
    with pytest.raises(ValueError):
        F.dim(1)
    snap = CivEnv(FakeCivGame(max_turns=5)).reset(seed=0)
    with pytest.raises(ValueError):
        F.step_features(snap, 4)


def test_every_new_action_type_appears_and_is_not_neutral(rows_by_kind):
    for kind in NEW_TYPES | {"set_production:at"}:
        assert rows_by_kind.get(kind), f"greedy games never offered {kind}"
        assert all(r.any() for r in rows_by_kind[kind]), kind
    # an old action type has nothing in the new block (item flags aside)
    for kind in ("move_unit", "end_turn", "set_research", "set_civic"):
        assert not any(r.any() for r in rows_by_kind[kind]), kind


def test_new_types_are_neutral_under_v2():
    for snap in _snapshots(seeds=(0,), turns=100):
        phi, _ = F.step_features(snap, 2)
        for a, row in zip(snap.legal_actions, phi, strict=True):
            if a.type in NEW_TYPES:
                assert not row[: F.N_ACTION].any() and not row[F.N_ACTION + F.N_GLOBAL :].any()


def test_actions_of_one_type_differ(rows_by_kind):
    for kind in ("improve_tile", "set_policy", "set_government", "purchase", "set_production:at"):
        distinct = {r.tobytes() for r in rows_by_kind[kind]}
        assert len(distinct) > 1, f"{kind} rows are all alike"


def test_district_tiles_differ_by_adjacency(rows_by_kind):
    d = F._O_DISTRICT
    districts = rows_by_kind["set_production:at"]
    assert all(r[d] == 1.0 for r in districts)
    assert len({round(float(r[d + 1]), 3) for r in districts}) > 1  # adjacency varies
    assert any(r[d + 3] == 1.0 for r in districts)  # some offer is the best
    assert all(r[d + 2] <= 0.0 for r in districts)
    assert not any(r[d] for r in rows_by_kind["set_production"])  # a plain item has no tile


def test_two_tiles_for_one_district_get_different_rows():
    d = F.DIM_V2 + F._O_DISTRICT
    for snap in _snapshots(seeds=range(6), turns=150):
        offers: dict = {}
        for i, a in enumerate(snap.legal_actions):
            if isinstance(a, SetProduction) and a.at is not None:
                offers.setdefault((a.city_id, a.item), []).append(i)
        phi, _ = F.step_features(snap, 3)
        for ix in offers.values():
            if len(ix) == 2 and phi[ix[0], d + 1] != phi[ix[1], d + 1]:
                assert phi[ix[0], d + 3] != phi[ix[1], d + 3]  # exactly one is the best
                return
    pytest.fail("no pair of offers with different adjacency in the sampled games")


def test_v3_checkpoint_round_trips_and_scores_new_actions(tmp_path):
    pol = Policy(8, rng=np.random.default_rng(0))
    assert pol.version == 3
    pol.save(tmp_path / "p.npz", {"kind": "ppo"})
    loaded, meta = Policy.load(tmp_path / "p.npz")
    assert loaded.version == 3 and meta["feature_version"] == 3 and meta["feature_dim"] == F.DIM_V3
    assert loaded.params["W1"].shape == (F.DIM_V3, 8)
    snap = next(s for s in _snapshots(seeds=(0,)) if s.turn > 30)
    z = loaded.logits(F.step_features(snap, loaded.version)[0])
    assert z.shape == (len(snap.legal_actions),)


@pytest.mark.parametrize("name", ["ppo", "q"])
def test_shipped_checkpoints_stay_v2(name):
    pol, meta = Policy.load(MODELS / f"{name}.npz")
    assert pol.version == 2 and meta["feature_version"] == 2 and meta["feature_dim"] == F.DIM_V2
    agent = RLAgent(MODELS / f"{name}.npz")
    agent.reset(0)
    snap = CivEnv(FakeCivGame(max_turns=20)).reset(seed=0)
    assert agent.act(snap).action in snap.legal_actions
    assert agent.policy is not None and agent.policy.version == 2


def test_a_dim_that_does_not_match_the_version_is_refused(tmp_path):
    Policy(0).save(tmp_path / "p.npz", {})
    with np.load(tmp_path / "p.npz") as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta"]))
    meta["feature_dim"] = F.DIM_V2  # a v3 file claiming v2's width
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ValueError):
        Policy.load(tmp_path / "bad.npz")


def test_training_on_v2_features_still_works():
    from napoleon.rl import train as T

    res = T.train(
        "q", 2, ["default"], turns=5, eval_turns=5, eval_seeds=(0,), eval_every=2, feature_version=2
    )
    assert res.policy.version == 2 and res.policy.params["w"].shape == (F.DIM_V2,)
