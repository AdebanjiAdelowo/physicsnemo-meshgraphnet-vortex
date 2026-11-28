"""Seed-paired statistics of the training-budget study: estimators and tracked results.

The estimator tests use small synthetic inputs with known answers. The consistency tests
recompute the principal numbers of ``results/training_budget/budget_analysis.json``
independently from the stored rollout curves and wake metrics. No dataset, checkpoint or
GPU is needed.
"""

import json

import numpy as np
import pytest

import budget_analysis as ba
from mgn_vortex.config import REPO_ROOT

STUDY = REPO_ROOT / "results" / "training_budget"
CUTOFFS = (11960, 59800, 119600)


# ------------------------------------------------------------------ estimators

def test_paired_seed_counts_and_relative_change():
    out = ba.paired_seed([1.0, 2.0, 4.0], [0.5, 2.5, 2.0])
    assert out["values"] == [-0.5, 0.5, -2.0]
    assert out["n_improved"] == 2 and out["n_worse"] == 1
    assert out["relative_mean"] == pytest.approx(np.mean([-0.5, 0.25, -0.5]))
    higher = ba.paired_seed([1, 2, 3], [2, 2, 1], lower_is_better=False)
    assert higher["n_improved"] == 1 and higher["n_worse"] == 1


def test_rank_and_kendall_tau():
    r = ba.rank({11960: 3.0, 59800: 1.0, 119600: 2.0})
    assert r == {11960: 3, 59800: 1, 119600: 2}
    assert ba.rank({1: 3, 2: 5}, lower_is_better=False) == {1: 2, 2: 1}
    assert ba.kendall_tau(r, r) == 1.0
    assert ba.kendall_tau({1: 1, 2: 2, 3: 3}, {1: 3, 2: 2, 3: 1}) == -1.0


def test_hierarchical_bootstrap_brackets_and_is_deterministic():
    rng_data = np.random.default_rng(1)
    diffs = {s: rng_data.normal(-1.0, 0.2, 50) for s in range(3)}
    a = ba.hierarchical_bootstrap(diffs, n=2000)
    b = ba.hierarchical_bootstrap(diffs, n=2000)
    assert a == b
    assert a["interval95"][0] < a["observed"] < a["interval95"][1]
    assert a["distinct_seed_multisets"] == 10
    # identical seeds and identical trajectories give a degenerate interval
    flat = ba.hierarchical_bootstrap({s: np.full(10, 0.3) for s in range(3)}, n=200)
    assert flat["interval95"] == pytest.approx([0.3, 0.3])


# ------------------------------------------------------------------ tracked results

pytestmark_results = pytest.mark.skipif(not (STUDY / "budget_analysis.json").exists(), reason="analysis not written")


@pytest.fixture(scope="module")
def analysis():
    return json.loads((STUDY / "budget_analysis.json").read_text())


def _curves(seed, cutoff):
    with np.load(STUDY / f"steps_{cutoff:06d}" / f"mp10_seed{seed}" / "evaluation" / "rollout_curves.npz") as z:
        return {k: z[k].astype(np.float64) for k in z.files}


def _wake(seed, cutoff):
    return json.loads((STUDY / f"steps_{cutoff:06d}" / f"mp10_seed{seed}" / "evaluation" / "wake_metrics.json").read_text())


@pytestmark_results
def test_analysis_covers_every_complete_seed(analysis):
    seeds = sorted({int(p.name.split("seed")[1]) for p in STUDY.glob("steps_119600/mp10_seed*")
                    if all((STUDY / f"steps_{c:06d}" / p.name / "evaluation" / "eval_metrics.json").exists() for c in CUTOFFS)})
    assert analysis["integrity"]["seeds"] == seeds
    assert analysis["integrity"]["evaluations"] == 3 * len(seeds)
    assert analysis["integrity"]["rollouts_evaluated"] == 150 * len(seeds)
    assert analysis["integrity"]["same_dataset_manifest"]
    assert analysis["integrity"]["same_test_trajectories"]
    assert analysis["integrity"]["steps_match_cutoffs"]


@pytestmark_results
def test_principal_metrics_recompute_from_curves(analysis):
    for s in analysis["integrity"]["seeds"]:
        for c in CUTOFFS:
            got = analysis["per_seed"][str(s)][str(c)]
            cv, wk = _curves(s, c), _wake(s, c)
            e = cv["rel_l2_velocity"]
            ke = cv["kinetic_energy_pred"][:, 598] / cv["kinetic_energy_true"][:, 598]
            shed = np.array([r["shedding_reference"] for r in wk])
            assert got["velocity_mean_300_599"] == pytest.approx(e[:, 299:].mean(), rel=1e-12)
            assert got["velocity_mean_1_299"] == pytest.approx(e[:, :299].mean(), rel=1e-12)
            assert got["velocity_step_599"] == pytest.approx(e[:, 598].mean(), rel=1e-12)
            assert got["energy_ratio_599_mean"] == pytest.approx(ke.mean(), rel=1e-12)
            assert got["trajectories_below_persistence_599"] == int((e[:, 598] < cv["persistence_rel_l2_velocity"][:, 598]).sum())
            assert got["shedding_reference_count"] == int(shed.sum()) == 36
            assert got["shedding_preserved_300_599"] == sum(int(r.get("shedding_preserved_extrapolation", 0)) for r in wk if r["shedding_reference"])
            for h in ba.HORIZONS:
                assert got[f"h{h}_rel_l2_velocity"] == pytest.approx(e[:, h - 1].mean(), rel=1e-6)


@pytestmark_results
def test_seed_aggregates_and_paired_counts(analysis):
    seeds = analysis["integrity"]["seeds"]
    for c in CUTOFFS:
        vals = [analysis["per_seed"][str(s)][str(c)]["velocity_mean_300_599"] for s in seeds]
        agg = analysis["by_cutoff"][str(c)]["velocity_mean_300_599"]
        assert agg["mean"] == pytest.approx(np.mean(vals))
        assert agg["median"] == pytest.approx(np.median(vals))
        if len(seeds) > 1:
            assert agg["sd"] == pytest.approx(np.std(vals, ddof=1))
    comp = analysis["comparisons"]["119600_vs_59800"]["seed_level"]["velocity_mean_300_599"]
    d = [analysis["per_seed"][str(s)]["119600"]["velocity_mean_300_599"] - analysis["per_seed"][str(s)]["59800"]["velocity_mean_300_599"] for s in seeds]
    assert comp["values"] == pytest.approx(d)
    assert comp["n_improved"] == sum(x < 0 for x in d)


@pytestmark_results
def test_no_rollout_is_nonfinite(analysis):
    assert analysis["integrity"]["nonfinite_trajectories_total"] == 0
