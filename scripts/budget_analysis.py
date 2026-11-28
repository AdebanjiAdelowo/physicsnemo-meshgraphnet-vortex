"""Seed-paired statistical analysis of the matched-data training-budget study.

    python scripts/budget_analysis.py            # writes results/training_budget/budget_analysis.{json,md}

Reads only tracked numerical outputs under ``results/training_budget``: the evaluation of every
(seed, cutoff) snapshot, its training metrics and history, and, if present, the validation
rollouts of ``scripts/validation_rollout.py``. No model is run.

Statistical design. The seed is the unit of replication: each seed is one training trajectory
whose three checkpoints are paired. Test trajectories are paired observations nested within a
seed (the same 50 trajectories for every checkpoint). Seed-level summaries are mean, sample
standard deviation, median and range over seeds, and the number of seeds in which a difference
has a given sign. Trajectory-level differences are summarised per seed and by a two-level
bootstrap (seeds with replacement, then trajectories within each drawn seed, keeping the
trajectory pairing across checkpoints). With three seeds the seed level of the bootstrap has
only ten distinct multisets, so its intervals describe the observed spread and are not
calibrated confidence intervals. No significance tests are computed.

Per-trajectory one-step increment errors are not stored (only their pooled value per snapshot),
so one-step comparisons are seed-level only. The step-1 rollout error, which is a one-step
state error from the reference initial condition, is available per trajectory.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from _bootstrap import ROOT

CUTOFFS = (11960, 59800, 119600)
HORIZONS = (1, 10, 100, 299, 599)
BASE, MID, EXT = CUTOFFS
RNG_SEED = 20261128
N_BOOT = 10000
FIELDS = ("rel_l2_velocity", "rel_l2_pressure", "rel_l2_vorticity", "kinetic_energy_rel_error", "persistence_rel_l2_velocity")


# ------------------------------------------------------------------ loading

def load(study: Path) -> dict:
    """{seed: {cutoff: snapshot}} for every seed whose three cutoffs are all evaluated."""
    runs = {}
    for folder in sorted(study.glob("steps_*/mp10_seed*")):
        cutoff, seed = int(folder.parent.name.split("_")[1]), int(folder.name.split("seed")[1])
        ev = folder / "evaluation"
        if not (ev / "eval_metrics.json").is_file():
            continue
        with np.load(ev / "rollout_curves.npz") as c:
            curves = {k: c[k].astype(np.float64) for k in c.files}
        runs.setdefault(seed, {})[cutoff] = {
            "train": json.loads((folder / "train_metrics.json").read_text()),
            "provenance": json.loads((folder / "training_provenance.json").read_text()),
            "eval": json.loads((ev / "eval_metrics.json").read_text()),
            "wake": json.loads((ev / "wake_metrics.json").read_text()),
            "curves": curves,
            "history": np.genfromtxt(folder / "history.csv", delimiter=",", names=True),
        }
    complete = {s: r for s, r in runs.items() if set(r) == set(CUTOFFS)}
    incomplete = sorted(set(runs) - set(complete))
    return complete, incomplete


def validation_rollouts(study: Path) -> dict:
    out = {}
    for path in sorted((study / "validation_rollout").glob("steps_*_mp10_seed*.json")):
        rec = json.loads(path.read_text())
        out.setdefault(int(rec["run"].split("seed")[1]), {})[rec["cutoff"]] = rec
    return out


# ------------------------------------------------------------------ per-snapshot quantities

def per_trajectory(snap: dict) -> dict:
    """Arrays over the 50 test trajectories."""
    c, w = snap["curves"], snap["wake"]
    ke = c["kinetic_energy_pred"] / c["kinetic_energy_true"]
    arr = lambda key: np.asarray([np.nan if r.get(key) is None else r[key] for r in w], dtype=np.float64)  # noqa: E731
    return {
        "velocity_mean_300_599": c["rel_l2_velocity"][:, 299:].mean(axis=1),
        "velocity_mean_1_299": c["rel_l2_velocity"][:, :299].mean(axis=1),
        "velocity_step_599": c["rel_l2_velocity"][:, 598],
        "velocity_step_1": c["rel_l2_velocity"][:, 0],
        "pressure_mean_300_599": c["rel_l2_pressure"][:, 299:].mean(axis=1),
        "vorticity_mean_300_599": c["rel_l2_vorticity"][:, 299:].mean(axis=1),
        "velocity_over_persistence_599": c["rel_l2_velocity"][:, 598] / c["persistence_rel_l2_velocity"][:, 598],
        "energy_ratio_599": ke[:, 598],
        "abs_log_energy_ratio_599": np.abs(np.log(ke[:, 598])),
        "energy_log_drift_per_100_300_599": arr("KE_log_drift_per_100_steps_extrapolation"),
        "shedding_reference": np.asarray([r["shedding_reference"] for r in w], dtype=bool),
        "shedding_preserved_100_299": arr("shedding_preserved_late_train"),
        "shedding_preserved_300_599": arr("shedding_preserved_extrapolation"),
        "amplitude_loss_step": arr("t_envelope<0.5"),
        "rms_ratio_300_599": arr("rms_ratio_extrapolation"),
        "band_power_ratio_300_599": arr("band_power_ratio_extrapolation"),
        "frequency_ratio_300_599": arr("frequency_ratio_extrapolation"),
        "abs_phase_deg_step100": arr("abs_phase_deg_step100"),
        "centreline_mean_u_error_300_599": arr("centreline_mean_u_rel_error_extrapolation"),
        "wake_unsteadiness_ratio_300_599": arr("wake_unsteadiness_ratio_extrapolation"),
        "peak_speed_ratio_max": arr("peak_speed_ratio_max"),
        "nonfinite": np.asarray([r["nonfinite"] for r in w], dtype=bool),
    }


def snapshot_scalars(snap: dict) -> dict:
    ev, tr = snap["eval"], snap["train"]
    t = per_trajectory(snap)
    shed, steady = t["shedding_reference"], ~t["shedding_reference"]
    out = {
        "validation_loss": tr["final_valid_loss"],
        "train_loss": tr["final_train_loss"],
        "one_step_velocity_increment": ev["one_step"]["window"]["rel_l2_velocity_increment"],
        "one_step_pressure": ev["one_step"]["window"]["rel_l2_pressure"],
        "one_step_velocity_increment_all_steps": ev["one_step"]["all"]["rel_l2_velocity_increment"],
        "velocity_mean_1_299": float(t["velocity_mean_1_299"].mean()),
        "velocity_mean_300_599": float(t["velocity_mean_300_599"].mean()),
        "velocity_mean_300_599_shedding": float(t["velocity_mean_300_599"][shed].mean()),
        "velocity_mean_300_599_steady": float(t["velocity_mean_300_599"][steady].mean()),
        "velocity_step_599": float(t["velocity_step_599"].mean()),
        "persistence_step_599": float(snap["curves"]["persistence_rel_l2_velocity"][:, 598].mean()),
        "trajectories_below_persistence_599": int((t["velocity_over_persistence_599"] < 1).sum()),
        "energy_ratio_599_mean": float(t["energy_ratio_599"].mean()),
        "energy_ratio_599_median": float(np.median(t["energy_ratio_599"])),
        "energy_ratio_599_shedding": float(t["energy_ratio_599"][shed].mean()),
        "energy_ratio_599_steady": float(t["energy_ratio_599"][steady].mean()),
        "abs_log_energy_ratio_599": float(t["abs_log_energy_ratio_599"].mean()),
        "trajectories_energy_deficit_599": int((t["energy_ratio_599"] < 1).sum()),
        "energy_log_drift_per_100_300_599": float(np.nanmean(t["energy_log_drift_per_100_300_599"])),
        "shedding_reference_count": int(shed.sum()),
        "shedding_preserved_100_299": int(np.nansum(t["shedding_preserved_100_299"][shed])),
        "shedding_preserved_300_599": int(np.nansum(t["shedding_preserved_300_599"][shed])),
        "amplitude_loss_median_step": float(np.nanmedian(t["amplitude_loss_step"][shed])),
        "rms_ratio_300_599_median_shedding": float(np.nanmedian(t["rms_ratio_300_599"][shed])),
        "frequency_ratio_300_599_median_shedding": float(np.nanmedian(t["frequency_ratio_300_599"][shed])),
        "abs_phase_deg_step100_median_shedding": float(np.nanmedian(t["abs_phase_deg_step100"][shed])),
        "centreline_mean_u_error_300_599": float(np.nanmean(t["centreline_mean_u_error_300_599"])),
        "wake_unsteadiness_ratio_300_599_median_steady": float(np.nanmedian(t["wake_unsteadiness_ratio_300_599"][steady])),
        "nonfinite_trajectories": int(t["nonfinite"].sum()),
        "gpu_train_seconds_cumulative": tr["train_seconds"],
        "evaluation_seconds": ev["evaluation_seconds"],
        "peak_train_memory_mb": tr.get("peak_train_memory_mb"),
    }
    for h in HORIZONS:
        for f in FIELDS:
            out[f"h{h}_{f}"] = ev["rollout_horizons"][str(h)][f]["mean"]
    return out


# ------------------------------------------------------------------ statistics

def seed_summary(values: list) -> dict:
    v = np.asarray(values, dtype=np.float64)
    return {
        "values": [float(x) for x in v], "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else None,
        "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()), "n_seeds": int(v.size),
    }


def paired_seed(a: list, b: list, lower_is_better=True) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    s = seed_summary(d)
    s["relative_mean"] = float(np.mean(d / a)) if np.all(a != 0) else None
    s["n_improved"] = int(((d < 0) if lower_is_better else (d > 0)).sum())
    s["n_worse"] = int(((d > 0) if lower_is_better else (d < 0)).sum())
    return s


def hierarchical_bootstrap(diff_by_seed: dict, reducer=np.mean, n=N_BOOT, rng=None) -> dict:
    """Seeds with replacement, then trajectories within each; returns the observed statistic and 95 % percentile interval."""
    rng = rng or np.random.default_rng(RNG_SEED)
    seeds = sorted(diff_by_seed)
    arrays = [np.asarray(diff_by_seed[s], float) for s in seeds]
    arrays = [x[np.isfinite(x)] for x in arrays]
    observed = float(np.mean([reducer(x) for x in arrays]))
    draws = np.empty(n)
    for i in range(n):
        picks = rng.integers(0, len(arrays), len(arrays))
        draws[i] = np.mean([reducer(arrays[j][rng.integers(0, len(arrays[j]), len(arrays[j]))]) for j in picks])
    return {"observed": observed, "interval95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "resamples": n, "distinct_seed_multisets": int(_multisets(len(arrays)))}


def _multisets(k: int) -> int:
    from math import comb
    return comb(2 * k - 1, k)


def trajectory_bootstrap(diff: np.ndarray, n=N_BOOT, rng=None) -> list:
    rng = rng or np.random.default_rng(RNG_SEED)
    x = diff[np.isfinite(diff)]
    draws = [x[rng.integers(0, x.size, x.size)].mean() for _ in range(n)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def rank(values: dict, lower_is_better=True) -> dict:
    order = sorted(values, key=lambda k: values[k] if lower_is_better else -values[k])
    return {int(k): order.index(k) + 1 for k in values}


def kendall_tau(r1: dict, r2: dict) -> float:
    keys = sorted(r1)
    conc = disc = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            s = np.sign(r1[keys[i]] - r1[keys[j]]) * np.sign(r2[keys[i]] - r2[keys[j]])
            conc += s > 0
            disc += s < 0
    return float((conc - disc) / (len(keys) * (len(keys) - 1) / 2))


# ------------------------------------------------------------------ analysis

TRAJECTORY_METRICS = {
    "velocity_mean_300_599": True,
    "velocity_mean_1_299": True,
    "velocity_step_599": True,
    "velocity_step_1": True,
    "pressure_mean_300_599": True,
    "vorticity_mean_300_599": True,
    "abs_log_energy_ratio_599": True,
}

SEED_METRICS = {  # name: lower is better
    "validation_loss": True, "one_step_velocity_increment": True, "one_step_pressure": True,
    "velocity_mean_1_299": True, "velocity_mean_300_599": True, "velocity_mean_300_599_shedding": True,
    "velocity_mean_300_599_steady": True, "velocity_step_599": True, "abs_log_energy_ratio_599": True,
    "energy_ratio_599_mean": None, "shedding_preserved_100_299": False, "shedding_preserved_300_599": False,
    "amplitude_loss_median_step": False, "trajectories_below_persistence_599": False,
    **{f"h{h}_{f}": True for h in HORIZONS for f in FIELDS if f != "persistence_rel_l2_velocity"},
}

RANKING_CRITERIA = {  # (source, key, lower is better)
    "validation_loss": ("seed", "validation_loss", True),
    "one_step_velocity_increment": ("seed", "one_step_velocity_increment", True),
    "late_rollout_velocity_test": ("seed", "velocity_mean_300_599", True),
    "shedding_preserved_test": ("seed", "shedding_preserved_300_599", False),
    "energy_fidelity_test": ("seed", "abs_log_energy_ratio_599", True),
    "late_rollout_velocity_validation": ("valid", "velocity_mean_steps_300_599", True),
    "shedding_preserved_validation": ("valid", "shedding_preserved_extrapolation", False),
    "energy_fidelity_validation": ("valid", "abs_log_energy_ratio_599", True),
}


def analyse(study: Path) -> dict:
    runs, incomplete = load(study)
    seeds = sorted(runs)
    valid = validation_rollouts(study)
    scal = {s: {c: snapshot_scalars(runs[s][c]) for c in CUTOFFS} for s in seeds}
    traj = {s: {c: per_trajectory(runs[s][c]) for c in CUTOFFS} for s in seeds}

    # integrity: shared data manifest, shared test trajectories (persistence identical), step counts
    manifests = [runs[s][c]["provenance"]["dataset"] for s in seeds for c in CUTOFFS]
    # persistence depends only on the reference data: bitwise identical within a seed, and equal across
    # seeds up to float32 round-off of the seed-specific normalisation statistics
    pers = {s: [runs[s][c]["curves"]["persistence_rel_l2_velocity"] for c in CUTOFFS] for s in seeds}
    across = max(float(np.abs(pers[s][0] - pers[seeds[0]][0]).max()) for s in seeds)
    integrity = {
        "seeds": seeds, "incomplete_seeds": incomplete, "evaluations": len(seeds) * len(CUTOFFS),
        "same_dataset_manifest": all(m == manifests[0] for m in manifests),
        "same_test_trajectories": all(np.array_equal(p, pers[s][0]) for s in seeds for p in pers[s]) and across < 1e-6,
        "persistence_max_abs_difference_across_seeds": across,
        "steps_match_cutoffs": all(runs[s][c]["train"]["steps"] == c for s in seeds for c in CUTOFFS),
        "checkpoint_sha256": {f"{c}/seed{s}": runs[s][c]["eval"]["checkpoint_sha256"] for s in seeds for c in CUTOFFS},
        "nonfinite_trajectories_total": int(sum(scal[s][c]["nonfinite_trajectories"] for s in seeds for c in CUTOFFS)),
        "rollouts_evaluated": int(sum(len(runs[s][c]["wake"]) for s in seeds for c in CUTOFFS)),
    }

    by_cutoff = {c: {m: seed_summary([scal[s][c][m] for s in seeds]) for m in scal[seeds[0]][c] if isinstance(scal[seeds[0]][c][m], (int, float))} for c in CUTOFFS}

    comparisons = {}
    for label, (a, b) in {"59800_vs_11960": (BASE, MID), "119600_vs_11960": (BASE, EXT), "119600_vs_59800": (MID, EXT)}.items():
        comp = {}
        for m, lower in SEED_METRICS.items():
            comp[m] = paired_seed([scal[s][a][m] for s in seeds], [scal[s][b][m] for s in seeds],
                                  lower_is_better=True if lower is None else lower)
            if lower is None:
                comp[m].pop("n_improved"), comp[m].pop("n_worse")
        tcomp = {}
        for m, lower in TRAJECTORY_METRICS.items():
            diffs = {s: traj[s][b][m] - traj[s][a][m] for s in seeds}
            per_seed = {}
            for s in seeds:
                d = diffs[s][np.isfinite(diffs[s])]
                per_seed[s] = {"mean": float(d.mean()), "median": float(np.median(d)),
                               "n_improved": int((d < 0).sum()), "n": int(d.size),
                               "trajectory_bootstrap95": trajectory_bootstrap(d)}
            tcomp[m] = {"per_seed": per_seed, "hierarchical_bootstrap_mean": hierarchical_bootstrap(diffs),
                        "hierarchical_bootstrap_median": hierarchical_bootstrap(diffs, reducer=np.median)}
        # shedding subset only for the late-rollout velocity
        diffs = {s: (traj[s][b]["velocity_mean_300_599"] - traj[s][a]["velocity_mean_300_599"])[traj[s][a]["shedding_reference"]] for s in seeds}
        tcomp["velocity_mean_300_599_shedding"] = {"hierarchical_bootstrap_mean": hierarchical_bootstrap(diffs)}
        diffs = {s: (traj[s][b]["velocity_mean_300_599"] - traj[s][a]["velocity_mean_300_599"])[~traj[s][a]["shedding_reference"]] for s in seeds}
        tcomp["velocity_mean_300_599_steady"] = {"hierarchical_bootstrap_mean": hierarchical_bootstrap(diffs)}
        # shedding preservation transitions on the reference shedding trajectories
        trans = {}
        for s in seeds:
            shed = traj[s][a]["shedding_reference"]
            pa, pb = traj[s][a]["shedding_preserved_300_599"][shed] > 0, traj[s][b]["shedding_preserved_300_599"][shed] > 0
            trans[s] = {"both": int((pa & pb).sum()), "gained": int((~pa & pb).sum()), "lost": int((pa & ~pb).sum()), "neither": int((~pa & ~pb).sum())}
        tcomp["shedding_preserved_300_599_transitions"] = trans
        comparisons[label] = {"seed_level": comp, "trajectory_level": tcomp}

    # checkpoint rankings per seed
    rankings = {}
    for s in seeds:
        r = {}
        for name, (src, key, lower) in RANKING_CRITERIA.items():
            if src == "seed":
                vals = {c: scal[s][c][key] for c in CUTOFFS}
            else:
                if s not in valid or set(valid[s]) != set(CUTOFFS):
                    continue
                if key == "abs_log_energy_ratio_599":
                    vals = {c: float(np.mean([abs(np.log(row["KE_ratio_h599"])) for row in valid[s][c]["per_trajectory"]])) for c in CUTOFFS}
                else:
                    vals = {c: valid[s][c]["summary"][key] for c in CUTOFFS}
            r[name] = {"values": {int(c): float(v) for c, v in vals.items()}, "rank": rank(vals, lower)}
        rankings[s] = r
    agreement = {}
    for name in RANKING_CRITERIA:
        if name == "validation_loss":
            continue
        taus = [kendall_tau(rankings[s]["validation_loss"]["rank"], rankings[s][name]["rank"]) for s in seeds if name in rankings[s]]
        best = [rankings[s]["validation_loss"]["rank"] == rankings[s][name]["rank"] for s in seeds if name in rankings[s]]
        if taus:
            agreement[name] = {"kendall_tau_with_validation_loss_per_seed": taus,
                               "identical_ranking_seeds": int(sum(best)), "n_seeds": len(taus)}
    for name in ("late_rollout_velocity_validation", "shedding_preserved_validation", "energy_fidelity_validation"):
        test_name = name.replace("validation", "test")
        taus = [kendall_tau(rankings[s][name]["rank"], rankings[s][test_name]["rank"]) for s in seeds if name in rankings[s]]
        if taus:
            agreement[f"{name}_vs_{test_name}"] = {"kendall_tau_per_seed": taus}

    # selection rules: the checkpoint chosen per seed by a validation criterion, and its test outcome
    selection = {}
    for name in ("validation_loss", "late_rollout_velocity_validation", "energy_fidelity_validation", "shedding_preserved_validation"):
        picks = {}
        for s in seeds:
            if name not in rankings[s]:
                continue
            ranks = rankings[s][name]["rank"]
            best = min(ranks.values())
            tied = sorted(c for c, v in ranks.items() if v == best)
            chosen = tied[-1] if name != "shedding_preserved_validation" else tied[0]
            picks[s] = {"chosen_cutoff": chosen, "tied": tied,
                        "test_velocity_mean_300_599": scal[s][chosen]["velocity_mean_300_599"],
                        "test_shedding_preserved_300_599": scal[s][chosen]["shedding_preserved_300_599"],
                        "test_energy_ratio_599_mean": scal[s][chosen]["energy_ratio_599_mean"]}
        if picks:
            selection[name] = picks

    # kinetic-energy deficit: association of the step-599 energy ratio with wake quantities
    ke = {}
    for c in CUTOFFS:
        rows = {}
        for s in seeds:
            t = traj[s][c]
            shed = t["shedding_reference"]
            x = np.log(t["energy_ratio_599"])
            rows[s] = {
                "corr_log_energy_ratio_with_centreline_mean_u_error": float(np.corrcoef(x, t["centreline_mean_u_error_300_599"])[0, 1]),
                "corr_log_energy_ratio_with_velocity_mean_300_599": float(np.corrcoef(x, t["velocity_mean_300_599"])[0, 1]),
                "energy_ratio_599_shedding_preserved": float(t["energy_ratio_599"][shed & (t["shedding_preserved_300_599"] > 0)].mean()) if np.any(shed & (t["shedding_preserved_300_599"] > 0)) else None,
                "energy_ratio_599_shedding_lost": float(t["energy_ratio_599"][shed & ~(t["shedding_preserved_300_599"] > 0)].mean()) if np.any(shed & ~(t["shedding_preserved_300_599"] > 0)) else None,
                "energy_ratio_599_steady": float(t["energy_ratio_599"][~shed].mean()),
                "energy_ratio_curve_mean": [float(v) for v in (runs[s][c]["curves"]["kinetic_energy_pred"] / runs[s][c]["curves"]["kinetic_energy_true"]).mean(axis=0)[[0, 9, 99, 298, 598]]],
            }
        ke[c] = rows

    # cost
    cost = {s: {c: {"train_seconds_cumulative": scal[s][c]["gpu_train_seconds_cumulative"], "evaluation_seconds": scal[s][c]["evaluation_seconds"]} for c in CUTOFFS} for s in seeds}

    return {
        "integrity": integrity, "per_seed": {s: {c: scal[s][c] for c in CUTOFFS} for s in seeds},
        "by_cutoff": by_cutoff, "comparisons": comparisons, "rankings": rankings,
        "ranking_agreement": agreement, "validation_selection": selection,
        "validation_rollouts_available": {s: sorted(v) for s, v in valid.items()},
        "kinetic_energy": ke, "cost": cost,
        "notes": [
            "Seed is the unit of replication; trajectories are paired within seeds.",
            "Bootstrap intervals are descriptive; with 3 seeds the seed level has 10 distinct multisets.",
            "No significance tests are reported.",
            "Per-trajectory one-step increment errors are not stored; one-step comparisons are seed-level only.",
        ],
    }


# ------------------------------------------------------------------ report

def f(x, d=3):
    if x is None:
        return "n/a"
    if isinstance(x, float) and not np.isfinite(x):
        return "n/a"
    return f"{x:.{d}f}" if isinstance(x, float) else str(x)


def write_markdown(res: dict, path: Path) -> None:
    seeds = res["integrity"]["seeds"]
    L = ["# Training-budget study: seed-paired analysis", "",
         f"Generated by `scripts/budget_analysis.py` from `results/training_budget`. Seeds: {', '.join(map(str, seeds))}. "
         f"Evaluations: {res['integrity']['evaluations']}. Rollouts: {res['integrity']['rollouts_evaluated']}. "
         f"Non-finite rollouts: {res['integrity']['nonfinite_trajectories_total']}.", ""]
    if res["integrity"]["incomplete_seeds"]:
        L += [f"Incomplete seeds excluded: {res['integrity']['incomplete_seeds']}.", ""]
    L += ["## Per-seed results", "", "Each cell is 11,960 / 59,800 / 119,600 updates.", "",
          "| Metric | " + " | ".join(f"Seed {s}" for s in seeds) + " | Mean ± SD over seeds |", "|---|" + "---:|" * (len(seeds) + 1)]
    rows = [("Validation loss (normalised one-step MSE)", "validation_loss", 4),
            ("One-step velocity-increment error", "one_step_velocity_increment", 3),
            ("One-step pressure error", "one_step_pressure", 3),
            ("Mean velocity error, steps 1-299", "velocity_mean_1_299", 3),
            ("Mean velocity error, steps 300-599", "velocity_mean_300_599", 3),
            ("  shedding trajectories", "velocity_mean_300_599_shedding", 3),
            ("  steady trajectories", "velocity_mean_300_599_steady", 3),
            ("Velocity error, step 599", "velocity_step_599", 3),
            ("Trajectories below persistence at step 599 (of 50)", "trajectories_below_persistence_599", 0),
            ("Kinetic-energy ratio, step 599 (mean)", "energy_ratio_599_mean", 3),
            ("Kinetic-energy ratio, step 599 (median)", "energy_ratio_599_median", 3),
            ("Trajectories with energy deficit at step 599 (of 50)", "trajectories_energy_deficit_599", 0),
            ("Shedding preserved, steps 100-299 (of 36)", "shedding_preserved_100_299", 0),
            ("Shedding preserved, steps 300-599 (of 36)", "shedding_preserved_300_599", 0),
            ("Median step of amplitude loss, shedding (censored at 600)", "amplitude_loss_median_step", 1),
            ("Median predicted/reference RMS at 3D probe, steps 300-599", "rms_ratio_300_599_median_shedding", 3),
            ("Median frequency ratio at 3D probe, steps 300-599", "frequency_ratio_300_599_median_shedding", 3),
            ("Non-finite rollouts", "nonfinite_trajectories", 0)]
    for label, key, d in rows:
        cells = [" / ".join(f(res["per_seed"][s][c][key], d) if d else str(int(res["per_seed"][s][c][key])) for c in CUTOFFS) for s in seeds]
        agg = " / ".join(f"{f(res['by_cutoff'][c][key]['mean'], d)} ± {f(res['by_cutoff'][c][key]['sd'], d)}" for c in CUTOFFS)
        L.append(f"| {label} | " + " | ".join(cells) + f" | {agg} |")
    L += ["", "## Rollout errors by horizon", "", "Seed mean ± SD of the trajectory-mean error; individual seeds in brackets.", "",
          "| Step | Updates | Velocity | Pressure | Vorticity | Energy error | Persistence |", "|---:|---:|---|---|---|---|---:|"]
    for h in HORIZONS:
        for c in CUTOFFS:
            cells = []
            for fld in FIELDS[:-1]:
                s_ = res["by_cutoff"][c][f"h{h}_{fld}"]
                cells.append(f"{f(s_['mean'])} ± {f(s_['sd'])} [{', '.join(f(v) for v in s_['values'])}]")
            L.append(f"| {h} | {c:,} | " + " | ".join(cells) + f" | {f(res['by_cutoff'][c][f'h{h}_persistence_rel_l2_velocity']['mean'])} |")
    L += ["", "## Seed-paired differences", "",
          "Difference later minus earlier checkpoint. Relative: mean over seeds of difference/earlier. Improved: seeds with a change in the better direction.", ""]
    for label, comp in res["comparisons"].items():
        L += [f"### {label.replace('_vs_', ' vs ')}", "", "| Metric | Per seed | Mean ± SD | Median [min, max] | Relative | Seeds improved |", "|---|---|---|---|---:|---:|"]
        for key in ("validation_loss", "one_step_velocity_increment", "one_step_pressure", "velocity_mean_1_299", "velocity_mean_300_599",
                    "velocity_mean_300_599_shedding", "velocity_mean_300_599_steady", "velocity_step_599", "abs_log_energy_ratio_599",
                    "energy_ratio_599_mean", "shedding_preserved_300_599", "amplitude_loss_median_step"):
            s_ = comp["seed_level"][key]
            L.append(f"| {key} | {', '.join(f(v) for v in s_['values'])} | {f(s_['mean'])} ± {f(s_['sd'])} | {f(s_['median'])} [{f(s_['min'])}, {f(s_['max'])}] | "
                     f"{f(s_.get('relative_mean'), 2)} | {s_.get('n_improved', 'n/a')}/{s_['n_seeds']} |")
        L += ["", "Trajectory-level paired differences (mean over the 50 test trajectories per seed; hierarchical bootstrap of the seed-mean, descriptive 95 % interval):", "",
              "| Metric | Per-seed mean (trajectories improved) | Hierarchical mean [95 %] | Hierarchical median [95 %] |", "|---|---|---|---|"]
        for key in TRAJECTORY_METRICS:
            t = comp["trajectory_level"][key]
            ps = "; ".join(f"s{s}: {f(v['mean'])} ({v['n_improved']}/{v['n']})" for s, v in t["per_seed"].items())
            hb, hm = t["hierarchical_bootstrap_mean"], t["hierarchical_bootstrap_median"]
            L.append(f"| {key} | {ps} | {f(hb['observed'])} [{f(hb['interval95'][0])}, {f(hb['interval95'][1])}] | {f(hm['observed'])} [{f(hm['interval95'][0])}, {f(hm['interval95'][1])}] |")
        for sub in ("shedding", "steady"):
            hb = comp["trajectory_level"][f"velocity_mean_300_599_{sub}"]["hierarchical_bootstrap_mean"]
            L.append(f"| velocity_mean_300_599, {sub} only | | {f(hb['observed'])} [{f(hb['interval95'][0])}, {f(hb['interval95'][1])}] | |")
        tr = comp["trajectory_level"]["shedding_preserved_300_599_transitions"]
        L += ["", "Shedding preservation, steps 300-599, transitions on the 36 reference shedding trajectories: " +
              "; ".join(f"seed {s}: both {v['both']}, gained {v['gained']}, lost {v['lost']}, neither {v['neither']}" for s, v in tr.items()), ""]
    L += ["## Checkpoint rankings", "", "Rank 1 is best. Cells list the ranks of 11,960 / 59,800 / 119,600.", "",
          "| Criterion | " + " | ".join(f"Seed {s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
    for name in RANKING_CRITERIA:
        cells = []
        for s in seeds:
            r = res["rankings"][s].get(name)
            cells.append(" / ".join(str(r["rank"][c]) for c in CUTOFFS) if r else "n/a")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "Kendall tau between the validation-loss ranking and each criterion, per seed:", ""]
    for name, a in res["ranking_agreement"].items():
        key = "kendall_tau_with_validation_loss_per_seed" if "kendall_tau_with_validation_loss_per_seed" in a else "kendall_tau_per_seed"
        L.append(f"- {name}: {', '.join(f(t, 2) for t in a[key])}")
    if res["validation_selection"]:
        L += ["", "## Validation-based checkpoint selection", "", "| Rule | " + " | ".join(f"Seed {s}: chosen (test late velocity, shedding kept, energy ratio)" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
        for name, picks in res["validation_selection"].items():
            cells = [f"{p['chosen_cutoff']:,} ({f(p['test_velocity_mean_300_599'])}, {p['test_shedding_preserved_300_599']}, {f(p['test_energy_ratio_599_mean'])})" if (p := picks.get(s)) else "n/a" for s in seeds]
            L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## Kinetic-energy ratio", "", "| Updates | Seed | Mean ratio at steps 1/10/100/299/599 | Shedding kept | Shedding lost | Steady | corr(log ratio, centreline mean-u error) |", "|---:|---:|---|---:|---:|---:|---:|"]
    for c, rows in res["kinetic_energy"].items():
        for s, r in rows.items():
            L.append(f"| {c:,} | {s} | {' / '.join(f(v) for v in r['energy_ratio_curve_mean'])} | {f(r['energy_ratio_599_shedding_preserved'])} | {f(r['energy_ratio_599_shedding_lost'])} | {f(r['energy_ratio_599_steady'])} | {f(r['corr_log_energy_ratio_with_centreline_mean_u_error'], 2)} |")
    L += ["", "## Notes", ""] + [f"- {n}" for n in res["notes"]]
    path.write_text("\n".join(L) + "\n")


def to_json(obj):
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, default=ROOT / "results" / "training_budget")
    args = parser.parse_args()
    res = analyse(args.study)
    (args.study / "budget_analysis.json").write_text(json.dumps(to_json(res), indent=1) + "\n")
    write_markdown(res, args.study / "budget_analysis.md")
    print(f"{len(res['integrity']['seeds'])} seeds, {res['integrity']['evaluations']} evaluations written to {args.study}")


if __name__ == "__main__":
    main()
