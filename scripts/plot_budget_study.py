"""Figures of the matched-data training-budget study, from tracked numerical outputs only.

    python scripts/plot_budget_study.py --out figures

Reads ``results/training_budget`` (evaluations, histories, training metrics) and
``budget_analysis.json`` written by ``scripts/budget_analysis.py``. Colour identifies the
training budget (fixed order, repository palette); marker shape identifies the seed. Every
aggregate is drawn together with the individual seeds.

Representative trajectories (figure ``budget_representative_wakes``) are chosen by a fixed rule,
not by inspection: for each seed's 119,600-update checkpoint, among the reference shedding
trajectories, the trajectory with shedding preserved over steps 300-599 and the trajectory with
shedding lost whose mean velocity error over steps 300-599 is closest to the median of its group.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from _bootstrap import ROOT
from mgn_vortex import diagnostics as dg
from mgn_vortex.plotting import INK, MUTED, SERIES, plt

CUTOFFS = (11960, 59800, 119600)
LABEL = {c: f"{c:,} updates" for c in CUTOFFS}
COLOR = {c: SERIES[i][0] for i, c in enumerate(CUTOFFS)}
LINE = {c: SERIES[i][2] for i, c in enumerate(CUTOFFS)}
SEED_MARKER = {0: "o", 1: "s", 2: "D"}
PERSIST = dict(color=MUTED, ls=":", lw=1.6)
STEPS = np.arange(1, 600)


def load(study: Path):
    runs = {}
    for folder in sorted(study.glob("steps_*/mp10_seed*")):
        ev = folder / "evaluation"
        if not (ev / "eval_metrics.json").is_file():
            continue
        c, s = int(folder.parent.name.split("_")[1]), int(folder.name.split("seed")[1])
        with np.load(ev / "rollout_curves.npz") as z:
            curves = {k: z[k].astype(np.float64) for k in z.files}
        with np.load(ev / "wake_series.npz") as z:
            wake = {k: z[k] for k in z.files}
        runs.setdefault(s, {})[c] = {
            "curves": curves, "wake_series": wake,
            "wake": json.loads((ev / "wake_metrics.json").read_text()),
            "train": json.loads((folder / "train_metrics.json").read_text()),
            "history": np.genfromtxt(folder / "history.csv", delimiter=",", names=True),
        }
    return {s: r for s, r in runs.items() if set(r) == set(CUTOFFS)}


def seed_legend(ax, seeds, loc="upper right"):
    handles = [plt.Line2D([], [], color=INK, marker=SEED_MARKER[s], ls="none", label=f"seed {s}") for s in seeds]
    leg = ax.legend(handles=handles, loc=loc, title=None)
    ax.add_artist(leg)


def finish(fig, out: Path, name: str, seeds):
    fig.get_layout_engine().set(rect=(0, 0.045, 1, 0.955))
    fig.text(0.01, 0.008, f"MeshGraphNet K=10, 200 training / 50 test trajectories, seeds {', '.join(map(str, seeds))}, one Tesla T4",
             ha="left", va="bottom", fontsize=7, color=MUTED)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=180)
    plt.close(fig)


def per_budget(ax, seeds, values: dict, ylabel: str, title: str, logy=False, reference=None):
    """values[seed][cutoff] -> scalar; seeds as markers, mean as a line."""
    x = np.arange(len(CUTOFFS))
    for j, s in enumerate(seeds):
        y = [values[s][c] for c in CUTOFFS]
        ax.plot(x + (j - 1) * 0.06, y, color=MUTED, lw=0.8, alpha=0.6)
        for i, c in enumerate(CUTOFFS):
            ax.plot(x[i] + (j - 1) * 0.06, y[i], marker=SEED_MARKER[s], color=COLOR[c], ls="none", ms=7, mec="#fcfcfb", mew=1.2)
    mean = [np.mean([values[s][c] for s in seeds]) for c in CUTOFFS]
    ax.plot(x, mean, color=INK, lw=2, marker="_", ms=18, label="seed mean")
    if reference is not None:
        ax.axhline(reference, **PERSIST, label="velocity persistence")
    ax.set_xticks(x, [f"{c:,}" for c in CUTOFFS])
    ax.set(xlabel="Optimizer updates", ylabel=ylabel, title=title)
    if logy:
        ax.set_yscale("log")


def fig_losses(runs, seeds, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    for s in seeds:
        h = runs[s][119600]["history"]
        ax.plot(h["step"], h["train_loss"], color=MUTED, lw=1.0, alpha=0.8)
        v = np.isfinite(h["valid_loss"])
        ax.plot(h["step"][v], h["valid_loss"][v], color=INK, lw=1.4, marker=SEED_MARKER[s], ms=5)
    for c in CUTOFFS:
        ax.axvline(c, color=COLOR[c], lw=1.2, ls=LINE[c], label=LABEL[c])
    ax.plot([], [], color=MUTED, lw=1.0, label="training loss (running mean per log interval)")
    ax.plot([], [], color=INK, lw=1.4, label="validation loss")
    ax.set_yscale("log")
    ax.set(xlabel="Optimizer updates", ylabel="Normalised one-step MSE", title="Training and validation loss of the single trajectory per seed")
    seed_legend(ax, seeds, loc="lower left")
    ax.legend(loc="upper right")
    finish(fig, out, "budget_losses", seeds)


def fig_one_step(analysis, seeds, out):
    ps = analysis["per_seed"]
    vals = lambda key: {s: {c: ps[str(s)][str(c)][key] for c in CUTOFFS} for s in seeds}  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    per_budget(axes[0], seeds, vals("validation_loss"), "Normalised MSE", "Validation loss")
    per_budget(axes[1], seeds, vals("one_step_velocity_increment"), "Relative L2 error of the increment", "One-step velocity increment")
    per_budget(axes[2], seeds, vals("one_step_pressure"), "Relative L2 error", "One-step pressure")
    axes[0].legend(loc="upper right")
    seed_legend(axes[2], seeds)
    finish(fig, out, "budget_one_step", seeds)


def fig_late_rollout(analysis, seeds, out):
    ps = analysis["per_seed"]
    vals = lambda key: {s: {c: ps[str(s)][str(c)][key] for c in CUTOFFS} for s in seeds}  # noqa: E731
    pers = ps[str(seeds[0])][str(CUTOFFS[0])]["persistence_step_599"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    per_budget(axes[0], seeds, vals("velocity_mean_300_599"), "Mean relative velocity error", "Steps 300-599 (temporal extrapolation)", logy=True)
    per_budget(axes[1], seeds, vals("velocity_step_599"), "Relative velocity error", "Step 599", logy=True, reference=pers)
    axes[1].legend(loc="upper right")
    seed_legend(axes[0], seeds)
    finish(fig, out, "budget_late_rollout", seeds)


def fig_rollout_curves(runs, seeds, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained", sharey=True)
    for ax, key, title in zip(axes, ("rel_l2_velocity", "rel_l2_pressure", "rel_l2_vorticity"), ("Velocity", "Pressure", "Vorticity")):
        for c in CUTOFFS:
            per_seed = np.stack([runs[s][c]["curves"][key].mean(axis=0) for s in seeds])
            for row in per_seed:
                ax.plot(STEPS, row, color=COLOR[c], lw=0.8, alpha=0.45, ls=LINE[c])
            ax.plot(STEPS, per_seed.mean(axis=0), color=COLOR[c], lw=2, ls=LINE[c], label=LABEL[c])
        if key == "rel_l2_velocity":
            ax.plot(STEPS, runs[seeds[0]][CUTOFFS[0]]["curves"]["persistence_rel_l2_velocity"].mean(axis=0), **PERSIST, label="velocity persistence")
        ax.axvspan(300, 599, color=MUTED, alpha=0.07, lw=0)
        ax.set(xlabel="Rollout step", title=f"{title}: mean over 50 test trajectories", xlim=(1, 599), yscale="log")
    axes[0].set_ylabel("Relative L2 error")
    axes[0].legend(loc="lower right")
    axes[2].text(450, axes[2].get_ylim()[0] * 1.3, "extrapolation\nbeyond step 299", ha="center", fontsize=7.5, color=MUTED)
    finish(fig, out, "budget_rollout_curves", seeds)


def fig_paired(runs, seeds, out):
    """Per-trajectory paired differences of the late-rollout velocity error, by seed."""
    pairs = ((11960, 59800), (59800, 119600), (11960, 119600))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained", sharey=True)
    rng = np.random.default_rng(0)
    for ax, (a, b) in zip(axes, pairs):
        for j, s in enumerate(seeds):
            ea = runs[s][a]["curves"]["rel_l2_velocity"][:, 299:].mean(axis=1)
            eb = runs[s][b]["curves"]["rel_l2_velocity"][:, 299:].mean(axis=1)
            d = np.log10(eb / ea)
            shed = np.asarray([r["shedding_reference"] for r in runs[s][a]["wake"]])
            x = j + rng.uniform(-0.18, 0.18, d.size)
            ax.scatter(x[shed], d[shed], s=16, color=COLOR[b], marker=SEED_MARKER[s], alpha=0.8, linewidths=0)
            ax.scatter(x[~shed], d[~shed], s=16, facecolors="none", edgecolors=COLOR[b], marker=SEED_MARKER[s], alpha=0.9, linewidths=1)
            ax.plot([j - 0.3, j + 0.3], [np.median(d)] * 2, color=INK, lw=2)
            ax.text(j, 1.05, f"{int((d < 0).sum())}/50 lower", ha="center", fontsize=7.5, color=INK)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(len(seeds)), [f"seed {s}" for s in seeds])
        ax.set(title=f"{b:,} vs {a:,} updates", ylim=(-2.1, 1.2))
    axes[0].set_ylabel("log10 ratio of mean velocity error, steps 300-599")
    axes[0].scatter([], [], s=16, color=INK, label="reference shedding trajectory")
    axes[0].scatter([], [], s=16, facecolors="none", edgecolors=INK, label="reference steady trajectory")
    axes[0].plot([], [], color=INK, lw=2, label="median")
    axes[0].legend(loc="lower left")
    finish(fig, out, "budget_paired_trajectories", seeds)


def fig_shedding(analysis, seeds, out):
    ps = analysis["per_seed"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained", sharey=True)
    for ax, key, title in zip(axes, ("shedding_preserved_100_299", "shedding_preserved_300_599"), ("Steps 100-299 (training window)", "Steps 300-599 (extrapolation)")):
        n = ps[str(seeds[0])][str(CUTOFFS[0])]["shedding_reference_count"]
        per_budget(ax, seeds, {s: {c: ps[str(s)][str(c)][key] / n for c in CUTOFFS} for s in seeds}, f"Fraction of {n} reference shedding trajectories", title)
        ax.set_ylim(-0.03, 1)
    seed_legend(axes[0], seeds, loc="upper left")
    axes[1].legend(loc="upper left")
    finish(fig, out, "budget_shedding_preserved", seeds)


def fig_energy(runs, seeds, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
    for c in CUTOFFS:
        for s in seeds:
            cv = runs[s][c]["curves"]
            ratio = np.median(cv["kinetic_energy_pred"] / cv["kinetic_energy_true"], axis=0)
            axes[0].plot(STEPS, ratio, color=COLOR[c], lw=1.4, ls=LINE[c], label=LABEL[c] if s == seeds[0] else None)
            axes[0].plot(STEPS[::100], ratio[::100], color=COLOR[c], marker=SEED_MARKER[s], ls="none", ms=5)
        for j, s in enumerate(seeds):
            cv = runs[s][c]["curves"]
            r = cv["kinetic_energy_pred"][:, 598] / cv["kinetic_energy_true"][:, 598]
            x = CUTOFFS.index(c) + (j - 1) * 0.25
            axes[1].boxplot(r, positions=[x], widths=0.2, showfliers=True, patch_artist=True,
                            boxprops=dict(facecolor=COLOR[c], alpha=0.35, edgecolor=COLOR[c]), medianprops=dict(color=INK),
                            whiskerprops=dict(color=COLOR[c]), capprops=dict(color=COLOR[c]),
                            flierprops=dict(marker=SEED_MARKER[s], markeredgecolor=COLOR[c], markersize=4))
    for ax in axes:
        ax.axhline(1, color=MUTED, lw=1)
        ax.set_yscale("log")
    axes[0].axvspan(300, 599, color=MUTED, alpha=0.07, lw=0)
    axes[0].set(xlabel="Rollout step", ylabel="Predicted / reference kinetic energy", title="Median over test trajectories, per seed", xlim=(1, 599))
    seed_legend(axes[0], seeds, loc="lower left")
    axes[0].legend(loc="upper left")
    axes[1].set_xticks(range(3), [f"{c:,}" for c in CUTOFFS])
    axes[1].set(xlabel="Optimizer updates (boxes: seeds left to right)", ylabel="Predicted / reference kinetic energy", title="Step 599, 50 trajectories per seed")
    finish(fig, out, "budget_kinetic_energy", seeds)


def envelope(run, traj, period):
    i = list(run["wake_series"]["ref_probe_names"]).index(dg.MAIN_PROBE)
    t = run["wake_series"]["ref_probe"][traj, :, i, 1].astype(np.float64)
    p = run["wake_series"]["pred_probe"][traj, :, i, 1].astype(np.float64)
    return dg.phase_tracking(p, t, 1.0 / period)["envelope_ratio"]


def fig_amplitude(runs, seeds, out):
    fig, axes = plt.subplots(1, len(seeds), figsize=(4 * len(seeds), 3.7), layout="constrained", sharey=True)
    for ax, s in zip(np.atleast_1d(axes), seeds):
        for c in CUTOFFS:
            run = runs[s][c]
            env = np.stack([envelope(run, r["trajectory"], r["reference_period"]) for r in run["wake"] if r["shedding_reference"] and not r["nonfinite"]])
            # the demodulation is undefined within one reference period (at most 60 steps) of either end
            env[:, :60], env[:, 539:] = np.nan, np.nan
            with np.errstate(all="ignore"):
                ax.plot(STEPS, np.nanmedian(env, axis=0), color=COLOR[c], lw=2, ls=LINE[c], label=LABEL[c])
                ax.fill_between(STEPS, np.nanpercentile(env, 25, axis=0), np.nanpercentile(env, 75, axis=0), color=COLOR[c], alpha=0.12, lw=0)
        ax.axhline(0.5, color=MUTED, lw=1, ls="--")
        ax.axhline(1, color=MUTED, lw=0.8)
        ax.axvspan(300, 599, color=MUTED, alpha=0.07, lw=0)
        ax.set(title=f"Seed {s}", xlabel="Rollout step (steps 61-539; filter edges excluded)", xlim=(1, 599), yscale="log", ylim=(0.01, 5))
    np.atleast_1d(axes)[0].set_ylabel("In-band amplitude, predicted / reference (3D probe)")
    np.atleast_1d(axes)[0].legend(loc="lower left")
    finish(fig, out, "budget_shedding_amplitude", seeds)


def representative(run):
    rows = [r for r in run["wake"] if r["shedding_reference"] and not r["nonfinite"]]
    picks = {}
    for label, keep in (("preserved", True), ("lost", False)):
        group = [r for r in rows if (r.get("shedding_preserved_extrapolation", 0) > 0) == keep]
        if group:
            med = np.median([r["E_u_mean_extrapolation"] for r in group])
            picks[label] = min(group, key=lambda r: (abs(r["E_u_mean_extrapolation"] - med), r["trajectory"]))
    return picks


def fig_representative(runs, seeds, out):
    fig, axes = plt.subplots(len(seeds), 2, figsize=(11, 2.4 * len(seeds) + 0.6), layout="constrained", sharex=True, squeeze=False)
    selection = {}
    for row, s in enumerate(seeds):
        run = runs[s][119600]
        picks = representative(run)
        i = list(run["wake_series"]["ref_probe_names"]).index(dg.MAIN_PROBE)
        for col, label in enumerate(("preserved", "lost")):
            ax = axes[row, col]
            if label not in picks:
                ax.set_visible(False)
                continue
            r = picks[label]
            traj = r["trajectory"]
            selection[f"seed{s}_{label}"] = {"trajectory": traj, "E_u_mean_300_599": r["E_u_mean_extrapolation"]}
            ref = run["wake_series"]["ref_probe"][traj, :, i, 1]
            ax.plot(STEPS, ref, color=MUTED, lw=1.2, label="reference simulation")
            for c in (11960, 119600):
                ax.plot(STEPS, runs[s][c]["wake_series"]["pred_probe"][traj, :, i, 1], color=COLOR[c], lw=1.2, ls=LINE[c], label=f"MeshGraphNet, {LABEL[c]}")
            ax.axvline(300, color=MUTED, lw=0.8, ls="--")
            ax.set_title(f"Seed {s}, test trajectory {traj}: shedding {label} at 119,600 updates", fontsize=9)
            ax.set_ylabel("v at 3D probe")
    for ax in axes[-1]:
        ax.set_xlabel("Rollout step")
    axes[0, 0].legend(loc="lower left", fontsize=7)
    finish(fig, out, "budget_representative_wakes", seeds)
    return selection


def fig_cost(analysis, runs, seeds, out):
    ps = analysis["per_seed"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    for ax, key, ylabel in zip(axes, ("one_step_velocity_increment", "velocity_mean_300_599"),
                               ("One-step velocity-increment error", "Mean velocity error, steps 300-599")):
        for s in seeds:
            x = [runs[s][c]["train"]["train_seconds"] / 3600 for c in CUTOFFS]
            y = [ps[str(s)][str(c)][key] for c in CUTOFFS]
            ax.plot(x, y, color=MUTED, lw=0.8)
            for xi, yi, c in zip(x, y, CUTOFFS):
                ax.plot(xi, yi, marker=SEED_MARKER[s], color=COLOR[c], ms=7, ls="none", mec="#fcfcfb", mew=1.2)
        ax.set(xlabel="Cumulative T4 training time (hours)", ylabel=ylabel, yscale="log")
    for c in CUTOFFS:
        axes[0].plot([], [], color=COLOR[c], marker="o", ls="none", label=LABEL[c])
    axes[0].legend(loc="upper right")
    seed_legend(axes[1], seeds)
    axes[0].set_title("Accuracy against training cost")
    finish(fig, out, "budget_cost", seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, default=ROOT / "results" / "training_budget")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    runs = load(args.study)
    seeds = sorted(runs)
    analysis = json.loads((args.study / "budget_analysis.json").read_text())
    if analysis["integrity"]["seeds"] != seeds:
        raise ValueError("budget_analysis.json is out of date; run scripts/budget_analysis.py first")
    fig_losses(runs, seeds, args.out)
    fig_one_step(analysis, seeds, args.out)
    fig_late_rollout(analysis, seeds, args.out)
    fig_rollout_curves(runs, seeds, args.out)
    fig_paired(runs, seeds, args.out)
    fig_shedding(analysis, seeds, args.out)
    fig_energy(runs, seeds, args.out)
    fig_amplitude(runs, seeds, args.out)
    selection = fig_representative(runs, seeds, args.out)
    fig_cost(analysis, runs, seeds, args.out)
    (args.study / "representative_trajectories.json").write_text(json.dumps(
        {"rule": "per seed at 119,600 updates: shedding-reference trajectory, preserved or lost over steps 300-599, "
                 "with mean velocity error over steps 300-599 closest to its group median (ties: lower index)",
         "selection": selection}, indent=2) + "\n")
    print(f"figures for seeds {seeds} written to {args.out}")


if __name__ == "__main__":
    main()
