"""Roll out training-budget checkpoints on the validation trajectories, for checkpoint selection.

    python scripts/validation_rollout.py --threads 3
    python scripts/validation_rollout.py --verify-test 3   # also reproduce stored test curves

No training. Every saved budget snapshot (``runs/training_budget/steps_*/mp10_seed*``) is rolled
out on the CPU for 599 steps on the 10 validation trajectories of the matched-data manifest,
with the same model loading, rollout, metric and wake-diagnostic code as
``scripts/training_budget.py``. The validation trajectories were never used for gradient
updates; during training they supplied only the one-step validation loss. Their rollouts give
a selection signal that does not touch the test set.

The validation file must hold the 10 records whose SHA-256 is recorded in the snapshot's
``training_provenance.json``. Validation trajectories hold 600 time levels; training and the
one-step validation loss used the first 300. Steps 300 to 599 therefore extrapolate in time,
as for the test rollouts.

``--verify-test N`` additionally rolls out the first N test trajectories (from the local test
file, whose first records are those of the 50-record evaluation file) and reports the largest
difference to the stored CUDA ``rollout_curves.npz``. It is an independent recomputation of the
principal test metrics on a second backend.

Output: ``results/training_budget/validation_rollout/<cutoff>_<run>.json`` (scalars per
trajectory and summary) and ``.npz`` (per-step curves and wake series). Existing outputs are
reused after their checkpoint hash is checked.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from _bootstrap import ROOT
from long_horizon import wake_series
from long_horizon_analysis import curve_metrics, probe_metrics, shedding_trajectories, to_json
from mgn_vortex import diagnostics
from mgn_vortex.config import load_config
from mgn_vortex.data import data_dir, working_directory
from mgn_vortex.engine import load_trained_model
from mgn_vortex.evaluation import CURVES, trajectory_metrics
from mgn_vortex.rollout import rollout
from physicsnemo.datapipes.gnn.vortex_shedding_dataset import VortexSheddingDataset

CHECKED = ("rel_l2_velocity", "rel_l2_pressure", "rel_l2_vorticity", "kinetic_energy_pred", "persistence_rel_l2_velocity")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dataset_for(cfg, split: str, samples: int, run_dir: Path):
    """Upstream dataset of a non-training split with all 600 time levels, normalised by the run's statistics."""
    with working_directory(run_dir):
        return VortexSheddingDataset(name=f"vortex_shedding_{split}", data_dir=str(data_dir(cfg)), split=split,
                                     num_samples=samples, num_steps=cfg.num_test_time_steps)


def roll(model, dataset, trajectories, max_lag):
    curves = {name: [] for name in CURVES}
    wakes, geometries = [], []
    for traj in trajectories:
        result = rollout(model, dataset, traj, torch.device("cpu"), autoregressive=True)
        series = trajectory_metrics(result, max_lag)
        for name in CURVES:
            curves[name].append(series[name])
        codes = dataset[traj * (dataset.num_steps - 1)][0].x[:, 2:6].argmax(dim=1).numpy()
        geometry = diagnostics.wake_geometry(result["mesh_pos"], wall=codes == 3, interior=codes == 0)
        geometries.append(geometry)
        wakes.append(wake_series(result, geometry))
    return {name: np.stack(v) for name, v in curves.items()}, wakes, geometries


def summarise(curves, wakes, geometries, n):
    pred, ref = (
        {key.removeprefix(prefix): np.stack([row[key] for row in wakes]) for key in wakes[0] if key.startswith(prefix)}
        for prefix in ("pred_", "true_")
    )
    ref["probe_names"] = np.asarray(list(diagnostics.PROBES))
    ref["line_nodes"] = np.stack([g["line_nodes"] for g in geometries])
    shedding = set(shedding_trajectories(ref))
    rows = []
    for traj in range(n):
        row = curve_metrics(curves, traj)
        row.update(trajectory=traj, shedding_reference=traj in shedding)
        if not row["nonfinite"]:
            row.update(probe_metrics(pred, ref, traj, traj in shedding))
            row.pop("_sliding", None)
        rows.append(row)
    shed = [r for r in rows if r["shedding_reference"]]
    summary = {
        "trajectories": n,
        "shedding_reference_count": len(shed),
        "shedding_reference_trajectories": sorted(shedding),
        "velocity_mean_steps_300_599": float(np.mean([r["E_u_mean_extrapolation"] for r in rows])),
        "velocity_mean_steps_100_299": float(np.mean([r["E_u_mean_late_train"] for r in rows])),
        "velocity_step_599": float(np.mean([r["E_u_h599"] for r in rows])),
        "persistence_step_599": float(curves["persistence_rel_l2_velocity"][:, 598].mean()),
        "rollout_velocity_step_1": float(np.mean([r["E_u_h1"] for r in rows])),
        "energy_ratio_step_599": float(np.mean([r["KE_ratio_h599"] for r in rows])),
        "shedding_preserved_late_train": int(sum(r.get("shedding_preserved_late_train", 0) for r in shed)),
        "shedding_preserved_extrapolation": int(sum(r.get("shedding_preserved_extrapolation", 0) for r in shed)),
        "nonfinite_trajectories": int(sum(r["nonfinite"] for r in rows)),
    }
    return summary, rows, pred, ref


def process(cfg, snapshot: Path, out_dir: Path, verify_test: int) -> None:
    cutoff, run = snapshot.parent.name, snapshot.name
    target = out_dir / f"{cutoff}_{run}.json"
    checksum = sha256(snapshot / "budget_weights.pt")
    if target.exists():
        if json.loads(target.read_text())["checkpoint_sha256"] != checksum:
            raise ValueError(f"{target}: checkpoint hash differs")
        print(f"{target.name}: exists, skipped", flush=True)
        return
    provenance = json.loads((snapshot / "training_provenance.json").read_text())
    valid_file = data_dir(cfg) / "valid.tfrecord"
    expected = provenance["dataset"]["splits"]["valid"]["file_sha256"]
    if sha256(valid_file) != expected:
        raise ValueError(f"{valid_file} differs from the training manifest ({expected})")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as scratch:  # the dataset class reads its statistics from the working directory
        run_dir = Path(scratch)
        for name in ("edge_stats.json", "node_stats.json", "budget_weights.pt"):
            shutil.copyfile(snapshot / name, run_dir / name)
        model = load_trained_model(cfg, cfg.processor_size, run_dir, torch.device("cpu"))
        n = cfg.validation.num_samples
        curves, wakes, geometries = roll(model, dataset_for(cfg, "valid", n, run_dir), range(n), cfg.rollout.max_lag)
        agreement = None
        if verify_test:
            test_curves, _, _ = roll(model, dataset_for(cfg, "test", verify_test, run_dir), range(verify_test), cfg.rollout.max_lag)
            with np.load(snapshot / "evaluation" / "rollout_curves.npz") as stored:
                agreement = {}
                for name in CHECKED:
                    diff = np.abs(test_curves[name] - stored[name][:verify_test].astype(np.float64))
                    if name.startswith("kinetic"):
                        diff = diff / np.abs(stored[name][:verify_test].astype(np.float64))
                    agreement[name] = float(np.nanmax(diff))
    summary, rows, pred, ref = summarise(curves, wakes, geometries, n)
    record = {
        "cutoff": int(cutoff.split("_")[1]), "run": run, "checkpoint_sha256": checksum,
        "valid_file_sha256": expected, "device": "cpu", "torch_threads": torch.get_num_threads(),
        "seconds": time.perf_counter() - started, "summary": summary, "per_trajectory": rows,
        "test_reproduction": None if agreement is None else {
            "trajectories": verify_test, "max_abs_difference_to_stored_cuda_curves": agreement},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{cutoff}_{run}.npz", **curves,
                        **{f"pred_{k}": v for k, v in pred.items()}, **{f"ref_{k}": v for k, v in ref.items()})
    target.write_text(json.dumps(to_json(record), indent=2) + "\n")
    print(f"{target.name}: {record['seconds']:.0f} s, {summary}, test agreement {agreement}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, default=ROOT / "runs" / "training_budget")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "training_budget" / "validation_rollout")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--verify-test", type=int, default=0, help="also reproduce the first N stored test curves")
    parser.add_argument("snapshots", nargs="*", help="e.g. steps_119600/mp10_seed1; default: all")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config("training_budget", ["device=cpu"])
    snapshots = [args.study / s for s in args.snapshots] or sorted(args.study.glob("steps_*/mp10_seed*"))
    for snapshot in snapshots:
        if (snapshot / "budget_weights.pt").is_file():
            process(cfg, snapshot, args.out, args.verify_test)


if __name__ == "__main__":
    main()
