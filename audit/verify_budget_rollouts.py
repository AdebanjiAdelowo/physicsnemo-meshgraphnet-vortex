"""Compare a fresh CPU rerun of the training-budget validation rollouts with the tracked outputs.

    python scripts/validation_rollout.py --verify-test 2 --out <fresh dir>
    python audit/verify_budget_rollouts.py <fresh dir> [--write results/training_budget/verification/summary.json]

For every checkpoint the rerun must use the same checkpoint hash as the tracked file. The script
reports (1) the largest difference between the rerun and the tracked validation curves and
summary scalars, and (2) the agreement of the rerun's test trajectories with the stored CUDA
test curves. No training is involved.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRACKED = ROOT / "results" / "training_budget" / "validation_rollout"
CURVES = ("rel_l2_velocity", "rel_l2_pressure", "rel_l2_vorticity", "kinetic_energy_pred", "persistence_rel_l2_velocity")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fresh", type=Path)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    rows, worst_curve, worst_cuda = [], 0.0, 0.0
    for tracked in sorted(TRACKED.glob("*.json")):
        fresh = args.fresh / tracked.name
        if not fresh.exists():
            raise SystemExit(f"missing rerun for {tracked.name}")
        a, b = json.loads(tracked.read_text()), json.loads(fresh.read_text())
        if a["checkpoint_sha256"] != b["checkpoint_sha256"]:
            raise SystemExit(f"{tracked.name}: checkpoint hash differs")
        with np.load(tracked.with_suffix(".npz")) as za, np.load(fresh.with_suffix(".npz")) as zb:
            curve = max(float(np.nanmax(np.abs(za[k] - zb[k]) / np.maximum(np.abs(za[k]), 1e-12))) for k in CURVES)
        scalars = {k: abs(a["summary"][k] - b["summary"][k]) for k in a["summary"]
                   if isinstance(a["summary"][k], (int, float)) and not isinstance(a["summary"][k], bool)}
        same_counts = all(a["summary"][k] == b["summary"][k] for k in a["summary"] if "shedding" in k or "nonfinite" in k)
        cuda = max(b["test_reproduction"]["max_abs_difference_to_stored_cuda_curves"].values())
        worst_curve, worst_cuda = max(worst_curve, curve), max(worst_cuda, cuda)
        rows.append({"checkpoint": tracked.stem, "sha256": a["checkpoint_sha256"],
                     "max_rel_curve_difference_to_tracked": curve,
                     "max_abs_summary_difference_to_tracked": max(scalars.values()),
                     "shedding_and_nonfinite_counts_identical": same_counts,
                     "max_difference_to_stored_cuda_test_curves": cuda,
                     "rerun_seconds": b["seconds"]})
        print(f"{tracked.stem}: curves {curve:.1e}, counts identical {same_counts}, CUDA test agreement {cuda:.1e}")
    summary = {"checkpoints": len(rows), "max_rel_curve_difference_to_tracked": worst_curve,
               "max_difference_to_stored_cuda_test_curves": worst_cuda,
               "all_counts_identical": all(r["shedding_and_nonfinite_counts_identical"] for r in rows), "rows": rows}
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))
    if args.write:
        args.write.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
