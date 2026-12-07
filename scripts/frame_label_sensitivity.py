"""Sensitivity of the model comparison to test labels that fill the frame.

  python scripts/frame_label_sensitivity.py

The label-quality check of the system (requirement F11, selftrain.system, max_mask_frac = 0.95)
rejects reference masks that cover more than 95 % of the image, because such labels mark the
photograph rather than the wound. The frozen test split of data/seg was built before that rule and
contains ulcer photographs whose reference mask exceeds this share. This script lists them and
recomputes the pre-registered paired comparison (U-Net minus YOLOv8-seg, mean Dice over the test
photographs with an ulcer, paired percentile bootstrap B = 2000, seed 0, as in compare_models.py)
without them, and without them and the residual copy of results/leakage_sensitivity.json, for the
three comparison seeds (results/comparison, _seed1, _seed2).
Output: results/frame_label_sensitivity.json
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402

from selftrain.metrics import paired_bootstrap  # noqa: E402

MAX_MASK_FRAC = 0.95  # F11 rule of the system
TRUE_COPY = "roboflow_fid__Stage2_4_PNG"  # residual copy, see scripts/leakage_sensitivity.py


def load(run: str, model: str) -> dict:
    return {r["name"]: r for r in csv.DictReader(open(REPO / f"results/{run}/{model}_test_per_image.csv"))}


def comparison(run: str) -> dict:
    U, Y = load(run, "unet"), load(run, "yoloseg")
    pos_all = [n for n in U if U[n]["gt_positive"] == "True"]
    frame = sorted(n for n in pos_all if float(U[n]["gt_area"]) > MAX_MASK_FRAC)
    out = {"frame_filling": [{"name": n, "gt_area": round(float(U[n]["gt_area"]), 4),
                              "unet_dice": round(float(U[n]["dice"]), 4),
                              "yolo_dice": round(float(Y[n]["dice"]), 4)} for n in frame]}
    for tag, excl in (("all", set()), ("without_frame_filling", set(frame)),
                      ("without_frame_filling_and_copy", set(frame) | {n for n in pos_all if n.startswith(TRUE_COPY)})):
        pos = [n for n in pos_all if n not in excl]
        du = np.array([float(U[n]["dice"]) for n in pos]); dy = np.array([float(Y[n]["dice"]) for n in pos])
        pb = paired_bootstrap(du, dy, b=2000, seed=0)
        out[tag] = {"n_pos": len(pos), "unet_dice": float(du.mean()), "yolo_dice": float(dy.mean()),
                    "mean_diff": float(pb["mean_diff"]), "ci95": [float(x) for x in pb["ci95"]],
                    "p_value": float(pb["p_value"])}
    return out


def main() -> None:
    res = {"rule": f"reference mask covers more than {MAX_MASK_FRAC:.0%} of the image (F11)"}
    for seed, run in enumerate(("comparison", "comparison_seed1", "comparison_seed2")):
        res[f"comparison_seed{seed}"] = comparison(run)
    (REPO / "results/frame_label_sensitivity.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
