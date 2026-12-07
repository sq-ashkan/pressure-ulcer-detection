"""Qualitative comparison figure: photographs with the reference outline (white) and the
predicted ulcer regions of U-Net (top row) and YOLOv8-seg (bottom row), colour = stage,
exactly as evaluated (operating threshold, then removal of specks, as selftrain.evaluate).
Columns: best, median and worst ulcer photograph of the frozen test split by U-Net Dice,
and a false positive (ulcer-free photograph with the largest U-Net predicted area).

Only photographs that may be reproduced are shown: images of the five Roboflow sources
published under CC BY 4.0 (CC_BY_SOURCES; not neg_azh, neg_fuseg or PIID, which state no
licence), minus every image named in results/provenance_check.json (OCR found a copyright
mark or stock/clinic watermark) and stock-photo file names. Ulcer photographs whose
reference mask covers more than 95 % of the image are excluded as well (frame-filling
labels, rejected by the label check F11 of the system).

Selection on the eligible test photographs, ulcer photographs sorted by ascending U-Net
Dice (ties keep the file order of the per-image CSV, i.e. alphabetical):
    best    highest Dice
    median  position n // 2 (0-based) of the n sorted photographs (for even n the upper
            of the two middle photographs)
    worst   lowest Dice
    false positive  ulcer-free photograph with the largest U-Net predicted area > 0; the
            validation split is used when no such test photograph can be shown.
A selected photograph that shows a copyright or website notice missed by the OCR check
(VISIBLE_NOTICE, found by inspecting the candidates at full resolution) is not shown; the
next photograph of the same ranking takes its place.

The figure is drawn at its printed width (\\textwidth, 5.9 in), so the font sizes are the
printed sizes.

Command line (CPU, deterministic):
    .venv/bin/python scripts/make_qualitative.py
Outputs:
    docs/thesis/figures/qualitative_examples.pdf
    docs/thesis/generated/qualitative_cases.txt   case, image name, source, split, Dice of both models
"""
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

os.environ.setdefault("SELFTRAIN_DEVICE", "cpu")   # deterministic predictions (no MPS)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from selftrain.metrics import remove_specks  # noqa: E402
from selftrain.unet import UNetPredictor  # noqa: E402
from selftrain.yoloseg import YOLOPredictor  # noqa: E402

CC_BY_SOURCES = ("roboflow_maskrcnn", "roboflow_woundcare", "roboflow_fid", "roboflow_mobile", "rf_petchs_seg")
STOCK = ("istock", "shutterstock", "gettyimages", "adobestock", "dreamstime", "123rf", "alamy", "depositphotos")
MAX_MASK_FRAC = 0.95   # label check F11 of the system (selftrain.system, max_mask_frac)
# Notices the OCR check missed, found by inspecting the selected candidates at full resolution.
VISIBLE_NOTICE = {
    "roboflow_maskrcnn__Chronic-ulcer-403-_jpg.rf.ea09b05abcb136158b2379f2ffb39c23__41da6a":
        "website watermark 'www.utlitslaekning.is', bottom right",
    "roboflow_mobile__orthopaedic-wound-2-1_jpg.rf.ea87a7e392d43f0d10d51763fbac795e__24ca8d":
        "'Copyright Medetec (http://www...' notice, mirrored, top edge",
    "roboflow_mobile__foot-ulcer1-2_jpg.rf.69d5bd6aba2145d076a17c1619e4af3b__4c1964":
        "'Copyright Medetec (http://www...' notice, mirrored, left edge",
}
STAGE_RGB = {1: (86, 180, 233), 2: (0, 158, 115), 3: (230, 159, 0), 4: (213, 94, 0)}
MODELS = (("unet", "U-Net"), ("yoloseg", "YOLOv8-seg"))
W = 5.9                                   # printed width: \textwidth
plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})


def overlay(img, sem, gt):
    """Stage colours blended into the photograph; reference outline white with a dark edge."""
    out = img.copy().astype(np.float32)
    for s, c in STAGE_RGB.items():
        m = sem == s
        out[m] = 0.55 * out[m] + 0.45 * np.array(c[::-1], np.float32)
    out = out.astype(np.uint8)
    cs, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    t = max(2, round(img.shape[0] / 160))
    cv2.drawContours(out, cs, -1, (0, 0, 0), t + 3)
    cv2.drawContours(out, cs, -1, (255, 255, 255), t)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def provenance_flagged():
    """Image names (without extension) mentioned anywhere in results/provenance_check.json."""
    names = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str) and Path(x).suffix.lower() in (".jpg", ".jpeg", ".png"):
            names.add(Path(x).stem)
    walk(json.load(open(ROOT / "results/provenance_check.json")))
    return names


def source(name):
    return name.split("__", 1)[0]


def eligible(split, flagged):
    """Reproducible photographs of one split with the per-image results of both models."""
    res = {m: list(csv.DictReader(open(ROOT / f"results/comparison/{m}_{split}_per_image.csv"))) for m, _ in MODELS}
    yolo = {r["name"]: r for r in res["yoloseg"]}
    rows = []
    for r in res["unet"]:
        if any(k in r["name"].lower() for k in STOCK) or source(r["name"]) not in CC_BY_SOURCES or r["name"] in flagged:
            continue
        rows.append({"name": r["name"], "split": split, "positive": r["gt_positive"] == "True",
                     "gt_area": float(r["gt_area"]), "dice": {"unet": float(r["dice"]), "yoloseg": float(yolo[r["name"]]["dice"])},
                     "area": {"unet": float(r["pred_area"]), "yoloseg": float(yolo[r["name"]]["pred_area"])}})
    return rows


def first_shown(ranking, skipped):
    """First photograph of the ranking without a visible notice; the skipped ones are recorded."""
    for r in ranking:
        if r["name"] not in VISIBLE_NOTICE:
            return r
        skipped.append(r["name"])
    return None


def select(flagged):
    test, skipped = eligible("test", flagged), []
    pos = sorted([r for r in test if r["positive"] and r["gt_area"] <= MAX_MASK_FRAC], key=lambda r: r["dice"]["unet"])
    n, mid = len(pos), len(pos) // 2
    near_mid = sorted(range(n), key=lambda i: (abs(i - mid), -i))      # mid, mid + 1, mid - 1, ...
    cases = [("best", first_shown(pos[::-1], skipped)), ("median", first_shown([pos[i] for i in near_mid], skipped)),
             ("worst", first_shown(pos, skipped))]
    fp = None
    for split in ("test", "val"):
        neg = [r for r in (test if split == "test" else eligible(split, flagged)) if not r["positive"]]
        fp = first_shown(sorted([r for r in neg if r["area"]["unet"] > 0], key=lambda r: -r["area"]["unet"]), skipped)
        if fp:
            break
    cases.append(("false positive", fp))
    every = sorted(float(r["dice"]) for r in csv.DictReader(open(ROOT / "results/comparison/unet_test_per_image.csv"))
                   if r["gt_positive"] == "True")
    med = cases[1][1]["dice"]["unet"]
    info = {"n_eligible_ulcer": n, "median_position": pos.index(cases[1][1]),
            "frame_filling_excluded": sum(1 for r in test if r["positive"] and r["gt_area"] > MAX_MASK_FRAC),
            "n_all_ulcer": len(every), "median_all": float(np.median(every)),
            "rank_all": sum(1 for d in every if d < med), "skipped": skipped}
    return cases, info


def binary_dice(sem, gt):
    p, g = sem > 0, gt > 0
    return 1.0 if p.sum() + g.sum() == 0 else 2.0 * (p & g).sum() / (p.sum() + g.sum())


def label_corner(busy, fw=0.5, fh=0.14):
    """Corner for the in-image label that hides the fewest predicted or reference pixels
    (order of preference on ties: bottom left, bottom right, top left, top right)."""
    h, w = busy.shape
    rows = {"bottom": slice(h - int(fh * h), h), "top": slice(0, int(fh * h))}
    cols = {"left": slice(0, int(fw * w)), "right": slice(w - int(fw * w), w)}
    corners = [(v, u) for v in ("bottom", "top") for u in ("left", "right")]
    v, u = min(corners, key=lambda c: busy[rows[c[0]], cols[c[1]]].mean())
    return (0.03 if u == "left" else 0.97, 0.03 if v == "bottom" else 0.97, u, v)


def main():
    flagged = provenance_flagged()
    cases, info = select(flagged)
    thr = {m: json.load(open(ROOT / f"results/comparison/{m}_evaluation.json"))["threshold"] for m, _ in MODELS}
    preds = {"unet": UNetPredictor(ROOT / "runs/compare/unet/best.pt"),
             "yoloseg": YOLOPredictor(ROOT / "runs/compare/yoloseg/weights/selected.pt")}

    # layout in inches: row labels | 4 square images; column headers on top, legend below
    lab, gap, top, bot = 0.2, 0.05, 0.2, 0.24
    s = (W - lab - 3 * gap - 0.02) / 4
    h = top + 2 * s + gap + bot
    fig = plt.figure(figsize=(W, h))
    for j, (title, r) in enumerate(cases):
        head = title if r["split"] == "test" else f"{title} ({r['split']}.)"     # e.g. "false positive (val.)"
        fig.text((lab + j * (s + gap) + s / 2) / W, (h - top / 2) / h, head, ha="center", va="center", fontsize=9)
        img = cv2.imread(str(ROOT / "data/seg/images" / r["split"] / f"{r['name']}.jpg"))
        gt = cv2.imread(str(ROOT / "data/seg/masks" / r["split"] / f"{r['name']}.png"), 0)
        sems = {}
        for m, _ in MODELS:    # the prediction as evaluated (selftrain.evaluate): threshold, then speck removal
            sem = preds[m].to_semantic(preds[m].infer(img), thr[m])
            sems[m] = np.where(remove_specks(sem > 0), sem, 0).astype(np.uint8)
        x, y, ha, va = label_corner((gt > 0) | (sems["unet"] > 0) | (sems["yoloseg"] > 0))   # same corner in both rows
        for i, (m, label) in enumerate(MODELS):
            sem = sems[m]
            d, a = binary_dice(sem, gt), float((sem > 0).mean())
            if abs(d - r["dice"][m]) > 1e-3 or abs(a - r["area"][m]) > 1e-3:
                print(f"warning: {title}/{m}: Dice {d:.4f}, area {a:.4f} here; "
                      f"{r['dice'][m]:.4f}, {r['area'][m]:.4f} in the per-image CSV")
            r.setdefault("stages", {})[m] = sorted(int(k) for k in np.unique(sem) if k > 0)
            ax = fig.add_axes([(lab + j * (s + gap)) / W, (bot + (1 - i) * (s + gap)) / h, s / W, s / h])
            ax.imshow(overlay(img, sem, gt), interpolation="antialiased")
            ax.set_axis_off()
            note = f"Dice {r['dice'][m]:.3f}" if r["positive"] else f"{100 * r['area'][m]:.1f} % of image"
            ax.text(x, y, note, transform=ax.transAxes, fontsize=7.5, color="white", ha=ha, va=va,
                    bbox={"boxstyle": "square,pad=0.25", "fc": "black", "ec": "none", "alpha": 0.6})
            if j == 0:
                fig.text(lab / 2 / W, (bot + (1 - i) * (s + gap) + s / 2) / h, label, rotation=90,
                         ha="center", va="center", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(c) / 255) for c in STAGE_RGB.values()]
    handles.append(Line2D([0], [0], color="white", lw=1.6, path_effects=[pe.withStroke(linewidth=3.2, foreground="black")]))
    fig.legend(handles, [f"stage {k}" for k in STAGE_RGB] + ["reference outline"], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False, fontsize=8, handlelength=1.6,
               columnspacing=1.6, borderaxespad=0.1)
    fig.savefig(ROOT / "docs/thesis/figures/qualitative_examples.pdf", dpi=450)

    lines = []
    for t, r in cases:
        sizes = cv2.imread(str(ROOT / "data/seg/images" / r["split"] / f"{r['name']}.jpg")).shape[:2]
        lines.append(f"{t}: {r['name']} (source {source(r['name'])}, {r['split']} split, CC BY 4.0, {sizes[1]} x {sizes[0]} px; "
                     f"U-Net Dice {r['dice']['unet']:.3f}, YOLOv8-seg Dice {r['dice']['yoloseg']:.3f}; "
                     f"reference area {r['gt_area']:.4f}, predicted area U-Net {r['area']['unet']:.4f}, "
                     f"YOLOv8-seg {r['area']['yoloseg']:.4f} of the image; predicted stages U-Net {r['stages']['unet']}, "
                     f"YOLOv8-seg {r['stages']['yoloseg']})")
    lines.append(f"median rule: position {info['median_position']} (0-based) of {info['n_eligible_ulcer']} eligible test ulcer "
                 f"photographs sorted by U-Net Dice ({info['frame_filling_excluded']} frame-filling labels excluded); "
                 f"{info['rank_all']} of all {info['n_all_ulcer']} test ulcer photographs have a lower U-Net Dice, "
                 f"whose median is {info['median_all']:.4f}")
    for name in info["skipped"]:
        lines.append(f"not shown, visible notice: {name} ({VISIBLE_NOTICE[name]})")
    (ROOT / "docs/thesis/generated/qualitative_cases.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"ok: {len(flagged)} provenance-flagged names excluded; figure {W:.2f} x {h:.2f} in")


if __name__ == "__main__":
    main()
