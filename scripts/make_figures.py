"""Thesis figures (vector PDF) and LaTeX number macros, generated from results/.

Every number printed in the thesis comes from a macro written here, so text and
results cannot drift apart (thesis rule: no hand-copied numbers).

  python scripts/make_figures.py      -> docs/thesis/figures/*.pdf, docs/thesis/generated/*.tex

dataset_distribution.pdf is drawn from data/seg/manifest.csv (post-audit dataset) and the
YOLO labels data/seg/labels/<split>/<name>.txt (class c = stage c + 1).
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "thesis" / "figures"
GEN = ROOT / "docs" / "thesis" / "generated"
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
LABEL = {"unet": "U-Net", "yoloseg": "YOLOv8-seg"}
COL = {"unet": OKABE[0], "yoloseg": OKABE[1]}
# Every figure is drawn at the width it is printed at (the \includegraphics width in
# docs/thesis/chapters) and saved at exactly that size, so the sizes below are the printed
# font sizes: nothing under 7 pt, axis labels and titles 8.5 to 9 pt.
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "standard", "figure.dpi": 150,
    "figure.constrained_layout.use": True,
})
W = 5.9   # text width in inches (A4, 3 cm + 2.5 cm margins, 0.5 cm binding offset)

macros: dict[str, str] = {}


def mac(name, value, fmt="{:.3f}"):
    macros[name] = fmt.format(value) if isinstance(value, (float, np.floating)) else str(value)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def per_image(model, split):
    p = RES / "comparison" / f"{model}_{split}_per_image.csv"
    return list(csv.DictReader(open(p))) if p.exists() else []


def fig_dice_distribution():
    fig, ax = plt.subplots(figsize=(W * 0.44, 1.6))     # printed at 0.44 \textwidth, beside training_curves
    data = []
    for i, m in enumerate(("unet", "yoloseg")):
        d = [float(r["dice"]) for r in per_image(m, "test") if r["gt_positive"] == "True"]
        data.append(d)
        x = np.random.default_rng(i).normal(i + 1, 0.06, len(d))
        ax.scatter(x, d, s=5, color=COL[m], alpha=0.45, linewidths=0)
    bp = ax.boxplot(data, widths=0.35, showfliers=False, medianprops={"color": "black"})
    ax.set_xticks([1, 2], [LABEL["unet"], LABEL["yoloseg"]])
    ax.set_ylabel("Dice per photograph")
    ax.set_ylim(-0.02, 1.02)
    save(fig, "comparison_dice_distribution")


def fig_stage_dice(summary):
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.4))
    stages = ["stage1", "stage2", "stage3", "stage4"]
    for i, m in enumerate(("unet", "yoloseg")):
        v = [summary[m]["test"]["stage_dice"][s] for s in stages]
        ax.bar(np.arange(4) + (i - 0.5) * 0.36, v, 0.36, color=COL[m], label=LABEL[m])
    ax.set_xticks(range(4), ["Stage 1", "Stage 2", "Stage 3", "Stage 4"])
    ax.set_ylabel("pooled Dice (test)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    save(fig, "comparison_stage_dice")


def fig_false_positives(evals):
    order = [("BG", "background"), ("N", "healthy skin"), ("D", "diabetic"), ("V", "venous"), ("S", "surgical")]
    fig, ax = plt.subplots(figsize=(W * 0.7, 1.85))     # printed at 0.7 \textwidth
    for i, m in enumerate(("unet", "yoloseg")):
        e = evals[m]["extra_negatives"]
        v = [e[k]["false_positive_rate"] for k, _ in order]
        lo = [e[k]["false_positive_rate"] - e[k]["ci95"][0] for k, _ in order]
        hi = [e[k]["ci95"][1] - e[k]["false_positive_rate"] for k, _ in order]
        ax.bar(np.arange(len(order)) + (i - 0.5) * 0.36, v, 0.36, yerr=[lo, hi], capsize=2,
               color=COL[m], label=LABEL[m], error_kw={"elinewidth": 0.8})
    ax.set_xticks(range(len(order)), [f"{t}\n(n = {evals['unet']['extra_negatives'][k]['n']})" for k, t in order])
    ax.set_ylabel("false-positive rate")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    save(fig, "comparison_false_positives_by_wound_type")


def fig_threshold_curves(evals):
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.3))
    for m in ("unet", "yoloseg"):
        t = evals[m]["val_threshold_table"]
        xs = sorted(float(k) for k in t)
        ax.plot(xs, [t[str(x)] if str(x) in t else t[f"{x}"] for x in xs], color=COL[m], label=LABEL[m])
        ax.axvline(evals[m]["threshold"], color=COL[m], ls=":", lw=0.9)
    ax.set_xlabel("operating threshold")
    ax.set_ylabel("mean per-image Dice (val)")
    ax.legend(frameon=False)
    save(fig, "threshold_selection_val")


def fig_training_curves():
    from matplotlib.ticker import MultipleLocator
    # printed at 0.52 \textwidth beside comparison_dice_distribution; shared y axis
    fig, axes = plt.subplots(1, 2, figsize=(W * 0.52, 1.6), sharey=True)
    h = list(csv.DictReader(open(ROOT / "runs" / "compare" / "unet" / "history.csv")))
    axes[0].plot([int(r["epoch"]) for r in h], [float(r["val_dice"]) for r in h], color=COL["unet"], lw=1)
    axes[0].set_ylabel("validation Dice"); axes[0].set_title("U-Net")
    sel = json.load(open(ROOT / "runs" / "compare" / "yoloseg" / "selection.json"))
    pts = sorted((int(k[5:-3]), v) for k, v in sel["scores"].items())
    axes[1].plot([p[0] + 1 for p in pts], [p[1] for p in pts], color=COL["yoloseg"], lw=1)
    axes[1].set_title("YOLOv8-seg")
    for a, note in zip(axes, ("thr. 0.5", "conf. 0.25")):    # operating point of the binary Dice
        a.set_xlabel("epoch"); a.set_ylim(0, 1)
        a.xaxis.set_major_locator(MultipleLocator(20))
        a.text(0.96, 0.04, note, transform=a.transAxes, ha="right", va="bottom", fontsize=7.5)
    save(fig, "training_curves")


def dataset_macros():
    st = json.load(open(RES / "seg_dataset_stats.json"))
    mac("dsPhotographs", st["photographs"], "{}")
    mac("dsMerges", st["perceptual_merges"], "{}")
    for sp in ("train", "val", "test"):
        mac(f"dsPhotos{sp.capitalize()}", st["photographs_per_split"].get(sp, 0), "{}")
        mac(f"dsImages{sp.capitalize()}", st["images_per_split"].get(sp, 0), "{}")
    mac("dsAuditTwins", st["eval_with_train_twin"], "{}")
    mac("dsExtraNegatives", sum(st["extra_negatives"].values()), "{}")
    # after the SIFT twin audit (data/seg/manifest.csv): the dataset as evaluated
    import csv as _csv
    man = list(_csv.DictReader(open(ROOT / "data" / "seg" / "manifest.csv")))
    mac("dsPhotographsAudited", len({r["photograph"] for r in man}), "{}")
    for sp in ("val", "test"):
        mac(f"dsPhotos{sp.capitalize()}Audited", len({r["photograph"] for r in man if r["split"] == sp}), "{}")
        mac(f"dsImages{sp.capitalize()}Audited", sum(1 for r in man if r["split"] == sp), "{}")


def fig_dataset_distribution():
    """(a) photographs per split, stacked by source; (b) photographs with at least one
    stage-k region per split. Unit: photograph (manifest column 'photograph'). A photograph
    whose images come from several sources is counted once, under the source holding most
    of its images (ties: alphabetical), so the bars sum to the distinct photographs."""
    from collections import Counter, defaultdict
    man = list(csv.DictReader(open(ROOT / "data" / "seg" / "manifest.csv")))
    splits = ("train", "val", "test")
    src_of, split_of, stages = defaultdict(Counter), {}, defaultdict(set)
    for r in man:
        ph = r["photograph"]
        src_of[ph][r["source"]] += 1
        split_of[ph] = r["split"]
        lab = ROOT / "data" / "seg" / "labels" / r["split"] / f"{r['name']}.txt"
        if lab.exists():
            for line in lab.read_text().splitlines():
                if line.strip():
                    stages[ph].add(int(line.split()[0]) + 1)
    owner = {ph: sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] for ph, c in src_of.items()}
    sources = sorted(set(owner.values()))
    count = Counter((split_of[ph], owner[ph]) for ph in owner)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5))     # printed at \textwidth
    x = np.arange(len(splits)); bottom = np.zeros(len(splits))
    for i, s in enumerate(sources):
        v = np.array([count[(sp, s)] for sp in splits])
        axes[0].bar(x, v, 0.6, bottom=bottom, color=OKABE[i % len(OKABE)], label=s)
        bottom += v
    for xi, tot in zip(x, bottom):
        axes[0].text(xi, tot + 8, f"{int(tot)}", ha="center", fontsize=7.5)
    axes[0].set_xticks(x, splits); axes[0].set_ylabel("photographs")
    axes[0].set_title(f"(a) photographs per split and source (n = {len(owner)})")
    axes[0].legend(frameon=False, loc="upper right")
    width = 0.2
    for k in (1, 2, 3, 4):
        v = [sum(1 for ph in owner if split_of[ph] == sp and k in stages[ph]) for sp in splits]
        axes[1].bar(x + (k - 2.5) * width, v, width, color=OKABE[k - 1], label=f"stage {k}")
    axes[1].set_xticks(x, splits); axes[1].set_ylabel("photographs")
    axes[1].set_title("(b) photographs with a stage-k region")
    axes[1].legend(frameon=False)
    save(fig, "dataset_distribution")
    return {sp: {s: count[(sp, s)] for s in sources} for sp in splits}


def comparison_macros(summary, evals):
    for m, p in (("unet", "Unet"), ("yoloseg", "Yolo")):
        t = summary[m]["test"]
        mac(f"cmp{p}Dice", t["dice_mean"]); mac(f"cmp{p}DiceLo", t["dice_ci95"][0]); mac(f"cmp{p}DiceHi", t["dice_ci95"][1])
        mac(f"cmp{p}IoU", t["iou_mean"]); mac(f"cmp{p}Sens", t["sensitivity"]); mac(f"cmp{p}FPR", t["false_positive_rate"])
        mac(f"cmp{p}StageMacro", t["stage_dice_macro"]); mac(f"cmp{p}StageAcc", t["dominant_stage_accuracy"])
        mac(f"cmp{p}Thr", summary[m]["threshold"], "{:.2f}")
        mac(f"cmp{p}Ms", summary[m]["inference_ms_per_image"], "{:.1f}")
        mac(f"cmp{p}ExtraFPR", evals[m]["extra_negatives"]["all"]["false_positive_rate"])
        mac(f"cmp{p}NPos", t["n_positive"], "{}"); mac(f"cmp{p}NNeg", t["n_negative"], "{}")
    d = summary["paired_test"]
    mac("cmpDiff", d["mean_diff"]); mac("cmpDiffLo", d["ci95"][0]); mac("cmpDiffHi", d["ci95"][1])
    mac("cmpP", d["p_value"]); mac("cmpN", d["n"], "{}")
    mac("cmpWinner", LABEL[summary["winner"]], "{}")


def learning_curve_points():
    """U-Net test Dice per (fraction, seed): subsets from scripts/learning_curve.py, 100 % = comparison runs."""
    pts = {}
    sub = RES / "learning_curve" / "subsets.json"
    subsets = json.load(open(sub)) if sub.exists() else {}
    for tag, info in subsets.items():
        f = RES / "learning_curve" / tag / "unet_evaluation.json"
        if f.exists():
            pts.setdefault(info["photographs"], []).append(json.load(open(f))["test"]["dice_mean"])
    for d in ("comparison", "comparison_seed1", "comparison_seed2"):
        f = RES / d / "unet_evaluation.json"
        if f.exists():
            pts.setdefault(650, []).append(json.load(open(f))["test"]["dice_mean"])
    return dict(sorted(pts.items()))


def growth():
    reg = json.load(open(ROOT / "system_ws" / "registry.json"))
    vs = reg["versions"]
    photos = [v["train_photographs"] for v in vs]
    dice = [v["metrics"]["test_dice_mean"] for v in vs]
    lo = [v["metrics"]["test_dice_ci95"][0] for v in vs]
    hi = [v["metrics"]["test_dice_ci95"][1] for v in vs]
    prom = [bool(v["gate"].get("promoted")) for v in vs]
    lc = learning_curve_points()
    fig, ax = plt.subplots(figsize=(W * 0.55, 2.0))     # printed at 0.55 \textwidth
    if lc:
        xs = list(lc); means = [float(np.mean(v)) for v in lc.values()]; sds = [float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for v in lc.values()]
        for x, v in lc.items():
            ax.scatter([x] * len(v), v, s=8, color=OKABE[2], alpha=0.6, linewidths=0, zorder=2)
        ax.errorbar(xs, means, yerr=sds, color=OKABE[2], fmt="-s", ms=3.5, capsize=2.5, lw=1,
                    label="learning curve (mean $\\pm$ SD)")
    ax.errorbar(photos, dice, yerr=[np.subtract(dice, lo), np.subtract(hi, dice)], color=OKABE[0],
                fmt="-", capsize=2.5, lw=1, label="system versions v0–v3 (95 % CI)")
    for x, y, pr, v, top in zip(photos, dice, prom, vs, hi):
        ax.scatter([x], [y], s=26, zorder=3, color=OKABE[0] if pr else "white", edgecolors=OKABE[0])
        ax.annotate(f"v{v['version']}", (x, top), textcoords="offset points", xytext=(0, 2), ha="center",
                    va="bottom", fontsize=7.5)    # above the upper CI cap
    ax.set_xlabel("training photographs")
    ax.set_ylabel("test Dice (frozen test)")
    ax.set_ylim(0.6, 0.9)
    ax.legend(loc="lower right", frameon=False, borderaxespad=0.2, labelspacing=0.3)
    save(fig, "growth_learning_curve")
    for i, (x, v) in enumerate(lc.items()):
        k = chr(65 + i)
        mac(f"lcPhotos{k}", x, "{}"); mac(f"lcN{k}", len(v), "{}"); mac(f"lcMean{k}", float(np.mean(v)))
        mac(f"lcSd{k}", float(np.std(v, ddof=1)) if len(v) > 1 else 0.0); mac(f"lcMin{k}", min(v)); mac(f"lcMax{k}", max(v))
    for v in vs:
        n = v["version"]; m = v["metrics"]
        mac(f"gV{chr(65 + n)}Photos", v["train_photographs"], "{}")
        mac(f"gV{chr(65 + n)}Dice", m["test_dice_mean"]); mac(f"gV{chr(65 + n)}Lo", m["test_dice_ci95"][0])
        mac(f"gV{chr(65 + n)}Hi", m["test_dice_ci95"][1])
        if v["gate"].get("ci95"):
            mac(f"gV{chr(65 + n)}Diff", v["gate"]["mean_diff"], "{:+.3f}")
            mac(f"gV{chr(65 + n)}DiffLo", v["gate"]["ci95"][0], "{:+.3f}")
            mac(f"gV{chr(65 + n)}DiffHi", v["gate"]["ci95"][1], "{:+.3f}")
    mac("gCurrent", f"v{reg['current']}", "{}")


def piid():
    for m, p in (("unet", "Unet"), ("yoloseg", "Yolo")):
        r = json.load(open(RES / "external" / f"external_piid_{m}.json"))
        mac(f"piid{p}N", r["external_n"], "{}"); mac(f"piid{p}Removed", r["overlap_removed"], "{}")
        mac(f"piid{p}Sens", r["sensitivity"]); mac(f"piid{p}SensLo", r["sensitivity_ci95"][0])
        mac(f"piid{p}SensHi", r["sensitivity_ci95"][1]); mac(f"piid{p}StageAcc", r["stage_accuracy_detected"])
        mac(f"piid{p}Kappa", r["quadratic_kappa"])
    # printed at 0.65 \textwidth; shared y axis, one colour bar for the row share (cell text: photographs)
    fig, axes = plt.subplots(1, 2, figsize=(W * 0.65, 1.8), sharey=True)
    for ax, m in zip(axes, ("unet", "yoloseg")):
        cm = np.array(json.load(open(RES / "external" / f"external_piid_{m}.json"))["confusion_rows_piid_stage_cols_pred0to4"])
        rown = cm / cm.sum(1, keepdims=True)
        # pcolormesh keeps the matrix a vector graphic (imshow would embed a raster image)
        mesh = ax.pcolormesh(np.arange(cm.shape[1] + 1) - 0.5, np.arange(cm.shape[0] + 1) - 0.5, rown,
                             cmap="Blues", vmin=0, vmax=1, edgecolors="face", linewidth=0)
        ax.set_xlim(-0.5, cm.shape[1] - 0.5); ax.set_ylim(cm.shape[0] - 0.5, -0.5); ax.set_aspect("equal")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if rown[i, j] > 0.55 else "black")
        ax.set_xticks(range(5), ["none", "1", "2", "3", "4"]); ax.set_yticks(range(4), ["1", "2", "3", "4"])
        ax.tick_params(length=2, pad=2)
        ax.set_xlabel("predicted stage"); ax.set_title(LABEL[m])
    axes[0].set_ylabel("PIID stage")
    cb = fig.colorbar(mesh, ax=axes, ticks=[0, 0.5, 1], shrink=0.68, aspect=11, pad=0.03)
    cb.set_label("row share"); cb.ax.tick_params(length=2, pad=2); cb.outline.set_linewidth(0.5)
    save(fig, "external_piid_confusion")


def agreement():
    a = json.load(open(RES / "annotator_agreement.json"))
    mac("agrN", a["matched_photographs"], "{}"); mac("agrDice", a["binary_dice_mean"])
    mac("agrDiceLo", a["binary_dice_ci95"][0]); mac("agrDiceHi", a["binary_dice_ci95"][1])
    mac("agrDiceMedian", a["binary_dice_median"]); mac("agrStagePairs", a["stage_pairs"], "{}")
    mac("agrStageAgree", a["dominant_stage_agreement"])
    mac("agrStageBothOne", a["stage_confusion"]["1->1"], "{}")
    mac("agrKappa", a["cohen_kappa"], "{:+.2f}"); mac("agrKappaLo", a["cohen_kappa_ci95"][0], "{:+.2f}")
    mac("agrKappaHi", a["cohen_kappa_ci95"][1], "{:+.2f}")


def sensitivity():
    """Frame-filling test labels (results/frame_label_sensitivity.json), residual-copy shortlist
    (results/residual_copy_shortlist.json), PIID McNemar (results/external/piid_extra.json) and the
    promotion probability at the gain the learning curve predicts (results/gate_power.json)."""
    f = json.load(open(RES / "frame_label_sensitivity.json"))
    s0 = f["comparison_seed0"]
    mac("frameN", len(s0["frame_filling"]), "{}")
    mac("frameAreaMin", 100 * min(x["gt_area"] for x in s0["frame_filling"]), "{:.1f}")
    w = s0["without_frame_filling"]
    mac("frameNPos", w["n_pos"], "{}"); mac("frameP", w["p_value"])
    mac("frameDiff", w["mean_diff"], "{:+.3f}"); mac("frameDiffLo", w["ci95"][0], "{:+.3f}")
    mac("frameDiffHi", w["ci95"][1], "{:+.3f}")
    for tag, k in (("SOne", "comparison_seed1"), ("STwo", "comparison_seed2")):
        w = f[k]["without_frame_filling"]
        mac(f"frame{tag}Diff", w["mean_diff"], "{:+.3f}"); mac(f"frame{tag}DiffLo", w["ci95"][0], "{:+.3f}")
        mac(f"frame{tag}DiffHi", w["ci95"][1], "{:+.3f}")
    c = json.load(open(RES / "residual_copy_shortlist.json"))
    best = max(c["pairs"], key=lambda q: q["orb_inliers"])
    mac("copyImages", c["images"], "{}"); mac("copyShortlist", c["orb_shortlist"], "{}")
    mac("copyRank", best["rank_of_copy"], "{}"); mac("copyInliers", best["orb_inliers"], "{}")
    mac("copyOwnSlots", best["own_copies_in_shortlist"], "{}")
    pe = json.load(open(RES / "external" / "piid_extra.json"))["detected_by_both"]["mcnemar_exact_stage_correct"]
    mac("piidOnlyUnet", pe["only_unet_correct"], "{}"); mac("piidOnlyYolo", pe["only_yoloseg_correct"], "{}")
    mac("piidMcnemarP", pe["p_value"], "{:.4f}")
    g = json.load(open(RES / "gate_power.json"))["expected_gain_promotion"]["results"]
    for key, tag in (("growth_v1_vs_v0", "B"), ("growth_v2_vs_v1", "C"), ("growth_v3_vs_v1", "D")):
        mac(f"gExpGain{tag}", g[key]["expected_gain"]); mac(f"gProm{tag}", g[key]["p_promote_at_expected_gain"], "{:.2f}")


def seed1():
    s = json.load(open(RES / "comparison_seed1" / "summary.json"))
    d = s["paired_test"]
    mac("sOneDiff", d["mean_diff"]); mac("sOneDiffLo", d["ci95"][0]); mac("sOneDiffHi", d["ci95"][1])
    mac("sOneP", d["p_value"]); mac("sOneUnetDice", s["unet"]["test"]["dice_mean"])
    mac("sOneYoloDice", s["yoloseg"]["test"]["dice_mean"])


def seed2():
    f = RES / "comparison_seed2" / "summary.json"
    if not f.exists():
        return
    s = json.load(open(f)); d = s["paired_test"]
    mac("sTwoDiff", d["mean_diff"]); mac("sTwoDiffLo", d["ci95"][0]); mac("sTwoDiffHi", d["ci95"][1])
    mac("sTwoUnetDice", s["unet"]["test"]["dice_mean"]); mac("sTwoYoloDice", s["yoloseg"]["test"]["dice_mean"])
    runs = [json.load(open(RES / r / "summary.json")) for r in ("comparison", "comparison_seed1", "comparison_seed2")]
    for m, tag in (("unet", "Unet"), ("yoloseg", "Yolo")):
        v = [r[m]["test"]["dice_mean"] for r in runs]
        mac(f"seeds{tag}Mean", float(np.mean(v))); mac(f"seeds{tag}Sd", float(np.std(v, ddof=1)))
    diffs = [r["paired_test"]["mean_diff"] for r in runs]
    mac("seedsDiffMean", float(np.mean(diffs))); mac("seedsDiffMin", min(diffs)); mac("seedsDiffMax", max(diffs))


def write_macros():
    GEN.mkdir(parents=True, exist_ok=True)
    lines = ["% generated by scripts/make_figures.py -- do not edit"]
    for k, v in sorted(macros.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (GEN / "macros.tex").write_text("\n".join(lines) + "\n")


def main():
    summary = json.load(open(RES / "comparison" / "summary.json"))
    evals = {m: json.load(open(RES / "comparison" / f"{m}_evaluation.json")) for m in ("unet", "yoloseg")}
    fig_dice_distribution(); fig_stage_dice(summary); fig_false_positives(evals)
    fig_threshold_curves(evals); fig_training_curves(); fig_dataset_distribution()
    dataset_macros(); comparison_macros(summary, evals)
    growth(); piid(); agreement(); seed1(); seed2(); sensitivity()
    write_macros()
    print(f"{len(list(FIG.glob('*.pdf')))} figures, {len(macros)} macros")


if __name__ == "__main__":
    main()
