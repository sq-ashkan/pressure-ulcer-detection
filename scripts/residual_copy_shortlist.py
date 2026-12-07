"""Why the dataset builder missed the residual mirrored copy that the system found (Section 6.5/7.3).

  python scripts/residual_copy_shortlist.py

Builder (scripts/unify_dataset_v3.build_groups) and system (selftrain.system.dedupe) apply the same
four identity tests, but the ORB test compares each image only with the ORB_SHORTLIST (40) images of
highest dihedral correlation. This script ranks, over all images of data/seg, the test photograph
2934 (roboflow_fid Stage2_4) for each of the eight training images of its original
(Chronic-ulcer-686), counts the shortlist slots taken by the original's own augmented copies, and
measures the ORB inliers of each pair with the builder's own functions.
Output: results/residual_copy_shortlist.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import unify_dataset_v3 as u
man = list(csv.DictReader(open(ROOT / "data/seg/manifest.csv")))
paths = []
for r in man:
    c = list((ROOT / "data/seg/images" / r["split"]).glob(r["name"] + ".*"))
    paths.append(c[0] if c else None)
def nv(g):
    v = g.astype(np.float32).ravel(); v -= v.mean(); n = float(np.linalg.norm(v)); return v / n if n > 1e-6 else v
grids = np.zeros((len(paths), u.GRID_SIDE, u.GRID_SIDE), np.float32)
for i, p in enumerate(paths):
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    grids[i] = cv2.resize(im, (u.GRID_SIDE, u.GRID_SIDE))
base = np.stack([nv(g) for g in grids])
names = [r["name"] for r in man]
t = [i for i, n in enumerate(names) if n.startswith("roboflow_fid__Stage2_4_PNG")][0]
tr = [i for i, n in enumerate(names) if "Chronic-ulcer-686" in n]
st = u._dihedral_scores(base[t], base); order = np.argsort(-st)
out = {"images": len(paths), "orb_shortlist": u.ORB_SHORTLIST, "orb_min_inliers": u.ORB_MIN_INLIERS, "test_image": names[t], "pairs": []}
orb = cv2.ORB_create(nfeatures=u.ORB_FEATURES)
ft = u._describe(paths[t], orb)
for j in tr:
    s = u._dihedral_scores(base[j], base); o = np.argsort(-s)
    rank = int(np.where(o == t)[0][0])
    top = o[:u.ORB_SHORTLIST + 1]
    same = sum(man[k]["photograph"] == man[j]["photograph"] for k in top)
    fj = u._describe(paths[j], orb)
    inl = u._feature_inliers(*fj, *ft, cv2.NORM_HAMMING)
    out["pairs"].append({"train_image": names[j], "rank_of_copy": rank, "own_copies_in_shortlist": int(same) - 1, "orb_inliers": int(inl)})
(ROOT / "results/residual_copy_shortlist.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
