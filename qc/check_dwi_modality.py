"""QC sweep: flag DWI_preprocessed files that may actually be a different
sequence (observed case: one patient's "DWI" file had bright ventricles /
gray-white differentiation typical of T2, not the CSF-suppressed, diffusely
bright look of real trace DWI).

This is a TRIAGE tool, not a classifier: a central-ROI brightness-ratio
heuristic (ventricle region vs whole-brain mean, in the 55-72% height band
where lateral ventricles typically sit) does not cleanly separate confirmed-
good cases from confirmed-bad ones on a small spot check (ratios overlap
between confirmed-good and confirmed-bad cases). So it is used only to RANK
patients by suspicion and produce renderable montages for human visual
review -- it does not auto-decide anything. See check_dwi_bvalue_from_dicom.py
for the authoritative, DICOM-metadata-grounded version of this check.

Usage:
    python codes/qc/check_dwi_modality.py --out_dir toastohe_results/qc/dwi_modality
Produces:
    <out_dir>/ventricle_ratio_scores.csv   -- all patients, ranked descending by suspicion
    <out_dir>/montages/<pid>.png           -- 3-slice DWI montage for the top --top_n + --bottom_n + a random sample
"""
import os, sys, glob, argparse, random
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root -> paths.py
import paths

ap = argparse.ArgumentParser()
ap.add_argument("--dwi_dir", default=paths.DWI_DIR)
ap.add_argument("--out_dir", default="toastohe_results/qc/dwi_modality")
ap.add_argument("--top_n", type=int, default=40, help="most suspicious -- render montages")
ap.add_argument("--bottom_n", type=int, default=10, help="least suspicious -- render as 'clean' reference")
ap.add_argument("--random_n", type=int, default=20, help="random sample for calibration")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(os.path.join(args.out_dir, "montages"), exist_ok=True)


def ventricle_ratio(path):
    d = nib.load(path).get_fdata().astype(np.float32)
    mask = d > 0
    zs = np.where(mask.any((0, 1)))[0]
    if len(zs) < 10:
        return None
    z0, z1 = zs.min(), zs.max()
    zlo = int(z0 + 0.55 * (z1 - z0)); zhi = int(z0 + 0.72 * (z1 - z0))
    if zhi <= zlo:
        return None
    sl = d[:, :, zlo:zhi]; slmask = mask[:, :, zlo:zhi]
    xs = np.where(slmask.any((1, 2)))[0]; ys = np.where(slmask.any((0, 2)))[0]
    if len(xs) < 4 or len(ys) < 4:
        return None
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    hw = max(2, int(0.12 * (xs.max() - xs.min())))
    central = sl[cx - hw:cx + hw, cy - hw:cy + hw, :]
    cm = central[central > 0]; bm = sl[slmask]
    if cm.size < 20 or bm.size < 20:
        return None
    return float(cm.mean() / bm.mean())


files = sorted(glob.glob(os.path.join(args.dwi_dir, "*.nii.gz")))
print(f"scanning {len(files)} files in {args.dwi_dir} ...")
rows = []
for i, f in enumerate(files):
    pid = os.path.basename(f).replace(".nii.gz", "")
    try:
        r = ventricle_ratio(f)
    except Exception as e:
        r = None
        print(f"  [{pid}] ERROR: {e}")
    rows.append((pid, r))
    if (i + 1) % 200 == 0:
        print(f"  {i+1}/{len(files)}")

import pandas as pd
df = pd.DataFrame(rows, columns=["record_id", "ventricle_brightness_ratio"])
n_failed = df["ventricle_brightness_ratio"].isna().sum()
df = df.sort_values("ventricle_brightness_ratio", ascending=False)
df.to_csv(os.path.join(args.out_dir, "ventricle_ratio_scores.csv"), index=False)
print(f"saved ranking -> {args.out_dir}/ventricle_ratio_scores.csv  ({n_failed} failed to score)")

ok = df.dropna(subset=["ventricle_brightness_ratio"])
top = ok.head(args.top_n)["record_id"].tolist()
bottom = ok.tail(args.bottom_n)["record_id"].tolist()
rest = ok["record_id"].tolist()[args.top_n:-args.bottom_n] if len(ok) > args.top_n + args.bottom_n else []
random.seed(args.seed)
rand = random.sample(rest, min(args.random_n, len(rest)))

to_render = [("suspicious", pid) for pid in top] + [("clean_ref", pid) for pid in bottom] + [("random", pid) for pid in rand]
print(f"rendering {len(to_render)} montages ({len(top)} suspicious, {len(bottom)} clean-ref, {len(rand)} random)...")

for tag, pid in to_render:
    path = os.path.join(args.dwi_dir, f"{pid}.nii.gz")
    try:
        d = nib.load(path).get_fdata().astype(np.float32)
    except Exception as e:
        print(f"  [{pid}] render error: {e}"); continue
    mask = d > 0
    zs = np.where(mask.any((0, 1)))[0]
    if len(zs) < 3:
        continue
    z0, z1 = zs.min(), zs.max()
    zpicks = [int(z0 + f * (z1 - z0)) for f in (0.33, 0.5, 0.64, 0.75)]
    fig, axes = plt.subplots(1, len(zpicks), figsize=(4 * len(zpicks), 4))
    for ax, z in zip(axes, zpicks):
        ax.imshow(np.rot90(d[:, :, z]), cmap="gray")
        ax.set_title(f"z={z}", fontsize=9); ax.axis("off")
    score = ok.set_index("record_id").loc[pid, "ventricle_brightness_ratio"] if pid in ok["record_id"].values else float("nan")
    fig.suptitle(f"{pid}  [{tag}]  ventricle_ratio={score:.2f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "montages", f"{tag}_{pid}.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)

print(f"saved montages -> {args.out_dir}/montages/")
