"""Cohort-wide occlusion saliency + lesion-overlap + null-distribution sweep.

v2 -- revised after review of the v1 null design. Two issues were raised and
fixed here:

1. "Random location" null is too easy. Occlusion saliency is drawn to
   high-signal regions regardless of whether the model actually uses that
   signal prognostically (removing a bright region changes the input a lot,
   so P(poor) moves even if the drop is not evidence-driven). Since the acute
   DWI lesion is usually the brightest region in the volume, a uniformly-
   random-location null does not control for this: it mostly samples dim
   background, so real-vs-null looks artificially strong. Added an
   INTENSITY-MATCHED null: instead of moving the saliency map to a random
   brain location, keep the saliency map fixed and measure its overlap
   against a size-matched random sample of OTHER high-signal, non-lesion
   voxels (same brightness band, same voxel count as the lesion). This tests
   "does saliency track the lesion specifically, or would it light up any
   similarly-bright tissue" -- the confound raised by the review.
   (Adebayo et al., "Sanity Checks for Saliency Maps", NeurIPS 2018, is the
   standard reference for this class of control.)
2. Paired-test unit mismatch. v1 pooled all patients' null draws into one
   array for the violin plot, but ran the Wilcoxon test on one null MEAN per
   patient -- plot and test used different units. v2 guarantees exactly
   --n_null valid draws per patient (resampling on a degenerate shift instead
   of dropping it) and reports a per-patient permutation p-value
   p = (1 + #{null >= observed}) / (1 + n_null), so every downstream figure
   and test operates on the same n_patients-length paired arrays. Lesion size
   is automatically controlled because both the real score and every null
   draw for a given patient are computed against that same patient's own
   lesion mask / voxel budget.

Also supports --random_init: construct the identical architecture with a
FRESH random initialization (no pretrained Triad weights, no trained task
head) instead of loading the real operating checkpoint. Running the exact
same pipeline through an untrained network is the standard "sanity check" --
if lesion overlap is still elevated there, the signal is driven by image
intensity/occlusion mechanics, not learned prognostic content.

Usage:
    python codes/xai/occlusion_saliency_sweep.py --gpu 0 \
        --pat_csv toastohe_results/occlusion/cohort.csv \
        --out_dir toastohe_results/occlusion/full_sweep_v2
    # sanity-check control (untrained network, same patients):
    python codes/xai/occlusion_saliency_sweep.py --gpu 0 --random_init 1 \
        --pat_csv toastohe_results/occlusion/cohort.csv \
        --out_dir toastohe_results/occlusion/full_sweep_v2_randinit
--pat_csv is any CSV with a record_id column (the cohort to run).
Run from the repository root. GPU required.
"""
import os, sys, argparse
import numpy as np
import pandas as pd
import nibabel as nib
import torch
from scipy.ndimage import binary_erosion, gaussian_filter

sys.path.insert(0, os.path.dirname(__file__))
from ft_model_mt import load_operating_model, normalize_clinical, load_clinical_csv, MTNetXAI
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shared"))
from model import get_Plain_nnUNet

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", default="0")
ap.add_argument("--ckpt_dir", default="new_results/checkpoints/mrs_multitask_adamw_toastohe")
ap.add_argument("--task", default="mrs3mo", choices=["dis_mrs", "mrs1y", "mrs3mo"])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--pat_csv", required=True, help="CSV with a record_id column -- the cohort to run")
ap.add_argument("--win", type=int, default=16)
ap.add_argument("--stride", type=int, default=8)
ap.add_argument("--batch", type=int, default=24)
ap.add_argument("--n_null", type=int, default=20, help="valid null draws per patient, per null type")
ap.add_argument("--lesion_pct", type=float, default=92.0, help="bright-DWI percentile defining the lesion proxy")
ap.add_argument("--distractor_lo_pct", type=float, default=60.0,
                help="lower percentile bound for the intensity-matched null's candidate (bright, non-lesion) pool")
ap.add_argument("--out_dir", default="toastohe_results/occlusion/full_sweep_v2")
ap.add_argument("--dwi_dir", default=paths.DWI_DIR)
ap.add_argument("--brain_dir", default=paths.DWI_SKULLSTRIP_DIR)
ap.add_argument("--clinical_csv", default=paths.CLINICAL_CSV)
ap.add_argument("--random_init", type=int, default=0,
                help="1 = sanity-check control: fresh random-init network (no pretrained/trained weights)")
ap.add_argument("--keep_nii", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
device = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(args.seed)
os.makedirs(args.out_dir, exist_ok=True)

import json
meta = json.load(open(os.path.join(args.ckpt_dir, "metadata.json")))
CF = meta["tab_features"]
clin = load_clinical_csv(args.clinical_csv)

nets = []
if args.random_init:
    print("*** RANDOM-INIT SANITY CHECK: untrained network, no pretrained/trained weights loaded ***")
    for s in range(1):  # one random draw is enough; it's not an ensemble of anything trained
        enc = get_Plain_nnUNet(num_input_channels=1).encoder  # fresh init, Triad weights NOT loaded
        net = MTNetXAI(enc, len(CF), unfreeze_last=1).to(device)
        net.eval()
        net.set_task(["dis_mrs", "mrs1y", "mrs3mo"].index(args.task))
        nets.append(net)
else:
    for s in range(args.seeds):
        net, _ = load_operating_model(args.ckpt_dir, seed=s, device=device, task=args.task)
        nets.append(net)


def znorm(v):
    m = v > 0; z = np.zeros_like(v, np.float32)
    if m.sum() > 100: z[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-6)
    return z


@torch.no_grad()
def predict_batch(vol_batch, tab):
    xb = torch.from_numpy(vol_batch).float().to(device)
    tb = tab.expand(xb.size(0), -1)
    p = torch.zeros(xb.size(0), device=device)
    for net in nets: p += torch.sigmoid(net(xb, tb)).squeeze(1)
    return (p / len(nets)).cpu().numpy()


def occlusion_map(pid):
    img = nib.load(os.path.join(args.dwi_dir, f"{pid}.nii.gz"))
    base = znorm(img.get_fdata().astype(np.float32))
    bvol = nib.load(os.path.join(args.brain_dir, f"{pid}.nii.gz")).get_fdata().astype(np.float32)
    region = bvol > 0
    tab_raw = [pd.to_numeric(clin.loc[pid, f], errors="coerce") if f in clin.columns else np.nan for f in CF]
    tab = torch.from_numpy(normalize_clinical(tab_raw, meta)[None]).float().to(device)
    p_full = float(predict_batch(base[None, None], tab)[0])

    W, S = args.win, args.stride
    centers = list(range(0, 96, S))
    sal = np.zeros((96, 96, 96), np.float32); cnt = np.zeros((96, 96, 96), np.float32)
    boxes = []
    for x in centers:
        for y in centers:
            for z in centers:
                xs, ys, zs = slice(x, min(x + W, 96)), slice(y, min(y + W, 96)), slice(z, min(z + W, 96))
                if region[xs, ys, zs].any(): boxes.append((xs, ys, zs))
    for i in range(0, len(boxes), args.batch):
        chunk = boxes[i:i + args.batch]
        vb = np.repeat(base[None, None], len(chunk), 0)
        for k, (xs, ys, zs) in enumerate(chunk): vb[k, 0, xs, ys, zs] = 0.0
        dp = p_full - predict_batch(vb, tab)
        for (xs, ys, zs), d in zip(chunk, dp):
            sal[xs, ys, zs] += d; cnt[xs, ys, zs] += 1
    sal = np.where(cnt > 0, sal / np.maximum(cnt, 1), 0.0)
    sal = np.clip(sal, 0, None)
    sal = sal / (sal.max() + 1e-8)
    return sal, bvol, region, p_full, img.affine


def lesion_and_distractor_masks(bvol, region, lesion_pct, distractor_lo_pct):
    brain = binary_erosion(region, iterations=2)
    bd = bvol[brain]
    if bd.size == 0:
        return None
    lesion_thr = np.percentile(bd, lesion_pct)
    distractor_lo = np.percentile(bd, distractor_lo_pct)
    lesion = brain & (bvol > lesion_thr)
    distractor_pool = brain & (bvol > distractor_lo) & (bvol <= lesion_thr)  # bright, but NOT the lesion
    return brain, lesion, distractor_pool


def smoothed_saliency(sal, brain):
    sal_s = gaussian_filter(sal, 1.2) * brain
    if sal_s.max() <= 0:
        return None
    return sal_s / sal_s.max()


def overlap_score(sal_s, mask):
    denom = sal_s.sum()
    return float((sal_s * mask).sum() / denom) if denom > 1e-8 else np.nan


def random_location_null(sal_s, brain, lesion, n_null, max_tries=200):
    """Circularly shift the (fixed) saliency blob to a random brain location,
    re-measure overlap with the SAME lesion mask. Resamples on a degenerate
    shift so every patient gets exactly n_null valid draws."""
    nz = np.array(np.where(brain)).T
    if len(nz) == 0:
        return [np.nan] * n_null
    lo = nz.min(0); hi = nz.max(0); span = np.maximum(hi - lo, 1)
    scores = []
    tries = 0
    while len(scores) < n_null and tries < max_tries * n_null:
        tries += 1
        shift = rng.integers(-span, span + 1)
        shifted = np.roll(sal_s, shift=tuple(shift), axis=(0, 1, 2)) * brain
        s = overlap_score(shifted, lesion)
        if s == s:  # not NaN
            scores.append(s)
    while len(scores) < n_null:
        scores.append(np.nan)
    return scores


def intensity_matched_null(sal_s, distractor_pool, lesion_size, n_null, max_tries=200):
    """Keep the saliency map fixed; measure its overlap against a size-matched
    random sample of OTHER bright, non-lesion voxels. Controls for 'occlusion
    just likes bright things' -- if real overlap with the TRUE lesion isn't
    higher than this, the lesion-tracking claim doesn't hold."""
    pool_idx = np.array(np.where(distractor_pool)).T
    scores = []
    if len(pool_idx) == 0:
        return [np.nan] * n_null
    n_pick = min(lesion_size, len(pool_idx))
    for _ in range(n_null):
        sel = pool_idx[rng.choice(len(pool_idx), size=n_pick, replace=False)]
        mask = np.zeros_like(distractor_pool)
        mask[sel[:, 0], sel[:, 1], sel[:, 2]] = True
        scores.append(overlap_score(sal_s, mask))
    return scores


def perm_p(real, null_draws):
    null_draws = [v for v in null_draws if v == v]
    if not null_draws or real != real:
        return np.nan
    return (1 + sum(1 for v in null_draws if v >= real)) / (1 + len(null_draws))


pids = pd.read_csv(args.pat_csv)["record_id"].astype(str).tolist()
print(f"running occlusion v2 (random_init={bool(args.random_init)}) on {len(pids)} patients -> {args.out_dir}")

rows = []
for i, pid in enumerate(pids):
    try:
        sal, bvol, region, p_full, affine = occlusion_map(pid)
        masks = lesion_and_distractor_masks(bvol, region, args.lesion_pct, args.distractor_lo_pct)
        if masks is None:
            print(f"  [{i+1}/{len(pids)}] {pid}: empty brain mask, skipped"); continue
        brain, lesion, distractor_pool = masks
        sal_s = smoothed_saliency(sal, brain)
        if sal_s is None:
            print(f"  [{i+1}/{len(pids)}] {pid}: zero saliency, skipped"); continue

        real_score = overlap_score(sal_s, lesion)
        null_rand = random_location_null(sal_s, brain, lesion, args.n_null)
        null_int = intensity_matched_null(sal_s, distractor_pool, int(lesion.sum()), args.n_null)
        p_rand = perm_p(real_score, null_rand)
        p_int = perm_p(real_score, null_int)

        rows.append({"record_id": pid, "p_full": p_full, "lesion_overlap": real_score,
                      "null_rand_mean": float(np.nanmean(null_rand)), "null_rand_median": float(np.nanmedian(null_rand)),
                      "null_int_mean": float(np.nanmean(null_int)), "null_int_median": float(np.nanmedian(null_int)),
                      "perm_p_random_location": p_rand, "perm_p_intensity_matched": p_int,
                      "lesion_voxels": int(lesion.sum()), "brain_voxels": int(brain.sum()),
                      "distractor_pool_voxels": int(distractor_pool.sum())})
        for v in null_rand:
            rows.append({"record_id": pid, "null_type": "random_location", "null_draw": v})
        for v in null_int:
            rows.append({"record_id": pid, "null_type": "intensity_matched", "null_draw": v})

        if args.keep_nii:
            nib.save(nib.Nifti1Image(sal.astype(np.float32), affine), os.path.join(args.out_dir, f"{pid}_occ.nii.gz"))
        print(f"  [{i+1}/{len(pids)}] {pid}: real={real_score:.3f}  "
              f"null_rand={np.nanmean(null_rand):.3f} (p={p_rand:.3f})  "
              f"null_intensity={np.nanmean(null_int):.3f} (p={p_int:.3f})")
    except Exception as e:
        print(f"  [{i+1}/{len(pids)}] {pid}: ERROR {e}")

out = pd.DataFrame(rows)
out.to_csv(os.path.join(args.out_dir, "lesion_overlap_sweep_v2.csv"), index=False)
print(f"saved -> {args.out_dir}/lesion_overlap_sweep_v2.csv")
