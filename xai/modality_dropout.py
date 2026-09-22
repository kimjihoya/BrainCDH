"""Modality dropout — counterfactual "what if this branch weren't there?" for the operating mRS model.

Two distinct counterfactuals, both complementing modality_attribution.py (the exact linear
decomposition of the eval-time logit):

  1. FEATURE-level dropout: zero out h_img (or h_tab) *after* encoding, right before concat,
     and re-run the head. Since the head is linear over concat(h_img, h_tab) at eval (dropout
     off), this reproduces the same marginal contribution modality_attribution.py already
     reports algebraically — but expressed as an actual counterfactual probability
     ("P(poor outcome) if no image info were used at all"), which is the framing a clinician
     reads more naturally than a raw logit contribution.

  2. INPUT-level dropout ("ghost feature" check): forward an all-ZERO DWI volume through the
     real (trained) encoder, instead of zeroing the feature. Because of BatchNorm running
     stats + conv biases, a physically-empty scan does NOT necessarily produce h_img = 0 —
     the trained encoder can emit a non-trivial "ghost" embedding from pure zero input. This
     is exactly the failure mode `shared/model.py` documents and patches with a learned
     missing-DWI embedding for the general MultiTaskModel (#7); the operating FTNet has no
     such patch, so this script checks whether the ghost embedding is large enough to matter
     (compare ||pooled_ghost|| against the typical ||pooled_real|| norm, and the P(poor) it
     would produce if paired with each patient's real clinical vector).

Neither counterfactual requires retraining or architecture changes.

Usage:
    python xai/modality_dropout.py --gpu 0 --n 300 --out_dir results/xai/dropout
Run from the repository root.
"""
import os, sys, argparse, numpy as np, pandas as pd
import nibabel as nib
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from ft_model import load_operating_model, normalize_clinical, load_clinical_csv  # also puts repo root on sys.path
import paths

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", default="0")
ap.add_argument("--ckpt_dir", default="checkpoints/mrs_e2e_adamw")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--out_dir", default="results/xai/dropout")
ap.add_argument("--dwi_dir", default=paths.DWI_DIR)
ap.add_argument("--clinical_csv", default=paths.CLINICAL_CSV)
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(args.out_dir, exist_ok=True)

nets, meta = [], None
for s in range(args.seeds):
    net, meta = load_operating_model(args.ckpt_dir, seed=s, device=device)
    nets.append(net)
CF = meta["tab_features"]
clin = load_clinical_csv(args.clinical_csv)
oof = np.load("results/mrs/finetune_mrs2_tronly_adamw_oof.npz", allow_pickle=True)
ytrue = {p: int(y) for p, y in zip(oof["pat"].astype(str), oof["y"])}
pids = [p for p in oof["pat"].astype(str)
        if os.path.exists(os.path.join(args.dwi_dir, f"{p}.nii.gz")) and p in clin.index][:args.n]


def znorm(v):
    m = v > 0; z = np.zeros_like(v, np.float32)
    if m.sum() > 100: z[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-6)
    return z


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@torch.no_grad()
def pooled_of(net, x):
    """Replicates FTNet.image_feature's internal pooled-skip vector (896-d), pre-BN/pre-FC."""
    maps = net._skips(x)
    b = maps[0].size(0)
    return torch.cat([F.adaptive_avg_pool3d(t, 1).view(b, -1) for t in maps], dim=1)


@torch.no_grad()
def head_logit(net, imgf, tabf):
    lin = net.head[-1]  # final Linear(160->1); dropout is identity at eval
    h = torch.cat([imgf, tabf], dim=1)
    return float(lin(h)[0, 0])


@torch.no_grad()
def full_and_dropout_logits(net, x, tab):
    imgf = net.image_feature(x)   # (1,128)
    tabf = net.tab(tab)           # (1,32)
    l_full = head_logit(net, imgf, tabf)
    l_no_img = head_logit(net, torch.zeros_like(imgf), tabf)
    l_no_tab = head_logit(net, imgf, torch.zeros_like(tabf))
    return l_full, l_no_img, l_no_tab


# ── 1. per-patient feature-level dropout ────────────────────────────────────
rows = []
for p in pids:
    vol = znorm(nib.load(os.path.join(args.dwi_dir, f"{p}.nii.gz")).get_fdata().astype(np.float32))
    x = torch.from_numpy(vol[None, None]).float().to(device)
    tab_raw = [pd.to_numeric(clin.loc[p, f], errors="coerce") if f in clin.columns else np.nan for f in CF]
    tab = torch.from_numpy(normalize_clinical(tab_raw, meta)[None]).float().to(device)

    out = np.array([full_and_dropout_logits(n, x, tab) for n in nets])  # (seeds, 3)
    l_full, l_no_img, l_no_tab = out.mean(0)
    p_full, p_no_img, p_no_tab = sigmoid(l_full), sigmoid(l_no_img), sigmoid(l_no_tab)
    rows.append({
        "record_id": p, "y_true": ytrue.get(p, -1),
        "p_full": round(float(p_full), 4),
        "p_dropout_image": round(float(p_no_img), 4),
        "p_dropout_clinical": round(float(p_no_tab), 4),
        "delta_image": round(float(p_full - p_no_img), 4),      # how much the image branch pushed P
        "delta_clinical": round(float(p_full - p_no_tab), 4),   # how much the clinical branch pushed P
    })
df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out_dir, "modality_dropout.csv"), index=False)

# ── 2. input-level "ghost feature" check (single global diagnostic, seed 0) ─
ghost_vol = torch.zeros(1, 1, 96, 96, 96, device=device)
net0 = nets[0]
with torch.no_grad():
    pooled_ghost = pooled_of(net0, ghost_vol)
    ghost_norm = float(pooled_ghost.norm())
    real_norms = []
    for p in pids[:min(len(pids), 100)]:  # subsample for the norm-scale reference
        vol = znorm(nib.load(os.path.join(args.dwi_dir, f"{p}.nii.gz")).get_fdata().astype(np.float32))
        x = torch.from_numpy(vol[None, None]).float().to(device)
        real_norms.append(float(pooled_of(net0, x).norm()))
    real_norms = np.array(real_norms)

    ghost_feat = net0.img_fc(net0.img_bn(pooled_ghost))
    ghost_probs = []
    for p in pids:
        tab_raw = [pd.to_numeric(clin.loc[p, f], errors="coerce") if f in clin.columns else np.nan for f in CF]
        tab = torch.from_numpy(normalize_clinical(tab_raw, meta)[None]).float().to(device)
        tabf = net0.tab(tab)
        ghost_probs.append(sigmoid(head_logit(net0, ghost_feat, tabf)))
ghost_probs = np.array(ghost_probs)

# ── report ───────────────────────────────────────────────────────────────────
print(f"patients={len(df)}")
print(f"mean delta_image    = {df['delta_image'].mean():.4f}  (how much removing the image branch moves P)")
print(f"mean delta_clinical = {df['delta_clinical'].mean():.4f}")
print()
print("--- ghost-feature check (all-zero DWI volume through the trained encoder, seed 0) ---")
print(f"||pooled_ghost|| = {ghost_norm:.3f}  vs  ||pooled_real|| mean={real_norms.mean():.3f} "
      f"std={real_norms.std():.3f}  (n={len(real_norms)} real scans)")
print(f"ghost-image-feature + each patient's real clinical -> P(poor) mean={ghost_probs.mean():.4f} "
      f"std={ghost_probs.std():.4f}")
print("  -> if ghost_norm is well within the real-scan norm range and ghost P(poor) tracks the "
      "clinical-only baseline (~pre_mrs/ini_nih-driven prior), the encoder is NOT leaking a spurious "
      "'ghost' signal from empty input; if ghost_norm is an outlier or ghost P(poor) is anomalously "
      "high/low, the operating FTNet would need the same learned-missing-embedding fix already used "
      "in shared/model.py's MultiTaskModel (#7).")
print(f"saved -> {args.out_dir}/modality_dropout.csv")
