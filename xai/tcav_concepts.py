"""TCAV (Testing with Concept Activation Vectors) for the operating mRS model's DWI branch.

Answers a different question than occlusion/Grad-CAM/IG: not "which voxels mattered for THIS
patient", but "does the trained encoder's internal representation align with a clinically
meaningful CONCEPT, and does that concept systematically push predictions toward poor outcome?"

No retraining and no new concept labels are needed: this project already extracted a
registration-free ADC acute-core scalar per patient (extraction/extract_adc_scalars.py ->
results/adc_core_feats.npz, feature `adc_lo620_vol` = volume of tissue below 620x10^-6 mm^2/s,
the literature "at risk" threshold). That scalar becomes the concept label for free: patients in
the top tertile ("large acute infarct core") vs bottom tertile ("small/no visible core") of
adc_lo620_vol are the concept-positive / concept-negative example sets. The middle tertile is
left out of CAV training (standard TCAV practice: train the linear probe on clearly-separated
examples, not the ambiguous middle).

Method (Kim et al., 2018, "Interpretability Beyond Feature Attribution: TCAV"):
  1. Activation space: the 896-d pooled skip-feature vector inside FTNet.image_feature
     (post-GAP, pre-BN/FC) — the same representation modality_dropout.py's ghost-feature check
     operates on. Collected via a forward pass through the REAL trained encoder (no grad needed).
  2. CAV: fit a linear classifier (logistic regression) separating concept-positive from
     concept-negative activations. The CAV direction v_C = the classifier's weight vector,
     normalized to unit length.
  3. Sensitivity: for each patient in a target set (here: true poor-outcome cases, y_true=1),
     backprop the poor-outcome logit to the pooled-activation vector and take the directional
     derivative S_C = grad(logit, pooled) . v_C. S_C > 0 means moving the activation toward the
     concept direction would increase the predicted risk.
  4. TCAV score = fraction of the target set with S_C > 0.
  5. Significance: repeat steps 2-4 with the concept labels randomly permuted (a null CAV that
     encodes no real concept) N times, and report the TCAV score's percentile against that null
     distribution — the same permutation-testing convention already used elsewhere in this
     project (see frozen-probe validation, [[frozen-probe-validated]]) rather than trusting a
     single CAV's score at face value (TCAV scores from an under-trained or unlucky random CAV
     split can look artificially high).

Usage:
    python xai/tcav_concepts.py --gpu 0 --n_concept 150 --n_target 150 --n_perm 100
Run from the repository root.
"""
import os, sys, argparse, numpy as np, pandas as pd, nibabel as nib, torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(__file__))
from ft_model import load_operating_model, normalize_clinical, load_clinical_csv  # also puts repo root on sys.path
import paths

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", default="0")
ap.add_argument("--ckpt_dir", default="checkpoints/mrs_e2e_adamw")
ap.add_argument("--seed", type=int, default=0, help="single seed checkpoint (CAV probes one model, not the ensemble)")
ap.add_argument("--concept_npz", default="results/adc_core_feats.npz")
ap.add_argument("--concept_feature", default="adc_lo620_vol")
ap.add_argument("--n_concept", type=int, default=150, help="examples per concept class (top/bottom tertile)")
ap.add_argument("--n_target", type=int, default=150, help="true poor-outcome patients to test sensitivity on")
ap.add_argument("--n_perm", type=int, default=100, help="random-label null CAVs for the significance check")
ap.add_argument("--out_dir", default="results/xai/tcav")
ap.add_argument("--dwi_dir", default=paths.DWI_DIR)
ap.add_argument("--clinical_csv", default=paths.CLINICAL_CSV)
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(args.out_dir, exist_ok=True)
rng = np.random.default_rng(0)

net, meta = load_operating_model(args.ckpt_dir, seed=args.seed, device=device)
CF = meta["tab_features"]
clin = load_clinical_csv(args.clinical_csv)
oof = np.load("results/mrs/finetune_mrs2_tronly_adamw_oof.npz", allow_pickle=True)
ytrue = {p: int(y) for p, y in zip(oof["pat"].astype(str), oof["y"])}

concept = np.load(args.concept_npz, allow_pickle=True)
names = [str(n) for n in concept["names"]]
fi = names.index(args.concept_feature)
concept_val = {str(p): float(v[fi]) for p, v in zip(concept["pat_id"].astype(str), concept["feats"])}


def znorm(v):
    m = v > 0; z = np.zeros_like(v, np.float32)
    if m.sum() > 100: z[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-6)
    return z


def has_dwi(pid):
    return os.path.exists(os.path.join(args.dwi_dir, f"{pid}.nii.gz"))


@torch.no_grad()
def pooled_activation(pid):
    vol = znorm(nib.load(os.path.join(args.dwi_dir, f"{pid}.nii.gz")).get_fdata().astype(np.float32))
    x = torch.from_numpy(vol[None, None]).float().to(device)
    maps = net._skips(x)
    b = maps[0].size(0)
    return torch.cat([F.adaptive_avg_pool3d(t, 1).view(b, -1) for t in maps], dim=1)  # (1,896)


def sensitivity(pid, v_unit):
    """Directional derivative of the poor-outcome logit w.r.t. the pooled activation, along v_unit."""
    vol = znorm(nib.load(os.path.join(args.dwi_dir, f"{pid}.nii.gz")).get_fdata().astype(np.float32))
    x = torch.from_numpy(vol[None, None]).float().to(device)
    maps = net._skips(x)
    b = maps[0].size(0)
    pooled = torch.cat([F.adaptive_avg_pool3d(t, 1).view(b, -1) for t in maps], dim=1)
    pooled = pooled.clone().requires_grad_(True)
    feat = net.img_fc(net.img_bn(pooled))
    tab_raw = [pd.to_numeric(clin.loc[pid, f], errors="coerce") if f in clin.columns else np.nan for f in CF]
    tab = torch.from_numpy(normalize_clinical(tab_raw, meta)[None]).float().to(device)
    tabf = net.tab(tab)
    lin = net.head[-1]
    logit = lin(torch.cat([feat, tabf], dim=1))[0, 0]
    grad, = torch.autograd.grad(logit, pooled)
    return float((grad[0] * v_unit).sum())


# ── build concept-positive / concept-negative example sets (top/bottom tertile) ─────────────
pids_with_concept = [p for p in concept_val if has_dwi(p) and p in clin.index]
vals = np.array([concept_val[p] for p in pids_with_concept])
lo_thr, hi_thr = np.percentile(vals, [100 / 3, 200 / 3])
pos_pool = [p for p, v in zip(pids_with_concept, vals) if v >= hi_thr]
neg_pool = [p for p, v in zip(pids_with_concept, vals) if v <= lo_thr]
rng.shuffle(pos_pool); rng.shuffle(neg_pool)
pos_ex = pos_pool[:args.n_concept]
neg_ex = neg_pool[:args.n_concept]
print(f"concept='{args.concept_feature}' (large acute infarct core): "
      f"{len(pos_ex)} positive / {len(neg_ex)} negative examples "
      f"(tertile cuts: {lo_thr:.0f} / {hi_thr:.0f})")

X = torch.cat([pooled_activation(p) for p in pos_ex + neg_ex], dim=0).cpu().numpy()
y = np.array([1] * len(pos_ex) + [0] * len(neg_ex))
cav = LogisticRegression(max_iter=2000).fit(X, y)
train_acc = cav.score(X, y)
v = cav.coef_[0]
v_unit = torch.from_numpy(v / (np.linalg.norm(v) + 1e-8)).float().to(device)
print(f"CAV linear-probe train accuracy = {train_acc:.3f} (low accuracy = concept not linearly "
      f"separable in this activation space; TCAV score below would not be trustworthy)")

# ── target set: true poor-outcome patients ──────────────────────────────────────────────────
target_pids = [p for p, y_ in ytrue.items() if y_ == 1 and has_dwi(p) and p in clin.index][:args.n_target]
sens = np.array([sensitivity(p, v_unit) for p in target_pids])
tcav_score = float((sens > 0).mean())
print(f"\nTCAV score on {len(target_pids)} true poor-outcome patients = {tcav_score:.3f} "
      f"(fraction where the concept direction increases predicted risk)")

# ── permutation null: random concept labels -> null TCAV score distribution ────────────────
null_scores = []
all_ex = pos_ex + neg_ex
X_all = X  # already computed
for _ in range(args.n_perm):
    y_perm = rng.permutation(y)
    cav_null = LogisticRegression(max_iter=2000).fit(X_all, y_perm)
    v_null = cav_null.coef_[0]
    v_null_unit = torch.from_numpy(v_null / (np.linalg.norm(v_null) + 1e-8)).float().to(device)
    sens_null = np.array([sensitivity(p, v_null_unit) for p in target_pids])
    null_scores.append(float((sens_null > 0).mean()))
null_scores = np.array(null_scores)
pctl = float((null_scores < tcav_score).mean())
print(f"null distribution (n={args.n_perm} random-label CAVs): mean={null_scores.mean():.3f} "
      f"std={null_scores.std():.3f}")
print(f"real TCAV score is at the {pctl:.1%} percentile of the null -> "
      f"{'likely a real concept-outcome alignment' if pctl > 0.95 or pctl < 0.05 else 'not distinguishable from a random direction — inconclusive'}")

pd.DataFrame({
    "record_id": target_pids,
    "sensitivity": sens,
    "concept_aligned": sens > 0,
}).to_csv(os.path.join(args.out_dir, "tcav_sensitivity.csv"), index=False)
pd.DataFrame({"null_tcav_score": null_scores}).to_csv(
    os.path.join(args.out_dir, "tcav_null_distribution.csv"), index=False)
print(f"saved -> {args.out_dir}/{{tcav_sensitivity.csv, tcav_null_distribution.csv}}")
