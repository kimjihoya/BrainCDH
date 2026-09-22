"""Multimodal Integrated Gradients for the operating mRS model.

Implemented from scratch (no captum dependency — not in requirements.txt) since IG is a
short Riemann-sum loop: interpolate linearly from a baseline to the real input, average the
gradient of the logit along that path, and scale by (input - baseline).

    IG(x) = (x - x0) * (1/S) * sum_{s=1..S} d(logit)/dx |_{x0 + (s/S)*(x - x0)}

Requires `net(..., grad_all=True)`: the operating forward wraps the frozen
encoder stages in `torch.no_grad()` (see ft_model.py._skips), which severs
the autograd graph from the input pixels entirely — any input-level
gradient method (IG included) silently fails with "tensor not used in the
graph" unless grad_all=True keeps every stage differentiable. Grad-CAM
doesn't hit this since it only needs gradient w.r.t. the last (already
unfrozen) stage's activation, not all the way back to the input.

Baselines:
  - DWI:      all-zero volume. The training-time transform is per-volume z-score over brain
              voxels (NormalizeIntensityd), so zero is "average brain intensity", a reasonable
              "featureless scan" reference — same convention as the ghost-feature check in
              modality_dropout.py and the ADC-registration-free scalars.
  - clinical: the all-zero *normalized* vector, i.e. each continuous feature at its train-set
              mean (see normalize_clinical) — "a typical patient" reference.

The DWI and clinical paths are interpolated jointly (same alpha at each step), which is the
standard multimodal-IG extension: it makes IG's completeness axiom hold across the whole model,
not per-branch.

Outputs, per patient:
  - `{pid}_ig.nii.gz`   3D image-IG saliency map (same affine/orientation as occlusion_saliency.py
                        outputs, so it can be overlaid the same way and visually compared)
  - a row in `ig_clinical.csv` with per-feature clinical IG attributions
  - a completeness-axiom check: sum(IG_image) + sum(IG_clinical) should equal
    logit(x) - logit(baseline). The reported delta is a numerical-accuracy diagnostic (large
    delta => raise --steps); it is NOT a hyperparameter to tune away, just a sanity bound.

This is a complement to occlusion (the primary, model-faithful saliency method for this GAP-global
model — see occlusion_saliency.py's docstring) and Grad-CAM (illustrative only): agreement between
IG and occlusion on the same lesion is a robustness check, disagreement flags a method-specific
artifact rather than a ground-truth conflict.

Usage:
    python xai/integrated_gradients.py --gpu 0 --pat auto --topk 12 --steps 50
Run from the repository root.
"""
import os, sys, argparse, numpy as np, pandas as pd, nibabel as nib, torch

sys.path.insert(0, os.path.dirname(__file__))
from ft_model import load_operating_model, normalize_clinical, load_clinical_csv  # also puts repo root on sys.path
import paths

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", default="0")
ap.add_argument("--ckpt_dir", default="checkpoints/mrs_e2e_adamw")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--pat", default="auto")
ap.add_argument("--topk", type=int, default=12)
ap.add_argument("--steps", type=int, default=50, help="Riemann-sum steps along the interpolation path")
ap.add_argument("--batch", type=int, default=10, help="interpolation steps per forward batch")
ap.add_argument("--out_dir", default="results/xai/ig")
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


def znorm(v):
    m = v > 0; z = np.zeros_like(v, np.float32)
    if m.sum() > 100: z[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-6)
    return z


def logit_of(net, x, tab):
    return net(x, tab, grad_all=True)[0, 0]


def integrated_gradients(net, x0_img, x_img, x0_tab, x_tab, steps, batch):
    """Returns (ig_img (1,1,96,96,96), ig_tab (n_tab,), logit_baseline, logit_input)."""
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=device).view(-1, 1, 1, 1, 1)
    grad_img_sum = torch.zeros_like(x_img)
    grad_tab_sum = torch.zeros_like(x_tab)
    for i in range(0, steps, batch):
        a = alphas[i:i + batch]                                   # (b,1,1,1,1)
        b = a.size(0)
        interp_img = x0_img + a * (x_img - x0_img)                # (b,1,96,96,96)
        interp_tab = x0_tab + a.view(b, 1) * (x_tab - x0_tab)      # (b,n_tab)
        interp_img = interp_img.clone().requires_grad_(True)
        interp_tab = interp_tab.clone().requires_grad_(True)
        logits = net(interp_img, interp_tab, grad_all=True).sum()
        g_img, g_tab = torch.autograd.grad(logits, [interp_img, interp_tab])
        grad_img_sum += g_img.sum(dim=0, keepdim=True)
        grad_tab_sum += g_tab.sum(dim=0, keepdim=True)
    avg_grad_img = grad_img_sum / steps
    avg_grad_tab = grad_tab_sum / steps
    ig_img = (x_img - x0_img) * avg_grad_img
    ig_tab = (x_tab - x0_tab) * avg_grad_tab
    with torch.no_grad():
        l_base = float(logit_of(net, x0_img, x0_tab))
        l_input = float(logit_of(net, x_img, x_tab))
    return ig_img.detach(), ig_tab.detach()[0], l_base, l_input


def run(pid):
    img = nib.load(os.path.join(args.dwi_dir, f"{pid}.nii.gz"))
    base = znorm(img.get_fdata().astype(np.float32))
    x_img = torch.from_numpy(base[None, None]).float().to(device)
    x0_img = torch.zeros_like(x_img)  # all-zero baseline (see module docstring)

    tab_raw = [pd.to_numeric(clin.loc[pid, f], errors="coerce") if f in clin.columns else np.nan for f in CF]
    x_tab = torch.from_numpy(normalize_clinical(tab_raw, meta)[None]).float().to(device)
    x0_tab = torch.zeros_like(x_tab)

    ig_imgs, ig_tabs, deltas = [], [], []
    for net in nets:
        for p in net.parameters(): p.requires_grad_(False)  # IG only needs input grad, not param grad
        ig_img, ig_tab, l_base, l_input = integrated_gradients(
            net, x0_img, x_img, x0_tab, x_tab, args.steps, args.batch)
        completeness_delta = float(ig_img.sum() + ig_tab.sum()) - (l_input - l_base)
        ig_imgs.append(ig_img.cpu().numpy()[0, 0])
        ig_tabs.append(ig_tab.cpu().numpy())
        deltas.append(completeness_delta)

    ig_img_mean = np.mean(ig_imgs, axis=0)
    ig_tab_mean = np.mean(ig_tabs, axis=0)
    sal = np.clip(ig_img_mean, 0, None)     # keep positive-evidence voxels, same convention as occlusion
    sal = sal / (sal.max() + 1e-8)
    nib.save(nib.Nifti1Image(sal.astype(np.float32), img.affine),
              os.path.join(args.out_dir, f"{pid}_ig.nii.gz"))
    print(f"  {pid}: mean|completeness_delta|={np.mean(np.abs(deltas)):.4f} "
          f"(raise --steps if this is not small relative to the logit scale)")
    return {"record_id": pid, **{f"ig_{f}": round(float(v), 5) for f, v in zip(CF, ig_tab_mean)},
            "completeness_delta": round(float(np.mean(deltas)), 5)}


if args.pat != "auto":
    pids = [args.pat]
else:
    oof = np.load("results/mrs/finetune_mrs2_tronly_adamw_oof.npz", allow_pickle=True)
    order = np.argsort(oof["oof"])[::-1]
    avail = {os.path.basename(p).replace(".nii.gz", "") for p in os.listdir(args.dwi_dir)}
    pids = [p for p in oof["pat"][order].astype(str) if p in avail][:args.topk]

print(f"Integrated Gradients on {len(pids)} patient(s), steps={args.steps} -> {args.out_dir}")
rows = []
for pid in pids:
    try:
        rows.append(run(pid))
    except Exception as e:
        print(f"  {pid}: skipped ({e})")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out_dir, "ig_clinical.csv"), index=False)

ig_cols = [c for c in df.columns if c.startswith("ig_")]
ranking = df[ig_cols].abs().mean().sort_values(ascending=False)
print("\nmean |IG| clinical feature ranking (top 10) — compare against shap_clinical.py's ranking:")
for feat, val in ranking.head(10).items():
    print(f"  {feat.replace('ig_', ''):12s} {val:.4f}")
print(f"saved -> {args.out_dir}/ig_clinical.csv, {args.out_dir}/*_ig.nii.gz")
