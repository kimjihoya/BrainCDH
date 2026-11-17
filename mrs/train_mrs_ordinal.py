"""Ordinal mRS (0-6) prediction, ONE independent model per timepoint
(--target dis_mrs|mrs1y|mrs3mo) -- NOT a 4th head bolted onto the existing
binary multi-task model. Separate training run per outcome, same recipe as
the operating per-task binary model (train_mrs_endtoend_fixed.py: AdamW,
SWA, drop=0.6, wd=0.05, unfreeze=1, cosine, TTA), only the head/loss differ.

Why a separate model and not a joint aux head: we already tried adding an
ordinal aux loss INSIDE the binary multi-task training loop (CORN aux task,
code review #9, see train_lightning_multitask.py) -- mRS-itself improved but
the 4 main binary tasks got WORSE (shared gradient interference), so it was
turned off by default. Framed after NYU/Razavian-lab's admission-only
multimodal stroke paper (medRxiv 2026.05.27.26354289), which reports BOTH
binary and ordinal mRS from two separately-trained models (not one shared
head) -- this script follows that structure, so the existing binary
operating checkpoints are untouched.

Loss: CORN ordinal loss (Cao et al. 2020) -- K-1=6 conditional rank logits,
ported from train_lightning_multitask.py's masked_corn_loss/corn_decode
(already used/tested in this repo for the #9 aux-head experiment). NYU's own
paper used a softmax 7-way "soft ordinal cross-entropy" instead; CORN is a
reasonable substitute already validated in this codebase, not a literal
clone of their loss.

TOAST is one-hot encoded (toast_1..toast_7) via codes/shared/clinical_features.py,
same as train_mrs_multitask_toastohe.py -- every model in this project now
treats TOAST consistently as nominal, not ordinal/continuous.

Usage (mirrors train_mrs_endtoend_fixed.py's 3 modes):
    python codes/mrs/train_mrs_ordinal.py --target mrs3mo --gpu 0                      # tr-only OOF
    python codes/mrs/train_mrs_ordinal.py --target mrs3mo --gpu 0 --holdout 1 --seeds 3 # holdout
    python codes/mrs/train_mrs_ordinal.py --target mrs3mo --gpu 0 --save_final 1 --seeds 3  # deployable ckpt
Run from the repository root.
"""
import os, glob, numpy as np, pandas as pd, warnings, argparse, sys
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--target", default="mrs3mo", choices=["dis_mrs", "mrs1y", "mrs3mo"])
ap.add_argument("--gpu", default="0"); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--unfreeze", type=int, default=1); ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--enc_lr", type=float, default=1e-5); ap.add_argument("--head_lr", type=float, default=1e-3)
ap.add_argument("--drop", type=float, default=0.6); ap.add_argument("--wd", type=float, default=5e-2)
ap.add_argument("--swa", type=int, default=1); ap.add_argument("--swa_k", type=int, default=10)
ap.add_argument("--tta", type=int, default=1); ap.add_argument("--cosine", type=int, default=1)
ap.add_argument("--optim", default="adamw")
ap.add_argument("--holdout", type=int, default=0); ap.add_argument("--tag", default="")
ap.add_argument("--save_final", type=int, default=0)
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
import torch, torch.nn as nn, torch.nn.functional as F
import nibabel as nib
from sklearn.model_selection import KFold
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "shared")]
from model import _load_triad
from clinical_features import expand_cf, build_tab_matrix, fit_normalize
import paths
TRIAD_CKPT = paths.TRIAD_CKPT
DWI_DIR = paths.DWI_DIR
dev = "cuda" if torch.cuda.is_available() else "cpu"
K = 7  # mRS 0..6

OUT_ROOT = "new_results/mrs_ordinal"
os.makedirs(OUT_ROOT, exist_ok=True)

clin = pd.read_csv(paths.CLINICAL_CSV, dtype={"record_id": str}, encoding="utf-8-sig").set_index("record_id")
clin["male"] = clin["male"].astype(str).str.strip().str.lower().map({"m": 1.0, "f": 0.0})

v = pd.to_numeric(clin[args.target], errors="coerce"); v = v.where(v != 9)  # 9 = missing sentinel, same as binary scripts
mrs = v.where(v.between(0, 6))  # keep only valid 0-6

CF_BASE = ["age", "male", "sbp", "dbp", "ini_nih", "pre_mrs", "toast", "hx_htn", "hx_dm", "hx_af", "hx_hl",
           "hx_str", "hx_chd", "smok", "ekg_af", "ecg", "wbc", "hb", "hct", "plt", "pt", "bun", "cr", "crp",
           "fbs", "i_glu", "ha1c", "tc", "tg", "hdl", "ldl", "n_ssctri"]
CF = expand_cf(CF_BASE)

pats, ys, vpaths = [], [], []
for dp in sorted(glob.glob(os.path.join(DWI_DIR, "*.nii.gz"))):
    pid = os.path.basename(dp).replace(".nii.gz", "")
    if pid not in mrs.index or np.isnan(mrs[pid]) or pid not in clin.index: continue
    pats.append(pid); ys.append(float(mrs[pid])); vpaths.append(dp)
ys = np.array(ys); pats = np.array(pats)
TAB = build_tab_matrix(clin, pats, CF)
print(f"[{args.target}] cohort={len(ys)}  mRS distribution: " +
      ", ".join(f"{k}={int((ys==k).sum())}" for k in range(7)), flush=True)


def znorm(v):
    m = v > 0; z = np.zeros_like(v, np.float32)
    if m.sum() > 100: z[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-6)
    return z


print("loading DWI volumes...", flush=True)
VOL = np.zeros((len(ys), 1, 96, 96, 96), np.float16)
for i, p in enumerate(vpaths): VOL[i, 0] = znorm(nib.load(p).get_fdata().astype(np.float32))
print("volumes loaded", flush=True)


def augment(xb):
    if np.random.rand() < 0.5: xb = torch.flip(xb, [2])
    if np.random.rand() < 0.5: xb = torch.flip(xb, [3])
    if np.random.rand() < 0.5: xb = torch.flip(xb, [4])
    nr = np.random.randint(0, 4)
    if nr: xb = torch.rot90(xb, nr, [2, 3])
    if np.random.rand() < 0.3: xb = xb + torch.randn_like(xb) * 0.1
    if np.random.rand() < 0.3: xb = xb * float(np.random.uniform(0.8, 1.2))
    return xb


def masked_corn_loss(logits, targets01, num_classes):
    """Ported from train_lightning_multitask.py. targets01 in [0,1] (label/(K-1))."""
    mask = ~torch.isnan(targets01)
    if mask.sum() == 0: return torch.tensor(0.0, device=logits.device, requires_grad=True)
    z = logits[mask]
    y = torch.round(targets01[mask] * (num_classes - 1)).long().clamp(0, num_classes - 1)
    total = z.new_zeros(()); n_terms = 0
    for k in range(num_classes - 1):
        sub = y >= k if k > 0 else torch.ones_like(y, dtype=torch.bool)
        if sub.sum() == 0: continue
        total = total + F.binary_cross_entropy_with_logits(z[sub, k], (y[sub] > k).float())
        n_terms += 1
    return total / max(n_terms, 1)


def corn_class_probs(logits, num_classes):
    """Full per-class distribution P(y=k) derived from CORN's cumulative P(y>k)."""
    p_gt = torch.sigmoid(logits).cumprod(dim=1)        # (B, K-1) = P(y>0),...,P(y>K-2)
    p_gt = torch.cat([torch.ones_like(p_gt[:, :1]), p_gt], dim=1)   # prepend P(y>-1)=1 -> (B, K)
    p_gt = torch.cat([p_gt, torch.zeros_like(p_gt[:, :1])], dim=1)  # append P(y>K-1)=0 -> (B, K+1)
    return (p_gt[:, :-1] - p_gt[:, 1:]).clamp(min=0)    # (B, K): P(y=k) = P(y>k-1) - P(y>k)


def corn_point_estimate(logits, num_classes):
    """Expected value under the CORN-derived distribution (comparable to NYU's expectation estimator)."""
    probs = corn_class_probs(logits, num_classes)
    ranks = torch.arange(num_classes, device=logits.device, dtype=probs.dtype)
    return (probs * ranks).sum(dim=1)


class ORDNet(nn.Module):
    def __init__(s, enc, n_tab, unfreeze_last=1, drop=0.5, k=7):
        super().__init__()
        s.stages = enc.stages; s.nstage = len(s.stages); s.ufz = unfreeze_last
        for i, st in enumerate(s.stages):
            for p in st.parameters(): p.requires_grad = i >= s.nstage - unfreeze_last
        s.img_dim = 256 + 320 + 320
        s.img_bn = nn.BatchNorm1d(s.img_dim)
        s.img_fc = nn.Sequential(nn.Dropout(drop), nn.Linear(s.img_dim, 128), nn.ReLU())
        s.tab = nn.Sequential(nn.Linear(n_tab, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 32), nn.ReLU())
        s.head = nn.Sequential(nn.Dropout(drop), nn.Linear(160, k - 1))  # CORN: K-1 rank logits

    def encode(s, x):
        sk = []
        for i, st in enumerate(s.stages):
            if i < s.nstage - s.ufz:
                with torch.no_grad(): x = st(x)
            else: x = st(x)
            sk.append(x)
        b = sk[0].size(0)
        return torch.cat([F.adaptive_avg_pool3d(t, 1).view(b, -1) for t in sk[-3:]], 1)

    def forward(s, x, tab):
        h = torch.cat([s.img_fc(s.img_bn(s.encode(x))), s.tab(tab)], 1)
        return s.head(h)


def build_opt(enc_p, head_p):
    return torch.optim.AdamW([{"params": enc_p, "lr": args.enc_lr}, {"params": head_p, "lr": args.head_lr}],
                              weight_decay=args.wd)


def run_fold(tr, te, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    enc = _load_triad(TRIAD_CKPT).encoder
    net = ORDNet(enc, TAB.shape[1], args.unfreeze, args.drop, K).to(dev)
    enc_p = [p for p in net.stages.parameters() if p.requires_grad]
    head_p = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("stages")]
    opt = build_opt(enc_p, head_p)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs) if args.cosine else None
    scaler = torch.cuda.amp.GradScaler()
    tabn, mu, sd = fit_normalize(TAB, CF, fit_idx=tr)
    y01 = ys / (K - 1)
    swa_states = []

    def set_train():
        net.train()
        for i, stg in enumerate(net.stages):
            if i < net.nstage - net.ufz:
                for m in stg.modules():
                    if isinstance(m, (nn.BatchNorm3d, nn.InstanceNorm3d)): m.eval()

    for ep in range(args.epochs):
        set_train(); idx = np.random.permutation(tr)
        for s0 in range(0, len(idx), 8):
            bi = idx[s0:s0 + 8]
            if len(bi) < 2: continue
            xb = augment(torch.from_numpy(VOL[bi].astype(np.float32)).to(dev))
            yb = torch.tensor(y01[bi], dtype=torch.float32, device=dev)
            tb = torch.tensor(tabn[bi], dtype=torch.float32, device=dev)
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                out = net(xb, tb); loss = masked_corn_loss(out.float(), yb, K)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if sched: sched.step()
        if args.swa and ep >= args.epochs - args.swa_k:
            swa_states.append({k: v.detach().clone().float() for k, v in net.state_dict().items()})
    if args.swa and swa_states:
        avg = {k: sum(s[k] for s in swa_states) / len(swa_states) for k in swa_states[0]}
        net.load_state_dict(avg)
    flips = [[], [2], [3], [4], [2, 3], [2, 4], [3, 4], [2, 3, 4]] if args.tta else [[]]
    net.eval(); probs_acc = []
    with torch.no_grad(), torch.cuda.amp.autocast():
        for s0 in range(0, len(te), 8):
            bi = te[s0:s0 + 8]
            x0 = torch.from_numpy(VOL[bi].astype(np.float32)).to(dev)
            tb = torch.tensor(tabn[bi], dtype=torch.float32, device=dev)
            acc = 0
            for fl in flips:
                xb = torch.flip(x0, fl) if fl else x0
                acc = acc + corn_class_probs(net(xb, tb).float(), K)
            probs_acc.append((acc / len(flips)).cpu().numpy())
    return np.concatenate(probs_acc, 0)  # (n_te, K) class probabilities


lp = np.load("results/linear_probe_features.npz", allow_pickle=True)
te_ids = set(lp["te_pat_id"].astype(str))
is_te = np.array([p in te_ids for p in pats])
pool = np.where(~is_te)[0]

if args.save_final:
    import json
    out = f"new_results/checkpoints/{args.target}_ordinal_{args.optim}"
    os.makedirs(out, exist_ok=True)
    allidx = np.arange(len(pats))
    _, mu, sd = fit_normalize(TAB, CF)
    y01 = ys / (K - 1)
    for seed in range(args.seeds):
        torch.manual_seed(seed); np.random.seed(seed)
        enc = _load_triad(TRIAD_CKPT).encoder
        net = ORDNet(enc, TAB.shape[1], args.unfreeze, args.drop, K).to(dev)
        enc_p = [p for p in net.stages.parameters() if p.requires_grad]
        head_p = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("stages")]
        opt = build_opt(enc_p, head_p)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        scaler = torch.cuda.amp.GradScaler()
        tabn = np.nan_to_num((TAB - mu) / sd)  # mu/sd already onehot-safe from fit_normalize above
        swa_states = []
        for ep in range(args.epochs):
            net.train()
            for i, stg in enumerate(net.stages):
                if i < net.nstage - net.ufz:
                    for m in stg.modules():
                        if isinstance(m, (nn.BatchNorm3d, nn.InstanceNorm3d)): m.eval()
            ii = np.random.permutation(allidx)
            for s0 in range(0, len(ii), 8):
                bi = ii[s0:s0 + 8]
                if len(bi) < 2: continue
                xb = augment(torch.from_numpy(VOL[bi].astype(np.float32)).to(dev))
                yb = torch.tensor(y01[bi], dtype=torch.float32, device=dev)
                tb = torch.tensor(tabn[bi], dtype=torch.float32, device=dev)
                opt.zero_grad()
                with torch.cuda.amp.autocast():
                    loss = masked_corn_loss(net(xb, tb).float(), yb, K)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step()
            if ep >= args.epochs - args.swa_k:
                swa_states.append({k: v.detach().clone().float() for k, v in net.state_dict().items()})
        avg = {k: sum(s[k] for s in swa_states) / len(swa_states) for k in swa_states[0]}
        net.load_state_dict(avg)
        torch.save(net.state_dict(), f"{out}/model_seed{seed}.pt")
        print(f"  saved seed{seed}", flush=True)
    meta = {"target": args.target, "model": "Triad DWI end-to-end fine-tune (last stage) + clinical fusion, "
            "CORN ordinal head (6 rank logits, mRS 0-6), TOAST one-hot encoded, independent per-timepoint model",
            "optimizer": args.optim, "swa": bool(args.swa), "swa_k": args.swa_k, "drop": args.drop, "wd": args.wd,
            "unfreeze": args.unfreeze, "enc_lr": args.enc_lr, "head_lr": args.head_lr, "epochs": args.epochs,
            "tta": bool(args.tta), "cohort_n": int(len(pats)), "tab_features": CF, "tab_mean": mu.tolist(),
            "tab_std": sd.tolist(), "num_classes": K, "loss": "CORN (Cao et al. 2020)"}
    json.dump(meta, open(f"{out}/metadata.json", "w"), ensure_ascii=False, indent=2)
    print(f"saved ordinal checkpoint -> {out}/ (per-seed weights + metadata)")
    sys.exit(0)

if args.holdout:
    te_idx = np.where(is_te)[0]
    print(f"\n=== [{args.target}] ordinal holdout: train on {len(pool)} -> predict unseen {len(te_idx)} "
          f"({args.seeds} seed(s)) ===", flush=True)
    probs = np.zeros((len(te_idx), K))
    for seed in range(args.seeds):
        probs += run_fold(pool, te_idx, seed); print(f"  seed{seed} done", flush=True)
    probs /= args.seeds
    yte = ys[te_idx]
    pred_mrs = (probs * np.arange(K)).sum(1)
    mae = np.mean(np.abs(pred_mrs - yte))
    from scipy.stats import spearmanr
    rho = spearmanr(pred_mrs, yte)[0]
    print(f"\n★ [{args.target}] ordinal HOLDOUT: n={len(yte)} MAE={mae:.3f} Spearman={rho:.3f}")
    np.savez(f"{OUT_ROOT}/{args.target}_ordinal_holdout{args.tag}.npz",
             pat=pats[te_idx], y=yte, probs=probs, pred_mrs=pred_mrs)
    print(f"saved -> {OUT_ROOT}/{args.target}_ordinal_holdout{args.tag}.npz")
    sys.exit(0)

print(f"[tr-only] holdout excluded: pool={len(pool)}", flush=True)
oof = np.zeros((len(pool), K)); cnt = np.zeros((len(pool), K))
for seed in range(args.seeds):
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(np.arange(len(pool))):
        pred = run_fold(pool[tr], pool[te], seed)
        oof[te] += pred; cnt[te] += 1
    print(f"  seed{seed} done", flush=True)
oof /= np.maximum(cnt, 1)
ypool = ys[pool]
pred_mrs = (oof * np.arange(K)).sum(1)
mae = np.mean(np.abs(pred_mrs - ypool))
from scipy.stats import spearmanr
rho = spearmanr(pred_mrs, ypool)[0]
print(f"\n★ [{args.target}] ordinal OOF (tr-only CV, {args.seeds} seed(s)): n={len(ypool)} MAE={mae:.3f} Spearman={rho:.3f}")
np.savez(f"{OUT_ROOT}/{args.target}_ordinal_oof.npz", pat=pats[pool], y=ypool, probs=oof, pred_mrs=pred_mrs)
print(f"saved -> {OUT_ROOT}/{args.target}_ordinal_oof.npz")
