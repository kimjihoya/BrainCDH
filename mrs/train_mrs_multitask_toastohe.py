"""Same as train_mrs_multitask_test.py (the script that produced the operating
new_results/checkpoints/mrs_multitask_adamw/ checkpoint used throughout XAI/
comparator/Cox analyses), EXCEPT the nominal 7-level `toast` (TOAST etiologic
subtype) column is one-hot encoded (toast_1..toast_7) instead of being fed in
raw and z-scored as if it were continuous/ordinal. toast ranked #5 of 32 by
SHAP |value| (new_results/xai_multitask/shap/clinical_shap_importance.csv),
so this was not a negligible approximation -- see
results/INPUT_VARIABLES.md's own "Categorical (treated as continuous)" note.

Everything else (architecture, hyperparameters, cohort, 3 run modes) is
identical to train_mrs_multitask_test.py; only CF/TAB construction changed
(via codes/shared/clinical_features.py, shared with the xai/ loaders so a
checkpoint's tab_features/tab_mean/tab_std always match what inference code
builds from the raw CSV).

Usage (mirrors the original 3 modes):
    python codes/mrs/train_mrs_multitask_toastohe.py --gpu 0                      # tr-only OOF
    python codes/mrs/train_mrs_multitask_toastohe.py --gpu 1 --holdout 1 --seeds 3  # holdout
    python codes/mrs/train_mrs_multitask_toastohe.py --gpu 2 --save_final 1 --seeds 3  # deployable checkpoint
Run from the repository root.
"""
import os, glob, numpy as np, pandas as pd, warnings, argparse, sys
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--gpu", default="0"); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--unfreeze", type=int, default=1); ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--enc_lr", type=float, default=1e-5); ap.add_argument("--head_lr", type=float, default=1e-3)
ap.add_argument("--drop", type=float, default=0.6); ap.add_argument("--wd", type=float, default=5e-2)
ap.add_argument("--swa", type=int, default=1); ap.add_argument("--swa_k", type=int, default=10)
ap.add_argument("--tta", type=int, default=1); ap.add_argument("--cosine", type=int, default=1)
ap.add_argument("--optim", default="adamw")
ap.add_argument("--holdout", type=int, default=0, help="train on tr-pool with --seeds seeds, predict the held-out test set once")
ap.add_argument("--save_final", type=int, default=0, help="train on the FULL 815-patient cohort, save a deployable multi-task checkpoint")
ap.add_argument("--tag", default="")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
import torch, torch.nn as nn, torch.nn.functional as F
import nibabel as nib
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "shared")]
from model import _load_triad
from clinical_features import expand_cf, build_tab_matrix, fit_normalize
import paths
TRIAD_CKPT = paths.TRIAD_CKPT
DWI_DIR = paths.DWI_DIR
dev = "cuda" if torch.cuda.is_available() else "cpu"

TASKS = ["dis_mrs", "mrs1y", "mrs3mo"]
OUT_ROOT = "toastohe_results/predictions"
os.makedirs(OUT_ROOT, exist_ok=True)

clin = pd.read_csv(paths.CLINICAL_CSV, dtype={"record_id": str}, encoding="utf-8-sig").set_index("record_id")
clin["male"] = clin["male"].astype(str).str.strip().str.lower().map({"m": 1.0, "f": 0.0})

CF_BASE = ["age", "male", "sbp", "dbp", "ini_nih", "pre_mrs", "toast", "hx_htn", "hx_dm", "hx_af", "hx_hl",
           "hx_str", "hx_chd", "smok", "ekg_af", "ecg", "wbc", "hb", "hct", "plt", "pt", "bun", "cr", "crp",
           "fbs", "i_glu", "ha1c", "tc", "tg", "hdl", "ldl", "n_ssctri"]
CF = expand_cf(CF_BASE)  # toast -> toast_1..toast_7, everything else unchanged

label_cols = {}
for t in TASKS:
    v = pd.to_numeric(clin[t], errors="coerce"); v = v.where(v != 9)
    yl = pd.Series(np.nan, index=clin.index); yl[v >= 3] = 1.0; yl[v <= 2] = 0.0
    label_cols[t] = yl

pats, vpaths = [], []
for dp in sorted(glob.glob(os.path.join(DWI_DIR, "*.nii.gz"))):
    pid = os.path.basename(dp).replace(".nii.gz", "")
    if pid not in clin.index: continue
    if all(pid not in label_cols[t].index or np.isnan(label_cols[t][pid]) for t in TASKS): continue
    pats.append(pid); vpaths.append(dp)
pats = np.array(pats)
Y = np.full((len(pats), 3), np.nan, np.float32)
for j, t in enumerate(TASKS):
    Y[:, j] = [label_cols[t].get(p, np.nan) for p in pats]
MASK = ~np.isnan(Y)
print(f"union cohort n={len(pats)}  per-task n: " +
      ", ".join(f"{t}={int(MASK[:,j].sum())} (pos={int(np.nansum(Y[:,j]))})" for j, t in enumerate(TASKS)), flush=True)

TAB = build_tab_matrix(clin, pats, CF)
print(f"tab features: {len(CF)} (toast one-hot expanded from 1 -> 7)", flush=True)


def znorm(v):
    m = v > 0; z = np.zeros_like(v, np.float32)
    if m.sum() > 100: z[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-6)
    return z


print("loading DWI volumes...", flush=True)
VOL = np.zeros((len(pats), 1, 96, 96, 96), np.float16)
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


class MTNet(nn.Module):
    """Same backbone as the single-task FTNet, but 3 independent heads (one per mRS timepoint)."""
    def __init__(s, enc, n_tab, unfreeze_last=1, drop=0.5, n_tasks=3):
        super().__init__()
        s.stages = enc.stages; s.nstage = len(s.stages); s.ufz = unfreeze_last
        for i, st in enumerate(s.stages):
            for p in st.parameters(): p.requires_grad = i >= s.nstage - unfreeze_last
        s.img_dim = 256 + 320 + 320
        s.img_bn = nn.BatchNorm1d(s.img_dim)
        s.img_fc = nn.Sequential(nn.Dropout(drop), nn.Linear(s.img_dim, 128), nn.ReLU())
        s.tab = nn.Sequential(nn.Linear(n_tab, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 32), nn.ReLU())
        s.heads = nn.ModuleList([nn.Sequential(nn.Dropout(drop), nn.Linear(160, 1)) for _ in range(n_tasks)])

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
        return torch.cat([head(h) for head in s.heads], 1)  # (B, 3)


def build_opt(enc_p, head_p):
    return torch.optim.AdamW([{"params": enc_p, "lr": args.enc_lr}, {"params": head_p, "lr": args.head_lr}],
                              weight_decay=args.wd)


def masked_bce(logits, y, mask, pos_w):
    loss = 0.0
    for j in range(3):
        m = mask[:, j]
        if m.sum() < 2: continue
        loss = loss + F.binary_cross_entropy_with_logits(logits[m, j], y[m, j], pos_weight=pos_w[j])
    return loss / 3


def run_fold(tr, te, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    enc = _load_triad(TRIAD_CKPT).encoder
    net = MTNet(enc, TAB.shape[1], args.unfreeze, args.drop).to(dev)
    enc_p = [p for p in net.stages.parameters() if p.requires_grad]
    head_p = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("stages")]
    opt = build_opt(enc_p, head_p)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs) if args.cosine else None
    scaler = torch.cuda.amp.GradScaler()
    pos_w = []
    for j in range(3):
        m = MASK[tr, j]; yt = Y[tr, j][m]
        pos_w.append(torch.tensor([(yt == 0).sum() / max((yt == 1).sum(), 1)], device=dev, dtype=torch.float32))
    tabn, mu, sd = fit_normalize(TAB, CF, fit_idx=tr)
    Yt = np.nan_to_num(Y, nan=0.0)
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
            yb = torch.tensor(Yt[bi], dtype=torch.float32, device=dev)
            mb = torch.tensor(MASK[bi], device=dev)
            tb = torch.tensor(tabn[bi], dtype=torch.float32, device=dev)
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                out = net(xb, tb); loss = masked_bce(out.float(), yb, mb, pos_w)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if sched: sched.step()
        if args.swa and ep >= args.epochs - args.swa_k:
            swa_states.append({k: v.detach().clone().float() for k, v in net.state_dict().items()})
    if args.swa and swa_states:
        avg = {k: sum(s[k] for s in swa_states) / len(swa_states) for k in swa_states[0]}
        net.load_state_dict(avg)
    flips = [[], [2], [3], [4], [2, 3], [2, 4], [3, 4], [2, 3, 4]] if args.tta else [[]]
    net.eval(); ps = []
    with torch.no_grad(), torch.cuda.amp.autocast():
        for s0 in range(0, len(te), 8):
            bi = te[s0:s0 + 8]
            x0 = torch.from_numpy(VOL[bi].astype(np.float32)).to(dev)
            tb = torch.tensor(tabn[bi], dtype=torch.float32, device=dev)
            acc = 0
            for fl in flips:
                xb = torch.flip(x0, fl) if fl else x0
                acc = acc + torch.sigmoid(net(xb, tb)).float()
            ps.append((acc / len(flips)).cpu().numpy())
    return np.concatenate(ps, 0)  # (n_te, 3)


rng = np.random.default_rng(0)
def ci(y, p, n=3000):
    a = []; idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), True)
        if y[b].sum() < 2 or (1 - y[b]).sum() < 2: continue
        a.append(roc_auc_score(y[b], p[b]))
    return np.percentile(a, [2.5, 97.5]) if a else (np.nan, np.nan)


if args.save_final:
    import json
    out = f"new_results/checkpoints/mrs_multitask_{args.optim}_toastohe"
    os.makedirs(out, exist_ok=True)
    allidx = np.arange(len(pats))
    _, mu, sd = fit_normalize(TAB, CF)
    Yt = np.nan_to_num(Y, nan=0.0)
    for seed in range(args.seeds):
        torch.manual_seed(seed); np.random.seed(seed)
        enc = _load_triad(TRIAD_CKPT).encoder
        net = MTNet(enc, TAB.shape[1], args.unfreeze, args.drop).to(dev)
        enc_p = [p for p in net.stages.parameters() if p.requires_grad]
        head_p = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("stages")]
        opt = build_opt(enc_p, head_p)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        scaler = torch.cuda.amp.GradScaler()
        pos_w = []
        for j in range(3):
            m = MASK[:, j]; yt = Y[:, j][m]
            pos_w.append(torch.tensor([(yt == 0).sum() / max((yt == 1).sum(), 1)], device=dev, dtype=torch.float32))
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
                yb = torch.tensor(Yt[bi], dtype=torch.float32, device=dev)
                mb = torch.tensor(MASK[bi], device=dev)
                tb = torch.tensor(tabn[bi], dtype=torch.float32, device=dev)
                opt.zero_grad()
                with torch.cuda.amp.autocast():
                    loss = masked_bce(net(xb, tb).float(), yb, mb, pos_w)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step()
            if ep >= args.epochs - args.swa_k:
                swa_states.append({k: v.detach().clone().float() for k, v in net.state_dict().items()})
        avg = {k: sum(s[k] for s in swa_states) / len(swa_states) for k in swa_states[0]}
        net.load_state_dict(avg)
        torch.save(net.state_dict(), f"{out}/model_seed{seed}.pt")
        print(f"  saved seed{seed}", flush=True)
    meta = {"tasks": TASKS, "model": "Triad DWI end-to-end fine-tune (last stage) + clinical fusion, "
            "shared encoder, 3 independent heads (dis_mrs/mrs1y/mrs3mo) -- multi-task, male-fixed, "
            "TOAST one-hot encoded (toast_1..toast_7) instead of raw/z-scored",
            "optimizer": args.optim, "swa": bool(args.swa), "swa_k": args.swa_k, "drop": args.drop, "wd": args.wd,
            "unfreeze": args.unfreeze, "enc_lr": args.enc_lr, "head_lr": args.head_lr, "epochs": args.epochs,
            "tta": bool(args.tta), "cohort_n": int(len(pats)), "tab_features": CF, "tab_mean": mu.tolist(),
            "tab_std": sd.tolist(),
            "note": "Same as mrs_multitask_adamw/ except toast is one-hot encoded (7 dims) instead of a "
                    "single raw/z-scored integer (nominal variable, no natural order; ranked #5/32 by SHAP "
                    "|value| in the raw-toast version, so this was not a negligible approximation)."}
    json.dump(meta, open(f"{out}/metadata.json", "w"), ensure_ascii=False, indent=2)
    print(f"saved multi-task checkpoint -> {out}/ (per-seed weights + metadata)")
    sys.exit(0)

lp = np.load("results/linear_probe_features.npz", allow_pickle=True)
te_ids = set(lp["te_pat_id"].astype(str))
is_te = np.array([p in te_ids for p in pats])
pool = np.where(~is_te)[0]

if args.holdout:
    te_idx = np.where(is_te)[0]
    print(f"\n=== multi-task holdout: train on {len(pool)} -> predict unseen {len(te_idx)} "
          f"({args.seeds} seed(s)) ===", flush=True)
    pe = np.zeros((len(te_idx), 3))
    for seed in range(args.seeds):
        pe += run_fold(pool, te_idx, seed); print(f"  seed{seed} done", flush=True)
    pe /= args.seeds
    Yte = Y[te_idx]; Mte = MASK[te_idx]
    print(f"\n=== multi-task test results (HOLDOUT, {args.seeds} seed(s)) ===")
    rows = []
    for j, t in enumerate(TASKS):
        m = Mte[:, j]; y = Yte[m, j]; p = pe[m, j]
        a = roc_auc_score(y, p); lo, hi = ci(y, p); apv = average_precision_score(y, p)
        print(f"  {t}: n={int(m.sum())} pos={int(y.sum())}  AUROC={a:.3f} [{lo:.3f},{hi:.3f}] AP={apv:.3f}")
        rows.append({"target": t, "n": int(m.sum()), "n_pos": int(y.sum()), "auroc": round(a, 4),
                     "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "ap": round(apv, 4)})
    pd.DataFrame(rows).to_csv(f"{OUT_ROOT}/multitask_holdout_results{args.tag}.csv", index=False)
    np.savez(f"{OUT_ROOT}/multitask_holdout{args.tag}.npz", pat=pats[te_idx], y=Yte, mask=Mte, pred=pe)
    print(f"\nsaved -> {OUT_ROOT}/multitask_holdout_results{args.tag}.csv")
    sys.exit(0)

print(f"[tr-only] holdout excluded: pool={len(pool)}", flush=True)
Ypool = Y[pool]; Mpool = MASK[pool]

oof = np.zeros((len(pool), 3)); cnt = np.zeros((len(pool), 3))
strat = Ypool[:, 0]  # stratify on dis_mrs (always present in this cohort)
for seed in range(args.seeds):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.arange(len(pool)), strat):
        pred = run_fold(pool[tr], pool[te], seed)
        oof[te] += pred; cnt[te] += 1
    print(f"  seed{seed} done", flush=True)
oof /= np.maximum(cnt, 1)

print("\n=== multi-task test results (tr-only OOF, {} seed(s)) ===".format(args.seeds))
rows = []
for j, t in enumerate(TASKS):
    m = Mpool[:, j]
    y = Ypool[m, j]; p = oof[m, j]
    a = roc_auc_score(y, p); lo, hi = ci(y, p); apv = average_precision_score(y, p)
    print(f"  {t}: n={int(m.sum())} pos={int(y.sum())}  AUROC={a:.3f} [{lo:.3f},{hi:.3f}] AP={apv:.3f}")
    rows.append({"target": t, "n": int(m.sum()), "n_pos": int(y.sum()), "auroc": round(a, 4),
                 "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "ap": round(apv, 4)})

pd.DataFrame(rows).to_csv(f"{OUT_ROOT}/multitask_oof_results.csv", index=False)
np.savez(f"{OUT_ROOT}/multitask_oof.npz", pat=pats[pool], y=Ypool, mask=Mpool, oof=oof)
print(f"\nsaved -> {OUT_ROOT}/multitask_oof_results.csv, multitask_oof.npz")
print("\nCompare against the raw-toast operating checkpoint: dis_mrs/mrs1y/mrs3mo OOF AUROC in "
      "new_results/multitask_test/multitask_oof_results.csv")
