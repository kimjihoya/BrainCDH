"""3-way (train-CV OOF / holdout / extval) scoring of the classical-ML modality
ablation (clinical-only / DWI-only / DWI+clinical fusion), matching the exact
split convention used everywhere else in toastohe_results/ (train_cv_oof vs
holdout_test = the SAME 651/163 patient partition as the deep multitask model,
verified to match toastohe_results/predictions/*_probabilities_by_id.csv's
`split` column 1:1; extval = the external validation cohort).

modality_c_pca_sweep_results_toastohe.py only ever reported a single 5x5-OOF
number computed over the WHOLE internal cohort (train+holdout mixed into one
CV) and never touched extval. This script instead:
  1. train_cv_oof : 5x5 repeated StratifiedKFold OOF, fit on train patients only
  2. holdout      : final pipeline fit on all train patients, scored on the
                    untouched 163 holdout patients
  3. extval       : final pipeline fit on ALL internal patients (train+holdout,
                    "deploy" style, matching how the deep model's extval-facing
                    checkpoint is trained on the full 815 cohort), scored on
                    the external validation cohort
Threshold = Youden on train_cv_oof only (honest, holdout/extval-blind), same
convention as toastohe_results/performance/make_perf_metrics_table_toastohe.py.

DWI features: extval DWI pooled embeddings only exist for gap/max pooling
(toastohe_results/performance/extval_dwi_pooling.npz, 590 external-cohort patients with
usable DWI) -- no gapmax/std cached externally. Per-task best configs from
modality_c_pca_sweep_results_toastohe.csv are reused as-is for clinical_only
and dwi_only (both already restricted to gap/max in that sweep); the mrs3mo
FUSION arm's overall-best pool was "gapmax" (not extval-scorable), so it is
substituted here with "gap" (0.816 vs 0.810 gap/max/gapmax internal 5x5-OOF
AUROC are all within 0.01 of each other -- gap re-selected as the best
extval-compatible pool, not an arbitrary fallback).

Usage: python toastohe_results/ablation/modality_ablation_oof_holdout_extval.py
"""
import sys, os, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [os.path.join(_ROOT, "results", "ablation"), os.path.join(_ROOT, "codes", "shared"),
                os.path.join(_ROOT, "codes")]
from ablation_modality_pooling import load_features, load_labels, oof_auc, bootstrap_ci, block
import ablation_modality_pooling as amp
from clinical_features import expand_cf, build_tab_matrix
import paths

CF_BASE = ["age", "male", "sbp", "dbp", "ini_nih", "pre_mrs", "toast", "hx_htn", "hx_dm", "hx_af", "hx_hl",
           "hx_str", "hx_chd", "smok", "ekg_af", "ecg", "wbc", "hb", "hct", "plt", "pt", "bun", "cr", "crp",
           "fbs", "i_glu", "ha1c", "tc", "tg", "hdl", "ldl", "n_ssctri"]
CF = expand_cf(CF_BASE)

# (modality, pool_or_None, C, pca_dim) -- best extval-scorable config per target,
# taken from modality_c_pca_sweep_results_toastohe.csv (mrs3mo fusion substituted, see docstring)
CONFIGS = {
    "dis_mrs": [("clinical_only", None, 0.10, None),
                ("dwi_only", "gap", 0.03, 20),
                ("dwi_fusion", "max", 0.10, 20)],
    "mrs1y":   [("clinical_only", None, 0.03, None),
                ("dwi_only", "max", 0.03, 50),
                ("dwi_fusion", "max", 0.03, 20)],
    "mrs3mo":  [("clinical_only", None, 0.03, None),
                ("dwi_only", "gap", 0.03, 50),
                ("dwi_fusion", "gap", 0.03, 20)],  # substituted for gapmax, see docstring
}

# ---- internal cohort ----
pat, tab_legacy, t2, pools = load_features()  # pat: 814-ish, tr=train(651)/te=holdout(163)
clin = pd.read_csv(paths.CLINICAL_CSV, dtype={"record_id": str}, encoding="utf-8-sig").set_index("record_id")
tab = build_tab_matrix(clin, pat, CF)
labels = load_labels()

lp = np.load("results/linear_probe_features.npz", allow_pickle=True)
tr_pat_set = set(lp["tr_pat_id"].astype(str))
te_pat_set = set(lp["te_pat_id"].astype(str))

# ---- external validation cohort ----
ext_npz = np.load("toastohe_results/performance/extval_dwi_pooling.npz", allow_pickle=True)
ext_pat_dwi = ext_npz["pat"].astype(str)
ext_pools = {"gap": ext_npz["gap"], "max": ext_npz["max"]}
ext_clin_df = pd.read_csv("toastohe_results/ml_dataset/clinical_38var_extval.csv", dtype={"record_id": str}).set_index("record_id")


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def score(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    auc = roc_auc_score(y, p) if len(set(y.tolist())) >= 2 else np.nan
    if auc == auc:
        lo, hi = bootstrap_ci(y, p); ci = f"{lo:.3f}-{hi:.3f}"
    else:
        ci = "n/a"
    return {"n": len(y), "n_events": int(y.sum()), "threshold(Youden)": round(thr, 3),
            "Sensitivity": round(sens, 3) if sens == sens else np.nan,
            "Specificity": round(spec, 3) if spec == spec else np.nan,
            "Accuracy": round((tp + tn) / len(y), 3),
            "Balanced accuracy": round(np.nanmean([sens, spec]), 3),
            "AUROC": round(auc, 3) if auc == auc else np.nan, "95% CI": ci}


def fit_predict(train_blocks, train_y, eval_blocks, C):
    Xtr = np.concatenate(train_blocks, 1); Xev = np.concatenate(eval_blocks, 1)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
    clf.fit(Xtr, train_y)
    return clf.predict_proba(Xev)[:, 1]


rows = []
for target, configs in CONFIGS.items():
    yl = labels[target]
    y_full = np.array([yl[p] if p in yl.index else np.nan for p in pat])
    mask = ~np.isnan(y_full); idx = np.where(mask)[0]; y = y_full[idx].astype(int)
    pat_lab = pat[idx]

    train_pos = np.array([i for i, p in enumerate(pat_lab) if p in tr_pat_set])
    hold_pos = np.array([i for i, p in enumerate(pat_lab) if p in te_pat_set])
    assert len(train_pos) + len(hold_pos) == len(idx)

    # extval patients: label available (from ml_dataset csv) AND DWI available (ext_pools)
    y_ext_series = ext_clin_df[target]
    ext_idx = [i for i, p in enumerate(ext_pat_dwi)
               if p in y_ext_series.index and not pd.isna(y_ext_series.loc[p])]
    ext_pat_used = ext_pat_dwi[ext_idx]
    y_ext = y_ext_series.loc[ext_pat_used].to_numpy().astype(int)
    ext_tab = build_tab_matrix(ext_clin_df, ext_pat_used, CF)

    print(f"\n=== {target}  internal train={len(train_pos)} holdout={len(hold_pos)}  extval n={len(y_ext)} ===")

    for modality, pool, C, pca_dim in configs:
        amp.C = C
        if modality == "clinical_only":
            blocks_full = [tab[idx]]; ext_blocks_full = [ext_tab]; pca_flags = [False]
        elif modality == "dwi_only":
            blocks_full = [pools[pool][idx]]; ext_blocks_full = [ext_pools[pool][ext_idx]]; pca_flags = [True]
        else:  # dwi_fusion
            blocks_full = [pools[pool][idx], tab[idx]]
            ext_blocks_full = [ext_pools[pool][ext_idx], ext_tab]
            pca_flags = [True, False]
        amp.PCA_DIM = pca_dim if pca_dim else 50

        # (1) train-CV OOF
        p_oof = oof_auc(y[train_pos], [b[train_pos] for b in blocks_full], pca_flags)
        thr = youden(y[train_pos], p_oof)

        # (2) holdout: fit on train_pos, transform+predict on hold_pos (same internal arrays)
        tr_parts, ev_parts = [], []
        for Xb, do_pca in zip(blocks_full, pca_flags):
            bt, be = block(Xb, train_pos, hold_pos, amp.PCA_DIM, do_pca)
            tr_parts.append(bt); ev_parts.append(be)
        p_hold = fit_predict(tr_parts, y[train_pos], ev_parts, C)

        # (3) extval: fit on ALL internal (idx), transform+predict on extval patients
        tr_parts, ev_parts = [], []
        for Xb_int, Xb_ext, do_pca in zip(blocks_full, ext_blocks_full, pca_flags):
            Xfull = np.concatenate([Xb_int, Xb_ext], 0)
            ti = np.arange(len(Xb_int)); ei = np.arange(len(Xb_int), len(Xb_int) + len(Xb_ext))
            bt, be = block(Xfull, ti, ei, amp.PCA_DIM, do_pca)
            tr_parts.append(bt); ev_parts.append(be)
        p_ext = fit_predict(tr_parts, y, ev_parts, C)

        for split_name, yy, pp in [("Internal train-CV (OOF)", y[train_pos], p_oof),
                                     ("Holdout", y[hold_pos], p_hold),
                                     ("Extval", y_ext, p_ext)]:
            r = score(yy, pp, thr)
            r2 = {"target": target, "modality": modality, "pool": pool, "C": C, "pca_dim": pca_dim,
                  "split": split_name, **r}
            rows.append(r2)
            print(f"  {modality:14s} {str(pool):5s} {split_name:24s} "
                  f"n={r['n']:4d} ev={r['n_events']:3d}  AUROC={r['AUROC']}  "
                  f"Sens={r['Sensitivity']}  Spec={r['Specificity']}  BalAcc={r['Balanced accuracy']}")

out = pd.DataFrame(rows)
cols = ["target", "modality", "pool", "C", "pca_dim", "split", "n", "n_events", "threshold(Youden)",
        "Sensitivity", "Specificity", "Accuracy", "Balanced accuracy", "AUROC", "95% CI"]
out = out[cols]
out.to_csv("toastohe_results/ablation/modality_ablation_oof_holdout_extval.csv", index=False)
print("\nsaved -> toastohe_results/ablation/modality_ablation_oof_holdout_extval.csv")
