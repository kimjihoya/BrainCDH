"""Add sensitivity/specificity/accuracy/balanced-accuracy (Youden threshold,
same convention as toastohe_results/performance/make_perf_metrics_table_toastohe.py)
to the best-AUROC config per (target, modality) already found in
modality_c_pca_sweep_results_toastohe.csv. The sweep script computed p (OOF
probability) in-memory and only kept auroc/ap -- this reruns oof_auc() just for
the winning configs to get p back and score it properly.

Usage: python toastohe_results/ablation/modality_c_pca_sweep_metrics_toastohe.py
"""
import sys, os, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [os.path.join(_ROOT, "results", "ablation"), os.path.join(_ROOT, "codes", "shared"),
                os.path.join(_ROOT, "codes")]
from ablation_modality_pooling import load_features, load_labels, oof_auc, bootstrap_ci
import ablation_modality_pooling as amp
from clinical_features import expand_cf, build_tab_matrix
import paths

CLINICAL_CSV = paths.CLINICAL_CSV
CF_BASE = ["age", "male", "sbp", "dbp", "ini_nih", "pre_mrs", "toast", "hx_htn", "hx_dm", "hx_af", "hx_hl",
           "hx_str", "hx_chd", "smok", "ekg_af", "ecg", "wbc", "hb", "hct", "plt", "pt", "bun", "cr", "crp",
           "fbs", "i_glu", "ha1c", "tc", "tg", "hdl", "ldl", "n_ssctri"]
CF = expand_cf(CF_BASE)

BEST_POOL = {"dis_mrs": "max", "mrs1y": "max", "mrs3mo": "gapmax"}
DWI_ONLY_BEST_POOL = {"dis_mrs": "gap", "mrs1y": "max", "mrs3mo": "gap"}

sweep = pd.read_csv("toastohe_results/ablation/modality_c_pca_sweep_results_toastohe.csv")
best = sweep.loc[sweep.groupby(["target", "modality"])["auroc"].idxmax()]

pat, tab_legacy, t2, pools = load_features()
clin = pd.read_csv(CLINICAL_CSV, dtype={"record_id": str}, encoding="utf-8-sig").set_index("record_id")
tab = build_tab_matrix(clin, pat, CF)
labels = load_labels()


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def metrics_row(target, modality, C, pca_dim, y, p):
    thr = youden(y, p)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn); spec = tn / (tn + fp)
    auc = roc_auc_score(y, p); lo, hi = bootstrap_ci(y, p)
    return {"target": target, "modality": modality, "C": C, "pca_dim": pca_dim,
            "n": len(y), "n_pos": int(y.sum()), "threshold(Youden)": round(thr, 3),
            "Sensitivity": round(sens, 3), "Specificity": round(spec, 3),
            "Accuracy": round((tp + tn) / len(y), 3), "Balanced accuracy": round((sens + spec) / 2, 3),
            "AUROC": round(auc, 3), "95% CI": f"{lo:.3f}-{hi:.3f}"}


rows = []
for target in ["dis_mrs", "mrs1y", "mrs3mo"]:
    yl = labels[target]
    y_full = np.array([yl[p_] if p_ in yl.index else np.nan for p_ in pat])
    mask = ~np.isnan(y_full); idx = np.where(mask)[0]; y = y_full[idx].astype(int)

    dwi_pool = DWI_ONLY_BEST_POOL[target]; fus_pool = BEST_POOL[target]
    for _, r in best[best["target"] == target].iterrows():
        modality, C, pca_dim = r["modality"], r["C"], r["pca_dim"]
        amp.C = C
        if modality == "clinical_only":
            amp.PCA_DIM = 50  # unused (pca_flags=[False])
            p = oof_auc(y, [tab[idx]], [False])
        elif modality.startswith("dwi_only"):
            amp.PCA_DIM = int(pca_dim)
            p = oof_auc(y, [pools[dwi_pool][idx]], [True])
        else:  # dwi_fusion_*
            amp.PCA_DIM = int(pca_dim)
            p = oof_auc(y, [pools[fus_pool][idx], tab[idx]], [True, False])
        rows.append(metrics_row(target, modality, C, pca_dim, y, p))
        print(rows[-1], flush=True)

out = pd.DataFrame(rows)
cols = ["target", "modality", "C", "pca_dim", "n", "n_pos", "threshold(Youden)",
        "Sensitivity", "Specificity", "Accuracy", "Balanced accuracy", "AUROC", "95% CI"]
out = out[cols]
out.to_csv("toastohe_results/ablation/modality_c_pca_sweep_metrics_toastohe.csv", index=False)
print("\n" + out.to_string(index=False))
print("\nsaved -> toastohe_results/ablation/modality_c_pca_sweep_metrics_toastohe.csv")
