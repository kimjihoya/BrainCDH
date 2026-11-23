"""Modality ablation (clinical-only / DWI-only / DWI+clinical fusion), C x
PCA-dim robustness sweep, for the 3 mRS targets.

Rebuilds the clinical matrix with the project-standard 38-feature
TOAST-one-hot-encoded CF list (via codes/shared/clinical_features.py),
matching the operating multitask checkpoint. The frozen
DWI (Triad) / T2 (BrainIAC) pooled embeddings are reused unchanged from the
cached npz -- imaging features don't depend on clinical feature encoding.

CPU-only (LogisticRegression), no GPU needed -- runs alongside the GPU
hyperparameter-ablation queue.

Usage: python toastohe_results/ablation/modality_c_pca_sweep.py
"""
import sys, os, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [os.path.join(_ROOT, "results", "ablation"), os.path.join(_ROOT, "codes", "shared"),
                os.path.join(_ROOT, "codes")]
from ablation_modality_pooling import load_features, load_labels, oof_auc, bootstrap_ci
import ablation_modality_pooling as amp
from clinical_features import expand_cf, build_tab_matrix
import paths

OUT_CSV = "toastohe_results/ablation/modality_c_pca_sweep_results_toastohe.csv"
CLINICAL_CSV = paths.CLINICAL_CSV

CF_BASE = ["age", "male", "sbp", "dbp", "ini_nih", "pre_mrs", "toast", "hx_htn", "hx_dm", "hx_af", "hx_hl",
           "hx_str", "hx_chd", "smok", "ekg_af", "ecg", "wbc", "hb", "hct", "plt", "pt", "bun", "cr", "crp",
           "fbs", "i_glu", "ha1c", "tc", "tg", "hdl", "ldl", "n_ssctri"]
CF = expand_cf(CF_BASE)  # 32 -> 38 (toast -> toast_1..toast_7)

# per-target best pool, same winners as the raw-toast ablation_modality_pooling.py run
# (imaging-side pooling choice is independent of clinical encoding, unchanged)
BEST_POOL = {"dis_mrs": "max", "mrs1y": "max", "mrs3mo": "gapmax"}
DWI_ONLY_BEST_POOL = {"dis_mrs": "gap", "mrs1y": "max", "mrs3mo": "gap"}

C_GRID = [0.03, 0.1, 0.3, 1.0]
PCA_GRID = [20, 50, 80]


def main():
    pat, tab_legacy, t2, pools = load_features()
    clin = pd.read_csv(CLINICAL_CSV, dtype={"record_id": str}, encoding="utf-8-sig").set_index("record_id")
    tab = build_tab_matrix(clin, pat, CF)  # one-hot-encoded 38-feature matrix, replaces the cached 27-feature one
    print(f"tab rebuilt: {tab_legacy.shape} (legacy, raw toast) -> {tab.shape} (one-hot encoded)", flush=True)

    labels = load_labels()
    rows = []

    for target in ["dis_mrs", "mrs1y", "mrs3mo"]:
        yl = labels[target]
        y_full = np.array([yl[p] if p in yl.index else np.nan for p in pat])
        mask = ~np.isnan(y_full); idx = np.where(mask)[0]; y = y_full[idx].astype(int)
        print(f"\n=== {target}  n={len(y)} pos={int(y.sum())} ===", flush=True)

        for C in C_GRID:
            amp.C = C
            p = oof_auc(y, [tab[idx]], [False])
            auc = roc_auc_score(y, p); lo, hi = bootstrap_ci(y, p)
            print(f"  clinical_only        C={C:<5} AUROC={auc:.3f} [{lo:.3f},{hi:.3f}]", flush=True)
            rows.append({"target": target, "modality": "clinical_only", "C": C, "pca_dim": None,
                          "auroc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                          "ap": round(average_precision_score(y, p), 4), "n": len(y), "n_pos": int(y.sum())})

        dwi_pool = DWI_ONLY_BEST_POOL[target]
        fus_pool = BEST_POOL[target]
        for modality, blocks_fn, pool_name in [
            ("dwi_only", lambda pd_: [pools[dwi_pool][idx]], dwi_pool),
            ("dwi_fusion", lambda pd_: [pools[fus_pool][idx], tab[idx]], fus_pool),
        ]:
            pca_flags = [True] if modality == "dwi_only" else [True, False]
            for pd_ in PCA_GRID:
                for C in C_GRID:
                    amp.C = C; amp.PCA_DIM = pd_
                    p = oof_auc(y, blocks_fn(pd_), pca_flags)
                    auc = roc_auc_score(y, p); lo, hi = bootstrap_ci(y, p)
                    print(f"  {modality}({pool_name})  pca={pd_:<3} C={C:<5} AUROC={auc:.3f} "
                          f"[{lo:.3f},{hi:.3f}]", flush=True)
                    rows.append({"target": target, "modality": f"{modality}_{pool_name}", "C": C,
                                  "pca_dim": pd_, "auroc": round(auc, 4), "ci_lo": round(lo, 4),
                                  "ci_hi": round(hi, 4), "ap": round(average_precision_score(y, p), 4),
                                  "n": len(y), "n_pos": int(y.sum())})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nsaved {OUT_CSV}  ({len(df)} rows)", flush=True)


if __name__ == "__main__":
    main()
