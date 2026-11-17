"""Shared helper so every script that builds the 32-feature clinical tabular vector
(training scripts AND xai/ft_model_mt.py inference-time loaders) expands the
nominal 7-level `toast` column (TOAST etiologic subtype -- no natural order,
previously fed in raw as a single z-scored integer, see
new_results/xai_multitask/shap/clinical_shap_importance.csv: toast ranks #5 by
SHAP |value|, so the ordinal-treatment approximation was not negligible) into
7 one-hot indicator columns the SAME way everywhere, so a checkpoint's saved
`tab_features`/`tab_mean`/`tab_std` always lines up with what inference code
builds from the raw CSV.

Usage:
    from clinical_features import expand_cf, build_tab_row
    CF = expand_cf(CF_BASE)                       # "toast" -> toast_1..toast_7
    row = build_tab_row(clin.loc[pid], CF)         # same order as expand_cf
"""
import numpy as np
import pandas as pd

TOAST_LEVELS = [1, 2, 3, 4, 5, 6, 7]


def expand_cf(cf_base):
    """Replace 'toast' with toast_1..toast_7 one-hot columns, order preserved."""
    out = []
    for f in cf_base:
        if f == "toast":
            out.extend([f"toast_{k}" for k in TOAST_LEVELS])
        else:
            out.append(f)
    return out


def build_tab_row(clin_row, cf_expanded):
    """Build one patient's raw (pre-normalization) tabular vector, NaN for missing.
    `clin_row` is a pandas Series (one row of the clinical CSV), `cf_expanded` is
    the output of expand_cf(). toast_k = 1.0 if toast==k, 0.0 if toast is a valid
    OTHER level, NaN if toast itself is missing (so it z-scores/nan_to_num's the
    same way every other missing field does, rather than silently meaning
    "definitely not this subtype")."""
    toast_raw = pd.to_numeric(clin_row["toast"], errors="coerce") if "toast" in clin_row.index else np.nan
    vals = []
    for f in cf_expanded:
        if f.startswith("toast_"):
            k = int(f.split("_")[1])
            vals.append(np.nan if pd.isna(toast_raw) else float(toast_raw == k))
        else:
            vals.append(pd.to_numeric(clin_row[f], errors="coerce") if f in clin_row.index else np.nan)
    return vals


def build_tab_matrix(clin_df, pats, cf_expanded):
    """Vectorized build_tab_row over a list of patient ids -> (n, len(cf_expanded)) float array."""
    return np.array([build_tab_row(clin_df.loc[p], cf_expanded) for p in pats], float)


def onehot_mask(cf_expanded):
    """Boolean mask, True for one-hot dummy columns (toast_*). These must NOT be
    z-scored like the continuous columns: toast_7 is ~8/988 patients, so a 5-fold
    (or stratified) CV split can produce a fold where that column is constant 0 in
    the training subset -> std~1e-6 -> any test patient with toast_7=1 gets a
    ~1e6-scale normalized input -> exploding activations -> NaN weights. Keep
    one-hot columns as raw 0/1 (NaN -> 0), normalize everything else as usual."""
    return np.array([f.startswith("toast_") for f in cf_expanded])


def fit_normalize(tab, cf_expanded, fit_idx=None):
    """mu/sd computed on tab[fit_idx] (or all rows if fit_idx is None), continuous
    columns only; one-hot columns get mu=0, sd=1 (i.e. passed through raw, just
    NaN->0). Returns (tabn_full, mu, sd) where tabn_full is nan_to_num((tab-mu)/sd)
    for ALL rows of `tab` (so callers can reuse it for held-out rows too)."""
    oh = onehot_mask(cf_expanded)
    src = tab if fit_idx is None else tab[fit_idx]
    mu = np.nanmean(src, 0); mu = np.where(np.isnan(mu), 0, mu)
    sd = np.nanstd(src, 0) + 1e-6
    mu = np.where(oh, 0.0, mu); sd = np.where(oh, 1.0, sd)
    tabn = np.nan_to_num((tab - mu) / sd)
    return tabn, mu, sd
