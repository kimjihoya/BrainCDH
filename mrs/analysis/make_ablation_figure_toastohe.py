"""Publication figure summarizing both ablation studies for the 3 mRS targets,
using the TOAST-one-hot-encoded clinical feature set:
  (A) modality ablation (clinical / DWI-only / DWI+clinical fusion / our e2e
      model), best hyperparameters from the C/PCA robustness sweep for the
      frozen configs (toastohe_results/ablation/modality_c_pca_sweep_results_toastohe.csv)
  (B) e2e fine-tune hyperparameter sensitivity, small-multiples style -- now
      ALL 3 targets (dis_mrs/mrs1y/mrs3mo, not just mrs1y/dis_mrs) and 14
      one-factor-at-a-time levers (the original 11 plus 3 new: enc_lr x0.2,
      class-balance off, 5-seed ensemble), from
      toastohe_results/ablation/e2e_hparam_results_toastohe.csv

Palette: dataviz skill's validated categorical palette (light mode).
Usage: python toastohe_results/ablation/make_ablation_figure_toastohe.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
MUTED_INK, SEC_INK, GRID, BASELINE_LINE, SURFACE = (
    "#898781", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb")
PRIMARY_INK = "#0b0b0b"

import os
# Helvetica.ttf is not redistributed with this repo (licensed font); drop your
# own copy next to this script to match the paper figures exactly; otherwise
# this falls back to matplotlib's default sans-serif.
FONT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Helvetica.ttf")
if os.path.exists(FONT_PATH):
    fm.fontManager.addfont(FONT_PATH)
    FONT_NAME = fm.FontProperties(fname=FONT_PATH).get_name()
else:
    FONT_NAME = "Helvetica"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT_NAME],
    "axes.edgecolor": BASELINE_LINE,
    "axes.labelcolor": PRIMARY_INK,
    "text.color": PRIMARY_INK,
    "xtick.color": SEC_INK,
    "ytick.color": SEC_INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})

# ============================================================
# Panel A data (toastohe_results/ablation/modality_c_pca_sweep_results_toastohe.csv,
# best C/PCA config per modality; "ours" = this ablation's own single-task
# e2e baseline row, same convention as the raw-toast figure)
# ============================================================
TARGETS = ["mrs3mo", "mrs1y", "dis_mrs"]
TARGET_LABEL = {"dis_mrs": "Discharge mRS", "mrs1y": "1-year mRS", "mrs3mo": "3-month mRS"}

panelA = {
    "dis_mrs":  {"clinical": (0.8357, 0.8060, 0.8651), "dwi": (0.7514, 0.7156, 0.7859), "fusion": (0.8406, 0.8115, 0.8687), "ours": (0.8331, 0.7991, 0.8657)},
    "mrs1y":    {"clinical": (0.8418, 0.8028, 0.8776), "dwi": (0.7894, 0.7443, 0.8351), "fusion": (0.8527, 0.8169, 0.8878), "ours": (0.8387, 0.7981, 0.8765)},
    "mrs3mo":   {"clinical": (0.7957, 0.7526, 0.8370), "dwi": (0.7568, 0.7138, 0.7992), "fusion": (0.8147, 0.7787, 0.8512), "ours": (0.7991, 0.7512, 0.8423)},
}

# ============================================================
# Panel B data: e2e hyperparameter ablation, small multiples, all 3 targets
# ============================================================
df = pd.read_csv("toastohe_results/ablation/e2e_hparam_results_toastohe.csv")
df["lever_tag"] = df["tag"].str.lstrip("_")


def get(target, tag):
    r = df[(df.target == target) & (df.lever_tag == tag)].iloc[0]
    return r.auroc, r.ci_lo, r.ci_hi


BASE_TAG = "baseline"
# (panel title, [(x label, tag), ...]) -- x[0] is always the operating baseline
LEVERS = [
    ("Optimizer", [("AdamW", BASE_TAG), ("RAdam", "optim_radam"), ("SGD", "optim_sgd")]),
    ("Ensemble size", [("3 seeds", BASE_TAG), ("1 seed", "seeds1"), ("5 seeds", "seeds5")]),
    ("Test-time aug.", [("on", BASE_TAG), ("off", "tta_off")]),
    ("SWA", [("on", BASE_TAG), ("off", "swa_off")]),
    ("SWA window", [("10 ep", BASE_TAG), ("20 ep", "swak20")]),
    ("Unfreeze depth", [("1 stage", BASE_TAG), ("2 stages", "unfreeze2")]),
    ("Regularization", [("drop .6 / wd .05", BASE_TAG), ("drop .3 / wd .01", "lighter_reg")]),
    ("Encoder LR", [("1e-5", BASE_TAG), ("2e-6 (0.2x)", "enclr0.2x"), ("5e-5 (5x)", "enclr5x")]),
    ("Head LR", [("1e-3", BASE_TAG), ("3e-3", "headlr3x")]),
    ("LR schedule", [("cosine", BASE_TAG), ("constant", "cosine_off")]),
    ("Class balance", [("pos_weight on", BASE_TAG), ("off (plain BCE)", "posw_off")]),
]

# ============================================================
# Figure
# ============================================================
fig = plt.figure(figsize=(15, 12.5))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.7], hspace=0.55)
fig.subplots_adjust(top=0.90, bottom=0.08, left=0.055, right=0.98)

# ---------------------------------------------------------------
# Panel A: grouped bars, "ours" as a 4th bar
# ---------------------------------------------------------------
axA = fig.add_subplot(gs[0])
mod_order = ["clinical", "dwi", "ours"]
mod_label = {"clinical": "Clinical only", "dwi": "DWI only (frozen)",
             "ours": "Our model (e2e fine-tuned, TOAST-OHE)"}
mod_color = {"clinical": BLUE, "dwi": ORANGE, "ours": VIOLET}
n_mod = len(mod_order)
bar_w = 0.24
x = np.arange(len(TARGETS))

for i, mod in enumerate(mod_order):
    vals = [panelA[t][mod][0] for t in TARGETS]
    los = [panelA[t][mod][0] - panelA[t][mod][1] for t in TARGETS]
    his = [panelA[t][mod][2] - panelA[t][mod][0] for t in TARGETS]
    xpos = x + (i - (n_mod - 1) / 2) * bar_w
    ec = PRIMARY_INK if mod == "ours" else SURFACE
    lw = 1.6 if mod == "ours" else 1.2
    axA.bar(xpos, vals, width=bar_w * 0.92, color=mod_color[mod], label=mod_label[mod],
            zorder=3, edgecolor=ec, linewidth=lw)
    axA.errorbar(xpos, vals, yerr=[los, his], fmt="none", ecolor=PRIMARY_INK,
                 elinewidth=1.1, capsize=3, capthick=1.1, zorder=4, alpha=0.55)
    for xi, v in zip(xpos, vals):
        axA.text(xi, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=8.1, color=SEC_INK)

axA.set_xticks(x); axA.set_xticklabels([TARGET_LABEL[t] for t in TARGETS], fontsize=11)
axA.set_ylabel("OOF AUROC", fontsize=10.5)
axA.set_ylim(0.65, 0.93)
axA.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
axA.set_axisbelow(True)
for spine in ["top", "right"]: axA.spines[spine].set_visible(False)
axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, fontsize=9.3,
           handletextpad=0.5, columnspacing=1.4)

# ---------------------------------------------------------------
# Panel B: small multiples, one mini-panel per lever, 3x4 grid (11 levers).
# y-axis = Delta AUROC vs the operating baseline, for all 3 targets now.
# ---------------------------------------------------------------
TCOLOR = {"mrs3mo": AQUA, "mrs1y": BLUE, "dis_mrs": ORANGE}
TLABEL = {"mrs3mo": "3-month mRS", "mrs1y": "1-year mRS", "dis_mrs": "Discharge mRS"}
N_ROWS, N_COLS = 3, 4
gsB = gs[1].subgridspec(N_ROWS, N_COLS, wspace=0.28, hspace=1.0)
D_LO, D_HI = -0.095, 0.025
axesB = []
bar_w2 = 0.24
for i, (title, points) in enumerate(LEVERS):
    r, c = divmod(i, N_COLS)
    ax = fig.add_subplot(gsB[r, c])
    axesB.append(ax)
    alts = points[1:]  # baseline (points[0]) is implicit at y=0
    xs = np.arange(len(alts))
    base = {t: get(t, BASE_TAG)[0] for t in TARGETS}

    ax.axhspan(D_LO, 0, color="#f0efec", zorder=0, linewidth=0)
    for j, target in enumerate(["mrs3mo", "mrs1y", "dis_mrs"]):
        deltas = [get(target, tag)[0] - base[target] for _, tag in alts]
        xpos = xs + (j - 1) * bar_w2
        ax.bar(xpos, deltas, width=bar_w2 * 0.92, color=TCOLOR[target], zorder=3,
               label=TLABEL[target])
        for xi, d in zip(xpos, deltas):
            ax.text(xi, d + (0.003 if d >= 0 else -0.003), f"{d:+.3f}", ha="center",
                    va="bottom" if d >= 0 else "top", fontsize=5.8, color=SEC_INK, rotation=90)
    ax.axhline(0, color=PRIMARY_INK, linewidth=1.1, zorder=2)
    ax.set_xlim(-0.55, len(alts) - 0.45)
    ax.set_ylim(D_LO, D_HI)
    ax.set_xticks(xs); ax.set_xticklabels([a[0] for a in alts], fontsize=7.4)
    ax.set_title(title, fontsize=9.6, fontweight="bold", pad=5, color=PRIMARY_INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]: ax.spines[spine].set_visible(False)
    if c == 0:
        ax.set_ylabel("Delta vs baseline", fontsize=8.6)
        ax.tick_params(axis="y", labelsize=7.6)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)

# empty slot(s) in the grid stay blank (11 levers in a 12-slot 3x4 grid)
for k in range(len(LEVERS), N_ROWS * N_COLS):
    r, c = divmod(k, N_COLS)
    fig.add_subplot(gsB[r, c]).axis("off")

# shared legend for panel B
handles, labels_ = axesB[0].get_legend_handles_labels()
base_patch = plt.Line2D([0], [0], color=PRIMARY_INK, linewidth=1.6)
fig.legend(handles + [base_patch], labels_ + ["0 = operating baseline"], loc="lower center",
           bbox_to_anchor=(0.5, 0.012), ncol=4, frameon=False, fontsize=10.5)

# ---------------------------------------------------------------
# Panel titles / letters
# ---------------------------------------------------------------
posA = axA.get_position(); posA0 = posA
posB = axesB[0].get_position()
topB = max(ax.get_position().y1 for ax in axesB)
fig.text(0.5, posA0.y1 + 0.050, "Modality ablation (TOAST-OHE)", ha="center", va="bottom",
         fontsize=13, fontweight="bold")
fig.text(0.5, topB + 0.062, "End-to-end fine-tune hyperparameter sensitivity (TOAST-OHE, 3 targets, 14 levers)",
         ha="center", va="bottom", fontsize=13, fontweight="bold")
fig.text(posA.x0 - 0.040, posA0.y1 + 0.085, "A", transform=fig.transFigure,
         fontsize=16, fontweight="bold")
fig.text(posB.x0 - 0.040, topB + 0.095, "B", transform=fig.transFigure,
         fontsize=16, fontweight="bold")

fig.savefig("toastohe_results/ablation/ablation_summary_figure_toastohe.png", dpi=1200, bbox_inches="tight")
fig.savefig("toastohe_results/ablation/ablation_summary_figure_toastohe.pdf", bbox_inches="tight")
print("saved toastohe_results/ablation/ablation_summary_figure_toastohe.{png,pdf}")
