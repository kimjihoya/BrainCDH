"""Parallel-coordinates figure for the 4-factor full factorial ablation
(optimizer x ensemble x SWA x TTA, 16 runs per target), extended to ALL 3
mRS targets (3-month / 1-year / discharge) as 3 side-by-side panels, same
house style (surface/ink/grid tokens, Helvetica, dpi=1200 PNG + PDF).

5 of the 16 corners per target reuse already-run OFAT rows from
e2e_hparam_results_toastohe.csv (baseline, optim_radam, seeds1, swa_off,
tta_off); the other 11 are fresh runs from factorial_raw/*.csv (see
gpu*_factorial_queue.sh / train_mrs_endtoend_ablation_toastohe.py).

Usage: python toastohe_results/ablation/make_factorial_parcoords_figure_toastohe.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap

SEC_INK, GRID, SURFACE, PRIMARY_INK = "#52514e", "#e1e0d9", "#fcfcfb", "#0b0b0b"
HIGHLIGHT = "#eb6834"
SEQ_LO, SEQ_HI = "#6da7ec", "#0d366b"

import os
# Helvetica.ttf is not redistributed with this repo (licensed font); drop your
# own copy next to this script to match the paper figures exactly; otherwise
# this falls back to matplotlib's default sans-serif.
FONT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Helvetica.ttf")
FONT_BOLD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Helvetica Bold.ttf")
if os.path.exists(FONT_PATH):
    fm.fontManager.addfont(FONT_PATH)
    if os.path.exists(FONT_BOLD_PATH):
        fm.fontManager.addfont(FONT_BOLD_PATH)
    FONT_NAME = fm.FontProperties(fname=FONT_PATH).get_name()
else:
    FONT_NAME = "Helvetica"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT_NAME],
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": PRIMARY_INK,
    "text.color": PRIMARY_INK,
    "xtick.color": SEC_INK,
    "ytick.color": SEC_INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})

TARGETS = ["dis_mrs", "mrs3mo", "mrs1y"]
TARGET_TITLE = {"mrs3mo": "3-month mRS", "mrs1y": "1-year mRS", "dis_mrs": "Discharge mRS"}

# reused-OFAT corner -> (optim, ens, swa, tta)
REUSED = {
    "baseline":    ("AdamW", 3, 1, 1),
    "optim_radam": ("RAdam", 3, 1, 1),
    "seeds1":      ("AdamW", 1, 1, 1),
    "swa_off":     ("AdamW", 3, 0, 1),
    "tta_off":     ("AdamW", 3, 1, 0),
}
# fresh factorial-only corner -> (optim, ens, swa, tta)
NEW_CORNERS = {
    "fact_a1": ("AdamW", 3, 0, 0),
    "fact_a4": ("AdamW", 1, 0, 0),
    "fact_a3": ("AdamW", 1, 0, 1),
    "fact_a2": ("AdamW", 1, 1, 0),
    "fact_r3": ("RAdam", 3, 0, 0),
    "fact_r2": ("RAdam", 3, 0, 1),
    "fact_r1": ("RAdam", 3, 1, 0),
    "fact_r7": ("RAdam", 1, 0, 0),
    "fact_r6": ("RAdam", 1, 0, 1),
    "fact_r5": ("RAdam", 1, 1, 0),
    "fact_r4": ("RAdam", 1, 1, 1),
}

ofat = pd.read_csv("toastohe_results/ablation/e2e_hparam_results_toastohe.csv")
ofat["lever_tag"] = ofat["tag"].str.lstrip("_")


def load_cells(target):
    cells = []
    for tag, (optim, ens, swa, tta) in REUSED.items():
        r = ofat[(ofat.target == target) & (ofat.lever_tag == tag)].iloc[0]
        cells.append(dict(optim=optim, ens=ens, swa=swa, tta=tta, auroc=r.auroc,
                           tag=f"{tag} (reused OFAT)", baseline=(tag == "baseline")))
    for tag, (optim, ens, swa, tta) in NEW_CORNERS.items():
        path = f"toastohe_results/ablation/factorial_raw/{target}_{tag}.csv"
        r = pd.read_csv(path).iloc[0]
        cells.append(dict(optim=optim, ens=ens, swa=swa, tta=tta, auroc=r.auroc, tag=tag))
    assert len(cells) == 16, f"{target}: expected 16 cells, got {len(cells)}"
    return cells


AXES = [
    ("Optimizer", "optim", "AdamW", "RAdam"),
    ("Ensemble",  "ens",   3,       1),
    ("SWA",       "swa",   1,       0),
    ("TTA",       "tta",   1,       0),
]
DISPLAY = {"AdamW": "AdamW", "RAdam": "RAdam", 3: "3-seed", 1: "1-seed",
           ("swa", 1): "on", ("swa", 0): "off", ("tta", 1): "on", ("tta", 0): "off"}


def disp(key, val):
    return DISPLAY.get((key, val), DISPLAY.get(val, str(val)))


Y_TOP, Y_BOT = 60, 340


def draw_panel(ax, cells, panel_title):
    aurocs = [c["auroc"] for c in cells]
    auroc_min, auroc_max = min(aurocs) - 0.005, max(aurocs) + 0.005

    X = {name: i for i, (name, *_) in enumerate(AXES)}
    X["AUROC"] = len(AXES)

    jitter = {ax_key: {} for _, ax_key, *_ in AXES}
    for name, key, top_val, bot_val in AXES:
        for level in [top_val, bot_val]:
            members = [i for i, c in enumerate(cells) if c[key] == level]
            members.sort(key=lambda i: cells[i]["auroc"])
            n = len(members)
            span = 44
            for rank, i in enumerate(members):
                jitter[key][i] = -span / 2 + (span * rank / (n - 1) if n > 1 else span / 2)

    def y_of(c, i, key, top_val):
        is_top = c[key] == top_val
        return (Y_TOP + 30 if is_top else Y_BOT - 30) + jitter[key][i]

    def auroc_y(v):
        t = (v - auroc_min) / (auroc_max - auroc_min)
        return Y_BOT - t * (Y_BOT - Y_TOP)

    cmap = LinearSegmentedColormap.from_list("seq_blue", [SEQ_LO, SEQ_HI])

    xs_all = [X[name] for name, *_ in AXES] + [X["AUROC"]]
    for x in xs_all:
        ax.plot([x, x], [Y_TOP, Y_BOT], color="#c3c2b7", linewidth=1.3, zorder=1)
    for name, key, top_val, bot_val in AXES:
        x = X[name]
        ax.text(x, Y_TOP - 14, name, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.text(x + 0.05, Y_TOP - 2, disp(key, top_val), ha="left", va="bottom", fontsize=7.8, color=SEC_INK)
        ax.text(x + 0.05, Y_BOT + 14, disp(key, bot_val), ha="left", va="top", fontsize=7.8, color=SEC_INK)
    ax.text(X["AUROC"], Y_TOP - 14, "AUROC", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.text(X["AUROC"] + 0.05, Y_TOP - 2, f"{auroc_max:.3f}", ha="left", va="bottom", fontsize=7.8, color=SEC_INK)
    ax.text(X["AUROC"] + 0.05, Y_BOT + 14, f"{auroc_min:.3f}", ha="left", va="top", fontsize=7.8, color=SEC_INK)

    order = sorted(range(len(cells)), key=lambda i: cells[i].get("baseline", False))
    for i in order:
        c = cells[i]
        pts_x = [X[name] for name, *_ in AXES] + [X["AUROC"]]
        pts_y = [y_of(c, i, key, top_val) for _, key, top_val, _ in AXES] + [auroc_y(c["auroc"])]
        if c.get("baseline"):
            ax.plot(pts_x, pts_y, color=HIGHLIGHT, linewidth=3.0, zorder=5, solid_capstyle="round")
        else:
            color = cmap((c["auroc"] - auroc_min) / (auroc_max - auroc_min))
            ax.plot(pts_x, pts_y, color=color, linewidth=1.5, alpha=0.85, zorder=3, solid_capstyle="round")

    ax.set_xlim(-0.3, X["AUROC"] + 0.55)
    ax.set_ylim(Y_TOP - 30, Y_BOT + 30)
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(panel_title, fontsize=12, fontweight="bold", pad=18)
    return cmap, auroc_min, auroc_max


fig, axes = plt.subplots(1, 3, figsize=(19, 6.6))
fig.subplots_adjust(top=0.95, bottom=0.14, left=0.03, right=0.98, wspace=0.35)

for ax, target in zip(axes, TARGETS):
    cells = load_cells(target)
    draw_panel(ax, cells, TARGET_TITLE[target])

sm = plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list("seq_blue", [SEQ_LO, SEQ_HI]),
                            norm=plt.Normalize(0, 1))
cbar_ax = fig.add_axes([0.40, 0.035, 0.20, 0.022])
cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
cb.set_label("AUROC (line color, low -> high, per-panel scaled)", fontsize=8.5, color=SEC_INK)
cb.ax.tick_params(labelsize=7.5, color=SEC_INK, labelcolor=SEC_INK)
cb.set_ticks([0, 1]); cb.set_ticklabels(["min", "max"])
cb.outline.set_edgecolor("#c3c2b7")

base_handle = plt.Line2D([0], [0], color=HIGHLIGHT, linewidth=3)
fig.legend([base_handle], ["Operating config (AdamW · 3-seed · SWA on · TTA on)"],
           loc="lower right", bbox_to_anchor=(0.98, 0.022), frameon=False, fontsize=9.5)

fig.savefig("toastohe_results/ablation/factorial_parcoords_figure_toastohe.png", dpi=1200, bbox_inches="tight")
fig.savefig("toastohe_results/ablation/factorial_parcoords_figure_toastohe.pdf", bbox_inches="tight")
print("saved toastohe_results/ablation/factorial_parcoords_figure_toastohe.{png,pdf}")
