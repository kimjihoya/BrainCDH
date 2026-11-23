"""Multi-task-model loader for the XAI scripts, mirroring ft_model.py's
interface (load_operating_model / normalize_clinical / load_clinical_csv) so
the existing occlusion/SHAP/modality-attribution/Grad-CAM scripts work with
the multi-task checkpoint (new_results/checkpoints/mrs_multitask_adamw/) by
swapping the loader and picking which task's head to explain.

Architecture mirrors codes/mrs/train_mrs_multitask_toastohe.py::MTNet exactly
(shared DWI+clinical encoder, 3 independent heads for dis_mrs/mrs1y/mrs3mo).
`.head` is a property returning the currently-selected task's head so code
that does `net.head[-1]` (raw Linear weight access, e.g. modality_attribution.py,
tcav_concepts.py) keeps working unchanged.
"""
import os, sys, json
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "shared")]
from model import _load_triad
import paths

TRIAD_CKPT = paths.TRIAD_CKPT
TASKS = ["dis_mrs", "mrs1y", "mrs3mo"]


class MTNetXAI(nn.Module):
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
        s._task_idx = n_tasks - 1  # default: mrs3mo (last task) -- matches existing XAI flagship-target convention

    def set_task(s, task_idx):
        s._task_idx = task_idx
        return s

    @property
    def head(s):
        """Currently-selected task's head -- computed, not a stored submodule, so
        selecting a task never double-registers a module under a new name."""
        return s.heads[s._task_idx]

    def _skips(s, x, grad_all=False):
        sk = []
        for i, st in enumerate(s.stages):
            if (i < s.nstage - s.ufz) and not grad_all:
                with torch.no_grad(): x = st(x)
            else:
                x = st(x)
            sk.append(x)
        return sk[-3:]

    def image_feature(s, x, grad_all=False, return_maps=False):
        maps = s._skips(x, grad_all=grad_all)
        b = maps[0].size(0)
        pooled = torch.cat([F.adaptive_avg_pool3d(t, 1).view(b, -1) for t in maps], 1)
        feat = s.img_fc(s.img_bn(pooled))
        return (feat, maps) if return_maps else feat

    def forward(s, x, tab, t2=None, grad_all=False):
        feat = torch.cat([s.image_feature(x, grad_all=grad_all), s.tab(tab)], 1)
        return s.head(feat)


def load_operating_model(ckpt_dir, seed=0, device="cuda", n_tab=None, unfreeze=1, use_t2=False, task="mrs3mo"):
    """Same name/signature style as ft_model.py's single-task loader (drop-in
    replacement in the XAI scripts) plus a `task` kwarg selecting the head).
    n_tab is read from the checkpoint's own metadata.json (len(tab_features))
    unless explicitly overridden -- checkpoints can have 32 (raw toast) or 38
    (toast one-hot expanded) tabular inputs, and must match exactly."""
    meta = json.load(open(os.path.join(ckpt_dir, "metadata.json")))
    if n_tab is None:
        n_tab = len(meta["tab_features"])
    enc = _load_triad(TRIAD_CKPT).encoder
    net = MTNetXAI(enc, n_tab, unfreeze_last=unfreeze).to(device)
    state = torch.load(os.path.join(ckpt_dir, f"model_seed{seed}.pt"), map_location=device)
    net.load_state_dict(state)
    net.eval()
    net.set_task(TASKS.index(task))
    return net, meta


def normalize_clinical(tab_raw, meta):
    mu = np.array(meta["tab_mean"], float); sd = np.array(meta["tab_std"], float)
    mu = np.where(np.isnan(mu), 0, mu); sd = np.where((sd == 0) | np.isnan(sd), 1e-6, sd)
    return np.nan_to_num((np.asarray(tab_raw, float) - mu) / sd)


def load_clinical_csv(path):
    """Same male 'm'/'f' -> 1/0 fix as ft_model.py's version."""
    clin = pd.read_csv(path, dtype={"record_id": str}, encoding="utf-8-sig").set_index("record_id")
    if "male" in clin.columns:
        clin["male"] = clin["male"].astype(str).str.strip().str.lower().map({"m": 1.0, "f": 0.0})
    return clin
