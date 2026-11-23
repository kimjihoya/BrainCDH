# BrainCDH (Brain-Clinical DWI Hybrid)

BrainCDH is a multimodal framework for stroke outcome prediction that fuses a
pretrained diffusion-weighted imaging (DWI) foundation encoder with admission
clinical variables to predict poor functional outcome (modified Rankin Scale,
mRS ≥ 3) after acute ischemic stroke, at three time points: hospital
discharge, 3 months, and 1 year.

## Highlights

- End-to-end multimodal stroke outcome prediction (DWI + 38 admission
  clinical variables, TOAST etiologic subtype one-hot encoded), same recipe
  applied unchanged across all 3 mRS targets
- **Operating model: multi-task BrainCDH** — one shared DWI + clinical
  encoder, one independent linear head per mRS time point, adopted after
  head-to-head comparison against independent single-task models
- Pretrained MRI foundation encoder (Triad, DWI), last stage fine-tuned
- Explainability via occlusion (cohort-wide, with null-distribution and
  untrained-network sanity checks), Grad-CAM, SHAP, and modality attribution
- Modality + hyperparameter ablation studies across all 3 mRS targets
- Cox / Kaplan-Meier survival analysis linking predicted risk to all-cause
  mortality and incident vascular dementia
- External validation on an independent second-institution cohort
- **AUROC (3-month mRS, operating multi-task model):** 0.819 (internal CV),
  0.782 (holdout), 0.853 (external validation)

## 1. Main task — operating model (multi-task, TOAST one-hot encoded)

`mrs/train_mrs_multitask_toastohe.py` holds the operating model: one shared
Triad DWI + clinical encoder (last encoder stage fine-tuned) with three
independent linear heads, one per mRS time point (discharge / 3-month /
1-year), trained jointly with a per-patient-masked multi-task BCE loss (a
patient missing a given time point's label simply doesn't contribute to that
time point's loss). The 7-level nominal `toast` (TOAST etiologic subtype)
clinical feature is one-hot encoded (`toast_1`..`toast_7` via
`shared/clinical_features.py`) rather than fed in raw as a single z-scored
integer — every model in this repo now treats TOAST consistently as nominal.
Checkpoint: `new_results/checkpoints/mrs_multitask_adamw_toastohe/`.

```
DWI [96³] ─▶ Triad PlainConvEncoder ─▶ gap-pool last 3 skips ─▶ BN ─▶ MLP ─▶ 128-d ┐
                  (last stage trainable, rest frozen)                              ├─▶ concat[160] ─┬─▶ head(dis_mrs) ─▶ logit
clinical (32, admission) ──────────────▶ MLP ──────────────────────────▶ 32-d ─────┘                ├─▶ head(mrs3mo)  ─▶ logit
                                                                                                      └─▶ head(mrs1y)   ─▶ logit
```

A separate ordinal variant (`mrs/train_mrs_ordinal.py`, mRS 0-6 via CORN
ordinal loss, one independent model per timepoint) uses the same encoder,
hyperparameters, and TOAST one-hot encoding; only the head/loss differ.

| Flag | Effect |
|---|---|
| `--optim adamw` | default optimizer; selected on tr-only CV over radam and sgd |
| `--swa 1` | average weights over the last K epochs |
| `--drop 0.6 --wd 5e-2` | regularization |
| TTA (8 flips) + 3 seeds | inference-time averaging |

**Model selection**

- Hyperparameters were selected using training-only cross-validation.
- The holdout set was evaluated exactly once.
- An earlier holdout-based selection strategy was discarded to avoid selection bias.

```bash
# operating multi-task model — train + save (3 seeds)
python mrs/train_mrs_multitask_toastohe.py --optim adamw --swa 1 --wd 5e-2 --drop 0.6 \
       --unfreeze 1 --seeds 3 --save_final 1
# holdout evaluation (run once)
python mrs/train_mrs_multitask_toastohe.py --optim adamw --swa 1 --wd 5e-2 --drop 0.6 --seeds 3 --holdout 1

# ordinal variant (one call per target)
python mrs/train_mrs_ordinal.py --target mrs3mo --optim adamw --swa 1 --wd 5e-2 --drop 0.6 \
       --unfreeze 1 --seeds 3 --save_final 1
```

### 1a. Ablation study

`mrs/analysis/` holds the ablation and survival analyses used to justify the
operating model. All ablations use the same tr-only 5-fold cross-validation,
holdout fully excluded from selection, as the operating model above.

| File | Role |
|---|---|
| `ablation_modality_pooling.py` | frozen-embedding modality ablation (clinical / DWI / fusion) across all 3 targets, CPU-only |
| `modality_c_pca_sweep_toastohe.py` | robustness sweep of the modality ablation over PCA-dim x regularization strength |
| `modality_c_pca_sweep_metrics_toastohe.py` | full per-method metrics (sensitivity/specificity/accuracy, not just AUROC) for the sweep's selected config |
| `modality_ablation_oof_holdout_extval.py` | 3-way (train-CV OOF / holdout / external) scoring of the classical-ML modality ablation, matching the deep model's exact split convention |
| `mrs/train_mrs_endtoend_ablation_toastohe.py` | one-factor-at-a-time hyperparameter ablation (11 levers) + full factorial (2⁴: optimizer x ensemble x SWA x TTA) |
| `make_ablation_figure_toastohe.py` | paper figure summarizing both ablation studies across all 3 mRS targets |
| `make_factorial_parcoords_figure_toastohe.py` | parallel-coordinates figure for the 2⁴ factorial ablation, all 3 mRS targets |

**Finding:** optimizer (AdamW > RAdam) and ensemble size (3-seed > 1-seed)
are the only hyperparameters with a consistent effect across all 3 targets;
SWA and TTA are sub-noise-floor. Imaging contributes a real margin over
clinical variables alone for 3-month/1-year mRS, but not for discharge mRS.
See `new_results/ablation/FACTORIAL_ABLATION_mrs3mo.md` and
`results/ablation/ABLATION_STUDY.md` for the full write-ups.

### 1b. Survival analysis (Cox / Kaplan-Meier)

`mrs/analysis/cox_survival_3mrs_toastohe.py` tests whether each mRS model's
predicted risk stratifies long-term outcomes (internal cohort only — CV pool
+ holdout combined; the external cohort has no linked long-term follow-up).

- Outcomes: **all-cause mortality** and **incident vascular dementia**
  (physician-diagnosed). MACE is excluded (uniformly null in every prior run).
- Predictor: `prob_poor`, each patient's out-of-fold (or holdout)
  prediction — never trained on that patient's own label.
- A "Reference" risk group is defined by the Youden-optimal threshold
  computed on OOF/CV-pool predictions only; patients at/above threshold are
  further tertile-split (T1/T2/T3) to test dose-response.
- Continuous and categorical Cox models (`lifelines.CoxPHFitter`), Kaplan-Meier
  curves compared via the multivariate log-rank test. Sensitivity models
  additionally adjust for age/sex and age/sex/BMI.

```bash
python mrs/analysis/cox_survival_3mrs_toastohe.py   # Cox fits + KM figures + summary markdown
```

Running the script also writes a human-readable `SURVIVAL_COX_SUMMARY.md`
alongside the CSV outputs.

## 2. Pipeline

```
preprocessing/        raw DICOM → preprocessed 96³ volumes
  preprocess_dwi.py       DWI b1000 → 96³ int16
  preprocess_flair.py     CE-FLAIR → 96³ int16 (same spec)
  skullstrip_dwi.py       optional DWI skull-strip (display/figure use only, not model input)
  extract_adc.py          pull ADC series out of raw zips → NIfTI
  cache_adc96.py          resample ADC onto the 96³ grid

extraction/           frozen foundation embeddings + engineered scalars
  extract_dwi_embeddings.py   Triad DWI pooled embeddings (max/gap/std/gapmax)
  extract_flair_triad.py      Triad FLAIR embeddings
  extract_flair_mismatch.py   FLAIR-DWI mismatch scalars
  extract_adc_scalars.py      ADC acute-core scalars
  extract_adc_lesion_scalars.py  in-lesion ADC scalars
  outcome_ceiling.py          scan of which outcomes are imaging-predictable

shared/               infrastructure shared across tasks
  model.py                MultiTaskModel (Triad / BrainIAC / BrainMVP backbones + fusion) — the general
                           experimentation framework this project grew out of; BrainCDH's operating model
                           (above) is a narrower, purpose-built architecture, not an instance of this class
  dataset.py               dataset + label construction from outcomes_final.csv
  linear_probe_diagnostic.py   frozen-probe helpers + embedding extraction
  config_utils.py          yaml config loader (_base_ inheritance)

configs/              yaml configs for the frozen-probe / extraction pipeline
  base.yml                 shared defaults (paths, backbone weights, model dims)
  *.yml, best/*.yml        experiment configs inheriting from base.yml via _base_
```

### 3. Explainability

Run against the operating multi-task model via a shared model-loading
interface, `xai/ft_model_mt.py`.

| Tool | Purpose | Output |
|---|---|---|
| `xai/occlusion_saliency_sweep.py` | Lesion localization (primary, cohort-wide) | occlusion ΔP map, lesion-overlap score vs. two null distributions (random-location, intensity-matched) + an untrained-network sanity check |
| `xai/occlusion_saliency_mt.py` | Lesion localization (single patient) | occlusion ΔP map: slide a cube, measure the prediction drop. Whole-head input, occlusion restricted to brain |
| `xai/gradcam_dwi_mt.py` | Visual explanation (illustrative) | 3D Grad-CAM heatmap (cleaner on skull-stripped display background; see note) |
| `xai/shap_clinical_mt.py` | Clinical feature importance | SHAP beeswarm (paper-style labels via `xai/clinical_labels.py`) + mean-\|SHAP\| ranking |
| `xai/modality_attribution_mt.py` | Modality contribution | exact split of each logit into image vs. clinical (the fusion head is linear over the concatenated features) — not stable across independently-trained instances of this architecture |

Helpers: `contact_sheet.py` (tile all patients), `rank_best_cases.py` (rank
by saliency-on-lesion overlap, used for both the top-N gallery and the
TP/TN contrast montage), `render_saliency_png.py` (PNG overlays from saved
saliency NIfTIs, no viewer needed).

```bash
CKPT=new_results/checkpoints/mrs_multitask_adamw_toastohe
OOF=toastohe_results/predictions/multitask_oof.npz

python xai/occlusion_saliency_sweep.py --gpu 0 --task mrs3mo --ckpt_dir $CKPT \
       --pat_csv toastohe_results/occlusion/cohort.csv --out_dir toastohe_results/occlusion/full_sweep
python xai/rank_best_cases.py --dir toastohe_results/occlusion/full_sweep --suffix _occ --top 12
python xai/modality_attribution_mt.py --gpu 0 --task mrs3mo --ckpt_dir $CKPT --oof_npz $OOF --n 1000
python xai/shap_clinical_mt.py --gpu 0 --task mrs3mo --ckpt_dir $CKPT --oof_npz $OOF --n 200
```

Note on saliency: the operating model uses global average pooling, so its decision is global and
saliency is distributed. It is trained on whole-head DWI, and predictions are skull-invariant
(removing the skull changes P by ≤ 0.03). Grad-CAM is input-dependent — on whole-head input it is
confounded by skull edges, on skull-stripped input it localizes to the lesion. Occlusion runs on the
real whole-head input and is prediction-based, so the skull is excluded automatically; it is the
primary saliency method. Grad-CAM is illustrative only.

## 4. Additional tasks

The same backbone, fusion, and validation framework was applied to other stroke outcomes.

| Task | Folder | Best AUROC | Note |
|---|---|---|---|
| Early neurological deterioration (END1) | `end1/` | ~0.65 | future event; imaging near-ceiling, frozen probe wins |
| Vascular dementia (cross-sectional probe) | `dementia/` | ~0.74 | age-driven; encoder fine-tuning overfits (negative result) — separate from the incident-vascular-dementia *survival outcome* used in §1b |
| MACE (recurrent vascular events) | `mace/` | ~0.69 | driven by cardiac source, not visible on brain MRI |

Imaging helps when the outcome reflects current visible damage (mRS), not a future stochastic event
(END1/MACE) or an age-driven diagnosis (dementia). At ~100–800 patients, a frozen foundation encoder
with a linear/MLP head usually beats end-to-end fine-tuning; mRS is the task where fine-tuning matches
it.

## 5. Installation

```bash
pip install -r requirements.txt
```

File-system paths are placeholders (`/path/to/...`). There are two places to fill them in:

- `paths.py` — used by the stand-alone scripts (`mrs/`, `xai/`, and the non-config
  `preprocessing/` / `extraction/` scripts).
- `configs/*.yml` — used by the config-driven pipeline (`linear_probe_diagnostic`,
  `extract_dwi_embeddings`, `extract_flair_triad`, `skullstrip_dwi`). See `configs/README.md`.

Point both at the same real directories. Scripts launch from the repository root.
`data/csvs/outcomes_final_v2.csv` is repo-relative and is the single source of truth for labels
(the clinical input table, `all_data.csv`, is a separate file — see
`results/INPUT_VARIABLES.md` for the 32-variable input table and the sex-encoding fix applied
this session).
Encoder training uses a GPU (96³ volumes); frozen probes run on CPU.

### Required external resources

| Slot | Used by | Provide |
|---|---|---|
| `paths.py: TRIAD_CKPT` | mRS / dementia encoders | Triad PlainConvUNet-MAE weights (Section 6) |
| `paths.py: BRAINIAC_CKPT` | optional T2 branch (not used by the operating model) | BrainIAC checkpoint |
| `paths.py: DATA_ROOT` | all image scripts | Directory containing `DWI_preprocessed/`, `FLAIR_preprocessed/`, `T2_preprocessed/`, and `all_data.csv` |
| `results/*.npz` caches | frozen probes | precomputed embeddings / scalars (run `extraction/` first) |

## 6. Pretrained foundation models

This project uses publicly available pretrained MRI foundation models, either kept frozen or lightly fine-tuned depending on the experiment. Please cite the original work when using these backbones.

| Backbone | Modality | Role here | Reference |
|---|---|---|---|
| Triad | DWI | Main image encoder (operating BrainCDH model) | [Paper](https://doi.org/10.1016/j.media.2026.103992) · [Code](https://github.com/wangshansong1/Triad) |
| BrainIAC | T2 | Optional T2 branch (not used by the operating model) | [Paper](https://doi.org/10.1038/s41593-026-02202-6) · [Code](https://github.com/AIM-KannLab/BrainIAC) |
| BrainMVP | — | Alternate backbone (optional) | [Paper](https://arxiv.org/abs/2410.10604) · [Code](https://github.com/shaohao011/BrainMVP) |

## 7. Citation

_[TODO: add paper / preprint citation once available.]_
