"""Display names for the 32 clinical input features (`CF` in the mRS training
scripts), for SHAP/Table-1-style figures. Matches results/INPUT_VARIABLES.md
definitions. Import CLEAN_LABEL and map raw column codes -> paper-style names."""

CLEAN_LABEL = {
    "age": "Age, years",
    "male": "Sex",
    "sbp": "Systolic BP, mmHg",
    "dbp": "Diastolic BP, mmHg",
    "ini_nih": "Admission NIHSS",
    "pre_mrs": "Pre-stroke mRS",
    "toast": "TOAST subtype",
    "toast_1": "TOAST: large-artery atherosclerosis",
    "toast_2": "TOAST: cardioembolism",
    "toast_3": "TOAST: small-vessel occlusion",
    "toast_4": "TOAST: other determined etiology",
    "toast_5": "TOAST: cryptogenic",
    "toast_6": "TOAST: ESUS",
    "toast_7": "TOAST: undetermined (two or more causes / incomplete evaluation)",
    "hx_htn": "Hypertension",
    "hx_dm": "Diabetes mellitus",
    "hx_af": "Atrial fibrillation (history)",
    "hx_hl": "Hyperlipidemia",
    "hx_str": "Prior stroke",
    "hx_chd": "Coronary heart disease",
    "smok": "Smoking history",
    "ekg_af": "Atrial fibrillation on admission ECG",
    "ecg": "ECG abnormality",
    "wbc": "WBC, $\\times10^{3}$/uL",
    "hb": "Hemoglobin, g/dL",
    "hct": "Hematocrit, %",
    "plt": "Platelet, $\\times10^{3}$/uL",
    "pt": "PT, INR",
    "bun": "BUN, mg/dL",
    "cr": "Creatinine, mg/dL",
    "crp": "CRP, mg/dL",
    "fbs": "Fasting glucose, mg/dL",
    "i_glu": "Admission glucose, mg/dL",
    "ha1c": "HbA1c, %",
    "tc": "Total cholesterol, mg/dL",
    "tg": "Triglycerides, mg/dL",
    "hdl": "HDL, mg/dL",
    "ldl": "LDL, mg/dL",
    "n_ssctri": "Troponin, ng/mL",
}


def clean(features):
    """Map a list of raw CF codes to display names (falls back to the raw code if unmapped)."""
    return [CLEAN_LABEL.get(f, f) for f in features]
