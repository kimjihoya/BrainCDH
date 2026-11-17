"""Ground-truth DWI/b0 check straight from the raw DICOM archive (no pixel heuristics).

Root cause found by manual spot-check (see toastohe_results/qc/dwi_modality/):
every patient whose DWI_preprocessed file visually looked like T2 (bright
ventricles, gray-white differentiation) has SeriesDescription="sDWI b0" /
"ssDWI ... B0" with DiffusionBValue=0 in the raw DICOM -- i.e. the file in
DWI_preprocessed is the DWI sequence's NON-diffusion-weighted b0 reference
image, not the actual trace/high-b diffusion-weighted image. A b0 image has
long-TE/TR, no diffusion weighting, so it looks exactly like T2 (that is
literally what it physically is). Confirmed-good patients all have
SeriesDescription containing "TRACEW" (the true trace-weighted b!=0 image).

This script reads ONLY the DICOM header (stop_before_pixels, fast) of one
representative file per patient directly out of the nested archive
(DWI_data.zip -> DWI_data/<pid>.zip -> *.dcm), entirely in memory -- no
extraction to disk, no pixel data decoded. It replaces the pixel-ratio
heuristic in check_dwi_modality.py with an exact, metadata-grounded flag.

Usage:
    python codes/qc/check_dwi_bvalue_from_dicom.py \
        --out toastohe_results/qc/dwi_modality/bvalue_check.csv
"""
import os, sys, io, zipfile, argparse
import pydicom
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root -> paths.py
import paths

ap = argparse.ArgumentParser()
ap.add_argument("--zip", default=paths.DWI_ZIP)
ap.add_argument("--out", default="toastohe_results/qc/dwi_modality/bvalue_check.csv")
args = ap.parse_args()

BVAL_TAGS = [(0x0018, 0x9087), (0x2001, 0x1003), (0x0043, 0x1039)]


def get_bval(ds):
    for tag in BVAL_TAGS:
        if tag in ds:
            v = ds[tag].value
            try:
                return float(v[0]) if isinstance(v, (list, tuple)) else float(v)
            except (TypeError, ValueError):
                pass
    return None


rows = []
with zipfile.ZipFile(args.zip) as outer:
    names = [n for n in outer.namelist() if n.endswith(".zip") and "/" in n]
    print(f"{len(names)} patient archives found in {args.zip}")
    for i, name in enumerate(names):
        pid = os.path.basename(name).replace(".zip", "")
        try:
            inner_bytes = outer.read(name)
            with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
                dcm_names = [n for n in inner.namelist() if n.lower().endswith(".dcm")]
                if not dcm_names:
                    rows.append({"record_id": pid, "status": "no_dcm"}); continue
                with inner.open(sorted(dcm_names)[0]) as f:
                    ds = pydicom.dcmread(io.BytesIO(f.read()), stop_before_pixels=True)
                sd = str(getattr(ds, "SeriesDescription", ""))
                bval = get_bval(ds)
                rows.append({"record_id": pid, "status": "ok",
                             "series_description": sd,
                             "bval": bval,
                             "TE": float(getattr(ds, "EchoTime", float("nan"))),
                             "TR": float(getattr(ds, "RepetitionTime", float("nan"))),
                             "is_b0_or_t2like": bool(("b0" in sd.lower()) or (bval == 0.0)),
                             "n_files_in_zip": len(dcm_names)})
        except Exception as e:
            rows.append({"record_id": pid, "status": f"error:{e}"})
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(names)}")

df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
df.to_csv(args.out, index=False)
n_flag = df.get("is_b0_or_t2like", pd.Series(dtype=bool)).sum()
print(f"saved -> {args.out}")
print(f"flagged as b0/T2-like (no real diffusion weighting): {n_flag} / {len(df)}")
