"""
Recover true-trace (b=1000) DWI for the 262 patients whose DWI_preprocessed
volume was actually a non-diffusion-weighted b0 reference image (identified
by qc/check_dwi_bvalue_from_dicom.py). Source: DWI_b1000_recovered.zip (flat
zip, one folder per patient, one subfolder per DICOM series — NOT the nested
DWI_data.zip layout).

Matching rule (verified on multiple patients): the correct b1000/TRACEW
series for a given patient is the one whose SeriesDate + AcquisitionTime
exactly match the original (bad) b0 series in DWI_data.zip — same
acquisition, SeriesNumber off by +1 (e.g. b0=202, b1000=203). This matters
because some patients have DWI from multiple exam dates in the recovered
archive, and we must reconstruct the volume for the same timepoint the
original (contaminated) DWI_preprocessed entry was built from, not just any
trace series.

Output: nii.gz volumes at paths.DWI_RECOVERED_DIR, same format as
preprocess_dwi.py (resampled to 96^3, normalized int16) — a separate
directory from DWI_DIR, so nothing in the existing pipeline is touched.

Usage:
    python codes/preprocessing/recover_b1000_dwi.py
    python codes/preprocessing/recover_b1000_dwi.py --workers 4
"""

import os
import io
import re
import sys
import zipfile
import tempfile
import argparse
import subprocess
import traceback
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import pydicom
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root -> paths.py
import paths

TARGET_SHAPE = (96, 96, 96)
BV_TAGS = [(0x0018, 0x9087), (0x2001, 0x1003), (0x0043, 0x1039)]


def get_bval(ds):
    for tag in BV_TAGS:
        if tag in ds:
            try:
                return float(ds[tag].value)
            except Exception:
                pass
    return None


def original_series_key(pat_id: str):
    """Read the original (bad) b0 series from DWI_data.zip and return
    (SeriesDate, AcquisitionTime) to match against the recovered archive."""
    outer = zipfile.ZipFile(paths.DWI_ZIP)
    inner_name = f"DWI_data/{pat_id}.zip"
    if inner_name not in outer.namelist():
        return None
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    dcms = [n for n in inner.namelist() if n.endswith(".dcm")]
    if not dcms:
        return None
    ds = pydicom.dcmread(io.BytesIO(inner.read(dcms[0])), stop_before_pixels=True)
    return (ds.get("SeriesDate"), ds.get("AcquisitionTime"))


def list_recovered_series(zf: zipfile.ZipFile, pat_id: str):
    """-> {series_folder_name: [dcm member names]}"""
    prefix = f"DWI_b1000_recovered/{pat_id}/"
    out = defaultdict(list)
    for n in zf.namelist():
        if n.startswith(prefix) and n.endswith(".dcm"):
            rest = n[len(prefix):]
            series = rest.split("/")[0]
            out[series].append(n)
    return out


def pick_series(zf, pat_id, series_map, target_key):
    """Pick the series folder matching the original acquisition date/time.
    Falls back to the first b1000/tracew series if no exact match (should
    not happen given the verified 1:1 correspondence, but don't hard-fail)."""
    target_date, target_time = target_key if target_key else (None, None)
    candidates = []
    for series, files in series_map.items():
        ds = pydicom.dcmread(io.BytesIO(zf.read(files[0])), stop_before_pixels=True)
        sd, at = ds.get("SeriesDate"), ds.get("AcquisitionTime")
        bval = get_bval(ds)
        desc = (ds.get("SeriesDescription") or "").lower()
        is_trace = "b1000" in desc or "tracew" in desc or bval == 1000.0
        candidates.append((series, files, sd, at, is_trace))

    if target_date is not None:
        exact = [c for c in candidates if c[2] == target_date and c[3] == target_time and c[4]]
        if exact:
            return exact[0][0], exact[0][1]

    trace_only = [c for c in candidates if c[4]]
    pool = trace_only if trace_only else candidates
    if not pool:
        return None, None
    pool.sort(key=lambda c: len(c[1]), reverse=True)
    return pool[0][0], pool[0][1]


def resample_to_target(img: nib.Nifti1Image, target=TARGET_SHAPE) -> nib.Nifti1Image:
    data = img.get_fdata(dtype=np.float32)
    factor = [t / s for t, s in zip(target, data.shape)]
    resampled = zoom(data, factor, order=1)
    new_affine = img.affine.copy()
    for i in range(3):
        new_affine[:, i] *= (img.shape[i] / target[i])
    return nib.Nifti1Image(resampled, new_affine)


def process_patient(pat_id: str, out_dir: str) -> str:
    out_path = os.path.join(out_dir, f"{pat_id}.nii.gz")
    if os.path.exists(out_path):
        return f"SKIP {pat_id}"

    try:
        target_key = original_series_key(pat_id)

        zf = zipfile.ZipFile(paths.DWI_B1000_RECOVERED_ZIP)
        series_map = list_recovered_series(zf, pat_id)
        if not series_map:
            return f"FAIL {pat_id}: not in recovered zip"

        series, files = pick_series(zf, pat_id, series_map, target_key)
        if not files:
            return f"FAIL {pat_id}: no usable series"

        slices = []
        for name in files:
            dcm = pydicom.dcmread(io.BytesIO(zf.read(name)), stop_before_pixels=False)
            slices.append(dcm)
        try:
            slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))
        except Exception:
            slices.sort(key=lambda x: int(getattr(x, "InstanceNumber", 0)))

        with tempfile.TemporaryDirectory() as tmpdir:
            dcm_dir = os.path.join(tmpdir, "dcm")
            os.makedirs(dcm_dir)
            for i, dcm in enumerate(slices):
                dcm.save_as(os.path.join(dcm_dir, f"slice_{i:04d}.dcm"))

            result = subprocess.run(
                ["dcm2niix", "-z", "y", "-f", "dwi", "-o", tmpdir, dcm_dir],
                capture_output=True, text=True,
            )

            nii_files = sorted(Path(tmpdir).glob("dwi*.nii.gz"))
            if not nii_files:
                return f"FAIL {pat_id}: dcm2niix no output | {result.stderr[:200]}"

            chosen = nii_files[0]
            if len(nii_files) > 1:
                for f in nii_files:
                    if "b1000" in f.name.lower() or "trace" in f.name.lower():
                        chosen = f
                        break

            img = nib.load(str(chosen))
            if img.ndim == 4:
                data = img.get_fdata(dtype=np.float32)[..., -1]
                img = nib.Nifti1Image(data, img.affine)

            if img.shape != TARGET_SHAPE:
                img = resample_to_target(img)

            data = img.get_fdata(dtype=np.float32)
            mn, mx = data.min(), data.max()
            i16 = ((data - mn) / (mx - mn + 1e-8) * 32767).astype(np.int16)
            nib.save(nib.Nifti1Image(i16, img.affine), out_path)

        return f"OK {pat_id} (series={series}, n_slices={len(slices)})"

    except Exception:
        return f"FAIL {pat_id}: {traceback.format_exc()}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=paths.DWI_RECOVERED_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pat_ids", nargs="*", default=None)
    parser.add_argument("--bvalue_check_csv", default="toastohe_results/qc/dwi_modality/bvalue_check.csv")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.pat_ids:
        pat_ids = args.pat_ids
    else:
        bv = pd.read_csv(args.bvalue_check_csv)
        pat_ids = sorted(bv[bv.is_b0_or_t2like == True]["record_id"].tolist())

    print(f"to recover: {len(pat_ids)} patients  |  workers={args.workers}  |  out={args.out_dir}")

    ok = fail = skip = 0
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        futures = {exe.submit(process_patient, pid, args.out_dir): pid for pid in pat_ids}
        for i, future in enumerate(as_completed(futures), 1):
            msg = future.result()
            if msg.startswith("OK"):
                ok += 1
            elif msg.startswith("SKIP"):
                skip += 1
            else:
                fail += 1
                print(msg)
            if i % 25 == 0 or i == len(pat_ids):
                print(f"  [{i}/{len(pat_ids)}]  OK={ok}  SKIP={skip}  FAIL={fail}")

    print(f"\ndone — OK={ok}  SKIP={skip}  FAIL={fail}")
    print(f"output dir: {args.out_dir}")


if __name__ == "__main__":
    main()
