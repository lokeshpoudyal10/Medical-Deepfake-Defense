from pathlib import Path

import pandas as pd
import pydicom

RAW_ROOT = Path("Img_processing/forensics_project/data/CT_scans")

print("=== 1. CHECKING SUBFOLDERS ===")
for exp_name in ["EXP1_blind", "EXP2_open"]:
    exp_dir = RAW_ROOT / "CT_Scans" / exp_name
    if not exp_dir.exists():
        exp_dir = RAW_ROOT / exp_name
    if exp_dir.exists():
        folders = sorted([p.name for p in exp_dir.iterdir() if p.is_dir()])
        print(f"{exp_name}: {len(folders)} patient folders | Sample folders: {folders[:8]}")
        first_folder = exp_dir / folders[0]
        dcm_files = sorted(first_folder.glob("*.dcm"))
        print(f"  -> Inside '{folders[0]}': {len(dcm_files)} .dcm files | Sample: {[f.name for f in dcm_files[:4]]}")
    else:
        print(f"Could not find {exp_dir}")

print("\n=== 2. INSPECTING GROUND TRUTH CSVs ===")
for csv_file in sorted(RAW_ROOT.rglob("*.csv")):
    if "labels" in csv_file.name.lower():
        df_lbl = pd.read_csv(csv_file)
        print(f"\nFile: {csv_file.name} | Shape: {df_lbl.shape}")
        print("Columns:", list(df_lbl.columns))
        print(df_lbl.head(5).to_string(index=False))

print("\n=== 3. INSPECTING SAMPLE RESPONSE CSVs ===")
for pattern in ["*AI_instances*.csv", "*AI_patients*.csv"]:
    matches = list(RAW_ROOT.rglob(pattern))
    if matches:
        df_resp = pd.read_csv(matches[0])
        print(f"\nFile: {matches[0].name} | Shape: {df_resp.shape}")
        print("Columns:", list(df_resp.columns))
        print(df_resp.head(3).to_string(index=False))

print("\n=== 4. INSPECTING SAMPLE DICOM METADATA ===")
sample_dcms = list(RAW_ROOT.rglob("*.dcm"))
if sample_dcms:
    ds = pydicom.dcmread(sample_dcms[0], stop_before_pixels=True)
    print(f"Sample DICOM path: {sample_dcms[0]}")
    for tag in ["PatientID", "StudyInstanceUID", "SOPInstanceUID", "InstanceNumber", "SliceLocation", "RescaleSlope", "RescaleIntercept", "Rows", "Columns"]:
        print(f"  {tag}: {getattr(ds, tag, 'MISSING')}")