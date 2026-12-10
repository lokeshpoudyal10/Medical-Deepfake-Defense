from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
from scipy.stats import kurtosis, skew

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
PATCH_DIR = PROJECT_ROOT / "data" / "processed" / "patches"
TABULAR_OUT = PROJECT_ROOT / "data" / "processed" / "forensic_tabular.csv"

PATCH_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(MANIFEST_PATH)

HALF_PATCH = 96  # Produces 192x192 patches (allows +/-16px random crop to 160x160 in training)
tabular_rows = []
patch_paths = []

print(f"Extracting 3-channel forensic tensors & tabular features for {len(df)} slices...")

for idx, row in df.iterrows():
    dcm_path = Path(row["filepath"])
    if not dcm_path.is_absolute():
        dcm_path = PROJECT_ROOT / dcm_path

    ds = pydicom.dcmread(dcm_path)
    raw_px = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu_full = raw_px * slope + intercept

    hu_padded = np.pad(hu_full, pad_width=HALF_PATCH, mode="reflect")
    cx = int(row["x"]) + HALF_PATCH
    cy = int(row["y"]) + HALF_PATCH
    hu_patch = hu_padded[cy - HALF_PATCH : cy + HALF_PATCH, cx - HALF_PATCH : cx + HALF_PATCH]

    # 3. Build 3-Channel Hybrid Forensic Tensor (192 x 192 x 3)
    # Channel 0: Normalized Lung Window [-1350 HU, +150 HU]
    ch0_anatomy = np.clip((hu_patch - (-1350.0)) / 1500.0, 0.0, 1.0).astype(np.float32)

    # Channel 1: High-frequency Spatial Noise Residual (HU - 3x3 Median)
    median_hu = cv2.medianBlur(hu_patch, 3)
    residual = hu_patch - median_hu
    ch1_residual = np.clip((residual - residual.mean()) / (residual.std() + 1e-6), -5.0, 5.0).astype(np.float32)

    # Channel 2: Laplacian 2nd-Order Edge & Blending Energy
    lap = cv2.Laplacian(ch0_anatomy, cv2.CV_32F, ksize=3)
    ch2_laplacian = np.clip((lap - lap.mean()) / (lap.std() + 1e-6), -5.0, 5.0).astype(np.float32)

    patch_tensor = np.stack([ch0_anatomy, ch1_residual, ch2_laplacian], axis=-1)
    patch_file = PATCH_DIR / f"patch_{idx:04d}.npy"
    np.save(patch_file, patch_tensor)
    patch_paths.append(patch_file.relative_to(PROJECT_ROOT).as_posix())

    # 4. Extract 18 Classical Forensic Features (Inner 96x96 Core vs. Outer 160x160 Ring)
    # Center 160x160 window: indices [16:176, 16:176]
    core_slice = slice(48, 144) 
    outer_mask = np.zeros((160, 160), dtype=bool)
    outer_mask[32:128, 32:128] = True
    outer_mask = ~outer_mask

    hu_160 = hu_patch[16:176, 16:176]
    res_160 = residual[16:176, 16:176]
    lap_160 = lap[16:176, 16:176]
    ch0_160 = ch0_anatomy[16:176, 16:176]

    res_core = residual[core_slice, core_slice]
    res_ring = res_160[outer_mask]
    lap_core = lap[core_slice, core_slice]
    lap_ring = lap_160[outer_mask]
    hu_core = hu_patch[core_slice, core_slice]
    hu_ring = hu_160[outer_mask]

    # 2D FFT High-Frequency Energy Ratio on central 96x96 core
    fft_shift = np.fft.fftshift(np.fft.fft2(ch0_anatomy[core_slice, core_slice]))
    mag_spec = np.log1p(np.abs(fft_shift))
    yy, xx = np.ogrid[:96, :96]
    dist_from_center = np.sqrt((yy - 48) ** 2 + (xx - 48) ** 2)
    hf_energy_ratio = float(mag_spec[dist_from_center > 24].sum() / (mag_spec.sum() + 1e-6))

    gx = cv2.Sobel(ch0_160, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ch0_160, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)

    tabular_rows.append({
        "row_idx": idx,
        "split": row["split"],
        "uuid": row["uuid"],
        "raw_class": row["raw_class"],
        "binary_label": row["binary_label"],
        "multiclass_label": row["multiclass_label"],
        "hu_core_mean": float(hu_core.mean()),
        "hu_core_std": float(hu_core.std()),
        "hu_core_p10": float(np.percentile(hu_core, 10)),
        "hu_core_p90": float(np.percentile(hu_core, 90)),
        "hu_core_skew": float(skew(hu_core.ravel())),
        "hu_core_kurt": float(kurtosis(hu_core.ravel())),
        "hu_core_to_ring_mean_diff": float(hu_core.mean() - hu_ring.mean()),
        "res_core_std": float(res_core.std()),
        "res_ring_std": float(res_ring.std()),
        "res_std_ratio": float(res_core.std() / (res_ring.std() + 1e-6)),
        "res_core_kurt": float(kurtosis(res_core.ravel())),
        "lap_core_var": float(lap_core.var()),
        "lap_ring_var": float(lap_ring.var()),
        "lap_var_ratio": float(lap_core.var() / (lap_ring.var() + 1e-6)),
        "fft_hf_ratio": hf_energy_ratio,
        "grad_mean": float(grad_mag.mean()),
        "grad_std": float(grad_mag.std()),
        "grad_p95": float(np.percentile(grad_mag, 95)),
    })

    if (idx + 1) % 100 == 0 or (idx + 1) == len(df):
        print(f"  Processed {idx + 1}/{len(df)} slices")

df["patch_path"] = patch_paths
df.to_csv(MANIFEST_PATH, index=False)

df_tab = pd.DataFrame(tabular_rows)
df_tab.to_csv(TABULAR_OUT, index=False)
print(f"\nSaved updated manifest with patch_path -> {MANIFEST_PATH}")
print(f"Saved 18 classical forensic features -> {TABULAR_OUT}")