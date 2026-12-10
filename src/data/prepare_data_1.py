from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
candidate_roots = [
    PROJECT_ROOT / "data" / "CT_scans",
    Path("data/CT_scans"),
    Path("Img_processing/forensics_project/data/CT_scans"),
]
DATA_ROOT = next((p for p in candidate_roots if p.exists()), None)
assert DATA_ROOT is not None, f"Could not locate data/CT_scans in {[str(p) for p in candidate_roots]}"

SCAN_BASE = DATA_ROOT / "CT_Scans" if (DATA_ROOT / "CT_Scans").exists() else DATA_ROOT

exp_configs = [
    {
        "exp_name": "EXP1_blind",
        "scan_dir": SCAN_BASE / "EXP1_blind",
        "labels_csv": next(DATA_ROOT.rglob("labels_exp1.csv")),
        "patients_csv": next(DATA_ROOT.rglob("*EXP1*patients.csv"), None),
    },
    {
        "exp_name": "EXP2_open",
        "scan_dir": SCAN_BASE / "EXP2_open",
        "labels_csv": next(DATA_ROOT.rglob("labels_exp2.csv")),
        "patients_csv": next(DATA_ROOT.rglob("*EXP2*patients.csv"), None),
    },
]

class_to_id = {"TB": 0, "TM": 1, "FB": 2, "FM": 3}
all_records = []

for cfg in exp_configs:
    df_labels = pd.read_csv(cfg["labels_csv"])
    df_labels["uuid_str"] = df_labels["uuid"].astype(str).str.strip()
    annotated_uuids = set(df_labels["uuid_str"])

    for _, row in df_labels.iterrows():
        uuid_str = row["uuid_str"]
        raw_class = str(row["type"]).strip().upper()
        center_slice = int(row["slice"])
        x_coord = int(row["x"])
        y_coord = int(row["y"])
        patient_folder = cfg["scan_dir"] / uuid_str

        if not patient_folder.exists() or raw_class not in class_to_id:
            continue

        for offset in [-2, -1, 0, 1, 2]:
            target_slice = center_slice + offset
            dcm_path = patient_folder / f"{target_slice}.dcm"
            if dcm_path.exists():
                all_records.append({
                    "filepath": dcm_path.as_posix(),
                    "experiment": cfg["exp_name"],
                    "uuid": uuid_str,
                    "slice_num": target_slice,
                    "center_slice": center_slice,
                    "slice_offset": offset,
                    "is_center_slice": int(offset == 0),
                    "x": x_coord,
                    "y": y_coord,
                    "has_coords": 1,
                    "raw_class": raw_class,
                    "binary_label": 0 if raw_class in {"TB", "TM"} else 1,
                    "binary_name": "Authentic" if raw_class in {"TB", "TM"} else "Tampered",
                    "multiclass_label": class_to_id[raw_class],
                })

    if cfg["patients_csv"] is not None:
        df_patients = pd.read_csv(cfg["patients_csv"])
        id_col = "id" if "id" in df_patients.columns else "uuid"
        df_patients["id_str"] = df_patients[id_col].astype(str).str.strip()

        for _, prow in df_patients.iterrows():
            uuid_str = prow["id_str"]
            if uuid_str in annotated_uuids:
                continue

            raw_class = str(prow["type"]).strip().upper()
            patient_folder = cfg["scan_dir"] / uuid_str
            if not patient_folder.exists() or raw_class not in class_to_id:
                continue

            dcm_files = sorted(patient_folder.glob("*.dcm"), key=lambda p: int(p.stem))
            if not dcm_files:
                continue

            mid_idx = len(dcm_files) // 2
            center_slice = int(dcm_files[mid_idx].stem)
            for offset in [-2, -1, 0, 1, 2]:
                target_slice = center_slice + offset
                dcm_path = patient_folder / f"{target_slice}.dcm"
                if dcm_path.exists():
                    all_records.append({
                        "filepath": dcm_path.as_posix(),
                        "experiment": cfg["exp_name"],
                        "uuid": uuid_str,
                        "slice_num": target_slice,
                        "center_slice": center_slice,
                        "slice_offset": offset,
                        "is_center_slice": int(offset == 0),
                        "x": 256,
                        "y": 256,
                        "has_coords": 0,
                        "raw_class": raw_class,
                        "binary_label": 0 if raw_class in {"TB", "TM"} else 1,
                        "binary_name": "Authentic" if raw_class in {"TB", "TM"} else "Tampered",
                        "multiclass_label": class_to_id[raw_class],
                    })

df = pd.DataFrame(all_records).drop_duplicates(subset=["filepath", "center_slice"]).reset_index(drop=True)

exp1_uuids = set(df[df["experiment"] == "EXP1_blind"]["uuid"])
exp2_uuids = set(df[df["experiment"] == "EXP2_open"]["uuid"])
print(f"Unique patients -> EXP1: {len(exp1_uuids)} | EXP2: {len(exp2_uuids)} | Overlap: {len(exp1_uuids & exp2_uuids)}")

gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
train_val_idx, test_idx = next(gss_test.split(df, df["multiclass_label"], groups=df["uuid"]))

df["split"] = "train"
df.iloc[test_idx, df.columns.get_loc("split")] = "test"

df_train_val = df.iloc[train_val_idx].reset_index(drop=True)
gss_val = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=42)
train_sub_idx, val_sub_idx = next(
    gss_val.split(df_train_val, df_train_val["multiclass_label"], groups=df_train_val["uuid"])
)
val_original_idx = train_val_idx[val_sub_idx]
df.iloc[val_original_idx, df.columns.get_loc("split")] = "val"

df = df[(df["split"] == "train") | (df["is_center_slice"] == 1)].reset_index(drop=True)

train_u = set(df[df["split"] == "train"]["uuid"])
val_u = set(df[df["split"] == "val"]["uuid"])
test_u = set(df[df["split"] == "test"]["uuid"])
assert len(train_u & val_u) == 0 and len(train_u & test_u) == 0 and len(val_u & test_u) == 0, "Patient leakage detected!"

out_path = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path, index=False)

print(f"\nSaved {len(df)} total rows to {out_path}")
print(f"Patients per split -> Train: {len(train_u)} | Val: {len(val_u)} | Test: {len(test_u)}")
print("\n=== SLICE COUNT BY SPLIT & CLASS ===")
print(pd.crosstab(df["split"], df["raw_class"], margins=True))