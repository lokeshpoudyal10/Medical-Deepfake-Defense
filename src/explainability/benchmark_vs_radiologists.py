import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
CKPT_PATH = PROJECT_ROOT / "models" / "best_convnext_forensic.pth"
MODELS_DIR = PROJECT_ROOT / "models"

candidate_roots = [
    PROJECT_ROOT / "data" / "CT_scans",
    Path("data/CT_scans"),
]
DATA_ROOT = next((p for p in candidate_roots if p.exists()), None)
assert DATA_ROOT is not None, "Could not locate data/CT_scans directory."

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DualHeadForensicConvNeXt(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.convnext_tiny(weights=None)
        in_features = backbone.classifier[2].in_features
        backbone.classifier[2] = nn.Identity()
        self.backbone = backbone
        self.head_binary = nn.Sequential(nn.Dropout(0.35), nn.Linear(in_features, 1))
        self.head_multiclass = nn.Sequential(nn.Dropout(0.35), nn.Linear(in_features, 4))

    def forward(self, x):
        feat = self.backbone(x)
        return self.head_binary(feat).squeeze(-1), self.head_multiclass(feat)


ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
model = DualHeadForensicConvNeXt().to(DEVICE)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

df = pd.read_csv(MANIFEST_PATH)
test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

tta_bin_probs = []
tta_multi_probs = []

with torch.no_grad():
    for _, row in test_df.iterrows():
        patch = np.load(PROJECT_ROOT / row["patch_path"])
        crop = patch[16:176, 16:176, :]  # (160, 160, 3)

        views = [
            crop,
            np.fliplr(crop),
            np.flipud(crop),
            np.rot90(crop, k=1),
        ]
        batch_t = torch.stack(
            [torch.from_numpy(np.ascontiguousarray(v.transpose(2, 0, 1))).float() for v in views]
        ).to(DEVICE)

        out_bin, out_multi = model(batch_t)
        prob_bin = torch.sigmoid(out_bin).mean().item()
        prob_multi = torch.softmax(out_multi, dim=1).mean(dim=0).cpu().numpy()

        tta_bin_probs.append(prob_bin)
        tta_multi_probs.append(prob_multi)

test_df["tta_tamper_prob"] = tta_bin_probs
test_df["tta_pred_binary"] = (test_df["tta_tamper_prob"] >= 0.45).astype(int)
test_df["tta_pred_multi"] = [int(np.argmax(p)) for p in tta_multi_probs]

patient_preds = (
    test_df.groupby(["experiment", "uuid", "raw_class", "binary_label"], as_index=False)
    .agg(
        max_tamper_prob=("tta_tamper_prob", "max"),
        pred_tampered=("tta_pred_binary", "max"),
    )
)
patient_preds["correct_tamper_detection"] = (
    patient_preds["pred_tampered"] == patient_preds["binary_label"]
).astype(int)

test_uuids = set(patient_preds["uuid"].astype(str))
print(f"=== HELD-OUT TEST SET PATIENT BENCHMARK ({len(patient_preds)} Unique Patients) ===")
print(
    f"Proposed ConvNeXt-Tiny (TTA) Patient Tampering Accuracy: "
    f"{patient_preds['correct_tamper_detection'].mean():.4f} "
    f"({patient_preds['correct_tamper_detection'].sum()}/{len(patient_preds)})"
)
print(
    f"Tampered Patients Caught (FB + FM Recall): "
    f"{patient_preds[patient_preds['binary_label'] == 1]['correct_tamper_detection'].mean():.4f}"
)

benchmark_rows = [
    {
        "Evaluator": "Proposed Hybrid ConvNeXt-Tiny (TTA)",
        "Role": "AI Forensic Detector",
        "Patients_Evaluated": len(patient_preds),
        "Tampered_Scan_Catch_Rate": round(
            float(patient_preds[patient_preds["binary_label"] == 1]["correct_tamper_detection"].mean()), 4
        ),
        "Overall_Correct_Verdict_Rate": round(float(patient_preds["correct_tamper_detection"].mean()), 4),
    }
]

reviewer_patterns = [
    ("Baseline Screening AI (Mirsky)", "Diagnostic AI (Fooled by Attack)", "*AI_patients.csv"),
    ("Human Radiologist 1", "Board-Certified Radiologist", "*Reviewer 1_patients.csv"),
    ("Human Radiologist 2", "Board-Certified Radiologist", "*Reviewer 2_patients.csv"),
    ("Human Radiologist 3", "Board-Certified Radiologist", "*Reviewer 3_patients.csv"),
]

for label_name, role_desc, pattern in reviewer_patterns:
    csv_files = list(DATA_ROOT.rglob(pattern))
    if not csv_files:
        continue

    df_rev = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    id_col = "id" if "id" in df_rev.columns else "uuid"
    df_rev["uuid_str"] = df_rev[id_col].astype(str).str.strip()
    sub = df_rev[df_rev["uuid_str"].isin(test_uuids)].copy()

    if len(sub) == 0:
        continue

    if "misdiagnosed" in sub.columns:
        sub["not_fooled"] = (~sub["misdiagnosed"].astype(bool)).astype(int)
    elif "label" in sub.columns and "prediction" in sub.columns:
        sub["not_fooled"] = (sub["label"].astype(bool) == sub["prediction"].astype(bool)).astype(int)
    else:
        continue

    tampered_sub = sub[sub["type"].astype(str).str.upper().isin(["FB", "FM"])]
    catch_rate = float(tampered_sub["not_fooled"].mean()) if len(tampered_sub) > 0 else 0.0
    overall_rate = float(sub["not_fooled"].mean())

    benchmark_rows.append({
        "Evaluator": label_name,
        "Role": role_desc,
        "Patients_Evaluated": len(sub),
        "Tampered_Scan_Catch_Rate": round(catch_rate, 4),
        "Overall_Correct_Verdict_Rate": round(overall_rate, 4),
    })

df_bench = pd.DataFrame(benchmark_rows)
print("\n=== CLINICAL & FORENSIC COMPARISON ON TEST PATIENTS ===")
print(df_bench.to_string(index=False))

out_bench = MODELS_DIR / "human_vs_model_benchmark.json"
with open(out_bench, "w") as f:
    json.dump(benchmark_rows, f, indent=2)
print(f"\nSaved benchmark comparison -> {out_bench}")