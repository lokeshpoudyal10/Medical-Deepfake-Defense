import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABULAR_PATH = PROJECT_ROOT / "data" / "processed" / "forensic_tabular.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(TABULAR_PATH)

meta_cols = {"row_idx", "split", "uuid", "raw_class", "binary_label", "multiclass_label"}
feature_cols = [c for c in df.columns if c not in meta_cols]

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "val"]
test_df = df[df["split"] == "test"]

X_train, X_val, X_test = train_df[feature_cols], val_df[feature_cols], test_df[feature_cols]

rf_bin = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    class_weight="balanced",
    random_state=42,
    n_jobs=1
)

rf_bin.fit(X_train, train_df["binary_label"])

val_bin_preds = rf_bin.predict(X_val)
val_bin_probs = rf_bin.predict_proba(X_val)[:, 1]
test_bin_preds = rf_bin.predict(X_test)
test_bin_probs = rf_bin.predict_proba(X_test)[:, 1]

print("=== BASELINE 1 (OPENCV + RANDOM FOREST): BINARY TAMPERING ===")
print(f"Val  Accuracy: {accuracy_score(val_df['binary_label'], val_bin_preds):.4f} | F1: {f1_score(val_df['binary_label'], val_bin_preds):.4f} | ROC-AUC: {roc_auc_score(val_df['binary_label'], val_bin_probs):.4f}")
print(f"Test Accuracy: {accuracy_score(test_df['binary_label'], test_bin_preds):.4f} | F1: {f1_score(test_df['binary_label'], test_bin_preds):.4f} | ROC-AUC: {roc_auc_score(test_df['binary_label'], test_bin_probs):.4f}")
print("\nTest Binary Classification Report:")
print(classification_report(test_df["binary_label"], test_bin_preds, target_names=["Authentic", "Tampered"], zero_division=0))

# --- TASK B: 4-CLASS FORENSIC SUBTYPE (TB, TM, FB, FM) ---

rf_multi = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    class_weight="balanced",
    random_state=42,
    n_jobs=1
)
rf_multi.fit(X_train, train_df["multiclass_label"])

test_multi_preds = rf_multi.predict(X_test)
class_names = ["TB", "TM", "FB", "FM"]

print("=== BASELINE 1 (OPENCV + RANDOM FOREST): 4-CLASS SUBTYPE ===")
print(f"Test 4-Class Accuracy: {accuracy_score(test_df['multiclass_label'], test_multi_preds):.4f} | Macro-F1: {f1_score(test_df['multiclass_label'], test_multi_preds, average='macro'):.4f}")
print(classification_report(test_df["multiclass_label"], test_multi_preds, target_names=class_names, zero_division=0))

importance = pd.Series(rf_bin.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("Top 5 Classical Forensic Features:")
print(importance.head(5).to_string())

metrics_summary = {
    "model_name": "Baseline_1_OpenCV_RandomForest",
    "binary_val_acc": round(float(accuracy_score(val_df["binary_label"], val_bin_preds)), 4),
    "binary_val_auc": round(float(roc_auc_score(val_df["binary_label"], val_bin_probs)), 4),
    "binary_test_acc": round(float(accuracy_score(test_df["binary_label"], test_bin_preds)), 4),
    "binary_test_f1": round(float(f1_score(test_df["binary_label"], test_bin_preds)), 4),
    "binary_test_auc": round(float(roc_auc_score(test_df["binary_label"], test_bin_probs)), 4),
    "multiclass_test_acc": round(float(accuracy_score(test_df["multiclass_label"], test_multi_preds)), 4),
    "multiclass_test_macro_f1": round(float(f1_score(test_df["multiclass_label"], test_multi_preds, average="macro")), 4),
    "test_binary_confusion_matrix": confusion_matrix(test_df["binary_label"], test_bin_preds).tolist(),
}

out_json = MODELS_DIR / "baseline_metrics.json"
with open(out_json, "w") as f:
    json.dump(metrics_summary, f, indent=2)
print(f"\nSaved baseline metrics -> {out_json}")