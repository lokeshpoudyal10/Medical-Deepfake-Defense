import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
print(f"Running on device: {DEVICE} | Mixed Precision (AMP): {USE_AMP}")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST_PATH)
train_df = df[df["split"] == "train"].reset_index(drop=True)
val_df = df[df["split"] == "val"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)

class ForensicPatchDataset(Dataset):
    def __init__(self, split_df, is_train=False):
        self.paths = [PROJECT_ROOT / p for p in split_df["patch_path"]]
        self.bin_labels = split_df["binary_label"].values.astype(np.float32)
        self.multi_labels = split_df["multiclass_label"].values.astype(np.int64)
        self.is_train = is_train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        patch = np.load(self.paths[idx])

        if self.is_train:
            top = np.random.randint(0, 33)
            left = np.random.randint(0, 33)
            crop = patch[top : top + 160, left : left + 160, :]

            if np.random.rand() < 0.5:
                crop = np.fliplr(crop)
            if np.random.rand() < 0.5:
                crop = np.flipud(crop)
            k_rot = np.random.randint(0, 4)
            if k_rot > 0:
                crop = np.rot90(crop, k=k_rot)
        else:
            # Deterministic center 160x160 crop for Val/Test
            crop = patch[16:176, 16:176, :]

        tensor = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))).float()
        return tensor, torch.tensor(self.bin_labels[idx]), torch.tensor(self.multi_labels[idx])


train_loader = DataLoader(ForensicPatchDataset(train_df, is_train=True), batch_size=16, shuffle=True, num_workers=0)
val_loader = DataLoader(ForensicPatchDataset(val_df, is_train=False), batch_size=16, shuffle=False, num_workers=0)
test_loader = DataLoader(ForensicPatchDataset(test_df, is_train=False), batch_size=16, shuffle=False, num_workers=0)


class DualHeadForensicConvNeXt(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        in_features = backbone.classifier[2].in_features
        backbone.classifier[2] = nn.Identity()
        self.backbone = backbone

        self.head_binary = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(in_features, 1),
        )
        self.head_multiclass = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(in_features, 4),
        )

    def forward(self, x):
        feat = self.backbone(x)
        logit_bin = self.head_binary(feat).squeeze(-1)
        logits_multi = self.head_multiclass(feat)
        return logit_bin, logits_multi


model = DualHeadForensicConvNeXt().to(DEVICE)

num_auth = int((train_df["binary_label"] == 0).sum())
num_tamp = int((train_df["binary_label"] == 1).sum())
pos_weight = torch.tensor([num_auth / max(num_tamp, 1)], dtype=torch.float32, device=DEVICE)
criterion_bin = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

class_counts = np.bincount(train_df["multiclass_label"].values, minlength=4).astype(np.float32)
smooth_weights = np.sqrt(class_counts.sum() / np.maximum(class_counts, 1.0))
smooth_weights = smooth_weights / smooth_weights.mean()
criterion_multi = nn.CrossEntropyLoss(weight=torch.tensor(smooth_weights, dtype=torch.float32, device=DEVICE))

EPOCHS = 25
optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

best_val_score = -1.0
best_threshold = 0.50
best_ckpt_path = MODELS_DIR / "best_convnext_forensic.pth"

print(f"\nStarting training for {EPOCHS} epochs (pos_weight={pos_weight.item():.3f})...")

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0

    for x_batch, y_bin, y_multi in train_loader:
        x_batch = x_batch.to(DEVICE)
        y_bin = y_bin.to(DEVICE)
        y_multi = y_multi.to(DEVICE)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            out_bin, out_multi = model(x_batch)
            loss_b = criterion_bin(out_bin, y_bin)
            loss_m = criterion_multi(out_multi, y_multi)
            loss = 0.55 * loss_b + 0.45 * loss_m

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        train_loss += loss.item() * len(x_batch)

    scheduler.step()
    train_loss /= len(train_df)

    model.eval()
    val_probs_bin, val_targets_bin = [], []
    val_preds_multi, val_targets_multi = [], []

    with torch.no_grad():
        for x_batch, y_bin, y_multi in val_loader:
            x_batch = x_batch.to(DEVICE)
            out_bin, out_multi = model(x_batch)
            val_probs_bin.extend(torch.sigmoid(out_bin).cpu().numpy().tolist())
            val_targets_bin.extend(y_bin.numpy().tolist())
            val_preds_multi.extend(torch.argmax(out_multi, dim=1).cpu().numpy().tolist())
            val_targets_multi.extend(y_multi.numpy().tolist())

    val_probs_bin = np.array(val_probs_bin)
    val_targets_bin = np.array(val_targets_bin)
    val_auc = roc_auc_score(val_targets_bin, val_probs_bin)
    val_macro_f1 = f1_score(val_targets_multi, val_preds_multi, average="macro", zero_division=0)

    best_ep_thresh = 0.50
    best_ep_bal_acc = -1.0
    for th in np.linspace(0.20, 0.80, 61):
        preds_th = (val_probs_bin >= th).astype(int)
        bal_acc = balanced_accuracy_score(val_targets_bin, preds_th)
        if bal_acc > best_ep_bal_acc:
            best_ep_bal_acc = bal_acc
            best_ep_thresh = float(th)

    composite_score = 0.5 * val_auc + 0.5 * val_macro_f1
    if composite_score >= best_val_score:
        best_val_score = composite_score
        best_threshold = best_ep_thresh
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "best_threshold": best_threshold,
                "epoch": epoch,
                "val_auc": float(val_auc),
                "val_macro_f1": float(val_macro_f1),
            },
            best_ckpt_path,
        )

    if epoch % 5 == 0 or epoch == 1:
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | Loss: {train_loss:.4f} | "
            f"Val AUC: {val_auc:.4f} | Val BalAcc: {best_ep_bal_acc:.4f} (th={best_ep_thresh:.2f}) | "
            f"Val 4-Class Macro-F1: {val_macro_f1:.4f}"
        )

ckpt = torch.load(best_ckpt_path, map_location=DEVICE, weights_only=True)
model.load_state_dict(ckpt["model_state_dict"])
opt_th = ckpt["best_threshold"]
model.eval()

test_probs_bin, test_targets_bin = [], []
test_preds_multi, test_probs_multi, test_targets_multi = [], [], []

with torch.no_grad():
    for x_batch, y_bin, y_multi in test_loader:
        x_batch = x_batch.to(DEVICE)
        out_bin, out_multi = model(x_batch)
        test_probs_bin.extend(torch.sigmoid(out_bin).cpu().numpy().tolist())
        test_targets_bin.extend(y_bin.numpy().tolist())
        probs_m = torch.softmax(out_multi, dim=1).cpu().numpy()
        test_probs_multi.extend(probs_m.tolist())
        test_preds_multi.extend(np.argmax(probs_m, axis=1).tolist())
        test_targets_multi.extend(y_multi.numpy().tolist())

test_probs_bin = np.array(test_probs_bin)
test_targets_bin = np.array(test_targets_bin, dtype=int)
test_preds_bin = (test_probs_bin >= opt_th).astype(int)

print(f"\n=== PROPOSED MODEL (DUAL-HEAD CONVNEXT-TINY) @ Epoch {ckpt['epoch']} | Threshold = {opt_th:.2f} ===")
print(
    f"Test Binary Accuracy: {accuracy_score(test_targets_bin, test_preds_bin):.4f} | "
    f"Balanced Acc: {balanced_accuracy_score(test_targets_bin, test_preds_bin):.4f} | "
    f"F1: {f1_score(test_targets_bin, test_preds_bin):.4f} | "
    f"ROC-AUC: {roc_auc_score(test_targets_bin, test_probs_bin):.4f}"
)
print("\nTest Binary Classification Report:")
print(classification_report(test_targets_bin, test_preds_bin, target_names=["Authentic", "Tampered"], zero_division=0))

class_names = ["TB", "TM", "FB", "FM"]
print("=== PROPOSED MODEL: 4-CLASS FORENSIC SUBTYPE ===")
print(
    f"Test 4-Class Accuracy: {accuracy_score(test_targets_multi, test_preds_multi):.4f} | "
    f"Macro-F1: {f1_score(test_targets_multi, test_preds_multi, average='macro', zero_division=0):.4f}"
)
print(classification_report(test_targets_multi, test_preds_multi, target_names=class_names, zero_division=0))

deep_metrics = {
    "model_name": "Proposed_DualHead_Hybrid_ConvNeXt_Tiny",
    "best_epoch": int(ckpt["epoch"]),
    "optimal_threshold": round(float(opt_th), 4),
    "binary_val_auc": round(float(ckpt["val_auc"]), 4),
    "binary_test_acc": round(float(accuracy_score(test_targets_bin, test_preds_bin)), 4),
    "binary_test_bal_acc": round(float(balanced_accuracy_score(test_targets_bin, test_preds_bin)), 4),
    "binary_test_f1": round(float(f1_score(test_targets_bin, test_preds_bin)), 4),
    "binary_test_auc": round(float(roc_auc_score(test_targets_bin, test_probs_bin)), 4),
    "multiclass_test_acc": round(float(accuracy_score(test_targets_multi, test_preds_multi)), 4),
    "multiclass_test_macro_f1": round(float(f1_score(test_targets_multi, test_preds_multi, average="macro", zero_division=0)), 4),
    "test_binary_confusion_matrix": confusion_matrix(test_targets_bin, test_preds_bin).tolist(),
    "test_multiclass_confusion_matrix": confusion_matrix(test_targets_multi, test_preds_multi).tolist(),
}

with open(MODELS_DIR / "deep_forensic_metrics.json", "w") as f:
    json.dump(deep_metrics, f, indent=2)
print(f"Saved model checkpoint -> {best_ckpt_path}")
print(f"Saved deep forensic metrics -> {MODELS_DIR / 'deep_forensic_metrics.json'}")