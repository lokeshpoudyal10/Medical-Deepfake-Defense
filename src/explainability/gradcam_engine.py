from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
CKPT_PATH = PROJECT_ROOT / "models" / "best_convnext_forensic.pth"
OUT_VIZ_DIR = PROJECT_ROOT / "reports" / "gradcam_samples"
OUT_VIZ_DIR.mkdir(parents=True, exist_ok=True)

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


def generate_gradcam_plusplus(model, input_tensor, target_class_idx=None):
    """
    Computes Grad-CAM++ spatial localization heatmap on ConvNeXt-Tiny's final feature stage.
    If target_class_idx is None, explains the Binary Tampering logit; otherwise explains the 4-class logit.
    """
    activations = []
    gradients = []

    target_layer = model.backbone.features[-1][-1]
    fwd_handle = target_layer.register_forward_hook(lambda m, inp, out: activations.append(out))
    bwd_handle = target_layer.register_full_backward_hook(lambda m, gin, gout: gradients.append(gout[0]))

    model.zero_grad()
    logit_bin, logits_multi = model(input_tensor)
    score = logit_bin[0] if target_class_idx is None else logits_multi[0, target_class_idx]
    score.backward()

    fwd_handle.remove()
    bwd_handle.remove()

    act = activations[0]   # (1, C, H, W)
    grad = gradients[0]    # (1, C, H, W)

    grad_2 = grad.pow(2)
    grad_3 = grad.pow(3)
    sum_act_grad3 = (act * grad_3).sum(dim=(2, 3), keepdim=True)
    alpha = grad_2 / (2.0 * grad_2 + sum_act_grad3 + 1e-7)
    weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)

    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(160, 160), mode="bicubic", align_corners=False)
    cam_np = cam.squeeze().detach().cpu().numpy()
    cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)

    prob_tamper = float(torch.sigmoid(logit_bin[0]).item())
    probs_4class = torch.softmax(logits_multi[0], dim=0).detach().cpu().numpy()
    return cam_np, prob_tamper, probs_4class


def create_side_by_side_overlay(patch_160, cam_160, alpha=0.45):
    """Creates a clean 3-panel side-by-side image: [Lung CT | Noise Residual | Grad-CAM++ Overlay]."""
    ct_uint8 = np.clip(patch_160[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
    ct_bgr = cv2.cvtColor(ct_uint8, cv2.COLOR_GRAY2BGR)

    res_norm = (patch_160[:, :, 1] - patch_160[:, :, 1].min()) / (
        patch_160[:, :, 1].max() - patch_160[:, :, 1].min() + 1e-8
    )
    res_bgr = cv2.applyColorMap(np.clip(res_norm * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_BONE)

    heatmap_bgr = cv2.applyColorMap(np.clip(cam_160 * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay_bgr = cv2.addWeighted(ct_bgr, 1.0 - alpha, heatmap_bgr, alpha, 0)

    cv2.drawMarker(overlay_bgr, (80, 80), (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=12, thickness=1)
    return np.hstack([ct_bgr, res_bgr, overlay_bgr])


if __name__ == "__main__":
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
    model = DualHeadForensicConvNeXt().to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    df = pd.read_csv(MANIFEST_PATH)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    class_names = ["TB", "TM", "FB", "FM"]

    pointing_hits = 0
    tampered_total = 0

    for idx, row in test_df.iterrows():
        patch = np.load(PROJECT_ROOT / row["patch_path"])
        crop = patch[16:176, 16:176, :]
        tensor = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))).float().unsqueeze(0).to(DEVICE)

        cam_160, prob_t, probs_4 = generate_gradcam_plusplus(model, tensor)
        pred_cls = class_names[int(np.argmax(probs_4))]

        if row["binary_label"] == 1:
            tampered_total += 1
            peak_y, peak_x = np.unravel_index(np.argmax(cam_160), cam_160.shape)
            dist = np.hypot(peak_x - 80, peak_y - 80)
            if dist <= 35.0:
                pointing_hits += 1

        panel = create_side_by_side_overlay(crop, cam_160)
        out_img = OUT_VIZ_DIR / f"test_{idx:02d}_uuid{row['uuid']}_true-{row['raw_class']}_pred-{pred_cls}_p{prob_t:.2f}.png"
        cv2.imwrite(str(out_img), panel)

    loc_acc = pointing_hits / max(tampered_total, 1)
    print(f"Generated {len(test_df)} Grad-CAM++ 3-panel forensic overlays -> {OUT_VIZ_DIR}")
    print(f"Grad-CAM++ Pointing-Game Localization Accuracy on Tampered Test Scans: {loc_acc:.4f} ({pointing_hits}/{tampered_total})")