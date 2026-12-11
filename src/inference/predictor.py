import base64
import hashlib
import io
from pathlib import Path
import os
import urllib.request

import cv2
import numpy as np
import pydicom
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = PROJECT_ROOT / "models" / "best_convnext_forensic.pth"
CLASS_NAMES = ["TB", "TM", "FB", "FM"]
CLASS_DESCRIPTIONS = {
    "TB": "True Benign (Authentic Healthy Scan)",
    "TM": "True Malignant (Authentic Cancerous Nodule)",
    "FB": "False Benign (TAMPERED — Real Tumor Erased)",
    "FM": "False Malicious (TAMPERED — Fake Tumor Injected)",
}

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


def encode_png_base64(bgr_img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr_img)
    if not ok:
        raise ValueError("Failed to encode image to PNG.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


class ForensicPredictor:
    def __init__(self, ckpt_path: Path = DEFAULT_CKPT, threshold: float = 0.45):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = threshold
        self.model = DualHeadForensicConvNeXt().to(self.device)
        self.ckpt_loaded = False
        self.ckpt_epoch = 0
        
        ckpt_path = Path(ckpt_path)
        model_url = os.getenv(
            "MODEL_WEIGHTS_URL",
            "https://github.com/lokeshpoudyal10/Medical-Deepfake-Defense/releases/download/v1.0.0/best_convnext_forensic.pth",
        )
        if not ckpt_path.exists() and model_url:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(model_url, ckpt_path)

        if Path(ckpt_path).exists():
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.ckpt_loaded = True
            self.ckpt_epoch = int(ckpt.get("epoch", 0))

        self.model.eval()

    def load_image_to_hu(self, file_bytes: bytes, filename: str):
        sha256_hash = hashlib.sha256(file_bytes).hexdigest()
        ext = Path(filename).suffix.lower()
        dicom_audit = {"file_type": ext.lstrip(".").upper() or "UNKNOWN", "is_dicom": False}

        if ext == ".dcm":
            ds = pydicom.dcmread(io.BytesIO(file_bytes))
            raw_px = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            hu_full = raw_px * slope + intercept

            required_tags = ["PatientID", "Modality", "StudyInstanceUID", "InstanceNumber", "Rows", "Columns"]
            missing_tags = [t for t in required_tags if not hasattr(ds, t)]
            dicom_audit = {
                "file_type": "DICOM (.dcm)",
                "is_dicom": True,
                "PatientID": str(getattr(ds, "PatientID", "MISSING")),
                "Modality": str(getattr(ds, "Modality", "MISSING")),
                "Manufacturer": str(getattr(ds, "Manufacturer", "UNSPECIFIED")),
                "InstanceNumber": str(getattr(ds, "InstanceNumber", "MISSING")),
                "SliceLocation": str(getattr(ds, "SliceLocation", "MISSING")),
                "Dimensions": f"{hu_full.shape[1]}x{hu_full.shape[0]}",
                "RescaleSlope_Intercept": f"{slope} / {intercept}",
                "Header_Integrity": "PASS" if len(missing_tags) == 0 else f"WARNING (Missing: {', '.join(missing_tags)})",
            }
        else:
            arr = np.frombuffer(file_bytes, dtype=np.uint8)
            gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"Unsupported or corrupted image file: {filename}")
            hu_full = (gray.astype(np.float32) / 255.0) * 1500.0 - 1350.0
            dicom_audit["Dimensions"] = f"{hu_full.shape[1]}x{hu_full.shape[0]}"
            dicom_audit["Header_Integrity"] = "N/A (8-bit Raster Image)"

        return hu_full, dicom_audit, sha256_hash

    def build_forensic_patch(self, hu_full: np.ndarray, cx: int, cy: int) -> np.ndarray:
        half = 80
        hu_padded = np.pad(hu_full, pad_width=half, mode="reflect")
        px_x = int(np.clip(cx, 0, hu_full.shape[1] - 1)) + half
        px_y = int(np.clip(cy, 0, hu_full.shape[0] - 1)) + half
        hu_patch = hu_padded[px_y - half : px_y + half, px_x - half : px_x + half]

        ch0 = np.clip((hu_patch - (-1350.0)) / 1500.0, 0.0, 1.0).astype(np.float32)
        median_hu = cv2.medianBlur(hu_patch, 3)
        residual = hu_patch - median_hu
        ch1 = np.clip((residual - residual.mean()) / (residual.std() + 1e-6), -5.0, 5.0).astype(np.float32)
        lap = cv2.Laplacian(ch0, cv2.CV_32F, ksize=3)
        ch2 = np.clip((lap - lap.mean()) / (lap.std() + 1e-6), -5.0, 5.0).astype(np.float32)

        return np.stack([ch0, ch1, ch2], axis=-1)

    def locate_most_suspicious_roi(self, hu_full: np.ndarray):
        h, w = hu_full.shape
        if h <= 192 and w <= 192:
            return w // 2, h // 2

        ys = list(range(112, max(h - 112, 113), 72))
        xs = list(range(112, max(w - 112, 113), 72))
        candidates = []
        tensors = []

        for y in ys:
            for x in xs:
                patch = self.build_forensic_patch(hu_full, x, y)
                if patch[:, :, 0].mean() < 0.08:
                    continue
                candidates.append((x, y))
                tensors.append(torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1))).float())

        if not tensors:
            return w // 2, h // 2

        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            out_bin, _ = self.model(batch)
            probs = torch.sigmoid(out_bin).cpu().numpy()

        best_idx = int(np.argmax(probs))
        return candidates[best_idx]

    def _compute_gradcam_pp(self, crop_160: np.ndarray) -> np.ndarray:
        activations, gradients = [], []
        target_layer = self.model.backbone.features[-1][-1]
        h_fwd = target_layer.register_forward_hook(lambda m, inp, out: activations.append(out))
        h_bwd = target_layer.register_full_backward_hook(lambda m, gin, gout: gradients.append(gout[0]))

        tensor = torch.from_numpy(np.ascontiguousarray(crop_160.transpose(2, 0, 1))).float().unsqueeze(0).to(self.device)
        self.model.zero_grad()
        logit_bin, _ = self.model(tensor)
        logit_bin[0].backward()

        h_fwd.remove()
        h_bwd.remove()

        act = activations[0]
        grad = gradients[0]
        grad_2 = grad.pow(2)
        grad_3 = grad.pow(3)
        alpha = grad_2 / (2.0 * grad_2 + (act * grad_3).sum(dim=(2, 3), keepdim=True) + 1e-7)
        weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)

        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(160, 160), mode="bicubic", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()
        return (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)

    def predict_scan(
        self,
        file_bytes: bytes,
        filename: str,
        x: int | None = None,
        y: int | None = None,
        overlay_alpha: float = 0.45,
    ) -> dict:
        hu_full, dicom_audit, sha256_hash = self.load_image_to_hu(file_bytes, filename)

        if x is None or y is None:
            cx, cy = self.locate_most_suspicious_roi(hu_full)
            roi_mode = "Automatic Lung Grid Scan"
        else:
            cx, cy = int(x), int(y)
            roi_mode = "Targeted Coordinate ROI"

        crop = self.build_forensic_patch(hu_full, cx, cy)

        views = [crop, np.fliplr(crop), np.flipud(crop), np.rot90(crop, k=1)]
        batch_t = torch.stack(
            [torch.from_numpy(np.ascontiguousarray(v.transpose(2, 0, 1))).float() for v in views]
        ).to(self.device)

        with torch.no_grad():
            out_bin, out_multi = self.model(batch_t)
            tamper_prob = float(torch.sigmoid(out_bin).mean().item())
            multi_probs = torch.softmax(out_multi, dim=1).mean(dim=0).cpu().numpy()

        is_tampered = tamper_prob >= self.threshold
        pred_idx = int(np.argmax(multi_probs))
        pred_subtype = CLASS_NAMES[pred_idx]

        cam_160 = self._compute_gradcam_pp(crop)

        ct_u8 = np.clip(crop[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
        ct_bgr = cv2.cvtColor(ct_u8, cv2.COLOR_GRAY2BGR)

        res_norm = (crop[:, :, 1] - crop[:, :, 1].min()) / (crop[:, :, 1].max() - crop[:, :, 1].min() + 1e-8)
        res_bgr = cv2.applyColorMap(np.clip(res_norm * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_BONE)

        heat_bgr = cv2.applyColorMap(np.clip(cam_160 * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay_bgr = cv2.addWeighted(ct_bgr, 1.0 - overlay_alpha, heat_bgr, overlay_alpha, 0)
        combined_bgr = np.hstack([ct_bgr, res_bgr, overlay_bgr])

        full_norm = np.clip((hu_full - (-1350.0)) / 1500.0 * 255.0, 0, 255).astype(np.uint8)
        full_bgr = cv2.cvtColor(full_norm, cv2.COLOR_GRAY2BGR)
        box_color = (0, 0, 255) if is_tampered else (0, 200, 0)
        cv2.rectangle(full_bgr, (max(cx - 80, 0), max(cy - 80, 0)), (min(cx + 80, full_bgr.shape[1] - 1), min(cy + 80, full_bgr.shape[0] - 1)), box_color, 2)

        return {
            "filename": filename,
            "sha256": sha256_hash,
            "verdict": "TAMPERED" if is_tampered else "AUTHENTIC",
            "is_tampered": bool(is_tampered),
            "tamper_probability": round(tamper_prob, 4),
            "threshold_used": self.threshold,
            "predicted_subtype": pred_subtype,
            "subtype_description": CLASS_DESCRIPTIONS[pred_subtype],
            "subtype_probabilities": {
                CLASS_NAMES[i]: round(float(multi_probs[i]), 4) for i in range(4)
            },
            "roi_center": {"x": cx, "y": cy, "mode": roi_mode},
            "dicom_audit": dicom_audit,
            "images_base64": {
                "full_context": encode_png_base64(full_bgr),
                "ct_roi": encode_png_base64(ct_bgr),
                "noise_residual": encode_png_base64(res_bgr),
                "gradcam_overlay": encode_png_base64(overlay_bgr),
                "combined_panel": encode_png_base64(combined_bgr),
            },
        }