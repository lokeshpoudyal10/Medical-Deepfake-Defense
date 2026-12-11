import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.api.main import app
from src.explainability.pdf_report import build_forensic_pdf_report
from src.inference.predictor import ForensicPredictor


def _make_synthetic_png_bytes() -> bytes:
    img = np.random.randint(30, 200, size=(512, 512), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()

def test_forensic_patch_and_prediction():
    predictor = ForensicPredictor()
    png_bytes = _make_synthetic_png_bytes()
    result = predictor.predict_scan(png_bytes, "synthetic_slice.png", x=256, y=256)

    assert result["verdict"] in {"AUTHENTIC", "TAMPERED"}
    assert 0.0 <= result["tamper_probability"] <= 1.0
    assert set(result["subtype_probabilities"].keys()) == {"TB", "TM", "FB", "FM"}
    assert len(result["sha256"]) == 64

    pdf_bytes = build_forensic_pdf_report(result)
    assert pdf_bytes.startswith(b"%PDF")

def test_fastapi_endpoints():
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    png_bytes = _make_synthetic_png_bytes()
    pred_resp = client.post(
        "/predict",
        files={"file": ("test_ct.png", png_bytes, "image/png")},
        data={"x": "256", "y": "256"},
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert "verdict" in body
    assert "gradcam_overlay" in body["images_base64"]