import json
import re
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from src.explainability.pdf_report import build_forensic_pdf_report
from src.inference.predictor import ForensicPredictor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

app = FastAPI(
    title="MedFake-CT Forensics API",
    description="Hybrid Deep Learning & Classical Forensics API for Detecting 3D CT-GAN Lung Scan Tampering",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = ForensicPredictor()


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "device": str(predictor.device),
        "checkpoint_loaded": predictor.ckpt_loaded,
        "checkpoint_epoch": predictor.ckpt_epoch,
        "threshold": predictor.threshold,
    }


@app.get("/benchmarks")
def get_benchmarks():
    payload = {}
    for key, fname in [
        ("baseline", "baseline_metrics.json"),
        ("deep_forensic", "deep_forensic_metrics.json"),
        ("human_vs_model", "human_vs_model_benchmark.json"),
    ]:
        fpath = MODELS_DIR / fname
        if fpath.exists():
            with open(fpath) as f:
                payload[key] = json.load(f)
    return payload


@app.post("/predict")
async def predict_single_slice(
    file: Annotated[UploadFile, File(...)],
    x: Annotated[int | None, Form()] = None,
    y: Annotated[int | None, Form()] = None,
    alpha: Annotated[float, Form()] = 0.45,
):
    try:
        file_bytes = await file.read()
        return predictor.predict_scan(
            file_bytes=file_bytes,
            filename=file.filename or "uploaded_scan.dcm",
            x=x,
            y=y,
            overlay_alpha=alpha,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict-series")
async def predict_volume_series(files: Annotated[list[UploadFile], File(...)]):
    if not files:
        raise HTTPException(status_code=400, detail="No slice files uploaded.")

    slice_results = []
    for f in files:
        file_bytes = await f.read()
        fname = f.filename or "slice.dcm"
        res = predictor.predict_scan(file_bytes=file_bytes, filename=fname)

        inst_str = res["dicom_audit"].get("InstanceNumber", "MISSING")
        if inst_str.isdigit():
            slice_idx = int(inst_str)
        else:
            nums = re.findall(r"\d+", Path(fname).stem)
            slice_idx = int(nums[-1]) if nums else len(slice_results)

        slice_results.append({
            "slice_index": slice_idx,
            "filename": fname,
            "verdict": res["verdict"],
            "is_tampered": res["is_tampered"],
            "tamper_probability": res["tamper_probability"],
            "predicted_subtype": res["predicted_subtype"],
            "roi_center": res["roi_center"],
            "combined_panel": res["images_base64"]["combined_panel"],
        })

    slice_results.sort(key=lambda r: r["slice_index"])
    max_prob = max(r["tamper_probability"] for r in slice_results)
    flagged_slices = [r["slice_index"] for r in slice_results if r["is_tampered"]]

    return {
        "total_slices": len(slice_results),
        "volume_verdict": "TAMPERED" if len(flagged_slices) > 0 else "AUTHENTIC",
        "max_tamper_probability": round(max_prob, 4),
        "flagged_slice_indices": flagged_slices,
        "slices": slice_results,
    }


@app.post("/report-pdf")
async def download_pdf_report(
    file: Annotated[UploadFile, File(...)],
    x: Annotated[int | None, Form()] = None,
    y: Annotated[int | None, Form()] = None,
):
    try:
        file_bytes = await file.read()
        pred = predictor.predict_scan(
            file_bytes=file_bytes,
            filename=file.filename or "uploaded_scan.dcm",
            x=x,
            y=y,
        )
        pdf_bytes = build_forensic_pdf_report(pred)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="forensic_audit_{Path(pred["filename"]).stem}.pdf"'},
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc