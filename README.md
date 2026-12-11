# Lung CT Tampering Detection & Localization

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c?logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-1.34%2B-ff4b4b?logo=streamlit)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ed?logo=docker)

An end-to-end medical image forensics system designed to detect, classify, and spatially localize **3D Conditional GAN (CT-GAN)** tampering in chest computed tomography (CT) scans. Combining calibrated **Hounsfield Unit (HU)** radiology windowing, classical spatial noise-residual extraction, and a **Dual-Head Hybrid `ConvNeXt-Tiny`** architecture with **Grad-CAM++** explainability, the platform flags both malicious tumor injections and tumor removals before scans reach clinical diagnosis.

---

## Threat Model & Forensic Taxonomy

In the Mirsky et al. (*USENIX Security*) 3D CT-GAN attack framework, adversaries intercept hospital PACS traffic and alter 3D lung volumes across consecutive slices:

| Class Code | Label | Clinical & Forensic Meaning | Real-World Impact |
| :--- | :--- | :--- | :--- |
| **`TB`** | **True Benign** | Authentic, untampered healthy lung CT | Baseline normal clinical scan |
| **`TM`** | **True Malignant** | Authentic, untampered cancerous nodule | Genuine pathology requiring oncology care |
| **`FB`** | **False Benign** | **Tampered:** Real malignant tumor erased via cGAN | Missed cancer diagnosis and delayed treatment |
| **`FM`** | **False Malicious** | **Tampered:** Fake malignant tumor injected via cGAN | Unnecessary biopsy, chemotherapy, or insurance fraud |

---

## Experimental Results (Held-Out Patient-Grouped Test Set)

All splits (`70% Train / 15% Val / 15% Test` across `597` slices from `98` unique patients) are strictly grouped by patient `UUID` via `GroupShuffleSplit` to prevent adjacent-slice data leakage.

### 1. Ablation Benchmark: Classical Forensics vs. Hybrid Deep Learning

| Model Architecture | Input Representation | Binary Test Acc | Binary ROC-AUC | 4-Class Test Acc | 4-Class Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline 1:** OpenCV + Balanced Random Forest | 18 Handcrafted Core/Ring Features | 77.27% | **0.9294** | 50.00% | 0.3554 |
| **Proposed:** Dual-Head `ConvNeXt-Tiny` (TTA) | 3-Channel Hybrid Forensic Tensor | **77.27%** | 0.8941 | **77.27%** | **0.5611** |

* **Tampering Subtype Separation (`ConvNeXt-Tiny`):** `FB` (Tumor Removal) achieved **1.00 F1-score** (`1.00` Precision / `1.00` Recall); `FM` (Tumor Injection) achieved **0.80 F1-score** (`0.80` Precision / `0.80` Recall).
* **Explainability Localization:** **Grad-CAM++** achieved **76.47% (`13/17`)** Pointing-Game localization accuracy on tampered test scans.

### 2. Clinical Comparison on Held-Out Test Patients (`n = 15`)

| Evaluator | Role | Tampered Scan Catch Rate (`FB + FM`) | Overall Correct Verdict Rate |
| :--- | :--- | :---: | :---: |
| **Proposed Hybrid `ConvNeXt-Tiny` (TTA)** | **AI Forensic Detector** | **83.33%** | **73.33%** |
| Human Radiologist 2 | Board-Certified Radiologist | 8.33% | 26.67% |
| Human Radiologist 1 | Board-Certified Radiologist | 0.00% | 20.00% |
| Human Radiologist 3 | Board-Certified Radiologist | 0.00% | 20.00% |
| Baseline Screening AI (Mirsky) | Diagnostic Cancer AI | 0.00% | 10.00% |

---

## System Architecture

1. **Hybrid 3-Channel Forensic Tensor (`160 × 160 × 3`):**
   * **Channel 0 (Anatomy):** Calibrated Hounsfield Units ($HU = \text{px} \times \text{Slope} + \text{Intercept}$) clipped to the clinical lung window `[-1350 HU, +150 HU]`.
   * **Channel 1 (Spatial Noise Residual):** High-frequency sensor residual (`HU - medianBlur(HU, 3)`) exposing synthetic GAN texture smoothness.
   * **Channel 2 (Laplacian Edge Energy):** Second-order spatial derivative (`cv2.Laplacian`) highlighting boundary blending seams.
2. **Dual-Head Multi-Task Backbone:** Fine-tuned `ConvNeXt-Tiny` predicting both binary tampering probability (`Authentic` vs. `Tampered`) and 4-class forensic root cause (`TB`, `TM`, `FB`, `FM`) with 4-way Test-Time Augmentation (TTA).
3. **Explainability & Audit Layer:** Pure-PyTorch **Grad-CAM++** localization overlays, DICOM tag integrity verification, SHA-256 chain-of-custody hashing, and downloadable **PDF Scan Integrity Certificates**.
4. **Full-Stack Deployment:** Decoupled **FastAPI** REST service (`app/api/main.py`) + **Streamlit** diagnostic dashboard (`app/ui/streamlit_app.py`), containerized with **Docker Compose** and verified via **GitHub Actions CI/CD**.

---

## Repository Structure

```text
forensics_project/
├── .github/workflows/ci-cd.yml            # Automated Ruff lint, Pytest, and Docker build checks
├── app/
│   ├── api/main.py                        # FastAPI inference & PDF audit report endpoints
│   └── ui/streamlit_app.py                # 3-tab Clinical Forensics Streamlit dashboard
├── data/processed/
│   ├── metadata.csv                       # Leakage-free patient-grouped split manifest
│   └── forensic_tabular.csv               # 18 classical OpenCV/FFT/HU forensic features
├── models/
│   ├── baseline_metrics.json              # Classical Random Forest benchmark metrics
│   ├── deep_forensic_metrics.json         # Dual-Head ConvNeXt-Tiny evaluation metrics
│   └── human_vs_model_benchmark.json      # Radiologist vs. Model clinical comparison
├── src/
│   ├── data/
│   │   ├── prepare_data.py                # Raw DICOM & CSV schema inspection utility
│   │   └── prepare_data_1.py              # Patient-grouped GroupShuffleSplit manifest builder
│   ├── features/
│   │   ├── extract_forensics.py           # 16-bit HU calibration & 3-channel tensor extractor
│   │   └── train_baseline.py              # Classical OpenCV + Random Forest baseline
│   ├── model/
│   │   └── train_deep_forensics.py        # Dual-Head ConvNeXt-Tiny training pipeline
│   ├── explainability/
│   │   ├── benchmark_vs_radiologists.py   # Patient-level TTA & clinician benchmark script
│   │   ├── gradcam_engine.py              # Grad-CAM++ & Pointing-Game localization evaluator
│   │   └── pdf_report.py                  # FPDF2 Scan Integrity Audit Certificate generator
│   └── inference/
│       └── predictor.py                   # Unified DICOM/PNG predictor & auto-ROI grid scanner
├── tests/
│   └── test_forensic_pipeline.py          # Automated Pytest unit & API integration tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── ruff.toml

# 1. Install dependencies
pip install -r requirements.txt

# 2. Start FastAPI inference backend (Terminal 1)
python -m uvicorn app.api.main:app --reload --port 8000

# 3. Start Streamlit forensic dashboard (Terminal 2)
python -m streamlit run app/ui/streamlit_app.py

Containerized Stack (Docker Compose)

docker compose up --build -d

Streamlit Dashboard: http://localhost:8501

FastAPI Swagger Docs: http://localhost:8000/docs

## Live Interactive Demos

* **Primary Deployment (Posit Connect Cloud):** `https://lokeshpoudyal-medical-deepfake-defense.share.connect.posit.cloud/`