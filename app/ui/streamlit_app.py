import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import base64
import io
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image

from src.explainability.pdf_report import build_forensic_pdf_report
from src.inference.predictor import ForensicPredictor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="MedFake-CT Forensics",
    page_icon="🫁",
    layout="wide",
)

@st.cache_resource
def get_local_predictor():
    return ForensicPredictor()

def check_api_available() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=1.2)
        return r.status_code == 200
    except requests.RequestException:
        return False

def run_inference(file_bytes: bytes, filename: str, x: int | None, y: int | None, alpha: float, use_api: bool) -> dict:
    if use_api:
        data = {"alpha": str(alpha)}
        if x is not None and y is not None:
            data["x"] = str(x)
            data["y"] = str(y)
        resp = requests.post(
            f"{API_URL}/predict",
            files={"file": (filename, file_bytes)},
            data=data,
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
    predictor = get_local_predictor()
    return predictor.predict_scan(file_bytes=file_bytes, filename=filename, x=x, y=y, overlay_alpha=alpha)


def b64_to_pil(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


use_api = check_api_available()
with st.sidebar:
    st.title("🫁 MedFake-CT Forensics")
    st.caption("3D CT-GAN Medical Tampering Detection & Localization")
    st.markdown("---")
    if use_api:
        st.success(f"Backend: FastAPI Connected ({API_URL})")
    else:
        st.info("Backend: Direct Local PyTorch Engine")

    overlay_alpha = st.slider("Grad-CAM++ Overlay Opacity", min_value=0.10, max_value=0.85, value=0.45, step=0.05)
    st.markdown("---")
    st.markdown("**Forensic Attack Taxonomy**")
    st.markdown(
        "- **TB:** True Benign (Authentic)\n"
        "- **TM:** True Malignant (Authentic)\n"
        "- **FB:** False Benign (*Tumor Erased*)\n"
        "- **FM:** False Malicious (*Tumor Injected*)"
    )

tab_inspect, tab_series, tab_bench = st.tabs([
    "🔍 Single Scan Forensic Inspector",
    "📊 3D Scan Series Analyzer",
    "🏆 Clinical & Model Benchmarks",
])

# ==============================================================================
# TAB 1: SINGLE SCAN FORENSIC INSPECTOR
# ==============================================================================
with tab_inspect:
    st.subheader("Single CT Slice Integrity & Grad-CAM++ Localization")

    col_src, col_roi = st.columns([2, 1])
    with col_src:
        input_mode = st.radio(
            "Select Scan Source",
            ["Upload CT Slice (.dcm / .png / .jpg)", "Built-In Held-Out Test Patient Sample"],
            horizontal=True,
        )

    file_bytes, filename = None, None
    preset_x, preset_y, true_label_info = None, None, None

    if input_mode == "Upload CT Slice (.dcm / .png / .jpg)":
        uploaded = st.file_uploader("Upload a Lung CT slice", type=["dcm", "png", "jpg", "jpeg"])
        if uploaded is not None:
            file_bytes = uploaded.read()
            filename = uploaded.name
    else:
        manifest_path = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
        if manifest_path.exists():
            df_meta = pd.read_csv(manifest_path)
            test_samples = df_meta[df_meta["split"] == "test"].reset_index(drop=True)
            options = [
                f"Patient {r['uuid']} | Slice {r['slice_num']} | Ground Truth: {r['raw_class']} ({r['binary_name']})"
                for _, r in test_samples.iterrows()
            ]
            selected_opt = st.selectbox("Choose a Held-Out Test Case", options)
            sel_row = test_samples.iloc[options.index(selected_opt)]
            dcm_path = Path(sel_row["filepath"])
            if not dcm_path.is_absolute():
                dcm_path = PROJECT_ROOT / dcm_path

            if dcm_path.exists():
                file_bytes = dcm_path.read_bytes()
                filename = f"patient_{sel_row['uuid']}_slice_{sel_row['slice_num']}.dcm"
                preset_x = int(sel_row["x"])
                preset_y = int(sel_row["y"])
                true_label_info = f"{sel_row['raw_class']} ({sel_row['binary_name']})"
            else:
                st.warning("Raw DICOM file not mounted locally—upload a .dcm or .png slice above.")
        else:
            st.info("metadata.csv not found locally—upload a .dcm or .png slice above.")

    with col_roi:
        coord_mode = st.selectbox("ROI Targeting Mode", ["Auto-Scan Lung Cavity", "Manual / Ground-Truth (x, y)"])
        if coord_mode == "Manual / Ground-Truth (x, y)":
            x_val = st.number_input("Center X (0–511)", min_value=0, max_value=511, value=preset_x or 256)
            y_val = st.number_input("Center Y (0–511)", min_value=0, max_value=511, value=preset_y or 256)
        else:
            x_val, y_val = None, None

    if file_bytes is not None and filename is not None:
        with st.spinner("Extracting Hounsfield Units, Noise Residuals & Grad-CAM++ Localization..."):
            pred = run_inference(file_bytes, filename, x_val, y_val, overlay_alpha, use_api)

        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Forensic Verdict", pred["verdict"], delta="ALERT" if pred["is_tampered"] else "VERIFIED", delta_color="inverse" if pred["is_tampered"] else "normal")
        m2.metric("Tampering Probability", f"{pred['tamper_probability']*100:.1f}%")
        m3.metric("Predicted Subtype", pred["predicted_subtype"])
        m4.metric("Inspected ROI", f"({pred['roi_center']['x']}, {pred['roi_center']['y']})")

        if true_label_info:
            st.caption(f"Ground-Truth Dataset Label: **{true_label_info}** | ROI Mode: **{pred['roi_center']['mode']}**")

        v1, v2, v3, v4 = st.columns(4)
        v1.image(b64_to_pil(pred["images_base64"]["full_context"]), caption="Full Slice & Inspected ROI", use_container_width=True)
        v2.image(b64_to_pil(pred["images_base64"]["ct_roi"]), caption="Ch 0: Lung Window HU", use_container_width=True)
        v3.image(b64_to_pil(pred["images_base64"]["noise_residual"]), caption="Ch 1: Spatial Noise Residual", use_container_width=True)
        v4.image(b64_to_pil(pred["images_base64"]["gradcam_overlay"]), caption="Grad-CAM++ Tamper Heatmap", use_container_width=True)

        c_chart, c_meta = st.columns([1, 1])
        with c_chart:
            probs_df = pd.DataFrame({
                "Subtype": list(pred["subtype_probabilities"].keys()),
                "Probability": [v * 100 for v in pred["subtype_probabilities"].values()],
            })
            fig_prob = px.bar(
                probs_df,
                x="Subtype",
                y="Probability",
                color="Subtype",
                range_y=[0, 100],
                title="4-Class Forensic Subtype Confidence (%)",
                color_discrete_map={"TB": "#22c55e", "TM": "#3b82f6", "FB": "#ef4444", "FM": "#f97316"},
            )
            st.plotly_chart(fig_prob, use_container_width=True)

        with c_meta:
            st.markdown("**DICOM Header & Chain-of-Custody Audit**")
            audit_rows = [{"Field": "SHA-256 Digest", "Value": pred["sha256"][:32] + "..."}]
            for k, v in pred["dicom_audit"].items():
                if k != "is_dicom":
                    audit_rows.append({"Field": k, "Value": str(v)})
            st.dataframe(pd.DataFrame(audit_rows), hide_index=True, use_container_width=True)

        pdf_bytes = build_forensic_pdf_report(pred)
        st.download_button(
            label="📄 Download Forensic Audit Certificate (PDF)",
            data=pdf_bytes,
            file_name=f"forensic_audit_{Path(filename).stem}.pdf",
            mime="application/pdf",
        )

# ==============================================================================
# TAB 2: 3D SCAN SERIES ANALYZER
# ==============================================================================
with tab_series:
    st.subheader("3D CT Volume Slice-Series Anomaly Profiler")
    st.write("Upload multiple consecutive slices from a patient CT series to detect localized 3D CT-GAN tampering across slice depth.")

    multi_files = st.file_uploader(
        "Upload consecutive CT slices (.dcm or .png)",
        type=["dcm", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    if multi_files:
        predictor = get_local_predictor()
        series_records = []
        progress = st.progress(0)
        for i, f in enumerate(multi_files):
            res = predictor.predict_scan(f.read(), f.name, overlay_alpha=overlay_alpha)
            inst = res["dicom_audit"].get("InstanceNumber", "MISSING")
            s_idx = int(inst) if inst.isdigit() else i
            series_records.append({
                "Slice": s_idx,
                "Filename": f.name,
                "Tamper_Prob": res["tamper_probability"] * 100.0,
                "Verdict": res["verdict"],
                "Subtype": res["predicted_subtype"],
                "Panel": res["images_base64"]["combined_panel"],
            })
            progress.progress((i + 1) / len(multi_files))

        df_series = pd.DataFrame(series_records).sort_values("Slice").reset_index(drop=True)
        fig_series = go.Figure()
        fig_series.add_trace(go.Scatter(
            x=df_series["Slice"],
            y=df_series["Tamper_Prob"],
            mode="lines+markers",
            name="Tampering Score (%)",
            line={"color": "#ef4444", "width": 3},
        ))
        fig_series.add_hline(y=45.0, line_dash="dash", line_color="orange", annotation_text="Decision Threshold (45%)")
        fig_series.update_layout(
            title="Tampering Probability Profile Across 3D Slice Depth",
            xaxis_title="CT Slice Index",
            yaxis_title="Tampering Probability (%)",
            yaxis_range=[0, 105],
        )
        st.plotly_chart(fig_series, use_container_width=True)

        peak_row = df_series.loc[df_series["Tamper_Prob"].idxmax()]
        st.warning(
            f"Peak Anomaly Detected on **{peak_row['Filename']}** (Slice {peak_row['Slice']}) — "
            f"Tampering Score: **{peak_row['Tamper_Prob']:.1f}%** | Subtype: **{peak_row['Subtype']}**"
        )
        st.image(b64_to_pil(peak_row["Panel"]), caption=f"Peak Suspicious Slice: {peak_row['Filename']} (Lung HU | Residual | Grad-CAM++)", use_container_width=True)

# ==============================================================================
# TAB 3: CLINICAL & MODEL BENCHMARKS
# ==============================================================================
with tab_bench:
    st.subheader("Held-Out Test Evaluation: Proposed Model vs. Human Radiologists & Baseline AI")

    bench_path = PROJECT_ROOT / "models" / "human_vs_model_benchmark.json"
    base_path = PROJECT_ROOT / "models" / "baseline_metrics.json"
    deep_path = PROJECT_ROOT / "models" / "deep_forensic_metrics.json"

    if bench_path.exists():
        df_human = pd.DataFrame(json.loads(bench_path.read_text()))
        df_human["Tampered Catch Rate (%)"] = df_human["Tampered_Scan_Catch_Rate"] * 100
        df_human["Overall Verdict Accuracy (%)"] = df_human["Overall_Correct_Verdict_Rate"] * 100

        fig_bench = px.bar(
            df_human,
            x="Evaluator",
            y=["Tampered Catch Rate (%)", "Overall Verdict Accuracy (%)"],
            barmode="group",
            title="Tampered Scan Detection: Hybrid ConvNeXt-Tiny vs. Radiologists & Screening AI",
            color_discrete_sequence=["#ef4444", "#3b82f6"],
        )
        st.plotly_chart(fig_bench, use_container_width=True)
        st.dataframe(df_human[["Evaluator", "Role", "Patients_Evaluated", "Tampered Catch Rate (%)", "Overall Verdict Accuracy (%)"]], hide_index=True, use_container_width=True)

    if base_path.exists() and deep_path.exists():
        st.markdown("---")
        st.subheader("Ablation Study: Classical OpenCV Forensics vs. Dual-Head Hybrid ConvNeXt-Tiny")
        b_m = json.loads(base_path.read_text())
        d_m = json.loads(deep_path.read_text())

        comp_df = pd.DataFrame([
            {
                "Model": "Baseline 1: Classical OpenCV + Random Forest",
                "Binary Test Acc": f"{b_m['binary_test_acc']*100:.2f}%",
                "Binary ROC-AUC": f"{b_m['binary_test_auc']:.4f}",
                "4-Class Test Acc": f"{b_m['multiclass_test_acc']*100:.2f}%",
                "4-Class Macro-F1": f"{b_m['multiclass_test_macro_f1']:.4f}",
            },
            {
                "Model": "Proposed: Dual-Head Hybrid ConvNeXt-Tiny",
                "Binary Test Acc": f"{d_m['binary_test_acc']*100:.2f}%",
                "Binary ROC-AUC": f"{d_m['binary_test_auc']:.4f}",
                "4-Class Test Acc": f"{d_m['multiclass_test_acc']*100:.2f}%",
                "4-Class Macro-F1": f"{d_m['multiclass_test_macro_f1']:.4f}",
            },
        ])
        st.dataframe(comp_df, hide_index=True, use_container_width=True)