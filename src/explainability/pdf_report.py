import base64
import tempfile
from datetime import UTC, datetime

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _safe_text(value: object) -> str:
    """Converts Unicode punctuation (e.g., em-dash) to latin-1 safe ASCII for FPDF core fonts."""
    text = str(value).replace("\u2014", "-").replace("\u2013", "-")
    return text.encode("latin-1", errors="replace").decode("latin-1")

def build_forensic_pdf_report(prediction: dict) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_fill_color(18, 38, 64)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_xy(12, 8)
    pdf.cell(0, 7, "MEDFAKE-CT FORENSICS | SCAN INTEGRITY AUDIT REPORT", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_x(12)
    utc_now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    pdf.cell(
        0,
        5,
        f"Generated: {utc_now}   |   Model: Dual-Head Hybrid ConvNeXt-Tiny (TTA)",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.ln(12)
    pdf.set_text_color(20, 20, 20)

    if prediction["is_tampered"]:
        pdf.set_fill_color(254, 226, 226)
        pdf.set_text_color(153, 27, 27)
    else:
        pdf.set_fill_color(220, 252, 231)
        pdf.set_text_color(22, 101, 52)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0,
        11,
        _safe_text(
            f"  FORENSIC VERDICT: {prediction['verdict']}   (Tampering Score: {prediction['tamper_probability']*100:.1f}%)"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        fill=True,
    )
    pdf.set_text_color(30, 30, 30)
    pdf.set_font("Helvetica", "", 10)
    pdf.ln(3)
    pdf.cell(
        0,
        6,
        _safe_text(f"Primary Subtype Classification: {prediction['subtype_description']}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.cell(
        0,
        6,
        _safe_text(
            f"Inspected ROI Center: (x={prediction['roi_center']['x']}, y={prediction['roi_center']['y']}) [{prediction['roi_center']['mode']}]"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "1. Chain-of-Custody & Cryptographic Digest", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, _safe_text(f"Source Filename : {prediction['filename']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 6, _safe_text(f"SHA-256 Hash    : {prediction['sha256']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "2. Multi-Class Forensic Subtype Probabilities", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    probs = prediction["subtype_probabilities"]
    for code, desc in [
        ("TB", "True Benign (Authentic Healthy)"),
        ("TM", "True Malignant (Authentic Cancer)"),
        ("FB", "False Benign (Tumor Removed)"),
        ("FM", "False Malicious (Tumor Injected)"),
    ]:
        pdf.cell(95, 6, f"{code} - {desc}", border=1)
        pdf.cell(35, 6, f"{probs[code]*100:.2f}%", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "3. DICOM / Image Header Audit", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    for k, v in prediction["dicom_audit"].items():
        if k == "is_dicom":
            continue
        pdf.cell(60, 6, _safe_text(k), border=1)
        pdf.cell(120, 6, _safe_text(v), border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(
        0,
        7,
        "4. Visual Forensic Localization (Lung Window | Noise Residual | Grad-CAM++)",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    panel_bytes = base64.b64decode(prediction["images_base64"]["combined_panel"])
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(panel_bytes)
        tmp_path = tmp.name

    pdf.image(tmp_path, x=15, w=180)
    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(
        0,
        5,
        "Disclaimer: Automated forensic decision-support output for research and triage verification.",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    return bytes(pdf.output())