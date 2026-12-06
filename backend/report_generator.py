"""
report_generator.py
Generates professional clinical AI research prototype PDF reports for:
1. Tabular ANN Analysis (WDBC cell nucleus measurements + SHAP/LIME/Decision Tree rules)
2. Image CNN Analysis (Histopathology classification + Grad-CAM heatmap overlay)
"""

import io
import datetime
import base64
from xml.sax.saxutils import escape as xml_escape
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    KeepTogether,
    HRFlowable,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from PIL import Image as PILImage


PRIMARY_COLOR = colors.HexColor("#087d81")      # Teal
SECONDARY_COLOR = colors.HexColor("#1e293b")    # Slate dark
BORDER_COLOR = colors.HexColor("#cbd5e1")       # Border grey
BG_LIGHT = colors.HexColor("#f8fafc")           # Light background
ALERT_RED = colors.HexColor("#b91c1c")          # Malignant red
SUCCESS_TEAL = colors.HexColor("#0f766e")       # Benign teal


def _get_base_styles():
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=PRIMARY_COLOR,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "Heading2Custom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=SECONDARY_COLOR,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155"),
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#64748b"),
    )
    return {
        "title": title_style,
        "subtitle": subtitle_style,
        "h2": h2_style,
        "body": body_style,
        "disclaimer": disclaimer_style,
    }


def _build_header(story, styles, report_type: str):
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header_data = [
        [
            Paragraph("<b>OncoExplain</b> · Multimodal Medical AI", styles["title"]),
            Paragraph(f"<b>Report Type:</b> {report_type}<br/><b>Generated:</b> {now_str}", styles["body"]),
        ]
    ]
    header_table = Table(header_data, colWidths=[4.0 * inch, 3.0 * inch])
    header_table.setStyle(
        TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (1, 0), (1, 0), "RIGHT"),
        ])
    )
    story.append(header_table)
    story.append(Paragraph("Final Year Engineering Project · Group 14 · Explainable AI for Healthcare", styles["subtitle"]))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY_COLOR, spaceBefore=2, spaceAfter=10))


def _build_disclaimer(story, styles):
    disclaimer_text = (
        "<b>ACADEMIC PROTOTYPE NOTICE:</b> This report is generated automatically by an experimental "
        "academic machine-learning research system for educational evaluation only. Predictions, "
        "confidence scores, surrogate decision-tree rules, and Grad-CAM visualizations are research outputs "
        "and do NOT constitute validated medical diagnoses, clinical recommendations, or tumor segmentations. "
        "Consult a certified pathologist and medical specialist for all clinical healthcare decisions."
    )
    box_data = [[Paragraph(disclaimer_text, styles["disclaimer"])]]
    box_table = Table(box_data, colWidths=[7.0 * inch])
    box_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#fecaca")),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ])
    )
    story.append(Spacer(1, 12))
    story.append(box_table)


def generate_tabular_pdf(
    prediction: str,
    confidence: float,
    probability_benign: float,
    probability_malignant: float,
    feature_dict: dict,
    shap_explanation: list,
    lime_explanation: list,
    rules: list,
) -> bytes:
    """Generate a PDF for Tabular ANN predictions and XAI explanations."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    styles = _get_base_styles()
    story = []

    _build_header(story, styles, "Tabular Cell Nucleus Analysis (ANN)")

    # 1. Prediction summary card
    pred_color = ALERT_RED if prediction.lower() == "malignant" else SUCCESS_TEAL
    pred_escaped = xml_escape(str(prediction).upper())
    summary_data = [
        [
            Paragraph("<b>Predicted Class:</b>", styles["body"]),
            Paragraph(f"<font color='{pred_color.hexval()}'><b>{pred_escaped}</b></font>", styles["h2"]),
            Paragraph("<b>Model Confidence:</b>", styles["body"]),
            Paragraph(f"<b>{confidence * 100:.2f}%</b>", styles["h2"]),
        ],
        [
            Paragraph("<b>P(Benign):</b>", styles["body"]),
            Paragraph(f"{probability_benign:.4f} ({probability_benign * 100:.1f}%)", styles["body"]),
            Paragraph("<b>P(Malignant):</b>", styles["body"]),
            Paragraph(f"{probability_malignant:.4f} ({probability_malignant * 100:.1f}%)", styles["body"]),
        ],
    ]
    summary_table = Table(summary_data, colWidths=[1.5 * inch, 2.0 * inch, 1.5 * inch, 2.0 * inch])
    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
            ("BOX", (0, 0), (-1, -1), 1, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
    )
    story.append(summary_table)
    story.append(Spacer(1, 10))

    # 2. Decision tree rules
    story.append(Paragraph("Surrogate Decision-Tree IF-THEN Rules", styles["h2"]))
    if rules:
        rules_text = "<br/>".join([xml_escape(f"• IF {r}" if not str(r).startswith("IF") else f"• {r}") for r in rules[:6]])
        story.append(Paragraph(rules_text, styles["body"]))
    else:
        story.append(Paragraph("Decision tree rules not available.", styles["body"]))
    story.append(Spacer(1, 8))

    # 3. Top SHAP and LIME features side-by-side
    story.append(Paragraph("Explainable AI Insights (SHAP & LIME)", styles["h2"]))
    xai_rows = [["Feature", "SHAP Impact", "Feature", "LIME Impact"]]
    shap_items = shap_explanation[:6] if shap_explanation else []
    lime_items = lime_explanation[:6] if lime_explanation else []
    max_len = max(len(shap_items), len(lime_items), 1)

    for i in range(max_len):
        s_feat = shap_items[i].get("feature", "—") if i < len(shap_items) else "—"
        s_val = f"{float(shap_items[i].get('contribution', shap_items[i].get('value', 0.0))):+.4f}" if i < len(shap_items) else "—"
        l_feat = lime_items[i].get("feature", "—") if i < len(lime_items) else "—"
        l_val = f"{float(lime_items[i].get('contribution', lime_items[i].get('value', 0.0))):+.4f}" if i < len(lime_items) else "—"
        xai_rows.append([s_feat, s_val, l_feat, l_val])

    xai_table = Table(xai_rows, colWidths=[2.2 * inch, 1.3 * inch, 2.2 * inch, 1.3 * inch])
    xai_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(xai_table)
    story.append(Spacer(1, 8))

    # 4. Input Clinical Features Sample
    if feature_dict:
        story.append(Paragraph("Submitted Patient Cell Nucleus Measurements (WDBC Sample)", styles["h2"]))
        feat_rows = [["Feature", "Value", "Feature", "Value"]]
        items = list(feature_dict.items())
        half = (len(items) + 1) // 2
        for i in range(half):
            f1, v1 = items[i]
            if i + half < len(items):
                f2, v2 = items[i + half]
            else:
                f2, v2 = "—", "—"
            v1_str = f"{float(v1):.4f}" if isinstance(v1, (int, float)) else str(v1)
            v2_str = f"{float(v2):.4f}" if isinstance(v2, (int, float)) else str(v2)
            feat_rows.append([f1, v1_str, f2, v2_str])

        feat_table = Table(feat_rows, colWidths=[2.2 * inch, 1.3 * inch, 2.2 * inch, 1.3 * inch])
        feat_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ])
        )
        story.append(feat_table)

    _build_disclaimer(story, styles)
    doc.build(story)
    return buffer.getvalue()


def generate_image_pdf(
    prediction: str,
    confidence: float,
    probability_benign: float,
    probability_malignant: float,
    filename: str,
    original_image_bytes: bytes,
    gradcam_data_uri: str = None,
    gradcam_available: bool = True,
    gradcam_note: str = None,
) -> bytes:
    """Generate a PDF for Histopathology CNN predictions and Grad-CAM explanations."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    styles = _get_base_styles()
    story = []

    _build_header(story, styles, "Breast Histopathology Image Analysis (EffNetV2-ViT)")

    # 1. Prediction summary card
    pred_color = ALERT_RED if prediction.lower() == "malignant" else SUCCESS_TEAL
    pred_escaped = xml_escape(str(prediction).upper())
    filename_escaped = xml_escape(str(filename or "Uploaded specimen"))
    summary_data = [
        [
            Paragraph("<b>Predicted Class:</b>", styles["body"]),
            Paragraph(f"<font color='{pred_color.hexval()}'><b>{pred_escaped}</b></font>", styles["h2"]),
            Paragraph("<b>Model Confidence:</b>", styles["body"]),
            Paragraph(f"<b>{confidence * 100:.2f}%</b>", styles["h2"]),
        ],
        [
            Paragraph("<b>P(Benign):</b>", styles["body"]),
            Paragraph(f"{probability_benign:.4f} ({probability_benign * 100:.1f}%)", styles["body"]),
            Paragraph("<b>P(Malignant):</b>", styles["body"]),
            Paragraph(f"{probability_malignant:.4f} ({probability_malignant * 100:.1f}%)", styles["body"]),
        ],
        [
            Paragraph("<b>Image Source:</b>", styles["body"]),
            Paragraph(filename_escaped, styles["body"]),
            Paragraph("<b>Model Architecture:</b>", styles["body"]),
            Paragraph("EffNetV2-ViT (EfficientNetV2-S + ViT)", styles["body"]),
        ]
    ]
    summary_table = Table(summary_data, colWidths=[1.5 * inch, 2.0 * inch, 1.5 * inch, 2.0 * inch])
    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
            ("BOX", (0, 0), (-1, -1), 1, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(summary_table)
    story.append(Spacer(1, 12))

    # 2. Visual comparison (Original vs Grad-CAM)
    story.append(Paragraph("Visual Evidence & Grad-CAM Attention Heatmap", styles["h2"]))

    # Prepare images for ReportLab
    img_cells = []
    headers = []

    # Original Image
    if original_image_bytes:
        try:
            orig_pil = PILImage.open(io.BytesIO(original_image_bytes)).convert("RGB")
            orig_buf = io.BytesIO()
            orig_pil.save(orig_buf, format="PNG")
            orig_buf.seek(0)
            orig_rl = RLImage(orig_buf, width=3.2 * inch, height=2.4 * inch)
            img_cells.append(orig_rl)
            headers.append(Paragraph("<b>Input Histopathology Specimen</b>", styles["body"]))
        except Exception:
            img_cells.append(Paragraph("Original image preview unavailable.", styles["body"]))
            headers.append(Paragraph("<b>Input Specimen</b>", styles["body"]))
    else:
        img_cells.append(Paragraph("No input image provided.", styles["body"]))
        headers.append(Paragraph("<b>Input Specimen</b>", styles["body"]))

    # Grad-CAM overlay
    if gradcam_available and gradcam_data_uri and "base64," in gradcam_data_uri:
        try:
            b64_str = gradcam_data_uri.split("base64,")[1]
            cam_data = base64.b64decode(b64_str)
            cam_buf = io.BytesIO(cam_data)
            cam_rl = RLImage(cam_buf, width=3.2 * inch, height=2.4 * inch)
            img_cells.append(cam_rl)
            headers.append(Paragraph("<b>Grad-CAM Saliency Overlay (Layer: backbone[-1])</b>", styles["body"]))
        except Exception:
            img_cells.append(Paragraph("Heatmap decoding error.", styles["body"]))
            headers.append(Paragraph("<b>Grad-CAM Overlay</b>", styles["body"]))
    else:
        note_txt = xml_escape(
            str(gradcam_note or "Grad-CAM explanation could not be computed for this sample.")
        )
        img_cells.append(Paragraph(f"<i>{note_txt}</i>", styles["body"]))
        headers.append(Paragraph("<b>Grad-CAM Status</b>", styles["body"]))

    image_table_data = [headers, img_cells]
    image_table = Table(image_table_data, colWidths=[3.5 * inch, 3.5 * inch])
    image_table.setStyle(
        TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(image_table)
    story.append(Spacer(1, 10))

    # Notes on interpretation
    story.append(
        Paragraph(
            "<b>Interpretability Notes:</b> The Grad-CAM heatmap highlights feature activations that contributed "
            "most positively to the CNN's classification score. Warmer colors (red/orange) indicate stronger "
            "positive evidence. Note that Grad-CAM indicates model focus regions, not certified clinical margins.",
            styles["body"],
        )
    )

    _build_disclaimer(story, styles)
    doc.build(story)
    return buffer.getvalue()
