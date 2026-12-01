from io import BytesIO
from datetime import datetime
from html import escape
import math
from pathlib import Path
from typing import Mapping, Sequence
from uuid import UUID, uuid4

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image as PILImage, UnidentifiedImageError
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as ReportImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .config import REPORTS_DIR


DISCLAIMER = (
    "AI-generated result for research/educational use. Not a medical diagnosis. "
    "Consult a qualified radiologist."
)


def _page_footer(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#d9e5e9"))
    canvas.line(18 * mm, 15 * mm, A4[0] - 18 * mm, 15 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#536c7d"))
    canvas.drawString(18 * mm, 10 * mm, "PulmoAI Research Prototype")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {document.page}")
    canvas.restoreState()


def _image(path: Path, max_width: float, max_height: float):
    image = ReportImage(str(path))
    scale = min(max_width / image.imageWidth, max_height / image.imageHeight, 1)
    image.drawWidth = image.imageWidth * scale
    image.drawHeight = image.imageHeight * scale
    return image


def _is_valid_image(path: Path) -> bool:
    try:
        with PILImage.open(path) as image:
            image.verify()
        return True
    except (UnidentifiedImageError, OSError):
        return False


def _chart(scores: list[tuple[str, float]]) -> bytes:
    labels = [name for name, _ in scores]
    values = [value * 100 for _, value in scores]
    figure, axis = plt.subplots(figsize=(8, 3.6))
    axis.barh(labels[::-1], values[::-1], color="#078f91")
    axis.set_xlim(0, 100)
    axis.set_xlabel("Model score (%)")
    axis.grid(axis="x", color="#dce7ec", linewidth=0.7)
    axis.set_axisbelow(True)
    figure.patch.set_facecolor("white")
    figure.tight_layout()
    try:
        output = BytesIO()
        figure.savefig(output, format="png", dpi=160, bbox_inches="tight")
        return output.getvalue()
    finally:
        plt.close(figure)


def generate_report(
    image_path: str | Path,
    gradcam_path: str | Path | None,
    probs: Mapping[str, float],
    class_names: Sequence[str],
    patient_info: Mapping[str, str | None],
    model_name: str,
    input_size: str,
    report_id: str | None = None,
    generated_at: datetime | None = None,
) -> Path:
    original_path = Path(image_path)
    if not original_path.is_file():
        raise FileNotFoundError(f"Original X-ray image not found: {original_path}")
    if not _is_valid_image(original_path):
        raise ValueError(f"Original X-ray image is not a valid image: {original_path}")
    if (
        len(class_names) != 6
        or len(set(class_names)) != 6
        or len(probs) != 6
        or set(class_names) != set(probs)
    ):
        raise ValueError("A score for each of the six model findings is required.")

    scores = sorted(
        ((name, float(probs[name])) for name in class_names),
        key=lambda item: item[1],
        reverse=True,
    )
    if any(not math.isfinite(score) or not 0 <= score <= 1 for _, score in scores):
        raise ValueError("Finding scores must be between 0 and 1.")

    generated_at = (generated_at or datetime.now()).astimezone()
    if report_id is None:
        report_id = uuid4().hex[:12].upper()
    else:
        try:
            report_id = UUID(report_id).hex.upper()
        except ValueError as exc:
            raise ValueError("Report ID must be a UUID.") from exc
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = REPORTS_DIR / f"pulmoai-report-{report_id}.pdf"

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#103245"),
            spaceAfter=5 * mm,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#087f84"),
            spaceBefore=4 * mm,
            spaceAfter=2 * mm,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SmallReport",
            parent=styles["BodyText"],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#536c7d"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Disclaimer",
            parent=styles["BodyText"],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#6e5220"),
            backColor=colors.HexColor("#fff5df"),
            borderColor=colors.HexColor("#eaa62f"),
            borderWidth=0.7,
            borderPadding=7,
        )
    )
    story = [
        Paragraph("PULMOAI — CHEST X-RAY RESEARCH REPORT", styles["ReportTitle"]),
        Paragraph(
            f"<b>Report ID:</b> {report_id} &nbsp;&nbsp; "
            f"<b>Date/time:</b> {escape(generated_at.strftime('%Y-%m-%d %H:%M:%S %Z'))}",
            styles["SmallReport"],
        ),
        Spacer(1, 4 * mm),
        Paragraph("Patient / case details", styles["SectionHeading"]),
    ]

    fields = [
        ("Name", patient_info.get("name")),
        ("Patient / case ID", patient_info.get("patient_id")),
        ("Age", patient_info.get("age")),
        ("Sex", patient_info.get("sex")),
    ]
    patient_table = Table(
        [
            [
                Paragraph(f"<b>{label}</b>", styles["BodyText"]),
                escape(value.strip()) if value and value.strip() else "Not provided",
            ]
            for label, value in fields
        ],
        colWidths=[38 * mm, 130 * mm],
    )
    patient_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eff7f7")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9e5e9")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([patient_table, Paragraph("Images", styles["SectionHeading"])])

    overlay_path = Path(gradcam_path) if gradcam_path else None
    original = _image(original_path, 82 * mm, 70 * mm)
    if overlay_path and overlay_path.is_file() and _is_valid_image(overlay_path):
        overlay = _image(overlay_path, 82 * mm, 70 * mm)
    else:
        overlay = Paragraph("Grad-CAM overlay unavailable for this analysis.", styles["SmallReport"])
    image_table = Table(
        [
            [Paragraph("<b>Original X-ray</b>", styles["BodyText"]),
             Paragraph("<b>Grad-CAM overlay</b>", styles["BodyText"])],
            [original, overlay],
        ],
        colWidths=[84 * mm, 84 * mm],
    )
    image_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("ALIGN", (0, 1), (-1, 1), "CENTER"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eff7f7")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#d9e5e9")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9e5e9")),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend(
        [
            image_table,
            Paragraph("Prediction summary", styles["SectionHeading"]),
            Paragraph(
                f"<b>Highest-scoring finding:</b> {escape(scores[0][0])} "
                f"({scores[0][1] * 100:.1f}% model score)",
                styles["BodyText"],
            ),
            Paragraph(
                "These are six independent model scores, not calibrated clinical probabilities.",
                styles["SmallReport"],
            ),
            Paragraph("Finding scores (sorted high to low)", styles["SectionHeading"]),
        ]
    )

    score_table = Table(
        [["Finding", "Model score (%)"]]
        + [[name, f"{score * 100:.1f}%"] for name, score in scores],
        colWidths=[125 * mm, 43 * mm],
        repeatRows=1,
    )
    score_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#103245")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f9fa")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9e5e9")),
                ("ALIGN", (1, 1), (1, -1), "RIGHT"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend(
        [
            score_table,
            Paragraph("Score chart", styles["SectionHeading"]),
            ReportImage(BytesIO(_chart(scores)), width=168 * mm, height=75 * mm),
            Paragraph("Model information", styles["SectionHeading"]),
            Paragraph(
                f"<b>Model:</b> {escape(model_name)}<br/>"
                f"<b>Input size:</b> {escape(input_size)}<br/>"
                f"<b>Inference date:</b> {escape(generated_at.strftime('%Y-%m-%d %H:%M:%S %Z'))}",
                styles["BodyText"],
            ),
            Spacer(1, 4 * mm),
            Paragraph(escape(DISCLAIMER), styles["Disclaimer"]),
        ]
    )

    document = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        title="PulmoAI Chest X-Ray Research Report",
        author="PulmoAI Research Prototype",
    )
    document.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    return pdf_path
