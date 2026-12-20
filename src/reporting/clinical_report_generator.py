import os
import json
import shutil
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.platypus import PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

REPORT_OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "clinical_reports"
)

os.makedirs(REPORT_OUTPUT_DIR, exist_ok=True)


def safe_name(text):

    if text is None or str(text).strip() == "":
        return "unknown_patient"

    return (
        str(text)
        .strip()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
    )


def copy_image_if_exists(image_path, report_asset_dir, new_name):

    if image_path is None:
        return None

    if not os.path.exists(image_path):
        return None

    ext = os.path.splitext(image_path)[1]

    save_path = os.path.join(
        report_asset_dir,
        f"{new_name}{ext}"
    )

    shutil.copy2(
        image_path,
        save_path
    )

    return save_path


def generate_clinical_report(
    final_report_path,
    patient_info,
    uploaded_image_path=None
):

    with open(final_report_path, "r") as f:
        report = json.load(f)

    generated_time = datetime.now().strftime(
        "%d-%m-%Y %H:%M:%S"
    )

    patient_name = patient_info.get(
        "name",
        "Unknown Patient"
    )

    patient_id = patient_info.get(
        "patient_id",
        "N/A"
    )

    age = patient_info.get(
        "age",
        "N/A"
    )

    gender = patient_info.get(
        "gender",
        "N/A"
    )

    report_name = (
        f"{safe_name(patient_name)}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    report_dir = os.path.join(
        REPORT_OUTPUT_DIR,
        report_name
    )

    asset_dir = os.path.join(
        report_dir,
        "assets"
    )

    os.makedirs(asset_dir, exist_ok=True)

    uploaded_copy = copy_image_if_exists(
        uploaded_image_path,
        asset_dir,
        "uploaded_xray"
    )

    segmented_copy = copy_image_if_exists(
        report.get("segmentation", {}).get("segmented_lung"),
        asset_dir,
        "segmented_lung"
    )

    segmentation_overlay_copy = copy_image_if_exists(
        report.get("segmentation", {}).get("segmentation_overlay"),
        asset_dir,
        "segmentation_overlay"
    )

    explanation_assets = []

    for index, explanation in enumerate(
        report.get("explanations", [])
    ):

        disease_safe = safe_name(
            explanation.get("disease", f"disease_{index}")
        )

        gradcam_copy = copy_image_if_exists(
            explanation.get("gradcam_overlay"),
            asset_dir,
            f"{disease_safe}_gradcam"
        )

        severity_copy = copy_image_if_exists(
            explanation.get("severity_map"),
            asset_dir,
            f"{disease_safe}_severity"
        )

        explanation_assets.append({
            "disease": explanation.get("disease"),
            "gradcam": gradcam_copy,
            "severity_map": severity_copy,
            "severity": explanation.get("severity", {})
        })

    html_path = os.path.join(
        report_dir,
        f"{report_name}_clinical_report.html"
    )

    json_path = os.path.join(
        report_dir,
        f"{report_name}_clinical_report.json"
    )

    html = build_html_report(
        report=report,
        patient_name=patient_name,
        patient_id=patient_id,
        age=age,
        gender=gender,
        generated_time=generated_time,
        uploaded_copy=uploaded_copy,
        segmented_copy=segmented_copy,
        segmentation_overlay_copy=segmentation_overlay_copy,
        explanation_assets=explanation_assets
    )

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    pdf_path = os.path.join(
        report_dir,
        f"{report_name}_clinical_report.pdf"
    )


    generate_pdf_report(
        pdf_path=pdf_path,
        report=report,
        patient_name=patient_name,
        patient_id=patient_id,
        age=age,
        gender=gender,
        generated_time=generated_time,
        uploaded_copy=uploaded_copy,
        segmented_copy=segmented_copy,
        segmentation_overlay_copy=segmentation_overlay_copy,
        explanation_assets=explanation_assets
    )


    final_json = {
        "patient_info": {
            "name": patient_name,
            "patient_id": patient_id,
            "age": age,
            "gender": gender
        },
        "generated_time": generated_time,
        "ai_report": report,
        "report_files": {
            "html_report": html_path,
            "pdf_report": pdf_path,
            "asset_dir": asset_dir
        }
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=4)

    return {
        "report_dir": report_dir,
        "html_report": html_path,
        "pdf_report": pdf_path,
        "json_report": json_path
    }


def image_tag(path, caption):

    if path is None:
        return f"""
        <div class="image-card">
            <p><strong>{caption}</strong></p>
            <p class="missing">Image not available</p>
        </div>
        """

    filename = os.path.basename(path)

    return f"""
    <div class="image-card">
        <p><strong>{caption}</strong></p>
        <img src="assets/{filename}" />
    </div>
    """


def build_prediction_rows(predictions):

    rows = ""

    for item in predictions:

        prediction = item.get("prediction", "N/A")

        status_class = (
            "positive"
            if prediction == "Positive"
            else "negative"
        )

        rows += f"""
        <tr>
            <td>{item.get("disease", "N/A")}</td>
            <td class="{status_class}">{prediction}</td>
            <td>{item.get("confidence_percent", "N/A")}%</td>
            <td>{item.get("threshold", "N/A")}</td>
        </tr>
        """

    return rows


def build_severity_rows(explanation_assets):

    if len(explanation_assets) == 0:
        return """
        <tr>
            <td colspan="3">No positive findings detected.</td>
        </tr>
        """

    rows = ""

    for item in explanation_assets:

        severity = item.get("severity", {})

        rows += f"""
        <tr>
            <td>{item.get("disease", "N/A")}</td>
            <td>{severity.get("severity", "N/A")}</td>
            <td>{severity.get("affected_lung_percentage", "N/A")}%</td>
        </tr>
        """

    return rows


def build_explanation_section(explanation_assets):

    if len(explanation_assets) == 0:
        return """
        <p class="normal-note">
            No GradCAM explanation generated because no disease was predicted positive.
        </p>
        """

    html = ""

    for item in explanation_assets:

        disease = item.get("disease", "Disease")

        severity = item.get("severity", {})

        html += f"""
        <div class="section">
            <h3>{disease}</h3>
            <p>
                <strong>Severity:</strong> {severity.get("severity", "N/A")}
                |
                <strong>Affected Lung Area:</strong>
                {severity.get("affected_lung_percentage", "N/A")}%
            </p>

            <div class="image-grid">
                {image_tag(item.get("gradcam"), "GradCAM Overlay")}
                {image_tag(item.get("severity_map"), "Severity Map")}
            </div>
        </div>
        """

    return html


def build_html_report(
    report,
    patient_name,
    patient_id,
    age,
    gender,
    generated_time,
    uploaded_copy,
    segmented_copy,
    segmentation_overlay_copy,
    explanation_assets
):

    prediction_rows = build_prediction_rows(
        report.get("positive_findings", [])
    )

    severity_rows = build_severity_rows(
        explanation_assets
    )

    explanation_section = build_explanation_section(
        explanation_assets
    )

    html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>RespiraVision Clinical Report</title>

    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 35px;
            color: #222;
            background: #ffffff;
        }}

        .header {{
            border-bottom: 3px solid #1f4e79;
            padding-bottom: 12px;
            margin-bottom: 25px;
        }}

        h1 {{
            color: #1f4e79;
            margin-bottom: 5px;
        }}

        h2 {{
            color: #1f4e79;
            border-bottom: 1px solid #ddd;
            padding-bottom: 6px;
            margin-top: 30px;
        }}

        h3 {{
            color: #333;
        }}

        .subtitle {{
            color: #555;
            font-size: 14px;
        }}

        .warning {{
            background: #fff3cd;
            color: #856404;
            padding: 12px;
            border-left: 5px solid #ffc107;
            margin-top: 20px;
            margin-bottom: 20px;
        }}

        .impression {{
            background: #e8f4fd;
            border-left: 5px solid #1f77b4;
            padding: 14px;
            font-size: 17px;
            font-weight: bold;
        }}

        table {{
            border-collapse: collapse;
            width: 100%;
            margin-top: 12px;
        }}

        th, td {{
            border: 1px solid #ccc;
            padding: 10px;
            text-align: left;
        }}

        th {{
            background-color: #f2f2f2;
        }}

        .positive {{
            color: #b00020;
            font-weight: bold;
        }}

        .negative {{
            color: #087f23;
            font-weight: bold;
        }}

        .section {{
            margin-top: 25px;
            padding: 15px;
            border: 1px solid #ddd;
            border-radius: 8px;
        }}

        .image-grid {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 18px;
            margin-top: 15px;
        }}

        .image-card {{
            border: 1px solid #ddd;
            padding: 10px;
            text-align: center;
            border-radius: 6px;
        }}

        .image-card img {{
            max-width: 100%;
            max-height: 360px;
            object-fit: contain;
        }}

        .missing {{
            color: #999;
            font-style: italic;
        }}

        .normal-note {{
            color: #087f23;
            font-weight: bold;
        }}

        .footer {{
            margin-top: 40px;
            font-size: 12px;
            color: #555;
            border-top: 1px solid #ddd;
            padding-top: 12px;
        }}

        @media print {{
            body {{
                margin: 20px;
            }}

            .section {{
                page-break-inside: avoid;
            }}
        }}
    </style>
</head>

<body>

    <div class="header">
        <h1>RespiraVision Clinical Report</h1>
        <div class="subtitle">
            AI-based Chest X-ray Screening, Explainability and Severity Assessment
        </div>
        <p><strong>Generated On:</strong> {generated_time}</p>
    </div>

    <div class="warning">
        <strong>Disclaimer:</strong>
        This report is generated by an AI-assisted academic prototype.
        It is not a replacement for professional radiological diagnosis.
    </div>

    <h2>Patient Information</h2>
    <table>
        <tr>
            <th>Patient Name</th>
            <td>{patient_name}</td>
        </tr>
        <tr>
            <th>Patient ID</th>
            <td>{patient_id}</td>
        </tr>
        <tr>
            <th>Age</th>
            <td>{age}</td>
        </tr>
        <tr>
            <th>Gender</th>
            <td>{gender}</td>
        </tr>
    </table>

    <h2>Final Impression</h2>
    <div class="impression">
        {report.get("final_impression", "N/A")}
    </div>

    <h2>Disease Prediction Results</h2>
    <table>
        <tr>
            <th>Disease</th>
            <th>Prediction</th>
            <th>Confidence</th>
            <th>Decision Threshold</th>
        </tr>
        {prediction_rows}
    </table>

    <h2>Severity Summary</h2>
    <table>
        <tr>
            <th>Disease</th>
            <th>Severity</th>
            <th>Affected Lung Area</th>
        </tr>
        {severity_rows}
    </table>

    <h2>Input and Lung Segmentation</h2>
    <div class="image-grid">
        {image_tag(uploaded_copy, "Uploaded Chest X-ray")}
        {image_tag(segmented_copy, "Segmented Lung")}
        {image_tag(segmentation_overlay_copy, "Segmentation Overlay")}
    </div>

    <h2>Explainability Outputs</h2>
    {explanation_section}

    <div class="footer">
        <p>
            RespiraVision uses U-Net based lung segmentation, DenseNet-based
            binary disease classifiers, GradCAM explainability and rule-based
            severity estimation from activated lung regions.
        </p>
    </div>

</body>
</html>
"""

    return html

def generate_pdf_report(
    pdf_path,
    report,
    patient_name,
    patient_id,
    age,
    gender,
    generated_time,
    uploaded_copy,
    segmented_copy,
    segmentation_overlay_copy,
    explanation_assets
):
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        rightMargin=30,
        leftMargin=30,
        topMargin=30,
        bottomMargin=30
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("RespiraVision Clinical Report", styles["Title"]))
    story.append(Paragraph("AI-based Chest X-ray Screening, Explainability and Severity Assessment", styles["Normal"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph(f"<b>Generated On:</b> {generated_time}", styles["Normal"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "<b>Disclaimer:</b> This report is generated by an AI-assisted academic prototype. "
        "It is not a replacement for professional radiological diagnosis.",
        styles["Normal"]
    ))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Patient Information", styles["Heading2"]))

    patient_table = Table([
        ["Patient Name", patient_name],
        ["Patient ID", patient_id],
        ["Age", str(age)],
        ["Gender", gender],
    ], colWidths=[150, 330])

    patient_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))

    story.append(patient_table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("Final Impression", styles["Heading2"]))
    story.append(Paragraph(report.get("final_impression", "N/A"), styles["Normal"]))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Final Disease Findings", styles["Heading2"]))

    findings = report.get("positive_findings", [])

    if len(findings) == 0:
        story.append(Paragraph("No selected disease detected.", styles["Normal"]))
    else:
        rows = [["Disease", "Prediction", "Confidence", "Threshold"]]

        for item in findings:
            rows.append([
                item.get("disease", "N/A"),
                item.get("prediction", "N/A"),
                f"{item.get('confidence_percent', 'N/A')}%",
                str(item.get("threshold", "N/A"))
            ])

        pred_table = Table(rows, colWidths=[150, 100, 100, 100])
        pred_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))

        story.append(pred_table)

    story.append(Spacer(1, 16))

    story.append(Paragraph("Lung Segmentation", styles["Heading2"]))

    seg_images = []

    for path, caption in [
        (uploaded_copy, "Uploaded Chest X-ray"),
        (segmented_copy, "Segmented Lung"),
        (segmentation_overlay_copy, "Segmentation Overlay")
    ]:
        if path and os.path.exists(path):
            seg_images.append([
                Paragraph(caption, styles["Heading4"]),
                RLImage(path, width=150, height=150)
            ])

    if seg_images:
        seg_table = Table(
            [[item[0] for item in seg_images],
            [item[1] for item in seg_images]],
            colWidths=[160] * len(seg_images)
        )

        seg_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))

        story.append(seg_table)

    # Move Explainability section to next page
    story.append(PageBreak())

    story.append(
        Paragraph(
            "Explainability and Severity",
            styles["Heading2"]
        )
    )

    if len(explanation_assets) == 0:
        story.append(Paragraph("No GradCAM explanation generated.", styles["Normal"]))
    else:
        for item in explanation_assets:
            severity = item.get("severity", {})

            story.append(Paragraph(item.get("disease", "Disease"), styles["Heading3"]))
            story.append(Paragraph(
                f"<b>Severity:</b> {severity.get('severity', 'N/A')} | "
                f"<b>Affected Lung Area:</b> {severity.get('affected_lung_percentage', 'N/A')}%",
                styles["Normal"]
            ))

            explain_cells = []
            explain_titles = []

            if item.get("gradcam") and os.path.exists(item["gradcam"]):
                explain_titles.append(Paragraph("GradCAM Overlay", styles["Heading4"]))
                explain_cells.append(RLImage(item["gradcam"], width=220, height=220))

            if item.get("severity_map") and os.path.exists(item["severity_map"]):
                explain_titles.append(Paragraph("Severity Map", styles["Heading4"]))
                explain_cells.append(RLImage(item["severity_map"], width=220, height=220))

            if explain_cells:
                explain_table = Table(
                    [explain_titles, explain_cells],
                    colWidths=[240] * len(explain_cells)
                )

                explain_table.setStyle(TableStyle([
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]))

                story.append(explain_table)
                story.append(Spacer(1, 12))
    doc.build(story)

if __name__ == "__main__":

    sample_report = os.path.join(
        BASE_DIR,
        "outputs",
        "final_pipeline",
        "latest",
        "final_report.json"
    )

    print(
        "Import this module and call generate_clinical_report(...) "
        "from dashboard or pipeline."
    )


