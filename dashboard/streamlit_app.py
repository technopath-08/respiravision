import os
import sys
import json
from datetime import datetime

import streamlit as st
from PIL import Image


# =====================================================
# PROJECT PATH FIX
# =====================================================

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)


from src.pipeline.respiravision_pipeline import run_pipeline

from src.reporting.clinical_report_generator import generate_clinical_report

# =====================================================
# STREAMLIT CONFIG
# =====================================================

st.set_page_config(
    page_title="RespiraVision",
    page_icon="🫁",
    layout="wide"
)


# =====================================================
# PATHS
# =====================================================

UPLOAD_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "uploaded_xrays"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "clinical_reports"
)

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# =====================================================
# TITLE
# =====================================================

st.title("🫁 RespiraVision")
st.subheader("AI-based Chest X-ray Disease Prediction, GradCAM Explainability & Severity Assessment")

st.warning(
    "This system is for academic/research demonstration only. "
    "It is not a substitute for professional medical diagnosis."
)


# =====================================================
# PATIENT FORM
# =====================================================

st.markdown("## Patient Information")

col1, col2, col3 = st.columns(3)

with col1:
    patient_name = st.text_input("Patient Name")

with col2:
    patient_age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        step=1
    )

with col3:
    patient_gender = st.selectbox(
        "Gender",
        ["Male", "Female", "Other"]
    )

patient_id = st.text_input("Patient ID / Registration Number")


# =====================================================
# FILE UPLOAD
# =====================================================

st.markdown("## Upload Chest X-ray")

uploaded_file = st.file_uploader(
    "Upload JPG, JPEG, or PNG image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Chest X-ray",
        width=400
    )


# =====================================================
# RUN ANALYSIS
# =====================================================

if st.button("Run RespiraVision Analysis"):

    if uploaded_file is None:
        st.error("Please upload a chest X-ray image first.")

    elif patient_name.strip() == "":
        st.error("Please enter patient name.")

    elif patient_id.strip() == "":
        st.error("Please enter patient ID / registration number.")

    else:

        with st.spinner("Running segmentation, prediction, GradCAM and severity assessment..."):

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            safe_patient_name = "".join(
                c if c.isalnum() else "_"
                for c in patient_name
            )

            file_ext = uploaded_file.name.split(".")[-1]

            saved_image_path = os.path.join(
                UPLOAD_DIR,
                f"{safe_patient_name}_{timestamp}.{file_ext}"
            )

            with open(saved_image_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # Run final ML pipeline
            run_pipeline(saved_image_path)

            # Find latest output folder
            final_pipeline_dir = os.path.join(
                BASE_DIR,
                "outputs",
                "final_pipeline"
            )

            latest_folder = max(
                [
                    os.path.join(final_pipeline_dir, folder)
                    for folder in os.listdir(final_pipeline_dir)
                    if os.path.isdir(os.path.join(final_pipeline_dir, folder))
                ],
                key=os.path.getmtime
            )

            report_json_path = os.path.join(
                latest_folder,
                "final_report.json"
            )

            with open(report_json_path, "r") as f:
                report = json.load(f)

        st.success("Analysis completed successfully!")

        # =================================================
        # DISPLAY RESULTS
        # =================================================

        st.markdown("## Final Impression")

        st.info(report["final_impression"])

        st.markdown("## Final Disease Findings")

        if len(report["positive_findings"]) == 0:
            st.success("No selected disease detected.")
        else:
            for item in report["positive_findings"]:

                status = item["prediction"]

                if status == "Positive":
                    st.error(
                        f"{item['disease']} → {status} "
                        f"({item['confidence_percent']}%)"
                    )
                else:
                    st.success(
                        f"{item['disease']} → {status} "
                        f"({item['confidence_percent']}%)"
                    )

        # =================================================
        # ALL MODEL PREDICTIONS
        # =================================================

        with st.expander("View All Model Predictions"):

            for item in report["all_predictions"]:

                st.write(
                    f"{item['disease']} : "
                    f"{item['prediction']} "
                    f"({item['confidence_percent']}%) "
                    f"[threshold={item['threshold']}]"
                )

        # =================================================
        # SEGMENTATION OUTPUT
        # =================================================

        st.markdown("## Lung Segmentation")

        seg_col1, seg_col2 = st.columns(2)

        with seg_col1:
            st.image(
                report["segmentation"]["segmented_lung"],
                caption="Segmented Lung Region",
                width=350
            )

        with seg_col2:
            st.image(
                report["segmentation"]["segmentation_overlay"],
                caption="Segmentation Overlay",
                width=350
            )

        # =================================================
        # GRADCAM + SEVERITY
        # =================================================

        st.markdown("## Explainability and Severity")

        if len(report["explanations"]) == 0:
            st.success("No positive disease findings detected.")

        else:
            for explanation in report["explanations"]:

                st.markdown(f"### {explanation['disease']}")

                severity = explanation["severity"]

                st.write(
                    f"**Severity:** {severity['severity']}"
                )

                st.write(
                    f"**Affected Lung Area:** "
                    f"{severity['affected_lung_percentage']}%"
                )

                col_a, col_b = st.columns(2)

                with col_a:
                    st.image(
                        explanation["gradcam_overlay"],
                        caption="GradCAM Overlay",
                        width=350
                    )

                with col_b:
                    st.image(
                        explanation["severity_map"],
                        caption="Severity Map",
                        width=350
                    )


        # =================================================
        # CLINICAL REPORT GENERATION
        # =================================================

        patient_info = {
            "name": patient_name,
            "patient_id": patient_id,
            "age": patient_age,
            "gender": patient_gender
        }

        clinical_report = generate_clinical_report(
            final_report_path=report_json_path,
            patient_info=patient_info,
            uploaded_image_path=saved_image_path
        )

        st.markdown("## Clinical Report")

        st.success(
            f"Clinical PDF report generated successfully."
        )

        with open(clinical_report["pdf_report"], "rb") as f:
            st.download_button(
                label="Download Clinical PDF Report",
                data=f,
                file_name=os.path.basename(clinical_report["pdf_report"]),
                mime="application/pdf"
            )