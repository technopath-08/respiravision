# 🫁 RespiraVision

### Explainable Multi-Disease Chest X-Ray Analysis & Clinical Decision-Support Research Prototype

**RespiraVision** is an end-to-end deep learning research prototype for chest X-ray analysis. The system combines **lung segmentation, disease-specific classification, explainable AI, severity estimation, automated reporting, and an interactive dashboard** into a unified workflow.

The project was developed as a **Final Year Project**, with **Pritesh Kumar Dash serving as the Lead Developer and primary technical contributor**, responsible for the majority of the machine-learning pipeline, model integration, explainability, severity assessment, and application implementation.

> ⚠️ **Disclaimer:** RespiraVision is an academic/research decision-support prototype. It has not been clinically certified or validated and is **not intended to replace professional medical diagnosis or clinical decision-making.**

---

## 🚀 Key Features

- 🫁 **Automatic lung segmentation** using U-Net
- 🧠 **Five independent binary disease classifiers**
- 🦠 COVID-19 detection
- 🫁 Tuberculosis detection
- 🫁 Pneumonia detection
- 🫁 Pneumothorax detection
- 💧 Pleural Effusion detection
- 🔥 **Grad-CAM explainability**
- 📊 Affected lung area estimation
- 🩺 Rule-based severity estimation
- 🖥️ Interactive Streamlit dashboard
- 📄 Automated clinical-style report generation
- 📁 Structured JSON outputs
- 📈 Model and pipeline evaluation
- ⚙️ End-to-end automated inference pipeline

---

# 🧠 System Overview

RespiraVision follows a multi-stage analysis pipeline:

```text
                 Chest X-Ray
                      │
                      ▼
             Image Preprocessing
                      │
                      ▼
             ┌─────────────────┐
             │ U-Net Lung      │
             │ Segmentation    │
             └────────┬────────┘
                      │
                      ▼
             Lung-focused Image
                      │
        ┌─────────────┼─────────────┐
        │             │             │
        ▼             ▼             ▼
      COVID           TB        Pneumonia
    DenseNet121    DenseNet121   DenseNet121
        │             │             │
        └─────────────┼─────────────┘
                      │
              ┌───────┴────────┐
              │                │
              ▼                ▼
        Pneumothorax     Pleural Effusion
         DenseNet121       DenseNet121
              │                │
              └───────┬────────┘
                      │
                      ▼
             Prediction & Thresholding
                      │
                      ▼
                Grad-CAM
              Explainability
                      │
                      ▼
             Affected Lung Area
                      │
                      ▼
             Severity Estimation
                      │
                      ▼
              Clinical-style Report
                      │
                      ▼
             Streamlit Dashboard
```

---

# 🧠 Disease Classification

Instead of using a single multiclass classifier, RespiraVision uses **five independent binary classifiers**.

| Disease          | Classification Task              |
| ---------------- | -------------------------------- |
| COVID-19         | COVID-19 vs Non-COVID            |
| Tuberculosis     | TB vs Non-TB                     |
| Pneumonia        | Pneumonia vs Non-Pneumonia       |
| Pneumothorax     | Pneumothorax vs Non-Pneumothorax |
| Pleural Effusion | Effusion vs Non-Effusion         |

Each classifier uses **DenseNet121 transfer learning**.

This design allows individual models to specialize in the radiographic characteristics of their target condition.

---

# 🫁 Lung Segmentation

RespiraVision uses a custom **U-Net architecture** to identify the lung region in chest X-ray images.

The segmentation stage produces:

- Lung mask
- Segmented lung image
- Segmentation overlay

The purpose of this stage is to reduce irrelevant background information and provide a lung-focused representation for subsequent analysis.

### Segmentation Evaluation

The segmentation model was evaluated using overlap and pixel-based metrics:

- Dice Score
- Intersection over Union (IoU)
- Pixel Accuracy

Reported segmentation performance:

| Metric         |     Result |
| -------------- | ---------: |
| Dice Score     | **95.43%** |
| IoU            | **91.73%** |
| Pixel Accuracy | **97.32%** |

---

# 🔥 Explainable AI with Grad-CAM

RespiraVision incorporates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to provide visual explanations for positive disease predictions.

Instead of returning only a classification such as:

```text
Pneumonia: Positive
```

the system generates visual heatmaps showing regions that contributed strongly to the model's prediction.

The explainability workflow is:

```text
Original X-Ray
      +
Model Prediction
      ↓
Grad-CAM Heatmap
      ↓
Grad-CAM Overlay
      ↓
Affected Region Analysis
```

This makes the model output more interpretable and allows users to visually inspect the areas associated with a prediction.

> Grad-CAM is an explainability mechanism and should not be interpreted as clinically validated lesion localization.

---

# 📊 Severity Estimation

RespiraVision includes a **rule-based severity estimation module**.

The estimated affected lung region is calculated using the relationship between:

1. The predicted lung segmentation mask
2. The active Grad-CAM region

The estimated affected lung area is then mapped to a severity category.

### Severity Thresholds

| Affected Lung Area | Severity |
| -----------------: | -------- |
|            `< 10%` | Mild     |
|       `10% – <30%` | Moderate |
|            `≥ 30%` | Severe   |

Example:

```json
{
  "affected_lung_percentage": 37.1,
  "severity": "Severe"
}
```

> The severity component is a research prototype based on Grad-CAM activation area and has not been clinically validated.

---

# 📈 Pipeline Benchmark

The complete pipeline was evaluated using representative positive and negative chest X-ray samples.

The benchmark evaluated the **end-to-end workflow**, rather than classification models in isolation.

Reported pipeline performance:

| Metric    |     Result |
| --------- | ---------: |
| Accuracy  | **90.50%** |
| Precision | **92.86%** |
| Recall    | **89.00%** |
| F1 Score  | **90.32%** |

Tuberculosis was evaluated using a larger sample set than some other diseases because additional testing was performed to investigate class imbalance and variability.

---

# 📊 Individual Model Evaluation

Individual disease classifiers can be evaluated separately using:

- Accuracy
- Precision
- Recall / Sensitivity
- Specificity
- F1 Score
- AUROC
- Confusion Matrix

This separation allows individual model performance to be examined independently from the complete inference pipeline.

---

# 🖥️ Streamlit Dashboard

RespiraVision provides an interactive Streamlit-based interface for running the analysis pipeline.

The dashboard is designed to allow users to:

1. Upload a chest X-ray
2. Run the RespiraVision pipeline
3. View lung segmentation
4. View disease predictions
5. View confidence scores
6. View Grad-CAM explanations
7. View affected lung area
8. View severity estimation
9. Generate the final report

---

# 📄 Automated Reporting

Each pipeline execution produces structured results that can be stored for further analysis.

Typical output information includes:

```text
run_id
image_path
final_impression
all_predictions
positive_findings
explanations
segmentation
severity
```

Example:

```json
{
  "final_impression": "Possible findings: Pneumonia",
  "positive_findings": [
    {
      "disease": "Pneumonia",
      "probability": 0.4629,
      "confidence_percent": 46.29
    }
  ]
}
```

The system can also generate visual outputs such as:

```text
lung_mask.png
segmented_lung.png
segmentation_overlay.png
gradcam_overlay
severity_map
final_report.json
```

---

# 🏗️ Project Architecture

```text
RespiraVision/
│
├── backend/
│   ├── api/
│   ├── app.py
│   └── Dockerfile
│
├── dashboard/
│   └── streamlit_app.py
│
├── deployment/
│   ├── cloud/
│   ├── docker/
│   └── model_optimization/
│
├── docs/
│   ├── Comparision.txt
│   ├── final_methodology_summary.md
│   └── methodology.md
│
├── frontend/
│   ├── public/
│   ├── src/
│   └── Final Year Project.html
│
├── models/
│   └── segmentation/
│
├── notebooks/
│   └── gpuSetup.ipynb
│
├── research/
│   ├── diagrams/
│   ├── experiment_notes/
│   ├── papers/
│   └── references/
│
├── src/
│   ├── classification/
│   ├── dashboard/
│   ├── explainability/
│   ├── models/
│   ├── pipeline/
│   ├── preprocessing/
│   ├── reporting/
│   ├── segmentation/
│   ├── severity/
│   ├── uncertainty/
│   └── utils/
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🔬 Core Components

### Classification

```text
src/classification/
```

Contains training and evaluation pipelines for the disease-specific classifiers.

### Segmentation

```text
src/segmentation/
```

Contains:

- U-Net architecture
- Lung segmentation training
- Segmentation preprocessing
- Segmentation evaluation
- Lung extraction utilities

### Explainability

```text
src/explainability/
```

Contains the RespiraVision Grad-CAM implementation.

### Severity Assessment

```text
src/severity/
```

Contains the affected-lung-area and rule-based severity estimation logic.

### Pipeline

```text
src/pipeline/
```

Integrates the individual components into the complete RespiraVision inference workflow.

### Reporting

```text
src/reporting/
```

Contains the clinical-style report generation functionality.

---

# ⚙️ Installation

## 1. Clone the repository

```bash
git clone https://github.com/technopath-08/RespiraVision.git
cd RespiraVision
```

## 2. Create a virtual environment

### Windows

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

The project primarily uses:

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit

---

# 🧪 Running the Pipeline

The complete RespiraVision pipeline can be executed using:

```bash
python -m src.pipeline.respiravision_pipeline --image "path/to/chest_xray.png"
```

Example:

```bash
python -m src.pipeline.respiravision_pipeline --image "path/to/chest_xray.png"
```

The general workflow is:

```text
Input X-Ray
     ↓
Image Preprocessing
     ↓
Lung Segmentation
     ↓
Disease Classification
     ↓
Positive Finding Selection
     ↓
Grad-CAM Explainability
     ↓
Affected Lung Area
     ↓
Severity Estimation
     ↓
Final Report
```

---

# 🖥️ Running the Dashboard

Launch the Streamlit dashboard using:

```bash
streamlit run dashboard/streamlit_app.py
```

The dashboard provides the user-facing interface for the RespiraVision inference workflow.

---

# 📂 Outputs

Generated results are stored under the project's output directories.

Typical outputs include:

```text
outputs/
├── final_pipeline/
├── final_pipeline_benchmark/
├── severity_reports/
└── uploaded_xrays/
```

A pipeline execution may contain:

```text
run/
├── final_report.json
├── lung_mask.png
├── segmented_lung.png
├── segmentation_overlay.png
└── gradcam/
    └── <disease>/
        ├── overlay.png
        └── severity_map.png
```

---

# 📚 Datasets

RespiraVision uses publicly available chest X-ray datasets for different components of the system.

Different datasets are used for different diseases and tasks because a single dataset does not provide all required:

- Disease categories
- Image samples
- Disease labels
- Lung segmentation masks
- Evaluation annotations

Dataset preprocessing and preparation are handled independently for the corresponding training and evaluation workflows.

> Dataset files are not included in this repository.

---

# 🛠️ Technologies

| Technology   | Purpose                                   |
| ------------ | ----------------------------------------- |
| Python       | Core development                          |
| PyTorch      | Deep learning                             |
| Torchvision  | DenseNet121 and computer vision utilities |
| OpenCV       | Image processing                          |
| NumPy        | Numerical computation                     |
| Pandas       | Data processing                           |
| Scikit-learn | Model evaluation                          |
| Matplotlib   | Visualization                             |
| U-Net        | Lung segmentation                         |
| DenseNet121  | Disease classification                    |
| Grad-CAM     | Explainable AI                            |
| Streamlit    | Interactive dashboard                     |
| JSON         | Structured outputs                        |
| Docker       | Deployment preparation                    |

---

# 🎯 Project Objectives

The primary objectives of RespiraVision are to:

1. Develop an automated lung segmentation system.
2. Develop disease-specific chest X-ray classifiers.
3. Detect five pulmonary conditions.
4. Provide visual explanations for model predictions.
5. Estimate affected lung area.
6. Convert affected area into an interpretable severity category.
7. Integrate individual models into a unified inference pipeline.
8. Provide an interactive user interface.
9. Generate structured clinical-style reports.
10. Explore an explainable AI workflow for chest X-ray decision support.

---

# 👨‍💻 My Role

### Lead Developer & Primary Technical Contributor

RespiraVision was developed as a **Final Year Project / academic group project**.

My primary contribution covered the majority of the technical implementation, including:

- Designing the overall ML pipeline architecture
- Developing disease-specific DenseNet121 classification workflows
- Implementing the U-Net lung segmentation pipeline
- Developing the Grad-CAM explainability workflow
- Implementing affected lung area estimation
- Developing the rule-based severity assessment module
- Integrating the individual components into the end-to-end pipeline
- Developing the Streamlit dashboard integration
- Implementing structured result generation and reporting
- Performing model evaluation and pipeline testing
- Organizing the project architecture and source code

### Team

| Member                 | Primary Contribution                                                                            |
| ---------------------- | ----------------------------------------------------------------------------------------------- |
| **Pritesh Kumar Dash** | Lead Developer, ML pipeline, model integration, explainability, severity assessment & dashboard |
| Smruti Rekha Swain     | Dataset collection and preprocessing                                                            |
| Harapriya Sahoo        | Model evaluation and testing                                                                    |
| Subhasis Sahoo         | Grad-CAM, severity assessment and Streamlit dashboard                                           |

> The project was completed collaboratively, but the majority of the technical implementation and system integration was handled by the Lead Developer.

---

# 🌟 What Makes RespiraVision Different?

A conventional chest X-ray classification system may provide only:

```text
Prediction → Disease
```

RespiraVision attempts to build a more complete workflow:

```text
                Chest X-Ray
                     │
                     ▼
             Lung Segmentation
                     │
                     ▼
             Disease Detection
                     │
                     ▼
             Model Explanation
                  Grad-CAM
                     │
                     ▼
             Affected Area
                     │
                     ▼
             Severity Estimate
                     │
                     ▼
             Structured Report
                     │
                     ▼
             Interactive Dashboard
```

The goal is therefore not simply to build another classifier, but to explore an **end-to-end explainable chest X-ray decision-support workflow**.

---

# ⚠️ Limitations

RespiraVision has several limitations:

- The system was developed and evaluated using public datasets.
- Dataset characteristics differ across diseases.
- The models may not generalize directly to all clinical populations.
- The five disease classifiers operate independently and may produce multiple positive findings for the same image.
- Classification thresholds are disease-specific.
- Grad-CAM provides model explanations but does not constitute clinically verified lesion segmentation.
- The severity module is rule-based and derived from Grad-CAM activation within the predicted lung region.
- Severity estimation has not undergone clinical validation.
- The reported metrics should not be interpreted as evidence of clinical readiness.
- The system should not be used as an autonomous diagnostic tool.

---

# 🔮 Future Scope

Potential future improvements include:

- External validation using unseen clinical datasets
- Larger multi-center datasets
- Probability calibration
- Improved disease-specific thresholds
- Clinically validated severity scoring
- Lesion-level segmentation
- Improved explainability localization
- Multi-label learning
- Model uncertainty estimation
- Grad-CAM++ comparison
- SHAP/LIME-based explainability experiments
- Dockerized deployment
- Cloud deployment
- REST API integration
- Integration with medical information systems

---

# 📜 Disclaimer

RespiraVision is an **academic research project and decision-support prototype**.

It has not been clinically certified or validated for medical diagnosis. Predictions, confidence scores, Grad-CAM visualizations, and severity estimates are outputs of the research system and must not replace evaluation by qualified healthcare professionals.

---

# ⭐ RespiraVision

### **Segment. Detect. Explain. Assess. Report.**

An end-to-end explainable chest X-ray analysis framework for pulmonary disease decision support.
