# RespiraVision

End-to-end explainable chest X-ray analysis prototype built as a Final Year Project (MCA). It chains U-Net lung segmentation, five independent DenseNet121 binary classifiers, Grad-CAM explainability, rule-based severity estimation, structured clinical-style reporting, and a Streamlit dashboard.

> **Disclaimer:** RespiraVision is an academic research prototype. It has not been clinically validated or certified and is not intended for medical diagnosis or clinical decision-making.

## Preview

![RespiraVision Dashboard Preview](assets/images/preview.png)

Sample generated clinical-style reports are available in [`assets/clinical_reports/`](assets/clinical_reports/).

## Key Features

- **Lung segmentation:** Custom U-Net producing a lung mask, segmented lung image, and overlay to strip irrelevant background before analysis.
- **Five binary classifiers:** Separate DenseNet121 models for COVID-19, Tuberculosis, Pneumonia, Pneumothorax, and Pleural Effusion.
- **Explainability:** Grad-CAM heatmaps and overlays highlighting regions that contributed to positive predictions.
- **Severity estimation:** Rule-based affected lung area calculation combining the predicted lung mask with active Grad-CAM regions.
- **Reporting and UI:** Automated JSON/clinical-style reports and an interactive Streamlit dashboard.

## Pipeline Overview

```text
Chest X-Ray
    |
    v
Image Preprocessing
    |
    v
U-Net Lung Segmentation  -->  Lung Mask / Segmented Lung / Overlay
    |
    v
5 Independent DenseNet121 Classifiers
(COVID-19 | TB | Pneumonia | Pneumothorax | Pleural Effusion)
    |
    v
Prediction & Disease-Specific Thresholding
    |
    v
Grad-CAM Explainability
    |
    v
Affected Lung Area & Rule-Based Severity Estimation
    |
    v
Clinical-Style Report (JSON) & Streamlit Dashboard

```

## Results

### Lung Segmentation (U-Net)

| Metric | Result |
| --- | --- |
| Dice Score | **95.43%** |
| IoU | **91.73%** |
| Pixel Accuracy | **97.32%** |

### End-to-End Pipeline Benchmark

Evaluated on representative positive and negative chest X-ray samples across the full workflow rather than isolated models:

| Metric | Result |
| --- | --- |
| Accuracy | **90.50%** |
| Precision | **92.86%** |
| Recall | **89.00%** |
| F1 Score | **90.32%** |

*Note on training curves:* Because each disease classifier and the U-Net segmenter were trained independently on separate public datasets, individual per-model training curves are omitted here to keep the README readable. Evaluation scripts for individual models (Accuracy, Precision, Recall, Specificity, F1, AUROC, Confusion Matrix) live in `src/classification/`.

## Severity Thresholds

The severity module compares active Grad-CAM regions against the predicted lung mask and maps the percentage to a research-only category:

| Affected Lung Area | Severity |
| --- | --- |
| `< 10%` | Mild |
| `10% to <30%` | Moderate |
| `>= 30%` | Severe |

## Project Structure

```text
respiravision/
├── assets/
│   ├── images/             # Dashboard screenshots & visual previews
│   └── clinical_reports/   # Sample generated reports
├── backend/                # API wrapper and Dockerfile
├── dashboard/
│   └── streamlit_app.py    # Interactive Streamlit dashboard
├── deployment/             # Cloud, Docker, and optimization configs
├── docs/                   # Methodology notes
├── models/                 # Model checkpoints (gitignored)
├── notebooks/              # GPU setup notebook
├── research/               # Diagrams, papers, and experiment notes
├── src/
│   ├── classification/     # Training & evaluation for the 5 DenseNet121 models
│   ├── explainability/     # Grad-CAM implementation
│   ├── pipeline/           # End-to-end inference pipeline
│   ├── preprocessing/      # Dataset prep scripts
│   ├── reporting/          # Clinical-style report generator
│   ├── segmentation/       # U-Net architecture, training, and inference
│   ├── severity/           # Affected lung area & severity estimation
│   └── utils/              # Shared helpers
└── requirements.txt

```

## Local Setup

1. Clone the repository:
```bash
git clone [https://github.com/technopath-08/respiravision.git](https://github.com/technopath-08/respiravision.git)
cd respiravision

```


2. Create and activate a virtual environment:
```powershell
# Windows
python -m venv .venv
.\.venv\Scripts\Activate.ps1

```


```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

```


3. Install dependencies:
```bash
pip install -r requirements.txt

```


4. Ensure trained model weights (`.pth`) are placed under `models/` (datasets and checkpoints are excluded from Git).

## Usage

Run the Streamlit dashboard:

```bash
streamlit run dashboard/streamlit_app.py

```

Run the CLI inference pipeline on a single image:

```bash
python -m src.pipeline.respiravision_pipeline --image "path/to/chest_xray.png"

```

Outputs (masks, overlays, Grad-CAM maps, severity maps, and `final_report.json`) are saved under `outputs/`.

## Tech Stack

* **ML / CV:** Python, PyTorch, Torchvision, DenseNet121, U-Net, OpenCV, Scikit-learn
* **Explainability:** Grad-CAM
* **Data / Plotting:** NumPy, Pandas, Matplotlib
* **App / Packaging:** Streamlit, JSON, Docker

## Limitations

* Trained and evaluated on separate public datasets; models may not generalize directly to unseen clinical populations.
* Five independent binary classifiers can trigger multiple positive findings on the same X-ray.
* Grad-CAM highlights influential pixels rather than clinically verified lesion boundaries.
* Rule-based severity estimation is derived from Grad-CAM activation area and is not clinically validated.

## Team

| Member | Primary Contribution |
| --- | --- |
| **Pritesh Kumar Dash** | Lead Developer — ML pipeline, U-Net & classifier integration, Grad-CAM, severity module, reporting, and Streamlit dashboard |
| Smruti Rekha Swain | Dataset collection and preprocessing |
| Harapriya Sahoo | Model evaluation and testing |
| Subhasis Sahoo | Grad-CAM, severity assessment, and dashboard support |

## Author

Pritesh Kumar Dash
