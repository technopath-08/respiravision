# RespiraVision Final Methodology Summary

## Project Goal

RespiraVision is an AI-based chest X-ray analysis system designed for multi-disease screening, lung segmentation, explainable GradCAM visualization, and rule-based severity assessment.

## Final Disease Classes

The system uses specialist binary models for:

1. COVID-19
2. Tuberculosis
3. Pneumonia
4. Pneumothorax
5. Pleural Effusion

## Why Binary Specialist Models Were Used

Chest X-rays can contain multiple simultaneous findings. Therefore, a multiclass system is medically limiting because it forces only one disease prediction per image.

RespiraVision uses a multi-label architecture where each disease is predicted independently using a separate binary classifier.

## Pipeline

Input Chest X-ray  
→ Lung Segmentation using U-Net  
→ Disease Prediction using binary DenseNet121 models  
→ GradCAM Explainability  
→ Rule-based Severity Estimation  
→ Final JSON Report

## Segmentation Model

A U-Net model was trained for lung segmentation.

Evaluation:

- Dice Score: 0.9543
- IoU Score: 0.9175
- Pixel Accuracy: 0.9733

## Classification Models

Binary disease classifiers were trained using DenseNet121.

CheXpert binary model results:

| Disease          | Accuracy | F1 Score |  AUROC |
| ---------------- | -------: | -------: | -----: |
| Pneumonia        |   82.98% |   0.8051 | 0.8987 |
| Pneumothorax     |   86.21% |   0.8660 | 0.9239 |
| Pleural Effusion |   94.12% |   0.9646 | 0.9551 |

## Explainability

GradCAM is generated for each positive disease finding to show the model's activated lung regions.

## Severity Assessment

Severity is estimated using the percentage of GradCAM-activated area inside the segmented lung mask.

Severity categories:

| Affected Lung Area | Severity |
| -----------------: | -------- |
|              0–10% | Mild     |
|             10–30% | Moderate |
|               30%+ | Severe   |

## Final Output

The system generates:

- disease predictions
- confidence scores
- lung segmentation mask
- GradCAM heatmaps
- severity map
- final JSON report
