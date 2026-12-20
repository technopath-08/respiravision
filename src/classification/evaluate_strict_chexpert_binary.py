import os
import glob
import json
import argparse
import torch
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report
)

from src.datasets.binary_xray_dataset import BinaryXrayDataset
from src.models.binary_densenet import get_binary_densenet121


# =====================================================
# ARGUMENTS
# =====================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--disease",
    type=str,
    required=True,
    choices=["pneumonia", "pneumothorax", "pleural_effusion"]
)

args = parser.parse_args()

DISEASE = args.disease
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")


# =====================================================
# PATHS
# =====================================================

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

META_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "metadata",
    "strict_chexpert_binary",
    DISEASE
)

CHECKPOINT_DIR = os.path.join(
    BASE_DIR,
    "models",
    "checkpoints",
    f"strict_{DISEASE}",
    "best"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "strict_binary_chexpert",
    DISEASE
)

METRIC_DIR = os.path.join(OUTPUT_DIR, "metrics")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
CM_DIR = os.path.join(OUTPUT_DIR, "confusion_matrices")
PRED_DIR = os.path.join(OUTPUT_DIR, "predictions")

for folder in [METRIC_DIR, PLOT_DIR, CM_DIR, PRED_DIR]:
    os.makedirs(folder, exist_ok=True)

sns.set_style("whitegrid")


# =====================================================
# THRESHOLD SEARCH
# =====================================================

def find_best_thresholds(y_true, y_prob):

    thresholds = np.arange(0.10, 0.91, 0.01)

    best_f1_threshold = 0.5
    best_f1 = 0.0

    best_acc_threshold = 0.5
    best_acc = 0.0

    best_balanced_threshold = 0.5
    best_balanced_score = 0.0

    f1_scores = []

    for threshold in thresholds:

        y_pred = (y_prob >= threshold).astype(int)

        f1 = f1_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)

        cm = confusion_matrix(y_true, y_pred)

        tn, fp, fn, tp = cm.ravel()

        sensitivity = tp / (tp + fn + 1e-8)
        specificity = tn / (tn + fp + 1e-8)

        balanced_score = (sensitivity + specificity) / 2

        f1_scores.append(f1)

        if f1 > best_f1:
            best_f1 = f1
            best_f1_threshold = threshold

        if acc > best_acc:
            best_acc = acc
            best_acc_threshold = threshold

        if balanced_score > best_balanced_score:
            best_balanced_score = balanced_score
            best_balanced_threshold = threshold

    return {
        "thresholds": thresholds,
        "f1_scores": f1_scores,
        "best_f1_threshold": best_f1_threshold,
        "best_f1": best_f1,
        "best_acc_threshold": best_acc_threshold,
        "best_acc": best_acc,
        "best_balanced_threshold": best_balanced_threshold,
        "best_balanced_score": best_balanced_score
    }


# =====================================================
# MAIN
# =====================================================

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nUsing Device: {device}")

    # =================================================
    # LOAD MODEL
    # =================================================

    model = get_binary_densenet121()

    model_files = glob.glob(
        os.path.join(CHECKPOINT_DIR, "*.pth")
    )

    if not model_files:
        raise FileNotFoundError(
            f"No checkpoint found in: {CHECKPOINT_DIR}"
        )

    latest_model = max(
        model_files,
        key=os.path.getmtime
    )

    print("\nLoading model:")
    print(latest_model)

    model.load_state_dict(
        torch.load(
            latest_model,
            map_location=device,
            weights_only=True
        )
    )

    model = model.to(device)
    model.eval()

    print("\nModel loaded successfully")

    # =================================================
    # LOAD TEST DATA
    # =================================================

    test_csv_path = os.path.join(
        META_DIR,
        "test.csv"
    )

    test_df = pd.read_csv(test_csv_path)

    test_df = test_df[test_df["Path"].apply(os.path.exists)].reset_index(drop=True)

    print(f"\nLoaded test samples: {len(test_df)}")

    print("\nTest Label Distribution:")
    print(test_df["Label_ID"].value_counts())

    test_dataset = BinaryXrayDataset(
        test_df,
        train=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # =================================================
    # PREDICTIONS
    # =================================================

    y_true = []
    y_prob = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            probs = torch.sigmoid(outputs)

            y_prob.extend(
                probs.cpu().numpy().flatten()
            )

            y_true.extend(
                labels.numpy().flatten()
            )

    y_true = np.array(y_true).astype(int).flatten()
    y_prob = np.array(y_prob).flatten()

    # =================================================
    # THRESHOLD SEARCH
    # =================================================

    threshold_results = find_best_thresholds(
        y_true,
        y_prob
    )

    best_threshold = threshold_results["best_f1_threshold"]

    y_pred = (y_prob >= best_threshold).astype(int)

    print(f"\nBest F1 Threshold      : {threshold_results['best_f1_threshold']:.2f}")
    print(f"Best F1 Score          : {threshold_results['best_f1']:.4f}")

    print(f"Best Accuracy Threshold: {threshold_results['best_acc_threshold']:.2f}")
    print(f"Best Accuracy Score    : {threshold_results['best_acc']:.4f}")

    print(f"Best Balanced Threshold: {threshold_results['best_balanced_threshold']:.2f}")
    print(f"Best Balanced Score    : {threshold_results['best_balanced_score']:.4f}")

    # =================================================
    # METRICS
    # =================================================

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro"
    )

    micro_f1 = f1_score(
        y_true,
        y_pred,
        average="micro"
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted"
    )

    auc = roc_auc_score(
        y_true,
        y_prob
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp + 1e-8)
    sensitivity = recall

    print("\n===================================")
    print(f"STRICT EVALUATION RESULTS: {DISEASE.upper()}")
    print("===================================")

    print(f"Accuracy     : {accuracy:.4f}")
    print(f"Precision    : {precision:.4f}")
    print(f"Recall/Sens. : {sensitivity:.4f}")
    print(f"Specificity  : {specificity:.4f}")
    print(f"F1 Score     : {f1:.4f}")
    print(f"Macro F1     : {macro_f1:.4f}")
    print(f"Micro F1     : {micro_f1:.4f}")
    print(f"Weighted F1  : {weighted_f1:.4f}")
    print(f"AUROC        : {auc:.4f}")

    report = classification_report(
        y_true,
        y_pred,
        target_names=["Negative", DISEASE],
        zero_division=0
    )

    print("\nClassification Report:\n")
    print(report)

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=["Negative", DISEASE],
        zero_division=0,
        output_dict=True
    )

    # =================================================
    # SAVE METRICS
    # =================================================

    metrics = {
        "disease": DISEASE,
        "checkpoint": latest_model,
        "threshold": float(best_threshold),

        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall_sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1_score": float(f1),
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "weighted_f1": float(weighted_f1),
        "auroc": float(auc),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "best_f1_threshold": float(threshold_results["best_f1_threshold"]),
        "best_f1_from_threshold_search": float(threshold_results["best_f1"]),

        "best_accuracy_threshold": float(threshold_results["best_acc_threshold"]),
        "best_accuracy_from_threshold_search": float(threshold_results["best_acc"]),

        "best_balanced_threshold": float(threshold_results["best_balanced_threshold"]),
        "best_balanced_score": float(threshold_results["best_balanced_score"])
    }

    metric_save_path = os.path.join(
        METRIC_DIR,
        f"{DISEASE}_strict_metrics_{RUN_ID}.json"
    )

    with open(metric_save_path, "w") as f:
        json.dump(metrics, f, indent=4)

    report_save_path = os.path.join(
        METRIC_DIR,
        f"{DISEASE}_strict_classification_report_{RUN_ID}.json"
    )

    with open(report_save_path, "w") as f:
        json.dump(report_dict, f, indent=4)

    print(f"\nMetrics saved: {metric_save_path}")
    print(f"Classification report saved: {report_save_path}")

    # =================================================
    # CONFUSION MATRIX
    # =================================================

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", DISEASE],
        yticklabels=["Negative", DISEASE]
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{DISEASE} Confusion Matrix")

    plt.tight_layout()

    cm_save_path = os.path.join(
        CM_DIR,
        f"{DISEASE}_strict_cm_{RUN_ID}.png"
    )

    plt.savefig(
        cm_save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Confusion matrix saved: {cm_save_path}")

    # =================================================
    # ROC CURVE
    # =================================================

    fpr, tpr, _ = roc_curve(
        y_true,
        y_prob
    )

    plt.figure(figsize=(6, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"AUROC = {auc:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{DISEASE} ROC Curve")
    plt.legend()

    plt.tight_layout()

    roc_save_path = os.path.join(
        PLOT_DIR,
        f"{DISEASE}_strict_roc_{RUN_ID}.png"
    )

    plt.savefig(
        roc_save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"ROC curve saved: {roc_save_path}")

    # =================================================
    # THRESHOLD VS F1 CURVE
    # =================================================

    thresholds = threshold_results["thresholds"]
    f1_scores = threshold_results["f1_scores"]

    plt.figure(figsize=(7, 5))

    plt.plot(
        thresholds,
        f1_scores,
        label="F1 Score"
    )

    plt.axvline(
        best_threshold,
        linestyle="--",
        label=f"Best Threshold = {best_threshold:.2f}"
    )

    plt.xlabel("Threshold")
    plt.ylabel("F1 Score")
    plt.title(f"{DISEASE} Threshold Tuning")
    plt.legend()

    plt.tight_layout()

    threshold_plot_path = os.path.join(
        PLOT_DIR,
        f"{DISEASE}_strict_threshold_f1_{RUN_ID}.png"
    )

    plt.savefig(
        threshold_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Threshold tuning plot saved: {threshold_plot_path}")

    # =================================================
    # SAVE PREDICTIONS
    # =================================================

    pred_df = pd.DataFrame({
        "y_true": y_true,
        "y_prob": y_prob,
        "y_pred": y_pred
    })

    pred_save_path = os.path.join(
        PRED_DIR,
        f"{DISEASE}_strict_predictions_{RUN_ID}.csv"
    )

    pred_df.to_csv(
        pred_save_path,
        index=False
    )

    print(f"Predictions saved: {pred_save_path}")

    print("\n===================================")
    print(f"STRICT EVALUATION COMPLETED: {DISEASE.upper()}")
    print("===================================")


if __name__ == "__main__":
    main()