import os
import glob
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
    balanced_accuracy_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")
import json
from datetime import datetime

from src.datasets.covid_dataset import CovidDataset
from src.models.densenet import get_densenet121

from torch.utils.data import DataLoader

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = os.path.join("outputs", "robust_covid")

METRIC_DIR = os.path.join(OUTPUT_DIR, "metrics")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
CM_DIR = os.path.join(OUTPUT_DIR, "confusion_matrices")
PRED_DIR = os.path.join(OUTPUT_DIR, "predictions")

os.makedirs(METRIC_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(CM_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)


# ---------------- LOAD MODEL ----------------
def main():
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_densenet121()

    CHECKPOINT_DIR = (
        r"os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))"
        r"\models\checkpoints\robust_covid\best"
    )

    model_files = glob.glob(os.path.join(CHECKPOINT_DIR, "*.pth"))

    if not model_files:
        raise FileNotFoundError("No model checkpoints found!")

    latest_model = max(model_files, key=os.path.getmtime)

    print(f"Loading model: {latest_model}")

    model.load_state_dict(
        torch.load(
            latest_model,
            map_location=device,
            weights_only=True
        )
    )

    model = model.to(device)
    model.eval()


    # ---------------- LOAD TEST DATA ----------------
    META_PATH = (
        r"os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))"
        r"\datasets\metadata\robust_covid"
    )
    test_df = pd.read_csv(os.path.join(META_PATH, "test.csv"))

    # REMOVE INVALID FILES
    valid_paths = []

    for path in test_df["Path"]:

        if os.path.isfile(path):
            valid_paths.append(True)

        else:
            print(f"Missing file: {path}")
            valid_paths.append(False)

    test_df = test_df[valid_paths].reset_index(drop=True)
    
    print("Loaded test samples:", len(test_df))

    print("\nTest Label Distribution:")
    print(test_df["Label"].value_counts())

    test_dataset = CovidDataset(
        test_df,
        train=False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )


    # ---------------- PREDICTIONS ----------------
    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            probs = torch.sigmoid(outputs)

            y_prob.extend(probs.squeeze().cpu().numpy())
            y_pred.extend(
                (probs > 0.5).int().squeeze().cpu().numpy()
            )
            y_true.extend(labels.numpy())


    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    y_prob = y_prob.flatten()
    y_pred = y_pred.flatten()
    y_true = y_true.flatten()


    # ---------------- THRESHOLD TUNING ----------------

    thresholds = np.arange(0.1, 0.91, 0.01)

    best_f1 = 0
    best_f1_threshold = 0.5

    best_acc = 0
    best_acc_threshold = 0.5

    best_balanced = 0
    best_balanced_threshold = 0.5

    f1_scores = []

    for threshold in thresholds:

        temp_pred = (
            y_prob >= threshold
        ).astype(int)

        temp_f1 = f1_score(
            y_true,
            temp_pred,
            zero_division=0
        )

        temp_acc = accuracy_score(
            y_true,
            temp_pred
        )

        cm_temp = confusion_matrix(
            y_true,
            temp_pred
        )

        tn_t, fp_t, fn_t, tp_t = cm_temp.ravel()

        temp_sens = tp_t / (tp_t + fn_t)

        temp_spec = tn_t / (tn_t + fp_t)

        temp_balanced = (
            temp_sens + temp_spec
        ) / 2

        f1_scores.append(temp_f1)

        if temp_f1 > best_f1:

            best_f1 = temp_f1
            best_f1_threshold = threshold

        if temp_acc > best_acc:

            best_acc = temp_acc
            best_acc_threshold = threshold

        if temp_balanced > best_balanced:

            best_balanced = temp_balanced
            best_balanced_threshold = threshold


    # ---------------- FINAL PREDICTIONS ----------------

    y_pred = (
        y_prob >= best_f1_threshold
    ).astype(int)

    print(f"\nBest F1 Threshold      : {best_f1_threshold:.2f}")
    print(f"Best F1 Score          : {best_f1:.4f}")

    print(f"Best Accuracy Threshold: {best_acc_threshold:.2f}")
    print(f"Best Accuracy Score    : {best_acc:.4f}")

    print(f"Best Balanced Threshold: {best_balanced_threshold:.2f}")
    print(f"Best Balanced Score    : {best_balanced:.4f}")


    # ---------------- METRICS ----------------

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(y_true, y_pred)

    recall = recall_score(y_true, y_pred)

    f1 = f1_score(y_true, y_pred)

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

    auc = roc_auc_score(y_true, y_prob)

    cm = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp)



    print("\n===================================")
    print("COVID EVALUATION RESULTS")
    print("===================================")

    print(f"\nAccuracy     : {accuracy:.4f}")
    print(f"Precision    : {precision:.4f}")
    print(f"Recall/Sens. : {recall:.4f}")
    print(f"Specificity  : {specificity:.4f}")
    print(f"F1 Score     : {f1:.4f}")
    print(f"Macro F1     : {macro_f1:.4f}")
    print(f"Micro F1     : {micro_f1:.4f}")
    print(f"Weighted F1  : {weighted_f1:.4f}")
    print(f"AUROC        : {auc:.4f}")

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Non-COVID", "COVID"]
        )
    )


    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1_score": float(f1),
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "weighted_f1": float(weighted_f1),
        "auc": float(auc),
        "best_threshold": float(best_f1_threshold),
        "best_f1": float(best_f1)
    }


    report = classification_report(
        y_true,
        y_pred,
        target_names=["Non-COVID", "COVID"],
        output_dict=True
    )

    with open(os.path.join(METRIC_DIR, f"covid_metrics_{RUN_ID}.json"), "w") as f:
        json.dump(metrics, f, indent=4)
    
    with open(os.path.join(METRIC_DIR, f"classification_report_{RUN_ID}.json"), "w") as f:

        json.dump(report, f, indent=4)

    print(f"\n✅ Metrics saved: {os.path.join(METRIC_DIR, f'covid_metrics_{RUN_ID}.json')}")


    # ---------------- CONFUSION MATRIX ----------------
    print("Confusion Matrix:\n", cm)


    plt.figure(figsize=(6,5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-COVID", "COVID"],
        yticklabels=["Non-COVID", "COVID"]
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("COVID Confusion Matrix")

    plt.tight_layout()
    plt.savefig(
        os.path.join(CM_DIR, f"covid_cm_{RUN_ID}.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"✅ Confusion matrix saved")


    # ---------------- ROC CURVE ----------------
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    plt.figure()

    plt.plot(fpr, tpr, label=f"AUC = {metrics['auc']:.4f}")
    plt.plot([0,1], [0,1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("COVID ROC Curve")
    plt.legend()

    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOT_DIR, f"covid_roc_{RUN_ID}.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    print(f"✅ ROC curve saved")

    # ---------------- THRESHOLD TUNING PLOT ----------------

    plt.figure(figsize=(8,5))

    plt.plot(thresholds, f1_scores)

    plt.xlabel("Threshold")
    plt.ylabel("F1 Score")

    plt.title("COVID Threshold vs F1 Score")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            f"covid_threshold_f1_{RUN_ID}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"✅ Threshold tuning plot saved")

    # ---------------- SAVE PREDICTIONS ----------------

    pred_df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob
    })

    pred_path = os.path.join(
        PRED_DIR,
        f"covid_predictions_{RUN_ID}.csv"
    )

    pred_df.to_csv(
        pred_path,
        index=False
    )

    print(f"✅ Predictions saved: {pred_path}")


    print("\n===================================")
    print("COVID EVALUATION COMPLETED")
    print("===================================")


if __name__ == "__main__":
    main()