import os
import json
import glob
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.pipeline.respiravision_pipeline import run_pipeline


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

TEST_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "manual_test_samples"
)

FINAL_PIPELINE_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "final_pipeline"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "respiravision_pipeline_evaluation"
)

METRICS_DIR = os.path.join(OUTPUT_DIR, "metrics")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
PRED_DIR = os.path.join(OUTPUT_DIR, "predictions")

for folder in [METRICS_DIR, PLOTS_DIR, PRED_DIR]:
    os.makedirs(folder, exist_ok=True)


RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")


CATEGORY_MAP = {
    "covid_positive": "COVID-19",
    "tb_positive": "Tuberculosis",
    "pneumonia_positive": "Pneumonia",
    "pneumothorax_positive": "Pneumothorax",
    "pleural_effusion_positive": "Pleural Effusion",
    "normal": "Normal",
    "pneumonia_negative": "Normal"
}


ALL_CLASSES = [
    "COVID-19",
    "Tuberculosis",
    "Pneumonia",
    "Pneumothorax",
    "Pleural Effusion",
    "Normal"
]


def get_latest_report():

    folders = [
        os.path.join(FINAL_PIPELINE_DIR, f)
        for f in os.listdir(FINAL_PIPELINE_DIR)
        if os.path.isdir(os.path.join(FINAL_PIPELINE_DIR, f))
    ]

    latest_folder = max(folders, key=os.path.getmtime)

    report_path = os.path.join(latest_folder, "final_report.json")

    return report_path


def get_single_prediction(report):

    findings = report["positive_findings"]

    if len(findings) == 0:
        return "Normal"

    # If multiple findings exist, take first final finding
    return findings[0]["disease"]


def main():

    y_true = []
    y_pred = []
    records = []

    for category in os.listdir(TEST_DIR):

        category_path = os.path.join(TEST_DIR, category)

        if not os.path.isdir(category_path):
            continue

        if category not in CATEGORY_MAP:
            print(f"Skipping unknown category: {category}")
            continue

        actual_label = CATEGORY_MAP[category]

        image_files = []

        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            image_files.extend(glob.glob(os.path.join(category_path, ext)))

        print("\n===================================")
        print(f"Evaluating Category: {category}")
        print(f"Actual Label       : {actual_label}")
        print(f"Images Found       : {len(image_files)}")
        print("===================================")

        for image_path in image_files:

            print(f"\nRunning pipeline for: {image_path}")

            run_pipeline(image_path)

            report_path = get_latest_report()

            with open(report_path, "r") as f:
                report = json.load(f)

            predicted_label = get_single_prediction(report)

            y_true.append(actual_label)
            y_pred.append(predicted_label)

            all_predictions = report["all_predictions"]

            record = {
                "image_path": image_path,
                "category": category,
                "actual_label": actual_label,
                "predicted_label": predicted_label,
                "final_impression": report["final_impression"],
                "report_path": report_path
            }

            for item in all_predictions:
                disease = item["disease"]
                record[f"{disease}_probability"] = item["probability"]
                record[f"{disease}_confidence"] = item["confidence_percent"]
                record[f"{disease}_prediction"] = item["prediction"]

            records.append(record)

    # ==============================
    # METRICS
    # ==============================

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=ALL_CLASSES,
        zero_division=0
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=ALL_CLASSES,
        zero_division=0,
        output_dict=True
    )

    print("\n===================================")
    print("RESPIRAVISION PIPELINE EVALUATION")
    print("===================================")

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\nClassification Report:\n")
    print(report_text)

    metrics = {
        "run_id": RUN_ID,
        "accuracy": float(accuracy),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "classification_report": report_dict
    }

    metrics_path = os.path.join(
        METRICS_DIR,
        f"respiravision_pipeline_metrics_{RUN_ID}.json"
    )

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # ==============================
    # SAVE PREDICTIONS CSV
    # ==============================

    pred_df = pd.DataFrame(records)

    pred_path = os.path.join(
        PRED_DIR,
        f"respiravision_pipeline_predictions_{RUN_ID}.csv"
    )

    pred_df.to_csv(pred_path, index=False)

    # ==============================
    # CONFUSION MATRIX
    # ==============================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=ALL_CLASSES
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=ALL_CLASSES
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(
        ax=ax,
        xticks_rotation=45,
        cmap="Blues",
        colorbar=True
    )

    plt.title("RespiraVision Pipeline Confusion Matrix")
    plt.tight_layout()

    cm_path = os.path.join(
        PLOTS_DIR,
        f"respiravision_pipeline_confusion_matrix_{RUN_ID}.png"
    )

    plt.savefig(cm_path, dpi=300)
    plt.close()

    # ==============================
    # DISEASE-WISE ACCURACY BAR GRAPH
    # ==============================

    class_accuracies = {}

    for cls in ALL_CLASSES:
        total = sum(1 for item in y_true if item == cls)
        correct = sum(
            1 for true, pred in zip(y_true, y_pred)
            if true == cls and pred == cls
        )

        if total == 0:
            class_accuracies[cls] = 0
        else:
            class_accuracies[cls] = correct / total

    plt.figure(figsize=(10, 6))

    plt.bar(
        class_accuracies.keys(),
        class_accuracies.values()
    )

    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.xlabel("Disease Class")
    plt.title("Disease-wise RespiraVision Pipeline Accuracy")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    bar_path = os.path.join(
        PLOTS_DIR,
        f"respiravision_disease_accuracy_{RUN_ID}.png"
    )

    plt.savefig(bar_path, dpi=300)
    plt.close()

    print("\nSaved Files:")
    print(f"Metrics          : {metrics_path}")
    print(f"Predictions CSV  : {pred_path}")
    print(f"Confusion Matrix : {cm_path}")
    print(f"Accuracy Graph   : {bar_path}")

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()