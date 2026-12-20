import sys
import os
import json
import glob
import csv
import subprocess
from datetime import datetime

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

PIPELINE_CMD = [
    sys.executable,
    "-m",
    "src.pipeline.respiravision_pipeline"
]

print("Using Python:", sys.executable)

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "final_pipeline_benchmark",
    RUN_ID
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(OUTPUT_DIR, "pipeline_results.csv")
LOG_PATH = os.path.join(OUTPUT_DIR, "pipeline_full_log.txt")
SUMMARY_PATH = os.path.join(OUTPUT_DIR, "pipeline_summary.json")

TESTS = {
    "COVID-19": {
        "positive": os.path.join(BASE_DIR, "outputs", "manual_test_samples", "covid_positive"),
        "negative": os.path.join(BASE_DIR, "outputs", "manual_test_samples", "pneumonia_negative"),
    },
    "Tuberculosis": {
        "positive": os.path.join(BASE_DIR, "datasets", "processed", "strict_tb", "test", "positive"),
        "negative": os.path.join(BASE_DIR, "datasets", "processed", "strict_tb", "test", "negative"),
    },
    "Pneumonia": {
        "positive": os.path.join(BASE_DIR, "outputs", "manual_test_samples", "pneumonia_positive"),
        "negative": os.path.join(BASE_DIR, "outputs", "manual_test_samples", "pneumonia_negative"),
    },
    "Pneumothorax": {
        "positive": os.path.join(BASE_DIR, "outputs", "manual_test_samples", "pneumothorax_positive"),
        "negative": os.path.join(BASE_DIR, "outputs", "manual_test_samples", "pneumonia_negative"),
    },
    "Pleural Effusion": {
        "positive": os.path.join(BASE_DIR, "outputs", "manual_test_samples", "pleural_effusion_positive"),
        "negative": os.path.join(BASE_DIR, "outputs", "manual_test_samples", "pneumonia_negative"),
    },
}

IMAGE_EXTS = ("*.png", "*.jpg", "*.jpeg")


def get_images(folder, limit=20):
    images = []
    for ext in IMAGE_EXTS:
        images.extend(glob.glob(os.path.join(folder, ext)))
    return images[:limit]


def extract_prediction(output_text, disease_name):
    prediction = "Unknown"
    confidence = 0.0

    output_text = output_text.replace("\x00", "")

    for line in output_text.splitlines():
        line = line.strip()

        if disease_name in line and ":" in line:
            if "Positive" in line:
                prediction = "Positive"
            elif "Negative" in line:
                prediction = "Negative"

            try:
                confidence = float(
                    line.split("(")[1].split("%")[0]
                )
            except Exception:
                confidence = 0.0

    return prediction, confidence


def run_single_image(image_path):
    result = subprocess.run(
        PIPELINE_CMD + ["--image", image_path],
        capture_output=True,
        text=True
    )

    output = result.stdout + "\n" + result.stderr
    return output


def main():
    rows = []
    summary = {}

    with open(LOG_PATH, "w", encoding="utf-8") as log_file:

        for disease_name, paths in TESTS.items():

            print("\n====================================")
            print(f"TESTING: {disease_name}")
            print("====================================")

            summary[disease_name] = {
                "TP": 0,
                "TN": 0,
                "FP": 0,
                "FN": 0,
                "positive_tested": 0,
                "negative_tested": 0
            }

            for test_type in ["positive", "negative"]:

                images = get_images(paths[test_type], limit=20)

                print(f"\n{test_type.upper()} images found: {len(images)}")

                for image_path in images:

                    print(f"Running: {os.path.basename(image_path)}")

                    output = run_single_image(image_path)

                    log_file.write("\n====================================\n")
                    log_file.write(f"Disease: {disease_name}\n")
                    log_file.write(f"Type: {test_type}\n")
                    log_file.write(f"Image: {image_path}\n")
                    log_file.write("====================================\n")
                    log_file.write(output)
                    log_file.write("\n\n")

                    prediction, confidence = extract_prediction(
                        output,
                        disease_name
                    )

                    expected = "Positive" if test_type == "positive" else "Negative"
                    correct = prediction == expected

                    if test_type == "positive":
                        summary[disease_name]["positive_tested"] += 1
                        if prediction == "Positive":
                            summary[disease_name]["TP"] += 1
                        else:
                            summary[disease_name]["FN"] += 1
                    else:
                        summary[disease_name]["negative_tested"] += 1
                        if prediction == "Negative":
                            summary[disease_name]["TN"] += 1
                        else:
                            summary[disease_name]["FP"] += 1

                    rows.append({
                        "Disease": disease_name,
                        "Test_Type": test_type,
                        "Image": image_path,
                        "Expected": expected,
                        "Predicted": prediction,
                        "Confidence": confidence,
                        "Correct": correct
                    })

    for disease_name, stats in summary.items():
        TP = stats["TP"]
        TN = stats["TN"]
        FP = stats["FP"]
        FN = stats["FN"]

        total = TP + TN + FP + FN

        stats["accuracy"] = round((TP + TN) / total, 4) if total else 0
        stats["precision"] = round(TP / (TP + FP), 4) if (TP + FP) else 0
        stats["recall"] = round(TP / (TP + FN), 4) if (TP + FN) else 0
        stats["specificity"] = round(TN / (TN + FP), 4) if (TN + FP) else 0
        stats["f1"] = round(
            (2 * stats["precision"] * stats["recall"]) /
            (stats["precision"] + stats["recall"]),
            4
        ) if (stats["precision"] + stats["recall"]) else 0

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Disease",
                "Test_Type",
                "Image",
                "Expected",
                "Predicted",
                "Confidence",
                "Correct"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n====================================")
    print("FINAL PIPELINE BENCHMARK COMPLETED")
    print("====================================")

    for disease_name, stats in summary.items():
        print(f"\n{disease_name}")
        print(f"TP: {stats['TP']} | FN: {stats['FN']}")
        print(f"TN: {stats['TN']} | FP: {stats['FP']}")
        print(f"Accuracy    : {stats['accuracy']}")
        print(f"Precision   : {stats['precision']}")
        print(f"Recall      : {stats['recall']}")
        print(f"Specificity : {stats['specificity']}")
        print(f"F1 Score    : {stats['f1']}")

    print("\nSaved:")
    print(CSV_PATH)
    print(SUMMARY_PATH)
    print(LOG_PATH)


if __name__ == "__main__":
    main()