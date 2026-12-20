import os
import json
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

SAVE_DIR = os.path.join(BASE_DIR, "outputs", "final_metrics_summary")
os.makedirs(SAVE_DIR, exist_ok=True)

rows = []

for root, dirs, files in os.walk(OUTPUTS_DIR):

    for file in files:

        if file.endswith(".json") and "metrics" in file.lower():

            path = os.path.join(root, file)

            try:
                with open(path, "r") as f:
                    data = json.load(f)

                disease = (
                    data.get("disease")
                    or data.get("class_name")
                    or os.path.basename(os.path.dirname(root))
                )

                rows.append({
                    "Disease/Model": disease,
                    "Accuracy": data.get("accuracy"),
                    "Precision": data.get("precision"),
                    "Recall/Sensitivity": data.get("recall") or data.get("sensitivity"),
                    "Specificity": data.get("specificity"),
                    "F1 Score": data.get("f1_score") or data.get("f1"),
                    "Macro F1": data.get("macro_f1"),
                    "Micro F1": data.get("micro_f1"),
                    "Weighted F1": data.get("weighted_f1"),
                    "AUROC": data.get("auroc") or data.get("roc_auc"),
                    "Source File": path
                })

            except Exception as e:
                print(f"Skipping {path}: {e}")

df = pd.DataFrame(rows)

csv_path = os.path.join(SAVE_DIR, "all_model_metrics_summary.csv")
json_path = os.path.join(SAVE_DIR, "all_model_metrics_summary.json")

df.to_csv(csv_path, index=False)

with open(json_path, "w") as f:
    json.dump(rows, f, indent=4)

print("\n===================================")
print("ALL MODEL METRICS COLLECTED")
print("===================================")

print(df)

print("\nSaved CSV:")
print(csv_path)

print("\nSaved JSON:")
print(json_path)