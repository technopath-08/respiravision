import os
import cv2
import json
import argparse
import numpy as np
from datetime import datetime


# =====================================================
# CONFIG
# =====================================================

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "severity_reports"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================
# SEVERITY LOGIC
# =====================================================

def classify_severity(affected_percentage):

    if affected_percentage < 10:
        return "Mild"

    elif affected_percentage < 30:
        return "Moderate"

    else:
        return "Severe"


# =====================================================
# MAIN SEVERITY FUNCTION
# =====================================================

def calculate_severity(mask_path, heatmap_path):

    lung_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    heatmap = cv2.imread(heatmap_path, cv2.IMREAD_GRAYSCALE)

    if lung_mask is None:
        raise FileNotFoundError(f"Lung mask not found: {mask_path}")

    if heatmap is None:
        raise FileNotFoundError(f"Heatmap not found: {heatmap_path}")

    lung_mask = cv2.resize(lung_mask, (224, 224))
    heatmap = cv2.resize(heatmap, (224, 224))

    # Binary lung mask
    lung_region = lung_mask > 127

    # Active GradCAM region
    affected_region = heatmap > 100

    # Only count affected area inside lungs
    affected_inside_lung = affected_region & lung_region

    total_lung_pixels = np.sum(lung_region)

    affected_pixels = np.sum(affected_inside_lung)

    if total_lung_pixels == 0:
        affected_percentage = 0.0
    else:
        affected_percentage = (
            affected_pixels / total_lung_pixels
        ) * 100

    severity = classify_severity(affected_percentage)

    result = {
        "affected_lung_percentage": round(float(affected_percentage), 2),
        "severity": severity,
        "total_lung_pixels": int(total_lung_pixels),
        "affected_pixels": int(affected_pixels)
    }

    return result


# =====================================================
# SAVE VISUAL SEVERITY MAP
# =====================================================

def save_severity_visual(mask_path, heatmap_path, output_path):

    lung_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    heatmap = cv2.imread(heatmap_path)

    lung_mask = cv2.resize(lung_mask, (224, 224))
    heatmap = cv2.resize(heatmap, (224, 224))

    lung_mask_binary = lung_mask > 127

    severity_map = np.zeros_like(heatmap)

    severity_map[lung_mask_binary] = heatmap[lung_mask_binary]

    cv2.imwrite(output_path, severity_map)


# =====================================================
# CLI
# =====================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mask",
        type=str,
        required=True,
        help="Path to lung segmentation mask"
    )

    parser.add_argument(
        "--heatmap",
        type=str,
        required=True,
        help="Path to GradCAM heatmap"
    )

    args = parser.parse_args()

    result = calculate_severity(
        args.mask,
        args.heatmap
    )

    print("\n===================================")
    print("RULE-BASED SEVERITY ASSESSMENT")
    print("===================================")

    print(f"Affected Lung Area : {result['affected_lung_percentage']}%")
    print(f"Severity Level     : {result['severity']}")

    json_path = os.path.join(
        OUTPUT_DIR,
        f"severity_report_{RUN_ID}.json"
    )

    visual_path = os.path.join(
        OUTPUT_DIR,
        f"severity_map_{RUN_ID}.png"
    )

    with open(json_path, "w") as f:
        json.dump(result, f, indent=4)

    save_severity_visual(
        args.mask,
        args.heatmap,
        visual_path
    )

    print("\n✅ Severity JSON saved:")
    print(json_path)

    print("\n✅ Severity visual map saved:")
    print(visual_path)