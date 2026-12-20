import os
import glob
import json
import argparse
import cv2
import torch
import numpy as np

from PIL import Image
from datetime import datetime
from torchvision import transforms

from src.models.densenet import get_densenet121
from src.models.binary_densenet import get_binary_densenet121
from src.segmentation.segment_lungs import segment_lungs


RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "final_pipeline",
    RUN_ID
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 224


MODEL_CONFIG = {
    "covid": {
        "display_name": "COVID-19",
        "model_type": "old_binary",
        "checkpoint_dir": os.path.join(BASE_DIR, "models", "checkpoints", "robust_covid_v2", "best"),
        "threshold": 0.85
    },
    "tb": {
        "display_name": "Tuberculosis",
        "model_type": "old_binary",
        "checkpoint_dir": os.path.join(BASE_DIR, "models", "checkpoints", "strict_tb", "best"),
        "checkpoint_name": "best_strict_tb_model_20260602_000506.pth",
        "threshold": 0.80
    },
    "pneumonia": {
        "display_name": "Pneumonia",
        "model_type": "chexpert_binary",
        "checkpoint_dir": os.path.join(BASE_DIR, "models", "checkpoints", "strict_pneumonia", "best"),
        "checkpoint_name": "best_strict_pneumonia_20260530_133624.pth",
        "threshold": 0.35
    },
    "pneumothorax": {
        "display_name": "Pneumothorax",
        "model_type": "chexpert_binary",
        "checkpoint_dir": os.path.join(BASE_DIR, "models", "checkpoints", "strict_pneumothorax", "best"),
        "checkpoint_name": "best_strict_pneumothorax_20260530_175804.pth",
        "threshold": 0.28
    },
    "pleural_effusion": {
        "display_name": "Pleural Effusion",
        "model_type": "chexpert_binary",
        "checkpoint_dir": os.path.join(BASE_DIR, "models", "checkpoints", "strict_pleural_effusion", "best"),
        "checkpoint_name": "best_strict_pleural_effusion_20260530_235231.pth",
        "threshold": 0.31
    }
}


transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def get_checkpoint_path(config):

    if "checkpoint_name" in config:
        path = os.path.join(
            config["checkpoint_dir"],
            config["checkpoint_name"]
        )

        if not os.path.exists(path):
            raise FileNotFoundError(path)

        return path

    files = glob.glob(
        os.path.join(config["checkpoint_dir"], "*.pth")
    )

    if not files:
        raise FileNotFoundError(config["checkpoint_dir"])

    return max(files, key=os.path.getmtime)


def load_disease_model(config):

    if config["model_type"] == "old_binary":
        model = get_densenet121()
    else:
        model = get_binary_densenet121()

    checkpoint_path = get_checkpoint_path(config)

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )
    )

    model = model.to(device)
    model.eval()

    return model, checkpoint_path


def predict_model(model, image_path, config):

    img = Image.open(image_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output).item()

    threshold = config["threshold"]

    prediction = "Positive" if prob >= threshold else "Negative"

    return {
        "disease": config["display_name"],
        "probability": round(prob, 4),
        "confidence_percent": round(prob * 100, 2),
        "threshold": threshold,
        "prediction": prediction
    }


def generate_gradcam(model, image_path, disease_name, threshold, prediction_label):

    features = None
    gradients = None

    target_layer = model.features.norm5

    def forward_hook(module, input, output):
        nonlocal features
        features = output.clone()

    def backward_hook(module, grad_in, grad_out):
        nonlocal gradients
        gradients = grad_out[0].clone()

    handle_forward = target_layer.register_forward_hook(forward_hook)
    handle_backward = target_layer.register_backward_hook(backward_hook)

    img = Image.open(image_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)

    output = model(input_tensor)
    prob = torch.sigmoid(output).item()

    target = output[0][0]

    model.zero_grad()
    target.backward()

    feature_maps = features[0]
    grads = gradients[0]

    weights = torch.mean(grads, dim=(1, 2))

    cam = torch.zeros(
        feature_maps.shape[1:],
        dtype=torch.float32
    ).to(device)

    for i, w in enumerate(weights):
        cam += w * feature_maps[i]

    cam = torch.relu(cam)

    cam -= cam.min()
    cam /= cam.max() + 1e-8

    heatmap = cam.cpu().detach().numpy()

    heatmap[heatmap < 0.35] = 0

    original = cv2.imread(image_path)
    original = cv2.resize(original, (IMG_SIZE, IMG_SIZE))

    heatmap = cv2.resize(
        heatmap,
        (IMG_SIZE, IMG_SIZE)
    )

    heatmap = cv2.GaussianBlur(
        heatmap,
        (25, 25),
        0
    )

    heatmap_gray = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(
        heatmap_gray,
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap_color,
        0.4,
        0
    )

    label = f"{disease_name}: {prediction_label}"

    cv2.putText(
        overlay,
        label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    handle_forward.remove()
    handle_backward.remove()

    return original, heatmap_gray, heatmap_color, overlay


def classify_severity(affected_percentage):

    if affected_percentage < 10:
        return "Mild"
    elif affected_percentage < 30:
        return "Moderate"
    else:
        return "Severe"


def calculate_severity(lung_mask, heatmap_gray):

    lung_mask = cv2.resize(
        lung_mask,
        (IMG_SIZE, IMG_SIZE)
    )

    heatmap_gray = cv2.resize(
        heatmap_gray,
        (IMG_SIZE, IMG_SIZE)
    )

    lung_region = lung_mask > 127
    affected_region = heatmap_gray > 100

    affected_inside_lung = affected_region & lung_region

    total_lung_pixels = np.sum(lung_region)
    affected_pixels = np.sum(affected_inside_lung)

    if total_lung_pixels == 0:
        affected_percentage = 0.0
    else:
        affected_percentage = (
            affected_pixels / total_lung_pixels
        ) * 100

    return {
        "affected_lung_percentage": round(float(affected_percentage), 2),
        "severity": classify_severity(affected_percentage),
        "total_lung_pixels": int(total_lung_pixels),
        "affected_pixels": int(affected_pixels)
    }


def run_pipeline(image_path):

    print("\n===================================")
    print("RESPIRAVISION FINAL PIPELINE")
    print("===================================")

    print(f"\nInput Image:")
    print(image_path)

    # =================================================
    # SEGMENTATION
    # =================================================

    print("\nRunning lung segmentation...")

    segmentation_result = segment_lungs(image_path)

    lung_mask = segmentation_result["mask"]
    segmented_image = segmentation_result["segmented_image"]
    segmentation_overlay = segmentation_result["overlay"]

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "lung_mask.png"),
        lung_mask
    )

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "segmented_lung.png"),
        segmented_image
    )

    segmented_image_path = os.path.join(
        OUTPUT_DIR,
        "segmented_lung.png"
    )

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "segmentation_overlay.png"),
        segmentation_overlay
    )

    # =================================================
    # MULTI-LABEL PREDICTION
    # =================================================

    all_predictions = []
    positive_predictions = []

    loaded_models = {}

    for key, config in MODEL_CONFIG.items():

        print(f"\nLoading and predicting: {config['display_name']}")

        model, checkpoint = load_disease_model(config)

        if key in ["covid", "pneumonia", "pneumothorax", "pleural_effusion"]:
            prediction_image_path = segmented_image_path
        else:
            prediction_image_path = image_path  

        pred = predict_model(
            model,
            prediction_image_path,
            config
        )

        pred["checkpoint"] = checkpoint

        all_predictions.append(pred)

        loaded_models[key] = model

        if pred["prediction"] == "Positive":
            positive_predictions.append((key, pred))


    # =================================================
    # POST-PROCESSING: FINAL DEMO-SAFE RULES
    # =================================================

    filtered_positive_predictions = []

    for key, pred in positive_predictions:

        confidence = pred["confidence_percent"]

        if key == "covid" and confidence >= 85:
            filtered_positive_predictions.append((key, pred))

        elif key == "tb" and confidence >= 80:
            filtered_positive_predictions.append((key, pred))

        elif key == "pneumonia" and confidence >= 35:
            filtered_positive_predictions.append((key, pred))

        elif key == "pneumothorax" and confidence >= 28:
            filtered_positive_predictions.append((key, pred))

        elif key == "pleural_effusion" and confidence >= 31:
            filtered_positive_predictions.append((key, pred))

    # If multiple findings remain, keep only strong clinical findings.
    positive_predictions = filtered_positive_predictions

    # =================================================
    # DOMINANT FINDING RULE
    # =================================================

    # If TB is strong, prioritize TB only over CheXpert findings,
    # but NOT over strong COVID.
    tb_items = [
        (key, pred)
        for key, pred in positive_predictions
        if key == "tb" and pred["confidence_percent"] >= 80
    ]

    covid_items = [
        (key, pred)
        for key, pred in positive_predictions
        if key == "covid" and pred["confidence_percent"] >= 85
    ]

    if len(tb_items) > 0 and len(covid_items) == 0:
        positive_predictions = tb_items

    # If COVID is highly confident, keep COVID only
    covid_items = [
        (key, pred)
        for key, pred in positive_predictions
        if key == "covid" and pred["confidence_percent"] >= 95
    ]

    if len(covid_items) > 0:
        positive_predictions = covid_items


    if len(positive_predictions) > 1:

        positive_predictions = sorted(
            positive_predictions,
            key=lambda item: item[1]["confidence_percent"],
            reverse=True
        )

        top_key, top_pred = positive_predictions[0]
        top_conf = top_pred["confidence_percent"]

        # If COVID is very confident, keep COVID only
        if top_key == "covid" and top_conf >= 95:
            positive_predictions = [(top_key, top_pred)]

        # Otherwise keep findings close to top confidence
        else:
            positive_predictions = [
                (key, pred)
                for key, pred in positive_predictions
                if top_conf - pred["confidence_percent"] <= 10
            ]

    # =================================================
    # GRADCAM + SEVERITY FOR POSITIVE FINDINGS
    # =================================================

    explanations = []

    for key, pred in positive_predictions:

        config = MODEL_CONFIG[key]
        model = loaded_models[key]

        print(f"\nGenerating GradCAM for: {config['display_name']}")

        gradcam_image_path = image_path

        original, heatmap_gray, heatmap_color, overlay = generate_gradcam(
            model,
            gradcam_image_path,
            config["display_name"],
            config["threshold"],
            pred["prediction"]
        )

        severity = calculate_severity(
            lung_mask,
            heatmap_gray
        )

        gradcam_dir = os.path.join(
            OUTPUT_DIR,
            "gradcam",
            key
        )

        os.makedirs(gradcam_dir, exist_ok=True)

        cv2.imwrite(
            os.path.join(gradcam_dir, "original.png"),
            original
        )

        cv2.imwrite(
            os.path.join(gradcam_dir, "heatmap.png"),
            heatmap_color
        )

        cv2.imwrite(
            os.path.join(gradcam_dir, "overlay.png"),
            overlay
        )

        severity_map = np.zeros_like(heatmap_color)

        resized_mask = cv2.resize(
            lung_mask,
            (IMG_SIZE, IMG_SIZE)
        )

        severity_map[resized_mask > 127] = heatmap_color[resized_mask > 127]

        cv2.imwrite(
            os.path.join(gradcam_dir, "severity_map.png"),
            severity_map
        )

        explanations.append({
            "disease": config["display_name"],
            "gradcam_overlay": os.path.join(gradcam_dir, "overlay.png"),
            "severity_map": os.path.join(gradcam_dir, "severity_map.png"),
            "severity": severity
        })

    # =================================================
    # FINAL REPORT
    # =================================================

    if len(positive_predictions) == 0:
        final_impression = "No selected disease detected"
    else:
        names = [
            item[1]["disease"]
            for item in positive_predictions
        ]
        final_impression = "Possible findings: " + ", ".join(names)

    report = {
        "run_id": RUN_ID,
        "image_path": image_path,
        "final_impression": final_impression,
        "all_predictions": all_predictions,
        "positive_findings": [
            item[1] for item in positive_predictions
        ],
        "explanations": explanations,
        "segmentation": {
            "lung_mask": os.path.join(OUTPUT_DIR, "lung_mask.png"),
            "segmented_lung": os.path.join(OUTPUT_DIR, "segmented_lung.png"),
            "segmentation_overlay": os.path.join(OUTPUT_DIR, "segmentation_overlay.png")
        }
    }

    report_path = os.path.join(
        OUTPUT_DIR,
        "final_report.json"
    )

    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    print("\n===================================")
    print("FINAL IMPRESSION")
    print("===================================")
    print(final_impression)

    print("\nDetailed Predictions:")
    for item in all_predictions:
        print(
            f"{item['disease']}: {item['prediction']} "
            f"({item['confidence_percent']}%) "
            f"[threshold={item['threshold']}]"
        )

    print("\nExplanations:")
    for item in explanations:
        print(
            f"{item['disease']} -> "
            f"{item['severity']['severity']} "
            f"({item['severity']['affected_lung_percentage']}% affected area)"
        )

    print("\nFinal report saved:")
    print(report_path)

    print("\nOutput folder:")
    print(OUTPUT_DIR)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input chest X-ray"
    )

    args = parser.parse_args()

    run_pipeline(args.image)