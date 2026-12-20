import os
import glob
import argparse
import cv2
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from datetime import datetime
from torchvision import transforms

from src.models.densenet import get_densenet121
from src.models.binary_densenet import get_binary_densenet121


# =====================================================
# ARGUMENTS
# =====================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--disease",
    type=str,
    required=True,
    help="covid, tb, pneumonia, pneumothorax, pleural_effusion"
)

parser.add_argument(
    "--image_dir",
    type=str,
    default=None,
    help="Optional custom image folder"
)

parser.add_argument(
    "--num_images",
    type=int,
    default=5
)

args = parser.parse_args()

DISEASE = args.disease.lower()
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

IMG_SIZE = 224


# =====================================================
# BASE PATH
# =====================================================

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


# =====================================================
# DISEASE CONFIG
# =====================================================

DISEASE_CONFIG = {
    "covid": {
        "model_type": "old_binary",
        "checkpoint_dir": os.path.join(BASE_DIR, "models", "checkpoints", "robust_covid_v2", "best"),
        "default_image_dir": os.path.join(BASE_DIR, "datasets", "processed", "robust_covid_v2", "test", "covid"),
        "positive_label": "COVID",
        "negative_label": "No COVID",
        "threshold": 0.85
    },

    "tb": {
        "model_type": "old_binary",
        "checkpoint_dir": os.path.join(BASE_DIR, "models", "checkpoints", "strict_tb", "best"),
        "checkpoint_name": "best_strict_tb_model_20260602_000506.pth",
        "default_image_dir": os.path.join(BASE_DIR, "datasets", "processed", "strict_tb", "test", "tb"),
        "positive_label": "TB",
        "negative_label": "No TB",
        "threshold": 0.80
    },

    "pneumonia": {
        "model_type": "chexpert_binary",
        "checkpoint_dir": os.path.join(BASE_DIR, "models", "checkpoints", "strict_pneumonia", "best"),
        "default_image_dir": os.path.join(BASE_DIR, "datasets", "processed", "strict_chexpert_binary", "pneumonia", "test", "positive"),
        "positive_label": "Pneumonia",
        "negative_label": "No Pneumonia",
        "threshold": 0.35
    },

    "pneumothorax": {
        "model_type": "chexpert_binary",
        "checkpoint_dir": os.path.join(BASE_DIR, "models", "checkpoints", "strict_pneumothorax", "best"),
        "default_image_dir": os.path.join(BASE_DIR, "datasets", "processed", "strict_chexpert_binary", "pneumothorax", "test", "positive"),
        "positive_label": "Pneumothorax",
        "negative_label": "No Pneumothorax",
        "threshold": 0.28
    },

    "pleural_effusion": {
        "model_type": "chexpert_binary",
        "checkpoint_dir": os.path.join(BASE_DIR, "models", "checkpoints", "strict_pleural_effusion", "best"),
        "default_image_dir": os.path.join(BASE_DIR, "datasets", "processed", "strict_chexpert_binary", "pleural_effusion", "test", "positive"),
        "positive_label": "Pleural Effusion",
        "negative_label": "No Pleural Effusion",
        "threshold": 0.31
    }
}


if DISEASE not in DISEASE_CONFIG:
    raise ValueError(
        f"Invalid disease: {DISEASE}. Choose from: {list(DISEASE_CONFIG.keys())}"
    )

config = DISEASE_CONFIG[DISEASE]


# =====================================================
# OUTPUT FOLDERS
# =====================================================

BASE_OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "gradcam",
    DISEASE
)

OVERLAY_DIR = os.path.join(BASE_OUTPUT_DIR, "overlays")
HEATMAP_DIR = os.path.join(BASE_OUTPUT_DIR, "heatmaps")
ORIGINAL_DIR = os.path.join(BASE_OUTPUT_DIR, "originals")
COMPARISON_DIR = os.path.join(BASE_OUTPUT_DIR, "comparison_plots")

for folder in [OVERLAY_DIR, HEATMAP_DIR, ORIGINAL_DIR, COMPARISON_DIR]:
    os.makedirs(folder, exist_ok=True)


# =====================================================
# DEVICE
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.backends.cudnn.enabled = False


# =====================================================
# LOAD MODEL
# =====================================================

if config["model_type"] == "old_binary":
    model = get_densenet121()
else:
    model = get_binary_densenet121()

checkpoint_name = config.get("checkpoint_name")

if checkpoint_name:

    latest_model = os.path.join(
        config["checkpoint_dir"],
        checkpoint_name
    )

    if not os.path.exists(latest_model):
        raise FileNotFoundError(latest_model)

else:

    checkpoint_files = glob.glob(
        os.path.join(config["checkpoint_dir"], "*.pth")
    )

    if not checkpoint_files:
        raise FileNotFoundError(
            f"No checkpoint found in: {config['checkpoint_dir']}"
        )

    latest_model = max(
        checkpoint_files,
        key=os.path.getmtime
    )

print(f"\nLoading model:")
print(latest_model)

model.load_state_dict(
    torch.load(
        latest_model,
        map_location=device
    )
)

model = model.to(device)
model.eval()

print("✅ Model loaded successfully")


# =====================================================
# TARGET LAYER
# =====================================================

target_layer = model.features.norm5


# =====================================================
# IMAGE PATHS
# =====================================================

image_dir = args.image_dir if args.image_dir else config["default_image_dir"]

image_paths = []

for ext in ["*.png", "*.jpg", "*.jpeg"]:
    image_paths.extend(glob.glob(os.path.join(image_dir, ext)))

if len(image_paths) == 0:
    raise FileNotFoundError(f"No images found in: {image_dir}")

sample_images = image_paths[:args.num_images]

print(f"\nDisease      : {DISEASE}")
print(f"Image folder : {image_dir}")
print(f"Images used  : {len(sample_images)}")


# =====================================================
# TRANSFORM
# =====================================================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================================
# HOOK STORAGE
# =====================================================

features = None
gradients = None


def forward_hook(module, input, output):
    global features
    features = output.detach().clone()


def backward_hook(module, grad_in, grad_out):
    global gradients
    gradients = grad_out[0].detach().clone()


target_layer.register_forward_hook(forward_hook)
target_layer.register_backward_hook(backward_hook)


# =====================================================
# GRADCAM FUNCTION
# =====================================================

def generate_gradcam(img_path):

    global features, gradients

    features = None
    gradients = None

    img = Image.open(img_path).convert("RGB")

    input_tensor = transform(img).unsqueeze(0).to(device)

    output = model(input_tensor)

    prob = torch.sigmoid(output)

    confidence = prob.item()

    threshold = config["threshold"]

    prediction = 1 if confidence >= threshold else 0

    target = output[0][0]

    model.zero_grad()

    target.backward()

    if features is None or gradients is None:
        raise RuntimeError("GradCAM hooks did not capture features/gradients.")

    feature_maps = features[0]
    grads = gradients[0]

    weights = torch.mean(
        grads,
        dim=(1, 2)
    )

    cam = torch.zeros(
        feature_maps.shape[1:],
        dtype=torch.float32
    ).to(device)

    for i, w in enumerate(weights):
        cam += w * feature_maps[i]

    cam = torch.relu(cam)

    cam = cam - cam.min()

    if cam.max() != 0:
        cam = cam / cam.max()

    heatmap = cam.cpu().detach().numpy()

    heatmap[heatmap < 0.35] = 0

    original = cv2.imread(img_path)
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

    heatmap = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap_color,
        0.4,
        0
    )

    predicted_label = (
        config["positive_label"]
        if prediction == 1
        else config["negative_label"]
    )

    label = f"{predicted_label} | Conf: {confidence:.4f} | Thr: {threshold:.2f}"

    cv2.putText(
        overlay,
        label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return original, heatmap_color, overlay, predicted_label, confidence


# =====================================================
# PROCESS IMAGES
# =====================================================

for img_path in sample_images:

    print(f"\nProcessing: {img_path}")

    original, heatmap, overlay, pred_label, confidence = generate_gradcam(
        img_path
    )

    filename = os.path.basename(img_path).split(".")[0]

    overlay_path = os.path.join(
        OVERLAY_DIR,
        f"overlay_{filename}_{RUN_ID}.png"
    )

    heatmap_path = os.path.join(
        HEATMAP_DIR,
        f"heatmap_{filename}_{RUN_ID}.png"
    )

    original_path = os.path.join(
        ORIGINAL_DIR,
        f"original_{filename}_{RUN_ID}.png"
    )

    comparison_path = os.path.join(
        COMPARISON_DIR,
        f"comparison_{filename}_{RUN_ID}.png"
    )

    cv2.imwrite(overlay_path, overlay)
    cv2.imwrite(heatmap_path, heatmap)
    cv2.imwrite(original_path, original)

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    ax[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    ax[0].set_title("Original X-ray")
    ax[0].axis("off")

    ax[1].imshow(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
    ax[1].set_title("GradCAM Heatmap")
    ax[1].axis("off")

    ax[2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    ax[2].set_title(f"Overlay: {pred_label}")
    ax[2].axis("off")

    plt.tight_layout()

    plt.savefig(
        comparison_path,
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    print(f"✅ Overlay Saved    : {overlay_path}")
    print(f"✅ Heatmap Saved    : {heatmap_path}")
    print(f"✅ Original Saved   : {original_path}")
    print(f"✅ Comparison Saved : {comparison_path}")


print("\n===================================")
print("RESPIRAVISION GRADCAM COMPLETED")
print("===================================")