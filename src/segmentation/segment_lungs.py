import os
import glob
import cv2
import torch
import numpy as np

from torchvision import transforms

from src.segmentation.unet import UNet

from src.utils.segmentation_utils import (
    threshold_mask,
    create_overlay,
    apply_mask
)

# =========================================================
# CONFIG
# =========================================================

IMG_SIZE = 256

# =========================================================
# BASE PATH
# =========================================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

# =========================================================
# MODEL PATH
# =========================================================

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "segmentation",
    "best"
)

# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =========================================================
# LOAD MODEL
# =========================================================

model = UNet()

model_files = glob.glob(
    os.path.join(MODEL_DIR, "*.pth")
)

if not model_files:

    raise FileNotFoundError(
        " No segmentation model found"
    )

latest_model = max(
    model_files,
    key=os.path.getmtime
)

print(f"\nLoading Segmentation Model:")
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

print("\nSegmentation model loaded")

# =========================================================
# IMAGE TRANSFORM
# =========================================================

transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================================================
# SEGMENTATION FUNCTION
# =========================================================

def segment_lungs(image_path):

    # =====================================================
    # LOAD IMAGE
    # =====================================================

    image = cv2.imread(image_path)

    if image is None:

        raise ValueError(
            f"Failed to load image:\n{image_path}"
        )

    original_image = image.copy()

    original_h, original_w = (
        original_image.shape[:2]
    )

    # =====================================================
    # CONVERT TO RGB
    # =====================================================

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # =====================================================
    # RESIZE
    # =====================================================

    resized_image = cv2.resize(
        image_rgb,
        (IMG_SIZE, IMG_SIZE)
    )

    # =====================================================
    # TRANSFORM
    # =====================================================

    input_tensor = transform(
        resized_image
    ).unsqueeze(0)

    input_tensor = input_tensor.to(device)

    # =====================================================
    # PREDICT MASK
    # =====================================================

    with torch.no_grad():

        output = model(input_tensor)

        prob = torch.sigmoid(output)

        pred_mask = prob.squeeze().cpu().numpy()

    # =====================================================
    # THRESHOLD MASK
    # =====================================================

    pred_mask = threshold_mask(
        pred_mask,
        threshold=0.5
    )

    # =====================================================
    # RESIZE MASK BACK
    # =====================================================

    pred_mask = cv2.resize(
        pred_mask,
        (original_w, original_h)
    )

    pred_mask = threshold_mask(
        pred_mask,
        threshold=0.5
    )

    # =====================================================
    # CREATE SEGMENTED IMAGE
    # =====================================================

    segmented_image = apply_mask(
        original_image,
        pred_mask
    )

    # =====================================================
    # CREATE OVERLAY
    # =====================================================

    overlay = create_overlay(
        original_image,
        pred_mask
    )

    # =====================================================
    # RETURN RESULTS
    # =====================================================

    return {

        "original_image": original_image,

        "mask": pred_mask,

        "segmented_image": segmented_image,

        "overlay": overlay
    }