import os
import glob
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

from datetime import datetime
from torch.utils.data import DataLoader

from src.segmentation.segmentation_dataset import (
    CheXMaskDataset
)

from src.segmentation.unet import UNet


# =========================================================
# RUN INFO
# =========================================================

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

# =========================================================
# PATHS
# =========================================================

BASE_DIR = (
    r"os.path.dirname(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))"
    r"\RespiraVision"
)

# =========================================================
# TEST DATASET PATHS
# =========================================================

TEST_IMAGE_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "segmentation",
    "test",
    "images"
)

TEST_MASK_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "segmentation",
    "test",
    "masks"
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
# OUTPUT PATHS
# =========================================================

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "segmentation_results"
)

MASK_DIR = os.path.join(
    OUTPUT_DIR,
    "masks"
)

OVERLAY_DIR = os.path.join(
    OUTPUT_DIR,
    "overlays"
)

PLOT_DIR = os.path.join(
    OUTPUT_DIR,
    "plots"
)

METRIC_DIR = os.path.join(
    OUTPUT_DIR,
    "metrics"
)

# =========================================================
# CREATE DIRECTORIES
# =========================================================

os.makedirs(MASK_DIR, exist_ok=True)

os.makedirs(OVERLAY_DIR, exist_ok=True)

os.makedirs(PLOT_DIR, exist_ok=True)

os.makedirs(METRIC_DIR, exist_ok=True)

# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"\nUsing Device: {device}")

# =========================================================
# LOAD MODEL
# =========================================================

model = UNet()

model_files = glob.glob(
    os.path.join(MODEL_DIR, "*.pth")
)

if not model_files:

    raise FileNotFoundError(
        "❌ No segmentation model found"
    )

latest_model = max(
    model_files,
    key=os.path.getmtime
)

print(f"\nLoading model:\n{latest_model}")

model.load_state_dict(
    torch.load(
        latest_model,
        map_location=device
    )
)

model = model.to(device)

model.eval()

print("\n✅ Segmentation model loaded")

# =========================================================
# TEST DATASET
# =========================================================

test_dataset = CheXMaskDataset(
    TEST_IMAGE_DIR,
    TEST_MASK_DIR
)

test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False
)

print(f"\nTest Samples: {len(test_dataset)}")

# =========================================================
# METRIC FUNCTIONS
# =========================================================

def dice_score(
    pred,
    target,
    smooth=1e-6
):

    pred = pred.reshape(-1)

    target = target.reshape(-1)

    intersection = (
        pred * target
    ).sum()

    return (
        (2.0 * intersection + smooth)
        /
        (
            pred.sum()
            +
            target.sum()
            +
            smooth
        )
    )


def iou_score(
    pred,
    target,
    smooth=1e-6
):

    pred = pred.reshape(-1)

    target = target.reshape(-1)

    intersection = (
        pred * target
    ).sum()

    union = (
        pred.sum()
        +
        target.sum()
        -
        intersection
    )

    return (
        intersection + smooth
    ) / (
        union + smooth
    )

def pixel_accuracy(pred, target):

    correct = (pred == target).sum()

    total = torch.numel(pred)

    return correct / total

# =========================================================
# EVALUATION
# =========================================================

dice_scores = []

iou_scores = []

pixel_accuracies = []

with torch.no_grad():

    for idx, (images, masks) in enumerate(test_loader):

        images = images.to(device)

        masks = masks.to(device)

        # =================================================
        # PREDICTION
        # =================================================

        outputs = model(images)

        probs = torch.sigmoid(outputs)

        preds = (probs > 0.5).float()

        # =================================================
        # METRICS
        # =================================================

        dice = dice_score(
            preds,
            masks
        ).item()

        iou = iou_score(
            preds,
            masks
        ).item()

        pix_acc = pixel_accuracy(
            preds,
            masks
        ).item()

        dice_scores.append(dice)

        iou_scores.append(iou)

        pixel_accuracies.append(pix_acc)

        # =================================================
        # SAVE MASK
        # =================================================

        pred_mask = preds.squeeze().cpu().numpy()

        pred_mask = (
            pred_mask * 255
        ).astype(np.uint8)

        mask_save_path = os.path.join(
            MASK_DIR,
            f"mask_{idx}.png"
        )

        plt.imsave(
            mask_save_path,
            pred_mask,
            cmap="gray"
        )

        # =================================================
        # SAVE OVERLAY
        # =================================================

        image_np = images.squeeze().cpu().numpy()

        image_np = np.transpose(
            image_np,
            (1, 2, 0)
        )

        image_np = (
            image_np - image_np.min()
        ) / (
            image_np.max()
            - image_np.min()
        )

        plt.figure(figsize=(6,6))

        plt.imshow(image_np)

        plt.imshow(
            pred_mask,
            alpha=0.4,
            cmap="jet"
        )

        plt.axis("off")

        overlay_save_path = os.path.join(
            OVERLAY_DIR,
            f"overlay_{idx}.png"
        )

        plt.savefig(
            overlay_save_path,
            bbox_inches="tight",
            pad_inches=0
        )

        plt.close()

# =========================================================
# FINAL METRICS
# =========================================================

avg_dice = np.mean(dice_scores)

avg_iou = np.mean(iou_scores)

avg_pixel_accuracy = np.mean(pixel_accuracies)

print("\n===================================")

print("SEGMENTATION EVALUATION RESULTS")

print("===================================")

print(f"\nAverage Dice Score : {avg_dice:.4f}")

print(f"Average IoU Score  : {avg_iou:.4f}")

print(f"Pixel Accuracy     : {avg_pixel_accuracy:.4f}")

# =========================================================
# SAVE METRICS
# =========================================================

metric_file = os.path.join(
    METRIC_DIR,
    f"segmentation_metrics_{RUN_ID}.txt"
)

with open(metric_file, "w") as f:

    f.write(
        f"Average Dice Score : {avg_dice:.4f}\n"
    )

    f.write(
        f"Average IoU Score  : {avg_iou:.4f}\n"
    )

    f.write(
        f"Pixel Accuracy     : {avg_pixel_accuracy:.4f}\n"
    )

print("\n✅ Metrics saved")


json_metric_file = os.path.join(
    METRIC_DIR,
    f"segmentation_metrics_{RUN_ID}.json"
)

metrics = {
    "average_dice_score": float(avg_dice),
    "average_iou_score": float(avg_iou),
    "pixel_accuracy": float(avg_pixel_accuracy)
}

with open(json_metric_file, "w") as f:
    json.dump(metrics, f, indent=4)

print("✅ JSON metrics saved")

# =========================================================
# DICE SCORE PLOT
# =========================================================

plt.figure(figsize=(8,5))

plt.plot(
    dice_scores,
    label="Dice Score"
)

plt.xlabel("Image Index")

plt.ylabel("Dice Score")

plt.title("Dice Scores Across Test Images")

plt.legend()

plt.savefig(

    os.path.join(
        PLOT_DIR,
        f"dice_scores_{RUN_ID}.png"
    )

)

plt.close()

# =========================================================
# IOU SCORE PLOT
# =========================================================

plt.figure(figsize=(8,5))

plt.plot(
    iou_scores,
    label="IoU Score"
)

plt.xlabel("Image Index")

plt.ylabel("IoU Score")

plt.title("IoU Scores Across Test Images")

plt.legend()

plt.savefig(

    os.path.join(
        PLOT_DIR,
        f"iou_scores_{RUN_ID}.png"
    )

)

plt.close()

print("✅ Evaluation plots saved")

print("\n===================================")
print("SEGMENTATION EVALUATION COMPLETED")
print("===================================")