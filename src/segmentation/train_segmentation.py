import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

from datetime import datetime
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast

from src.segmentation.segmentation_dataset import (
    CheXMaskDataset
)

from src.segmentation.unet import UNet


def dice_loss(preds, targets, smooth=1e-6):
    preds = torch.sigmoid(preds)

    preds = preds.view(-1)
    targets = targets.view(-1)

    intersection = (preds * targets).sum()

    dice = (2.0 * intersection + smooth) / (
        preds.sum() + targets.sum() + smooth
    )

    return 1 - dice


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
# DATASET PATHS
# =========================================================

TRAIN_IMAGE_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "segmentation",
    "train",
    "images"
)

TRAIN_MASK_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "segmentation",
    "train",
    "masks"
)

VAL_IMAGE_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "segmentation",
    "val",
    "images"
)

VAL_MASK_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "segmentation",
    "val",
    "masks"
)

# =========================================================
# MODEL SAVE PATHS
# =========================================================

SEGMENTATION_MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "segmentation"
)

BEST_DIR = os.path.join(
    SEGMENTATION_MODEL_DIR,
    "best"
)

EPOCH_DIR = os.path.join(
    SEGMENTATION_MODEL_DIR,
    "epochs"
)

FINAL_DIR = os.path.join(
    SEGMENTATION_MODEL_DIR,
    "final"
)

# =========================================================
# LOG PATHS
# =========================================================

LOG_DIR = os.path.join(
    BASE_DIR,
    "models",
    "training_logs",
    "segmentation"
)

# =========================================================
# CREATE DIRECTORIES
# =========================================================

os.makedirs(BEST_DIR, exist_ok=True)

os.makedirs(EPOCH_DIR, exist_ok=True)

os.makedirs(FINAL_DIR, exist_ok=True)

os.makedirs(LOG_DIR, exist_ok=True)

# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"\nUsing Device: {device}")

torch.backends.cudnn.benchmark = True

# =========================================================
# DATASETS
# =========================================================

train_dataset = CheXMaskDataset(
    TRAIN_IMAGE_DIR,
    TRAIN_MASK_DIR
)

val_dataset = CheXMaskDataset(
    VAL_IMAGE_DIR,
    VAL_MASK_DIR
)

# =========================================================
# DATALOADERS
# =========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print(f"\nTrain Samples: {len(train_dataset)}")

print(f"Validation Samples: {len(val_dataset)}")

# =========================================================
# MODEL
# =========================================================

model = UNet().to(device)

# =========================================================
# LOSS FUNCTION
# =========================================================

bce_loss = torch.nn.BCEWithLogitsLoss()

# =========================================================
# OPTIMIZER
# =========================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4
)

# =========================================================
# MIXED PRECISION
# =========================================================

scaler = GradScaler("cuda", enabled=torch.cuda.is_available())

# =========================================================
# TRAINING CONFIG
# =========================================================

EPOCHS = 40

best_val_loss = float("inf")

patience = 7
counter = 0

train_losses = []

val_losses = []

# =========================================================
# TRAINING LOOP
# =========================================================

for epoch in range(EPOCHS):

    # =====================================================
    # TRAINING
    # =====================================================

    model.train()

    train_running_loss = 0.0

    for images, masks in train_loader:

        images = images.to(device)

        masks = masks.to(device)

        optimizer.zero_grad()

        with autocast(
            device_type="cuda",
            enabled=torch.cuda.is_available()
        ):

            outputs = model(images)

            loss = bce_loss(outputs, masks) + dice_loss(outputs, masks)

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        train_running_loss += loss.item()

    train_epoch_loss = (
        train_running_loss / len(train_loader)
    )

    # =====================================================
    # VALIDATION
    # =====================================================

    model.eval()

    val_running_loss = 0.0

    with torch.no_grad():

        for images, masks in val_loader:

            images = images.to(device)

            masks = masks.to(device)

            with autocast(device_type="cuda"):

                outputs = model(images)

                loss = bce_loss(outputs, masks) + dice_loss(outputs, masks)

            val_running_loss += loss.item()

    val_epoch_loss = (
        val_running_loss / len(val_loader)
    )

    # =====================================================
    # STORE LOSSES
    # =====================================================

    train_losses.append(train_epoch_loss)

    val_losses.append(val_epoch_loss)

    # =====================================================
    # PRINT LOGS
    # =====================================================

    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    print(f"Train Loss : {train_epoch_loss:.4f}")

    print(f"Val Loss   : {val_epoch_loss:.4f}")

    torch.cuda.empty_cache()

    # =====================================================
    # SAVE BEST MODEL
    # =====================================================

    if val_epoch_loss < best_val_loss:

        best_val_loss = val_epoch_loss

        counter = 0

        torch.save(
            model.state_dict(),
            os.path.join(
                BEST_DIR,
                f"best_segmentation_model_{RUN_ID}.pth"
            )
        )

        print("✅ Best segmentation model saved")

    else:

        counter += 1

        print(f"Early Stopping Counter: {counter}/{patience}")

        if counter >= patience:

            print("\n⛔ Early stopping triggered")

            break

        print("✅ Best segmentation model saved")

    # =====================================================
    # SAVE EPOCH CHECKPOINT
    # =====================================================

    torch.save(
        model.state_dict(),
        os.path.join(
            EPOCH_DIR,
            f"epoch_{epoch+1}_{RUN_ID}.pth"
        )
    )

# =========================================================
# SAVE FINAL MODEL
# =========================================================

torch.save(
    model.state_dict(),
    os.path.join(
        FINAL_DIR,
        f"final_segmentation_model_{RUN_ID}.pth"
    )
)

print("\n✅ Final segmentation model saved")

# =========================================================
# SAVE TRAINING HISTORY
# =========================================================

history = {

    "train_loss": train_losses,

    "val_loss": val_losses
}

with open(

    os.path.join(
        LOG_DIR,
        f"segmentation_history_{RUN_ID}.json"
    ),

    "w"

) as f:

    json.dump(
        history,
        f,
        indent=4
    )

print("✅ Training history saved")

# =========================================================
# LOSS CURVE
# =========================================================

plt.figure(figsize=(8,5))

plt.plot(
    train_losses,
    label="Train Loss"
)

plt.plot(
    val_losses,
    label="Validation Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title(
    "Segmentation Training Loss"
)

plt.legend()

plt.savefig(

    os.path.join(
        LOG_DIR,
        f"segmentation_loss_curve_{RUN_ID}.png"
    )

)

plt.close()

print("✅ Loss curve saved")

print("\n===================================")
print("SEGMENTATION TRAINING COMPLETED")
print("===================================")