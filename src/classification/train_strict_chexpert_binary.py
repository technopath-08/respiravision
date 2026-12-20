import os
import json
import argparse
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datetime import datetime
from torch.utils.data import DataLoader
from torch.amp import GradScaler

from src.datasets.binary_xray_dataset import BinaryXrayDataset
from src.models.binary_densenet import get_binary_densenet121
from src.utils.trainer_binary_chexpert import (
    train_one_epoch_binary,
    validate_binary
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--disease",
    type=str,
    required=True,
    choices=["pneumonia", "pneumothorax", "pleural_effusion"]
)

args = parser.parse_args()

DISEASE = args.disease
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

METADATA_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "metadata",
    "strict_chexpert_binary",
    DISEASE
)

BASE_MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "checkpoints",
    f"strict_{DISEASE}"
)

BEST_DIR = os.path.join(BASE_MODEL_DIR, "best")
EPOCH_DIR = os.path.join(BASE_MODEL_DIR, "epochs")
FINAL_DIR = os.path.join(BASE_MODEL_DIR, "final")

LOG_DIR = os.path.join(
    BASE_DIR,
    "models",
    "training_logs",
    f"strict_{DISEASE}"
)

for folder in [BEST_DIR, EPOCH_DIR, FINAL_DIR, LOG_DIR]:
    os.makedirs(folder, exist_ok=True)


train_df = pd.read_csv(os.path.join(METADATA_DIR, "train.csv"))
val_df = pd.read_csv(os.path.join(METADATA_DIR, "val.csv"))
test_df = pd.read_csv(os.path.join(METADATA_DIR, "test.csv"))

print("\n===================================")
print(f"STRICT CHEXPERT DATASET LOADED: {DISEASE.upper()}")
print("===================================")

print(f"Train Samples : {len(train_df)}")
print(f"Val Samples   : {len(val_df)}")
print(f"Test Samples  : {len(test_df)}")

print("\nTrain Label Distribution:")
print(train_df["Label_ID"].value_counts())


train_dataset = BinaryXrayDataset(train_df, train=True)
val_dataset = BinaryXrayDataset(val_df, train=False)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.backends.cudnn.benchmark = True

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = True


model = get_binary_densenet121().to(device)


positive_count = (train_df["Label_ID"] == 1).sum()
negative_count = (train_df["Label_ID"] == 0).sum()

pos_weight_value = negative_count / positive_count

pos_weight = torch.tensor(
    [pos_weight_value],
    dtype=torch.float32
).to(device)

# criterion = torch.nn.BCEWithLogitsLoss(
#     pos_weight=pos_weight
# )

criterion = torch.nn.BCEWithLogitsLoss()

print(f"\nPositive Count : {positive_count}")
print(f"Negative Count : {negative_count}")
print(f"pos_weight     : {pos_weight_value:.4f}")


optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=8e-5,
    weight_decay=5e-4
)


scaler = GradScaler("cuda", enabled=torch.cuda.is_available())


scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


EPOCHS = 40
PATIENCE = 7

best_val_loss = float("inf")
counter = 0

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []


for epoch in range(EPOCHS):

    train_loss, train_acc = train_one_epoch_binary(
        model,
        train_loader,
        criterion,
        optimizer,
        device,
        scaler
    )

    val_loss, val_acc = validate_binary(
        model,
        val_loader,
        criterion,
        device
    )

    scheduler.step(val_loss)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Train Loss     : {train_loss:.4f}")
    print(f"Train Accuracy : {train_acc:.4f}")
    print(f"Val Loss       : {val_loss:.4f}")
    print(f"Val Accuracy   : {val_acc:.4f}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_path = os.path.join(
            BEST_DIR,
            f"best_strict_{DISEASE}_{RUN_ID}.pth"
        )

        torch.save(model.state_dict(), best_path)

        print(f"Best model saved: {best_path}")

        counter = 0

    else:
        counter += 1

    epoch_path = os.path.join(
        EPOCH_DIR,
        f"epoch_{epoch + 1}_{RUN_ID}.pth"
    )

    torch.save(model.state_dict(), epoch_path)

    if counter >= PATIENCE:
        print("\nEarly stopping triggered")
        break


final_path = os.path.join(
    FINAL_DIR,
    f"final_strict_{DISEASE}_{RUN_ID}.pth"
)

torch.save(model.state_dict(), final_path)

print(f"\nFinal model saved: {final_path}")


history = {
    "disease": DISEASE,
    "dataset": "strict_chexpert_binary",
    "train_loss": train_losses,
    "val_loss": val_losses,
    "train_accuracy": train_accuracies,
    "val_accuracy": val_accuracies,
    "learning_rate": 8e-5,
    "batch_size": 16,
    "loss": "BCEWithLogitsLoss",
    "pos_weight": float(pos_weight_value)
}

with open(
    os.path.join(LOG_DIR, f"training_history_{RUN_ID}.json"),
    "w"
) as f:
    json.dump(history, f, indent=4)

print("Training history saved")


plt.figure(figsize=(8, 5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"{DISEASE} Strict Binary Training vs Validation Loss")
plt.legend()
plt.savefig(os.path.join(LOG_DIR, f"loss_curve_{RUN_ID}.png"))
plt.close()


plt.figure(figsize=(8, 5))
plt.plot(train_accuracies, label="Train Accuracy")
plt.plot(val_accuracies, label="Val Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"{DISEASE} Strict Binary Training vs Validation Accuracy")
plt.legend()
plt.savefig(os.path.join(LOG_DIR, f"accuracy_curve_{RUN_ID}.png"))
plt.close()

print("Training graphs saved")

print("\n===================================")
print(f"STRICT BINARY TRAINING COMPLETED: {DISEASE.upper()}")
print("===================================")