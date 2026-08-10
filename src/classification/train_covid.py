import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.datasets.covid_dataset import CovidDataset
from src.models.densenet import get_densenet121
from src.utils.trainer_binary import train_one_epoch, validate


# ---------------- PATH ----------------

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

METADATA_DIR = (
    r"D:\MCA\4th Sem\Final Year Project\RespiraVision"
    r"\datasets\metadata\robust_covid_v2"
)

BASE_MODEL_DIR = r"D:\MCA\4th Sem\Final Year Project\RespiraVision\models"

BEST_DIR = os.path.join(BASE_MODEL_DIR, "checkpoints", "robust_covid_v2", "best")
EPOCH_DIR = os.path.join(BASE_MODEL_DIR, "checkpoints", "robust_covid_v2", "epochs")
FINAL_DIR = os.path.join(BASE_MODEL_DIR, "checkpoints", "robust_covid_v2", "final")

LOG_DIR = os.path.join(BASE_MODEL_DIR, "training_logs", "robust_covid_v2")

os.makedirs(BEST_DIR, exist_ok=True)
os.makedirs(EPOCH_DIR, exist_ok=True)
os.makedirs(FINAL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ---------------- LOAD CSV SPLITS ----------------

train_df = pd.read_csv(
    os.path.join(METADATA_DIR, "train.csv")
)

val_df = pd.read_csv(
    os.path.join(METADATA_DIR, "val.csv")
)

test_df = pd.read_csv(
    os.path.join(METADATA_DIR, "test.csv")
)

print("\nDataset Loaded Successfully")
print(f"Train Samples : {len(train_df)}")
print(f"Val Samples   : {len(val_df)}")
print(f"Test Samples  : {len(test_df)}")

# ---------------- DATASET ----------------
train_dataset = CovidDataset(train_df, train=True)

val_dataset = CovidDataset(val_df, train=False)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

# ---------------- MODEL ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

torch.cuda.empty_cache()
torch.backends.cuda.matmul.allow_tf32 = True

model = get_densenet121().to(device)

criterion = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4,
    weight_decay=1e-4
)

from torch.amp import GradScaler

scaler = GradScaler("cuda")

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=2
)

# ---------------- TRAIN ----------------
EPOCHS = 50

best_val_loss = float("inf")

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

patience = 7
counter = 0

for epoch in range(EPOCHS):

    train_loss, train_acc = train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    scaler
    )

    val_loss, val_acc = validate(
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

    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_acc:.4f}")

    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Accuracy: {val_acc:.4f}")


    torch.cuda.empty_cache()


    torch.cuda.empty_cache()

    # ---------------- SAVE BEST MODEL ----------------
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            os.path.join(
                BEST_DIR,
                f"best_covid_model_{RUN_ID}.pth"
            )
        )

        print("✅ Best model saved")

        counter = 0

    else:
        counter += 1

    # ---------------- SAVE EPOCH CHECKPOINT ----------------
    torch.save(
        model.state_dict(),
        os.path.join(
            EPOCH_DIR,
            f"epoch_{epoch+1}_{RUN_ID}.pth"
        )
    )

    # ---------------- EARLY STOPPING ----------------
    if counter >= patience:
        print("\n⛔ Early stopping triggered")
        break

# ---------------- SAVE FINAL MODEL ----------------
torch.save(
    model.state_dict(),
    os.path.join(
        FINAL_DIR,
        f"final_covid_model_{RUN_ID}.pth"
    )
)

print("\n✅ Final model saved")

import json

history = {
    "train_loss": train_losses,
    "val_loss": val_losses,
    "train_accuracy": train_accuracies,
    "val_accuracy": val_accuracies
}

with open(
    os.path.join(LOG_DIR, f"training_history_{RUN_ID}.json"),
    "w"
) as f:
    json.dump(history, f, indent=4)

print("✅ Training history saved")  

# ---------------- LOSS GRAPH ----------------
plt.figure(figsize=(8,5))

plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")

plt.legend()

plt.savefig(
    os.path.join(
        LOG_DIR,
        f"loss_curve_{RUN_ID}.png"
    )
)

plt.close()


# ---------------- ACCURACY GRAPH ----------------
plt.figure(figsize=(8,5))

plt.plot(train_accuracies, label="Train Accuracy")
plt.plot(val_accuracies, label="Val Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")

plt.legend()

plt.savefig(
    os.path.join(
        LOG_DIR,
        f"accuracy_curve_{RUN_ID}.png"
    )
)

plt.close()