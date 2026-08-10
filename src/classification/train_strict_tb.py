import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.datasets.tb_dataset import TBDataset
from src.models.densenet import get_densenet121
from src.utils.trainer_binary import train_one_epoch, validate


# ---------------- RUN INFO ----------------
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------- PATHS ----------------
BASE_DIR = r"D:\MCA\4th Sem\Final Year Project\RespiraVision"

DATASET_DIR = os.path.join(
    BASE_DIR,
    "datasets/raw/TBX11K/tbx11k-simplified"
)

IMAGE_DIR = os.path.join(DATASET_DIR, "images")

CSV_PATH = os.path.join(DATASET_DIR, "data.csv")

META_DIR = os.path.join(BASE_DIR, "datasets/metadata")

BASE_MODEL_DIR = r"D:\MCA\4th Sem\Final Year Project\RespiraVision\models"

BEST_DIR = os.path.join(BASE_MODEL_DIR, "checkpoints", "strict_tb", "best")
EPOCH_DIR = os.path.join(BASE_MODEL_DIR, "checkpoints", "strict_tb", "epochs")
FINAL_DIR = os.path.join(BASE_MODEL_DIR, "checkpoints", "strict_tb", "final")
LOG_DIR = os.path.join(BASE_MODEL_DIR, "training_logs", "strict_tb")

os.makedirs(BEST_DIR, exist_ok=True)
os.makedirs(EPOCH_DIR, exist_ok=True)
os.makedirs(FINAL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(META_DIR, exist_ok=True)


# ---------------- LOAD METADATA ----------------

META_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "metadata",
    "strict_tb"
)

train_df = pd.read_csv(
    os.path.join(META_DIR, "train.csv")
)

val_df = pd.read_csv(
    os.path.join(META_DIR, "val.csv")
)

print("\nTrain Samples:", len(train_df))
print("Validation Samples:", len(val_df))

print("\nTrain Distribution:")
print(train_df["Label_ID"].value_counts())

print("\nValidation Distribution:")
print(val_df["Label_ID"].value_counts())


# ---------------- DATASET ----------------
train_dataset = TBDataset(
    train_df,
    train=True
)

val_dataset = TBDataset(
    val_df,
    train=False
)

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


# ---------------- DEVICE ----------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.backends.cudnn.benchmark = True


# ---------------- MODEL ----------------
model = get_densenet121().to(device)

positive_count = (train_df["Label_ID"] == 1).sum()
negative_count = (train_df["Label_ID"] == 0).sum()

pos_weight_value = negative_count / positive_count

pos_weight = torch.tensor(
    [pos_weight_value],
    dtype=torch.float32
).to(device)

criterion = torch.nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

print(f"\nPositive Count : {positive_count}")
print(f"Negative Count : {negative_count}")
print(f"pos_weight     : {pos_weight_value:.4f}")

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=8e-5,
    weight_decay=5e-4
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=2
)

from torch.amp import GradScaler

scaler = GradScaler(
    "cuda",
    enabled=torch.cuda.is_available()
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

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------- SAVE BEST MODEL ----------------
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            os.path.join(
                BEST_DIR,
                f"best_strict_tb_model_{RUN_ID}.pth"
            )
        )

        print("Best TB model saved")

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
        print("\nEarly stopping triggered")
        break


# ---------------- SAVE FINAL MODEL ----------------
torch.save(
    model.state_dict(),
    os.path.join(
        FINAL_DIR,
        f"final_strict_tb_model_{RUN_ID}.pth"
))

print("\nFinal TB model saved")


# ---------------- LOSS GRAPH ----------------
plt.figure(figsize=(8,5))

plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("TB Training vs Validation Loss")

plt.legend()

plt.savefig(
    os.path.join(
        LOG_DIR,
        f"tb_loss_curve_{RUN_ID}.png"
    )
)

plt.close()


# ---------------- ACCURACY GRAPH ----------------
plt.figure(figsize=(8,5))

plt.plot(train_accuracies, label="Train Accuracy")
plt.plot(val_accuracies, label="Val Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("TB Training vs Validation Accuracy")

plt.legend()

plt.savefig(
    os.path.join(
        LOG_DIR,
        f"tb_accuracy_curve_{RUN_ID}.png"
    )
)

plt.close()

print("Training graphs saved")