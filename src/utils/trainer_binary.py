import torch
from torch.amp import autocast


# =========================================================
# TRAIN
# =========================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler
):

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device, non_blocking=True)

        labels = labels.to(device).float().unsqueeze(1)

        optimizer.zero_grad()

        # =================================================
        # MIXED PRECISION
        # =================================================

        with autocast(device_type="cuda"):

            outputs = model(images)

            loss = criterion(outputs, labels)

        # =================================================
        # BACKPROP
        # =================================================

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item()

        # =================================================
        # BINARY PREDICTIONS
        # =================================================

        probs = torch.sigmoid(outputs)

        preds = (probs > 0.5).float()

        correct += (preds == labels).sum().item()

        total += labels.size(0)

    epoch_loss = running_loss / len(loader)

    epoch_acc = correct / total

    return epoch_loss, epoch_acc


# =========================================================
# VALIDATE
# =========================================================

def validate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    running_loss = 0.0

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device, non_blocking=True)

            labels = labels.to(device).float().unsqueeze(1)

            with autocast(device_type="cuda"):

                outputs = model(images)

                loss = criterion(outputs, labels)

            running_loss += loss.item()

            probs = torch.sigmoid(outputs)

            preds = (probs > 0.5).float()

            correct += (preds == labels).sum().item()

            total += labels.size(0)

    epoch_loss = running_loss / len(loader)

    epoch_acc = correct / total

    return epoch_loss, epoch_acc