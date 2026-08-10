import cv2
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# DICE SCORE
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

    dice = (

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

    return dice


# =========================================================
# IOU SCORE
# =========================================================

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

    iou = (

        intersection + smooth

    ) / (

        union + smooth
    )

    return iou


# =========================================================
# CREATE OVERLAY
# =========================================================

def create_overlay(
    original_image,
    mask,
    alpha=0.3
):

    overlay = original_image.copy()

    binary_mask = mask > 127

    overlay[binary_mask] = [0, 255, 0]

    blended = cv2.addWeighted(
        original_image,
        1 - alpha,
        overlay,
        alpha,
        0
    )

    return blended


# =========================================================
# APPLY SEGMENTATION MASK
# =========================================================

def apply_mask(
    image,
    mask
):

    binary_mask = mask > 127

    segmented_image = np.zeros_like(image)

    segmented_image[binary_mask] = (
        image[binary_mask]
    )

    return segmented_image


# =========================================================
# NORMALIZE IMAGE
# =========================================================

def normalize_image(image):

    image = image.astype(np.float32)

    image = (
        image - image.min()
    ) / (
        image.max() - image.min() + 1e-8
    )

    return image


# =========================================================
# THRESHOLD MASK
# =========================================================

def threshold_mask(
    mask,
    threshold=0.5
):

    mask = (
        mask > threshold
    ).astype(np.uint8)

    mask = mask * 255

    return mask


# =========================================================
# DISPLAY RESULTS
# =========================================================

def display_segmentation_results(
    original_image,
    mask,
    segmented_image
):

    plt.figure(figsize=(15,5))

    # =====================================================
    # ORIGINAL
    # =====================================================

    plt.subplot(1,3,1)

    plt.imshow(
        cv2.cvtColor(
            original_image,
            cv2.COLOR_BGR2RGB
        )
    )

    plt.title("Original Image")

    plt.axis("off")

    # =====================================================
    # MASK
    # =====================================================

    plt.subplot(1,3,2)

    plt.imshow(
        mask,
        cmap="gray"
    )

    plt.title("Predicted Mask")

    plt.axis("off")

    # =====================================================
    # SEGMENTED IMAGE
    # =====================================================

    plt.subplot(1,3,3)

    plt.imshow(
        cv2.cvtColor(
            segmented_image,
            cv2.COLOR_BGR2RGB
        )
    )

    plt.title("Segmented Lungs")

    plt.axis("off")

    plt.tight_layout()

    plt.show()