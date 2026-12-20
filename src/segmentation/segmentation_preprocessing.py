import os
import cv2
import random

from sklearn.model_selection import train_test_split
from tqdm import tqdm


# =========================================================
# CONFIG
# =========================================================

SEED = 42
IMG_SIZE = 256

random.seed(SEED)


# =========================================================
# BASE PATH
# =========================================================

BASE_DIR = (
    r"os.path.dirname(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))"
    r"\RespiraVision"
)


# =========================================================
# RAW DATASET PATH
# =========================================================

RAW_DATASET_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "raw",
    "LungSegmentation",
    "Chest X-ray dataset for lung segmentation"
)

SOURCE_FOLDERS = [
    "Darwin",
    "Montgomery",
    "Shenzhen"
]


# =========================================================
# OUTPUT PATHS
# =========================================================

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "segmentation"
)

TRAIN_IMAGE_DIR = os.path.join(PROCESSED_DIR, "train", "images")
TRAIN_MASK_DIR = os.path.join(PROCESSED_DIR, "train", "masks")

VAL_IMAGE_DIR = os.path.join(PROCESSED_DIR, "val", "images")
VAL_MASK_DIR = os.path.join(PROCESSED_DIR, "val", "masks")

TEST_IMAGE_DIR = os.path.join(PROCESSED_DIR, "test", "images")
TEST_MASK_DIR = os.path.join(PROCESSED_DIR, "test", "masks")


# =========================================================
# CREATE DIRECTORIES
# =========================================================

for directory in [
    TRAIN_IMAGE_DIR,
    TRAIN_MASK_DIR,
    VAL_IMAGE_DIR,
    VAL_MASK_DIR,
    TEST_IMAGE_DIR,
    TEST_MASK_DIR
]:
    os.makedirs(directory, exist_ok=True)


# =========================================================
# COLLECT IMAGE-MASK PAIRS
# =========================================================

pairs = []

for source in SOURCE_FOLDERS:

    image_dir = os.path.join(
        RAW_DATASET_DIR,
        source,
        "img"
    )

    mask_dir = os.path.join(
        RAW_DATASET_DIR,
        source,
        "mask"
    )

    if not os.path.exists(image_dir):
        print(f"❌ Image folder missing: {image_dir}")
        continue

    if not os.path.exists(mask_dir):
        print(f"❌ Mask folder missing: {mask_dir}")
        continue

    image_files = [
        file for file in os.listdir(image_dir)
        if file.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    print(f"\n{source} images found: {len(image_files)}")

    for file_name in image_files:

        image_path = os.path.join(image_dir, file_name)

        mask_path = os.path.join(mask_dir, file_name)

        if not os.path.exists(mask_path):
            print(f"❌ Mask not found for {source}: {file_name}")
            continue

        unique_name = f"{source}_{file_name}"

        pairs.append({
            "image_path": image_path,
            "mask_path": mask_path,
            "file_name": unique_name
        })


print("\n===================================")
print("LUNG SEGMENTATION DATASET")
print("===================================")
print(f"Total image-mask pairs found: {len(pairs)}")


if len(pairs) == 0:
    raise Exception("No valid image-mask pairs found. Check folder names and mask filenames.")


# =========================================================
# TRAIN / VAL / TEST SPLIT
# =========================================================

train_pairs, temp_pairs = train_test_split(
    pairs,
    test_size=0.20,
    random_state=SEED
)

val_pairs, test_pairs = train_test_split(
    temp_pairs,
    test_size=0.50,
    random_state=SEED
)

print(f"\nTrain Samples : {len(train_pairs)}")
print(f"Val Samples   : {len(val_pairs)}")
print(f"Test Samples  : {len(test_pairs)}")


# =========================================================
# PROCESS FUNCTION
# =========================================================

def process_dataset(
    pair_list,
    image_output_dir,
    mask_output_dir,
    split_name
):

    print(f"\nProcessing {split_name} set...")

    for item in tqdm(pair_list):

        image_path = item["image_path"]
        mask_path = item["mask_path"]
        file_name = item["file_name"]

        image = cv2.imread(image_path)

        if image is None:
            print(f"❌ Failed image: {image_path}")
            continue

        mask = cv2.imread(
            mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            print(f"❌ Failed mask: {mask_path}")
            continue

        image = cv2.resize(
            image,
            (IMG_SIZE, IMG_SIZE)
        )

        mask = cv2.resize(
            mask,
            (IMG_SIZE, IMG_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        _, mask = cv2.threshold(
            mask,
            127,
            255,
            cv2.THRESH_BINARY
        )

        image_save_path = os.path.join(
            image_output_dir,
            file_name
        )

        mask_save_path = os.path.join(
            mask_output_dir,
            file_name
        )

        cv2.imwrite(image_save_path, image)
        cv2.imwrite(mask_save_path, mask)


# =========================================================
# PROCESS DATASETS
# =========================================================

process_dataset(
    train_pairs,
    TRAIN_IMAGE_DIR,
    TRAIN_MASK_DIR,
    "train"
)

process_dataset(
    val_pairs,
    VAL_IMAGE_DIR,
    VAL_MASK_DIR,
    "validation"
)

process_dataset(
    test_pairs,
    TEST_IMAGE_DIR,
    TEST_MASK_DIR,
    "test"
)


# =========================================================
# DONE
# =========================================================

print("\n===================================")
print("SEGMENTATION PREPROCESSING COMPLETED")
print("===================================")

print("\nProcessed Dataset Location:")
print(PROCESSED_DIR)