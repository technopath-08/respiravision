import os
import cv2
import argparse
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from src.segmentation.segment_lungs import segment_lungs


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

CHEXPERT_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "raw",
    "CheXpert"
)

TRAIN_CSV = os.path.join(CHEXPERT_DIR, "train.csv")

OUTPUT_BASE = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "strict_chexpert_binary"
)

META_BASE = os.path.join(
    BASE_DIR,
    "datasets",
    "metadata",
    "strict_chexpert_binary"
)

IMG_SIZE = 224
SEED = 42

DISEASE_MAP = {
    "pneumonia": "Pneumonia",
    "pneumothorax": "Pneumothorax",
    "pleural_effusion": "Pleural Effusion"
}


def fix_path(path):
    path = str(path).replace("/", os.sep)

    if path.startswith("CheXpert-v1.0-small"):
        path = path.replace("CheXpert-v1.0-small", "").lstrip(os.sep)

    if path.startswith("CheXpert"):
        path = path.replace("CheXpert", "").lstrip(os.sep)

    return os.path.join(CHEXPERT_DIR, path)


def make_dirs(disease):
    for split in ["train", "val", "test"]:
        for cls in ["positive", "negative"]:
            os.makedirs(
                os.path.join(OUTPUT_BASE, disease, split, cls),
                exist_ok=True
            )

    os.makedirs(
        os.path.join(META_BASE, disease),
        exist_ok=True
    )


def save_masked_image(src_path, save_path):
    try:
        result = segment_lungs(src_path)
        img = result["segmented_image"]
    except Exception:
        img = cv2.imread(src_path)

    if img is None:
        return False

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    cv2.imwrite(save_path, img)

    return True


def process_split(df, disease, split):
    rows = []

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc=f"{disease} {split}"
    ):

        src_path = row["full_path"]
        label = int(row["Label_ID"])
        cls = "positive" if label == 1 else "negative"

        relative_path = os.path.relpath(src_path, CHEXPERT_DIR)

        filename = (
            relative_path
            .replace("\\", "_")
            .replace("/", "_")
        )

        save_path = os.path.join(
            OUTPUT_BASE,
            disease,
            split,
            cls,
            filename
        )

        ok = save_masked_image(src_path, save_path)

        if not ok:
            continue

        rows.append({
            "Path": save_path,
            "Label_ID": label,
            "Class": cls,
            "Disease": disease,
            "Original_Path": src_path
        })

    meta_df = pd.DataFrame(rows)

    meta_path = os.path.join(
        META_BASE,
        disease,
        f"{split}.csv"
    )

    meta_df.to_csv(meta_path, index=False)

    print(f"\nSaved metadata: {meta_path}")
    print(meta_df["Label_ID"].value_counts())

    return meta_df


def create_dataset(disease):
    if disease not in DISEASE_MAP:
        raise ValueError(f"Invalid disease: {disease}")

    make_dirs(disease)

    disease_col = DISEASE_MAP[disease]

    df = pd.read_csv(TRAIN_CSV)

    df["full_path"] = df["Path"].apply(fix_path)

    df = df[df["full_path"].apply(os.path.exists)].reset_index(drop=True)

    # FINAL LOGIC:
    # Positive = target disease == 1
    # Negative = target disease == 0 OR target disease is NaN
    # Ignore only uncertain labels: -1
    df = df[df[disease_col] != -1].copy()

    positive_df = df[df[disease_col] == 1].copy()

    positive_df = positive_df.sample(
        n=min(30000, len(positive_df)),
        random_state=SEED
    )

    negative_df = df[
        (df[disease_col] == 0) |
        (df[disease_col].isna())
    ].copy()

    negative_df = negative_df.sample(
        n=min(len(positive_df) * 3, len(negative_df)),
        random_state=SEED
    )

    positive_df["Label_ID"] = 1
    negative_df["Label_ID"] = 0

    final_df = pd.concat(
        [positive_df, negative_df],
        ignore_index=True
    ).sample(frac=1, random_state=SEED).reset_index(drop=True)

    print("\n===================================")
    print(f"FINAL CHEXPERT BINARY DATASET: {disease.upper()}")
    print("===================================")

    print("Positive target samples:", len(positive_df))
    print("Negative non-target samples:", len(negative_df))
    print("\nFinal distribution:")
    print(final_df["Label_ID"].value_counts())

    train_df, temp_df = train_test_split(
        final_df,
        test_size=0.20,
        stratify=final_df["Label_ID"],
        random_state=SEED
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["Label_ID"],
        random_state=SEED
    )

    process_split(train_df, disease, "train")
    process_split(val_df, disease, "val")
    process_split(test_df, disease, "test")

    print("\n===================================")
    print(f"COMPLETED: {disease.upper()}")
    print("===================================")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--disease",
        type=str,
        required=True,
        choices=["pneumonia", "pneumothorax", "pleural_effusion"]
    )

    args = parser.parse_args()

    create_dataset(
        disease=args.disease
    )