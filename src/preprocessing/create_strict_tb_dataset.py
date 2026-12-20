import os
import cv2
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from src.segmentation.segment_lungs import segment_lungs


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

TB_RAW_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "raw",
    "TBX11K",
    "tbx11k-simplified"
)

TB_IMAGE_DIR = os.path.join(TB_RAW_DIR, "images")
TB_CSV = os.path.join(TB_RAW_DIR, "data.csv")

STRICT_CHEXPERT_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "strict_chexpert_binary"
)

OUTPUT_BASE = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "strict_tb"
)

META_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "metadata",
    "strict_tb"
)

IMG_SIZE = 224
SEED = 42


def make_dirs():
    for split in ["train", "val", "test"]:
        for cls in ["positive", "negative"]:
            os.makedirs(
                os.path.join(OUTPUT_BASE, split, cls),
                exist_ok=True
            )

    os.makedirs(META_DIR, exist_ok=True)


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


def collect_tb_data():
    df = pd.read_csv(TB_CSV)

    rows = []

    for _, row in df.iterrows():

        filename = row["fname"]
        label = row["target"]

        img_path = os.path.join(TB_IMAGE_DIR, filename)

        if not os.path.exists(img_path):
            continue

        if label == "tb":
            rows.append({
                "Original_Path": img_path,
                "Label_ID": 1,
                "Class": "positive",
                "Source": "TBX11K_TB"
            })

        elif label == "no_tb":
            rows.append({
                "Original_Path": img_path,
                "Label_ID": 0,
                "Class": "negative",
                "Source": "TBX11K_Normal"
            })

    return pd.DataFrame(rows)


def collect_chexpert_negative_data(max_per_disease=4000):
    rows = []

    disease_folders = [
        "pneumonia",
        "pneumothorax",
        "pleural_effusion"
    ]

    for disease in disease_folders:

        disease_positive_dir = os.path.join(
            STRICT_CHEXPERT_DIR,
            disease,
            "train",
            "positive"
        )

        if not os.path.exists(disease_positive_dir):
            print(f"Missing folder: {disease_positive_dir}")
            continue

        image_files = [
            os.path.join(disease_positive_dir, f)
            for f in os.listdir(disease_positive_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        if len(image_files) > max_per_disease:
            image_files = pd.Series(image_files).sample(
                n=max_per_disease,
                random_state=SEED
            ).tolist()

        for img_path in image_files:
            rows.append({
                "Original_Path": img_path,
                "Label_ID": 0,
                "Class": "negative",
                "Source": f"CheXpert_{disease}"
            })

    return pd.DataFrame(rows)


def process_split(df, split_name):
    processed_rows = []

    for index, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc=f"Processing {split_name}"
    ):

        src_path = row["Original_Path"]
        label = int(row["Label_ID"])
        cls = row["Class"]
        source = row["Source"]

        filename = (
            f"{source}_{index}_"
            + os.path.basename(src_path)
        )

        filename = filename.replace(" ", "_").replace("\\", "_").replace("/", "_")

        save_path = os.path.join(
            OUTPUT_BASE,
            split_name,
            cls,
            filename
        )

        ok = save_masked_image(src_path, save_path)

        if not ok:
            continue

        processed_rows.append({
            "Path": save_path,
            "Label_ID": label,
            "Class": cls,
            "Source": source,
            "Original_Path": src_path
        })

    meta_df = pd.DataFrame(processed_rows)

    meta_path = os.path.join(
        META_DIR,
        f"{split_name}.csv"
    )

    meta_df.to_csv(meta_path, index=False)

    print(f"\nSaved: {meta_path}")
    print(meta_df["Label_ID"].value_counts())

    return meta_df


def main():
    make_dirs()

    tb_df = collect_tb_data()
    chexpert_neg_df = collect_chexpert_negative_data(max_per_disease=1500)
    print("\nTBX11K distribution:")
    print(tb_df["Label_ID"].value_counts())
    print(tb_df["Source"].value_counts())

    print("\nCheXpert hard negatives:")
    print(chexpert_neg_df["Source"].value_counts())

    final_df = pd.concat(
        [tb_df, chexpert_neg_df],
        ignore_index=True
    )

    positive_df = final_df[final_df["Label_ID"] == 1].copy()
    negative_df = final_df[final_df["Label_ID"] == 0].copy()

    negative_df = negative_df.sample(
        n=min(len(positive_df) * 3, len(negative_df)),
        random_state=SEED
    )

    final_df = pd.concat(
        [positive_df, negative_df],
        ignore_index=True
    ).sample(frac=1, random_state=SEED).reset_index(drop=True)

    print("\n===================================")
    print("STRICT TB DATASET")
    print("===================================")
    print("Positive TB samples:", len(positive_df))
    print("Negative non-TB samples:", len(negative_df))
    print("\nFinal distribution:")
    print(final_df["Label_ID"].value_counts())
    print("\nSource distribution:")
    print(final_df["Source"].value_counts())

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

    process_split(train_df, "train")
    process_split(val_df, "val")
    process_split(test_df, "test")

    print("\n===================================")
    print("STRICT TB PREPROCESSING COMPLETED")
    print("===================================")


if __name__ == "__main__":
    main()