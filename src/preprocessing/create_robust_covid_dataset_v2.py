import os
import glob
import cv2
import torch
import random
import pandas as pd
import numpy as np

from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torchvision import transforms

from src.segmentation.unet import UNet


SEED = 42
random.seed(SEED)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

IMG_SIZE = 256

MAX_POSITIVE = 3500
MAX_PER_NEGATIVE_SOURCE = 1200

OUTPUT_DATASET_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "robust_covid_v2"
)

OUTPUT_META_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "metadata",
    "robust_covid_v2"
)

SEG_MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "segmentation",
    "best"
)

os.makedirs(OUTPUT_DATASET_DIR, exist_ok=True)
os.makedirs(OUTPUT_META_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


SOURCE_DIRS = {
    "covid_positive": {
        "path": os.path.join(
            BASE_DIR,
            "datasets",
            "processed",
            "final_dataset",
            "covid",
            "train",
            "covid"
        ),
        "label": 1,
        "class": "covid"
    },

    "covid_normal": {
        "path": os.path.join(
            BASE_DIR,
            "datasets",
            "processed",
            "final_dataset",
            "covid",
            "train",
            "normal"
        ),
        "label": 0,
        "class": "non_covid"
    },

    "pneumonia": {
        "path": os.path.join(
            BASE_DIR,
            "datasets",
            "processed",
            "binary_pneumonia",
            "train",
            "positive"
        ),
        "label": 0,
        "class": "non_covid"
    },

    "pneumothorax": {
        "path": os.path.join(
            BASE_DIR,
            "datasets",
            "processed",
            "binary_pneumothorax",
            "train",
            "positive"
        ),
        "label": 0,
        "class": "non_covid"
    },

    "pleural_effusion": {
        "path": os.path.join(
            BASE_DIR,
            "datasets",
            "processed",
            "binary_pleural_effusion",
            "train",
            "positive"
        ),
        "label": 0,
        "class": "non_covid"
    },


    "tb": {
        "path": os.path.join(
            BASE_DIR,
            "datasets",
            "processed",
            "final_dataset",
            "tb",
            "train",
            "tb"
        ),
        "label": 0,
        "class": "non_covid"
    }
}


def get_images(folder):

    images = []

    for ext in ["*.png", "*.jpg", "*.jpeg"]:
        images.extend(glob.glob(os.path.join(folder, ext)))

    return images


def load_segmentation_model():

    model = UNet()

    model_files = glob.glob(
        os.path.join(SEG_MODEL_DIR, "*.pth")
    )

    if not model_files:
        raise FileNotFoundError("No segmentation model found")

    latest_model = max(model_files, key=os.path.getmtime)

    print("Loading segmentation model:")
    print(latest_model)

    model.load_state_dict(
        torch.load(
            latest_model,
            map_location=device
        )
    )

    model = model.to(device)
    model.eval()

    return model


def create_lung_mask(model, image):

    h, w = image.shape[:2]

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    resized = cv2.resize(
        image_rgb,
        (IMG_SIZE, IMG_SIZE)
    )

    input_tensor = transform(resized).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output)
        mask = prob.squeeze().cpu().numpy()

    mask = (mask > 0.5).astype(np.uint8) * 255

    mask = cv2.resize(
        mask,
        (w, h),
        interpolation=cv2.INTER_NEAREST
    )

    return mask


def mask_and_save(model, record, split):

    src_path = record["source_path"]

    image = cv2.imread(src_path)

    if image is None:
        return None

    mask = create_lung_mask(model, image)

    masked = cv2.bitwise_and(
        image,
        image,
        mask=mask
    )

    save_dir = os.path.join(
        OUTPUT_DATASET_DIR,
        split,
        record["Class"]
    )

    os.makedirs(save_dir, exist_ok=True)

    filename = os.path.basename(src_path)

    save_name = f"{record['Source']}_{filename}"

    save_path = os.path.join(save_dir, save_name)

    cv2.imwrite(save_path, masked)

    return save_path


def main():

    print("\n===================================")
    print("CREATING ROBUST COVID V2 DATASET")
    print("ALL CLASSES WILL BE LUNG-MASKED")
    print("===================================")

    model = load_segmentation_model()

    records = []

    for source_name, info in SOURCE_DIRS.items():

        folder = info["path"]

        if not os.path.exists(folder):
            print(f"❌ Missing folder: {folder}")
            continue

        images = get_images(folder)

        if source_name == "covid_positive":
            images = random.sample(
                images,
                min(MAX_POSITIVE, len(images))
            )
        else:
            images = random.sample(
                images,
                min(MAX_PER_NEGATIVE_SOURCE, len(images))
            )

        print(f"{source_name}: {len(images)} images selected")

        for img_path in images:
            records.append({
                "source_path": img_path,
                "Label": info["label"],
                "Class": info["class"],
                "Source": source_name
            })

    random.shuffle(records)

    print("\nTotal selected:")
    print(len(records))

    print("\nLabel distribution:")
    print(pd.DataFrame(records)["Label"].value_counts())

    train_records, temp_records = train_test_split(
        records,
        test_size=0.20,
        random_state=SEED,
        stratify=[r["Label"] for r in records]
    )

    val_records, test_records = train_test_split(
        temp_records,
        test_size=0.50,
        random_state=SEED,
        stratify=[r["Label"] for r in temp_records]
    )

    split_map = {
        "train": train_records,
        "val": val_records,
        "test": test_records
    }

    for split, split_records in split_map.items():

        final_records = []

        print(f"\nProcessing {split}...")

        for record in tqdm(split_records):

            save_path = mask_and_save(
                model,
                record,
                split
            )

            if save_path is None:
                continue

            final_records.append({
                "Path": save_path,
                "Label": record["Label"],
                "Class": record["Class"],
                "Source": record["Source"]
            })

        df = pd.DataFrame(final_records)

        csv_path = os.path.join(
            OUTPUT_META_DIR,
            f"{split}.csv"
        )

        df.to_csv(csv_path, index=False)

        print(f"✅ Saved metadata: {csv_path}")
        print(df["Label"].value_counts())

    print("\n===================================")
    print("ROBUST COVID V2 DATASET CREATED")
    print("===================================")

    print("\nDataset:")
    print(OUTPUT_DATASET_DIR)

    print("\nMetadata:")
    print(OUTPUT_META_DIR)


if __name__ == "__main__":
    main()