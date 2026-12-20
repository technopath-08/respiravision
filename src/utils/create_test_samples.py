import os
import shutil
import random

SEED = 42
NUM_IMAGES = 5

random.seed(SEED)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "manual_test_samples"
)

SOURCES = {
    "pneumonia_positive": os.path.join(
        BASE_DIR,
        "datasets",
        "processed",
        "binary_pneumonia",
        "test",
        "positive"
    ),

    "pneumonia_negative": os.path.join(
        BASE_DIR,
        "datasets",
        "processed",
        "binary_pneumonia",
        "test",
        "negative"
    ),

    "pneumothorax_positive": os.path.join(
        BASE_DIR,
        "datasets",
        "processed",
        "binary_pneumothorax",
        "test",
        "positive"
    ),

    "pleural_effusion_positive": os.path.join(
        BASE_DIR,
        "datasets",
        "processed",
        "binary_pleural_effusion",
        "test",
        "positive"
    ),

    "covid_positive": os.path.join(
        BASE_DIR,
        "datasets",
        "processed",
        "final_dataset",
        "covid",
        "test",
        "covid"
    ),

    "tb_positive": os.path.join(
        BASE_DIR,
        "datasets",
        "processed",
        "final_dataset",
        "tb",
        "test",
        "unknown"
    )
}


def get_image_files(folder):

    if not os.path.exists(folder):
        print(f"❌ Folder not found: {folder}")
        return []

    files = [
        file for file in os.listdir(folder)
        if file.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    return files


def copy_samples(label, source_folder):

    image_files = get_image_files(source_folder)

    if len(image_files) == 0:
        print(f"⚠️ No images found for: {label}")
        return

    selected_files = random.sample(
        image_files,
        min(NUM_IMAGES, len(image_files))
    )

    destination_folder = os.path.join(
        OUTPUT_DIR,
        label
    )

    os.makedirs(destination_folder, exist_ok=True)

    for file_name in selected_files:

        src_path = os.path.join(
            source_folder,
            file_name
        )

        dst_path = os.path.join(
            destination_folder,
            file_name
        )

        shutil.copy2(src_path, dst_path)

    print(f"✅ {label}: copied {len(selected_files)} images")


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n===================================")
    print("CREATING MANUAL TEST SAMPLE SET")
    print("===================================")

    for label, source_folder in SOURCES.items():

        copy_samples(label, source_folder)

    print("\n✅ Test samples saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()