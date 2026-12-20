import os
import sys
import subprocess

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

TEST_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "manual_test_samples"
)

for category in os.listdir(TEST_DIR):

    category_path = os.path.join(TEST_DIR, category)

    if not os.path.isdir(category_path):
        continue

    print("\n===================================")
    print(f"TESTING CATEGORY: {category}")
    print("===================================")

    image_files = [
        f for f in os.listdir(category_path)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    for file in image_files:

        image_path = os.path.join(category_path, file)

        print(f"\nRunning pipeline for: {image_path}")

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.pipeline.respiravision_pipeline",
                "--image",
                image_path
            ],
            capture_output=True,
            text=True
        )

        print(result.stdout)

        if result.stderr:
            print(result.stderr)