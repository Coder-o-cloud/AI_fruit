"""
Fruit Model Training Script
============================
Fine-tunes YOLOv8n on the Fruits Detection dataset (8479 images, 6 classes).

Classes: Apple, Banana, Grapes, Orange, Pineapple, Watermelon

The dataset is downloaded automatically from GitHub (no API key needed).

Usage:
    python train_fruit_model.py
"""

import os
import sys
import shutil
import subprocess
from pathlib import Path

# ─── Configuration ──────────────────────────────────────────────────────────────
DATASET_REPO  = "https://github.com/lightly-ai/dataset_fruits_detection.git"
DATASET_DIR   = "dataset_fruits_detection"
MODEL_BASE    = "yolov8n.pt"          # pre-trained COCO base model
EPOCHS        = 50                     # training epochs
IMG_SIZE      = 640                    # training image size
BATCH_SIZE    = 16                     # reduce to 8 if you run out of memory
OUTPUT_NAME   = "fruit_model"          # training run name
FINAL_MODEL   = "fruit_model_best.pt" # saved to project root


def download_dataset():
    """Clone the fruit dataset from GitHub."""
    if os.path.isdir(DATASET_DIR) and os.listdir(DATASET_DIR):
        print(f"   Dataset folder '{DATASET_DIR}' already exists — skipping download.")
        return True

    print(f"   Cloning {DATASET_REPO} ...")
    print("   (This may take a few minutes — ~8500 images, ~640 MB)")
    result = subprocess.run(
        ["git", "clone", "--depth", "1", DATASET_REPO, DATASET_DIR],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"   git clone failed: {result.stderr}")
        return False
    return True


def create_data_yaml():
    """Create / verify the data.yaml config file for YOLOv8 training."""
    ds = Path(DATASET_DIR)

    # Auto-detect the structure
    train_img = ds / "train" / "images"
    val_img   = ds / "valid" / "images"

    if not train_img.exists():
        train_img = ds / "images" / "train"
    if not val_img.exists():
        val_img = ds / "images" / "val"
        if not val_img.exists():
            val_img = ds / "images" / "valid"

    # Check for existing data.yaml
    existing = ds / "data.yaml"
    if existing.exists():
        print(f"   Using existing data.yaml at {existing}")
        # Fix absolute paths in data.yaml — make them relative
        content = existing.read_text()
        if str(ds.absolute()) not in content and "../" not in content:
            # Paths might be relative already — good
            pass
        return str(existing)

    # Create our own
    class_names = ["Apple", "Banana", "Grapes", "Orange", "Pineapple", "Watermelon"]
    yaml_content = f"""# Fruit Detection Dataset
path: {ds.absolute()}
train: train/images
val: valid/images

nc: {len(class_names)}
names: {class_names}
"""
    yaml_path = ds / "data.yaml"
    yaml_path.write_text(yaml_content)
    print(f"   Created {yaml_path}")
    return str(yaml_path)


def main():
    from ultralytics import YOLO

    print("\n" + "=" * 60)
    print("  🍎 FRUIT DETECTION MODEL TRAINER")
    print("  Fine-tune YOLOv8 on 8479 fruit images (6 classes)")
    print("=" * 60)

    # 1) Download dataset
    print("\n📦 Step 1: Downloading dataset ...")
    if not download_dataset():
        print("❌ Dataset download failed. Make sure 'git' is installed.")
        sys.exit(1)

    # 2) Prepare data.yaml
    print("\n📋 Step 2: Preparing dataset config ...")
    data_yaml = create_data_yaml()

    # Show data.yaml contents
    print(f"\n   --- data.yaml ---")
    with open(data_yaml) as f:
        print(f.read())
    print(f"   --- end ---\n")

    # 3) Train
    print(f"🚀 Step 3: Training YOLOv8 for {EPOCHS} epochs ...")
    print(f"   Base model : {MODEL_BASE}")
    print(f"   Image size : {IMG_SIZE}")
    print(f"   Batch size : {BATCH_SIZE}")
    print()

    model = YOLO(MODEL_BASE)
    model.train(
        data=data_yaml,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        name=OUTPUT_NAME,
        patience=10,           # early stopping
        save=True,
        plots=True,
        verbose=True,
    )

    # 4) Save best model to project root
    best_pt = Path("runs") / "detect" / OUTPUT_NAME / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = best_pt.parent / "last.pt"

    if best_pt.exists():
        dest = Path(FINAL_MODEL)
        shutil.copy2(best_pt, dest)
        print(f"\n✅ Model saved → {dest.absolute()}")
    else:
        print("\n❌ Could not locate trained weights!")
        sys.exit(1)

    # 5) Validate
    print("\n🔍 Validating model ...")
    trained = YOLO(str(dest))
    names = list(trained.names.values())
    print(f"   Classes ({len(names)}): {names}")
    print(f"\n🎉 Training complete!")
    print(f"   Your model can now detect: {', '.join(names)}")
    print(f"\n   Start the app:  python app.py")
    print()


if __name__ == "__main__":
    main()
