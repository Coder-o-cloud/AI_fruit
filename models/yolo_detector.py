"""
FruitDetector — Hybrid YOLO + HuggingFace fruit classifier
===========================================================

Strategy:
  1. YOLO detects object regions (bounding boxes) in the image.
  2. Each cropped region is classified by a HuggingFace fruit/vegetable
     classifier (ResNet-50 with 36 classes).
  3. Only regions classified as fruit are returned.

This approach works IMMEDIATELY with no custom training — the classifier
is downloaded automatically from HuggingFace on first run.
"""

from ultralytics import YOLO
from config.settings import YOLO_MODEL, CONFIDENCE_THRESHOLD, DEVICE
from transformers import AutoModelForImageClassification
from PIL import Image
import torchvision.transforms as transforms
import torch
import numpy as np
import os

# ── HuggingFace fruit classifier ─────────────────────────────────────────────
FRUIT_CLASSIFIER_MODEL = "jazzmacedo/fruits-and-vegetables-detector-36"

# These are the 36 classes in the classifier.
# We keep only the FRUIT labels (not vegetables).
FRUIT_LABELS = {
    "apple", "banana", "capsicum", "carrot", "chilli pepper",
    "corn", "cucumber", "eggplant", "garlic", "ginger",
    "grapes", "jalepeno", "kiwi", "lemon", "lettuce",
    "mango", "onion", "orange", "paprika", "pear",
    "peas", "pineapple", "pomegranate", "potato", "raddish",
    "soy beans", "spinach", "sweetcorn", "sweetpotato", "tomato",
    "turnip", "watermelon", "bellpepper", "cabbage", "cauliflower",
    "beetroot",
}

# Subset that are actually fruits (for strict fruit-only mode)
STRICT_FRUIT_ONLY = {
    "apple", "banana", "grapes", "kiwi", "lemon", "mango",
    "orange", "paprika", "pear", "pineapple", "pomegranate",
    "tomato", "watermelon", "capsicum", "chilli pepper",
    "corn", "cucumber", "eggplant",
}

# ── COCO classes that should NEVER be sent to the fruit classifier ────────────
# These are obviously non-food objects. If YOLO detects one of these, we skip it
# completely instead of asking the classifier "is this a fruit?".
COCO_BLOCKLIST = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
}


class FruitClassifier:
    """Classify a cropped image region as a fruit/vegetable using ResNet-50."""

    def __init__(self):
        print(f"   Loading fruit classifier: {FRUIT_CLASSIFIER_MODEL}")
        self.model = AutoModelForImageClassification.from_pretrained(
            FRUIT_CLASSIFIER_MODEL
        )
        self.model.eval()
        self.labels = list(self.model.config.id2label.values())
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        print(f"   Fruit classifier ready — {len(self.labels)} classes")

    def classify(self, pil_image):
        """Return (label, confidence) for a PIL image crop."""
        tensor = self.preprocess(pil_image).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tensor).logits
        probs = torch.softmax(logits, dim=1)
        idx = torch.argmax(probs, dim=1).item()
        return self.labels[idx], float(probs[0, idx])


class FruitDetector:
    """
    Hybrid fruit detector.

    Uses YOLOv8 to locate objects, then a pre-trained fruit classifier
    to identify each crop. Works with 36 fruit/vegetable classes out-of-the-box.
    """

    def __init__(self, fruit_only=True):
        print("Initializing fruit detector ...")
        self.model = YOLO(YOLO_MODEL)
        self.classifier = FruitClassifier()
        self.fruit_only = fruit_only

        # Also maintain a whole-image classification fallback
        self.supported_fruits = sorted(STRICT_FRUIT_ONLY if fruit_only else FRUIT_LABELS)
        print(f"Fruit detector ready — {len(self.supported_fruits)} detectable classes")

    # ──────────────────────────────────────────────────────────────────────────
    def detect(self, image):
        """
        Detect fruits in a BGR numpy image.

        Returns a list of dicts:
            {"name": str, "box": [x1,y1,x2,y2], "confidence": float}
        """
        h, w = image.shape[:2]

        # Convert to RGB PIL for the classifier
        rgb = image[:, :, ::-1]  # BGR → RGB

        # ── Step 1: Try YOLO object detection ────────────────────────────────
        results = self.model(image)
        detections = []

        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < CONFIDENCE_THRESHOLD:
                    continue

                # Get the YOLO class name
                cls_id = int(box.cls[0])
                yolo_name = self.model.names[cls_id].lower()

                # BLOCK non-food objects (people, vehicles, furniture, etc.)
                if yolo_name in COCO_BLOCKLIST:
                    continue

                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

                # Clamp to image bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                # Crop the detected region and classify it
                crop = rgb[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                pil_crop = Image.fromarray(crop)
                label, cls_conf = self.classifier.classify(pil_crop)

                # Skip non-fruit if strict mode
                allowed = STRICT_FRUIT_ONLY if self.fruit_only else FRUIT_LABELS
                if label.lower() not in allowed:
                    continue

                # Use classifier label but YOLO confidence for box quality
                combined_conf = (conf + cls_conf) / 2
                detections.append({
                    "name": label.capitalize(),
                    "box": [x1, y1, x2, y2],
                    "confidence": round(combined_conf * 100, 1),
                })

        # ── Step 2: If YOLO found nothing, classify the whole image ──────────
        if not detections:
            pil_full = Image.fromarray(rgb)
            label, cls_conf = self.classifier.classify(pil_full)

            allowed = STRICT_FRUIT_ONLY if self.fruit_only else FRUIT_LABELS
            if label.lower() in allowed and cls_conf > 0.3:
                # Create a box covering most of the image
                margin_x, margin_y = int(w * 0.05), int(h * 0.05)
                detections.append({
                    "name": label.capitalize(),
                    "box": [margin_x, margin_y, w - margin_x, h - margin_y],
                    "confidence": round(cls_conf * 100, 1),
                })

        return detections