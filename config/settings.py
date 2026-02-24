import os
import torch

# YOLO model — used for object detection (bounding boxes)
# The fruit classifier handles identification
YOLO_MODEL = "yolov8n.pt"

LLAMA_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_TOKENS = 60

# Minimum confidence threshold (0-1) for detections
CONFIDENCE_THRESHOLD = 0.25
