from flask import Flask, render_template, request, jsonify
from models.yolo_detector import FruitDetector
from models.llama_describer import LlamaDescriber
from utils.drawing import draw_boxes
import cv2
import numpy as np
import base64
import os

app = Flask(__name__)

# Initialize models once at startup
print("Initializing models...")
detector = FruitDetector()
describer = LlamaDescriber()
print("Models ready!")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        # Read the uploaded image
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({"error": "Invalid image file"}), 400

        # Run YOLO detection
        detections = detector.detect(image)

        # Get descriptions for each detected fruit
        results = []
        for det in detections:
            name = det["name"]
            description = describer.describe(name)
            results.append({
                "name": name,
                "box": det["box"],
                "confidence": det.get("confidence", 0),
                "description": description
            })

        # Draw bounding boxes on the image
        annotated = draw_boxes(image.copy(), detections)

        # Encode annotated image to base64
        _, buffer = cv2.imencode(".jpg", annotated)
        img_base64 = base64.b64encode(buffer).decode("utf-8")

        return jsonify({
            "detections": results,
            "annotated_image": img_base64,
            "count": len(results)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
