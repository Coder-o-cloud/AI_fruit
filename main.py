from models.yolo_detector import FruitDetector
from models.llama_describer import LlamaDescriber
from utils.image_loader import load_image
from utils.drawing import draw_boxes
import cv2
import sys


def main():

    detector = FruitDetector()

    describer = LlamaDescriber()

    image_path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"

    try:
        image = load_image(image_path)
    except Exception as e:
        print(f"Error loading image from '{image_path}': {e}")
        return

    detections = detector.detect(image)

    print("\nDetections:")

    for det in detections:

        name = det["name"]

        print("Fruit:", name)

        description = describer.describe(name)

        print("Description:", description)
        print("------------")

    image = draw_boxes(image, detections)

    cv2.imshow("Result", image)

    cv2.waitKey(0)


if __name__ == "__main__":
    main()
