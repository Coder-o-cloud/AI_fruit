import cv2
from models.yolo_detector import FruitDetector
from utils.drawing import draw_boxes


def run_camera():

    detector = FruitDetector()

    cap = cv2.VideoCapture(0)

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        detections = detector.detect(frame)

        frame = draw_boxes(frame, detections)

        cv2.imshow("Fruit Detection", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_camera()