import cv2


def draw_boxes(image, detections):

    for det in detections:

        x1, y1, x2, y2 = det["box"]
        name = det["name"]

        cv2.rectangle(image, (x1, y1), (x2, y2), (0,255,0), 2)

        cv2.putText(
            image,
            name,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0,255,0),
            2
        )

    return image