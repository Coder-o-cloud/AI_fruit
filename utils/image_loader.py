import cv2


def load_image(path):

    image = cv2.imread(path)

    if image is None:
        raise Exception(f"Image not found at path: {path}")

    return image
