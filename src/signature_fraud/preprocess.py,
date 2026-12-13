"""Image preprocessing: grayscale -> binarise -> crop -> normalise size."""
import cv2
import numpy as np

CANVAS_W, CANVAS_H = 256, 128


def load_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def preprocess(img):
    """Return a CANVAS_H x CANVAS_W uint8 image, ink = 255, background = 0."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    ys, xs = np.where(binary > 0)
    if len(xs) == 0:  # blank image
        return np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
    cropped = binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = cropped.shape
    scale = min((CANVAS_W - 8) / w, (CANVAS_H - 8) / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
    x0, y0 = (CANVAS_W - new_w) // 2, (CANVAS_H - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def preprocess_file(path):
    return preprocess(load_image(path))
