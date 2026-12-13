"""Feature extraction for a single signature and for signature pairs."""
import cv2
import numpy as np
from skimage.feature import hog


def signature_features(img):
    """img: preprocessed image (ink=255). Returns 1-D float vector."""
    hog_vec = hog(img, orientations=9, pixels_per_cell=(16, 16),
                  cells_per_block=(2, 2), feature_vector=True)

    binary = (img > 0).astype(np.float32)
    h, w = binary.shape
    ink = binary.sum()

    # grid ink density (4 rows x 8 cols)
    grid = binary.reshape(4, h // 4, 8, w // 8).mean(axis=(1, 3)).ravel()

    ys, xs = np.nonzero(binary)
    if len(xs):
        cx, cy = xs.mean() / w, ys.mean() / h
        bw = (xs.max() - xs.min() + 1) / w
        bh = (ys.max() - ys.min() + 1) / h
    else:
        cx = cy = bw = bh = 0.0

    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    n_contours = len(contours)

    hu = cv2.HuMoments(cv2.moments(img, binaryImage=True)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)  # compress dynamic range

    geom = np.array([ink / (h * w), cx, cy, bw, bh, bw / (bh + 1e-6), n_contours])
    return np.concatenate([hog_vec, grid, geom, hu]).astype(np.float32)


def pair_features(f_ref, f_query):
    """Compare two signature feature vectors -> pair feature vector."""
    diff = np.abs(f_ref - f_query)
    cos = float(np.dot(f_ref, f_query) /
                (np.linalg.norm(f_ref) * np.linalg.norm(f_query) + 1e-9))
    dist = float(np.linalg.norm(f_ref - f_query))
    return np.concatenate([diff, [cos, dist]]).astype(np.float32)
