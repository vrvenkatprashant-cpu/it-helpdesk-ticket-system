"""Synthetic signature generator so the project runs without any dataset."""
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import splprep, splev


def _base_signature(rng, n_strokes=3):
    """A 'writer' = a few strokes, each a list of control points."""
    strokes = []
    x_cursor = 0.0
    for _ in range(n_strokes):
        n_pts = int(rng.integers(5, 9))
        xs = x_cursor + np.cumsum(rng.uniform(15, 45, n_pts))
        ys = rng.uniform(20, 100, n_pts)
        strokes.append(np.stack([xs, ys], axis=1))
        x_cursor = xs[-1] - rng.uniform(0, 20)
    return strokes


def _render(strokes, rng, thickness):
    img = np.full((160, 400), 255, dtype=np.uint8)
    for pts in strokes:
        k = min(3, len(pts) - 1)
        tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0, k=k)
        u = np.linspace(0, 1, 200)
        x, y = splev(u, tck)
        curve = np.stack([x, y], axis=1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [curve], False, 0, thickness, cv2.LINE_AA)
    # random affine (writers never sign exactly the same size / slant)
    angle = rng.normal(0, 2.0)
    scale = rng.normal(1.0, 0.05)
    M = cv2.getRotationMatrix2D((200, 80), angle, scale)
    img = cv2.warpAffine(img, M, (400, 160), borderValue=255)
    return img


def make_signature(base, rng, kind):
    """kind: 'genuine' (small natural variation) or 'forged' (larger deviation)."""
    sigma = 1.5 if kind == "genuine" else 7.0
    strokes = [pts + rng.normal(0, sigma, pts.shape) for pts in base]
    return _render(strokes, rng, thickness=int(rng.integers(2, 4)))


def generate_dataset(out_dir, n_writers=20, n_genuine=10, n_forged=10, seed=42):
    """Create data/<writer>/{genuine,forged}/*.png"""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    for w in range(n_writers):
        base = _base_signature(rng, n_strokes=int(rng.integers(2, 5)))
        for kind, n in (("genuine", n_genuine), ("forged", n_forged)):
            folder = out_dir / f"writer_{w:03d}" / kind
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                cv2.imwrite(str(folder / f"{i:02d}.png"),
                            make_signature(base, rng, kind))
    return out_dir
