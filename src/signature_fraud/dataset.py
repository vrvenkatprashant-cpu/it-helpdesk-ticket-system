"""Load a dataset laid out as  <root>/<writer>/genuine/*  and  <root>/<writer>/forged/*"""
from pathlib import Path

import numpy as np

from .features import signature_features, pair_features
from .preprocess import preprocess_file

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _images(folder):
    return sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in IMG_EXT)


def load_writers(root):
    """Return {writer: {'genuine': [feat...], 'forged': [feat...]}}"""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    writers = {}
    for wdir in sorted(p for p in root.iterdir() if p.is_dir()):
        gen = [signature_features(preprocess_file(p)) for p in _images(wdir / "genuine")]
        forg = [signature_features(preprocess_file(p)) for p in _images(wdir / "forged")]
        if len(gen) >= 2:
            writers[wdir.name] = {"genuine": gen, "forged": forg}
    if not writers:
        raise ValueError(f"No valid writers found in {root} (need >=2 genuine images each).")
    return writers


def build_pairs(writers, names, n_refs=3):
    """label 0 = genuine query, 1 = forged query (paired with genuine references)."""
    X, y = [], []
    for name in names:
        gen, forg = writers[name]["genuine"], writers[name]["forged"]
        k = min(n_refs, len(gen) - 1)
        refs, queries_gen = gen[:k], gen[k:]
        for ref in refs:
            for q in queries_gen:
                X.append(pair_features(ref, q)); y.append(0)
            for q in forg:
                X.append(pair_features(ref, q)); y.append(1)
    return np.array(X), np.array(y)
