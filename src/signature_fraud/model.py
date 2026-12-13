"""Training, evaluation and verification."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

from .dataset import load_writers, build_pairs
from .features import signature_features, pair_features
from .preprocess import preprocess_file


def train(data_dir, model_path="models/model.joblib", test_size=0.25, seed=42, n_refs=3):
    writers = load_writers(data_dir)
    names = sorted(writers)
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    n_test = max(1, int(len(names) * test_size)) if len(names) > 1 else 0
    test_names, train_names = names[:n_test], names[n_test:] or names

    X_tr, y_tr = build_pairs(writers, train_names, n_refs)
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 random_state=seed, n_jobs=-1)
    clf.fit(X_tr, y_tr)

    metrics = {"train_writers": len(train_names), "test_writers": len(test_names)}
    if test_names:
        X_te, y_te = build_pairs(writers, test_names, n_refs)
        if len(set(y_te)) == 2:
            prob = clf.predict_proba(X_te)[:, 1]
            pred = (prob >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
            metrics.update(
                accuracy=round(accuracy_score(y_te, pred), 4),
                roc_auc=round(roc_auc_score(y_te, prob), 4),
                FAR=round(fn / (fn + tp), 4),  # forged signatures wrongly accepted
                FRR=round(fp / (fp + tn), 4),  # genuine rejected
                confusion_matrix={"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
            )

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    metrics["model_path"] = str(model_path)
    return metrics


def verify(model_path, reference_paths, query_path, threshold=0.5):
    """Compare a query signature to one or more genuine references."""
    clf = joblib.load(model_path)
    q = signature_features(preprocess_file(query_path))
    probs = []
    for r in reference_paths:
        rf = signature_features(preprocess_file(r))
        probs.append(clf.predict_proba(pair_features(rf, q).reshape(1, -1))[0, 1])
    score = float(np.mean(probs))
    return {"forgery_probability": round(score, 4),
            "verdict": "FORGED" if score >= threshold else "GENUINE"}


def save_metrics(metrics, path="outputs/metrics.json"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(metrics, indent=2))
