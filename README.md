# Signature Fraud Detection

Detects whether a signature is **genuine** or **forged** by comparing it with
one or more known genuine reference signatures.

**Pipeline:** image → grayscale/Otsu binarise → crop & resize → features
(HOG, grid ink density, geometry, Hu moments) → pair features
(|ref − query|, cosine, distance) → Random Forest → forgery probability.

## Setup

```bash
git clone https://github.com/<venkatprashant-cpu>/signature-fraud-detection.git
cd signature-fraud-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py demo
```

This generates synthetic signatures, trains, evaluates on unseen writers and
verifies two sample signatures. No dataset needed.

## Use your own data

Arrange images like this (each writer needs at least 4 genuine images):

```
data/my_dataset/
  writer_01/genuine/*.png
  writer_01/forged/*.png
  writer_02/genuine/*.png
  ...
```

Public datasets such as CEDAR, GPDS or BHSig260 can be reorganised into this layout.

```bash
python main.py train --data data/my_dataset
python main.py verify --refs ref1.png ref2.png ref3.png --query test.png
```

Output: `{"forgery_probability": 0.92, "verdict": "FORGED"}`

## Tests

```bash
python -m pytest -q
```

## Metrics

`FAR` = forged signatures wrongly accepted. `FRR` = genuine signatures wrongly rejected.
Results are saved to `outputs/metrics.json`.

## Notes

The demo uses synthetic data, so its scores are not representative of real-world
accuracy. Train on a real dataset before any real use.

## License

MIT
