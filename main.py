"""Command line interface.

  python main.py demo                       # generate fake data, train, test, verify
  python main.py generate --out data/synthetic
  python main.py train --data data/synthetic
  python main.py verify --refs a.png b.png --query c.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from signature_fraud.model import train, verify, save_metrics  # noqa: E402
from signature_fraud.synthetic import generate_dataset  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Signature Fraud Detection")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="create synthetic signature dataset")
    g.add_argument("--out", default="data/synthetic")
    g.add_argument("--writers", type=int, default=20)

    t = sub.add_parser("train", help="train and evaluate")
    t.add_argument("--data", default="data/synthetic")
    t.add_argument("--model", default="models/model.joblib")

    v = sub.add_parser("verify", help="check a signature against references")
    v.add_argument("--model", default="models/model.joblib")
    v.add_argument("--refs", nargs="+", required=True)
    v.add_argument("--query", required=True)
    v.add_argument("--threshold", type=float, default=0.5)

    sub.add_parser("demo", help="run the full pipeline end to end")

    a = p.parse_args()

    if a.cmd == "generate":
        generate_dataset(a.out, n_writers=a.writers)
        print(f"Dataset created in {a.out}")
    elif a.cmd == "train":
        m = train(a.data, a.model)
        save_metrics(m)
        print(json.dumps(m, indent=2))
    elif a.cmd == "verify":
        print(json.dumps(verify(a.model, a.refs, a.query, a.threshold), indent=2))
    elif a.cmd == "demo":
        generate_dataset("data/synthetic")
        m = train("data/synthetic", "models/model.joblib")
        save_metrics(m)
        print("== Evaluation on unseen writers ==")
        print(json.dumps(m, indent=2))
        w = Path("data/synthetic/writer_000")
        refs = [str(w / "genuine" / f"{i:02d}.png") for i in range(3)]
        for kind in ("genuine", "forged"):
            r = verify("models/model.joblib", refs, str(w / kind / "09.png"))
            print(f"Query ({kind}) ->", r)


if __name__ == "__main__":
    main()
