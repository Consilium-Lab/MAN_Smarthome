#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import joblib
import numpy as np

from feature_extractor import FEATURE_NAMES

ROOT = Path(__file__).resolve().parent


def load_dataset(path):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required = list(FEATURE_NAMES) + ["label"]
        missing = [name for name in required if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        rows = list(reader)

    if not rows:
        raise ValueError("Empty dataset")

    X = np.array([
        [float(row[name]) for name in FEATURE_NAMES]
        for row in rows
    ])

    y = np.array([int(row["label"]) for row in rows])

    if not np.isfinite(X).all():
        raise ValueError("Invalid feature values")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be 0 or 1")

    scenarios = [
        row.get("scenario", "all")
        for row in rows
    ]

    return X, y, scenarios


def evaluate(model, X, y):
    predictions = model.predict(X)
    correct = int(np.sum(predictions == y))
    return correct, len(y), predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="consilium/data/synthetic_v03.csv"
    )
    parser.add_argument(
        "--candidate",
        default="models/consilium_v03_gemini_candidate.joblib"
    )
    args = parser.parse_args()

    dataset = ROOT / args.dataset
    original_path = ROOT / "models/consilium_v03.joblib"
    candidate_path = ROOT / args.candidate

    X, y, scenarios = load_dataset(dataset)

    original = joblib.load(original_path)
    candidate = joblib.load(candidate_path)

    old_correct, total, old_pred = evaluate(original, X, y)
    new_correct, _, new_pred = evaluate(candidate, X, y)

    print("=== MLP MODEL EVALUATION ===")
    print("Dataset:", dataset)
    print("Examples:", total)
    print()
    print(f"Original accuracy:  {old_correct / total:.2%}")
    print(f"Candidate accuracy: {new_correct / total:.2%}")
    print(f"Original errors:    {total - old_correct}")
    print(f"Candidate errors:   {total - new_correct}")

    print("\n=== SCENARIO BREAKDOWN ===")

    for scenario in sorted(set(scenarios)):
        indices = np.array([
            i for i, name in enumerate(scenarios)
            if name == scenario
        ])

        old_acc = np.mean(old_pred[indices] == y[indices])
        new_acc = np.mean(new_pred[indices] == y[indices])

        print(
            f"{scenario:15} "
            f"original={old_acc:.2%} "
            f"candidate={new_acc:.2%} "
            f"n={len(indices)}"
        )

    print("\n=== RESULT ===")

    if new_correct < old_correct:
        print("WARNING: Candidate has more errors.")
    elif new_correct > old_correct:
        print("Candidate has fewer errors on this dataset.")
    else:
        print("No accuracy difference on this dataset.")

    print("No model files modified.")


if __name__ == "__main__":
    main()
