#!/usr/bin/env python3
import argparse
import copy
import json
from pathlib import Path

import joblib
import numpy as np

from feature_extractor import FEATURE_NAMES

ROOT = Path(__file__).resolve().parent
SOURCE_MODEL = ROOT / "models/consilium_v03.joblib"
OUTPUT_MODEL = ROOT / "models/consilium_v03_gemini_candidate.joblib"
TRAINING_DATA = ROOT / "results/mlp_approved_training.jsonl"


def load_approved():
    if not TRAINING_DATA.exists():
        raise RuntimeError("Approved training journal not found")

    X, y = [], []
    seen = set()

    with TRAINING_DATA.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("training_approved") is not True:
                continue

            event_id = record.get("event_id")
            if not event_id or event_id in seen:
                continue

            if record.get("feature_names") != list(FEATURE_NAMES):
                raise ValueError(
                    f"Feature schema mismatch at line {line_number}"
                )

            features = record.get("features")
            label = record.get("label")

            if (
                not isinstance(features, list)
                or len(features) != len(FEATURE_NAMES)
                or label not in (0, 1)
                or not all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    for value in features
                )
            ):
                raise ValueError(
                    f"Invalid training example at line {line_number}"
                )

            X.append(features)
            y.append(label)
            seen.add(event_id)

    if not X:
        raise RuntimeError("No approved training examples")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)

    if not np.isfinite(X).all():
        raise ValueError("Training features contain NaN or infinity")

    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train a separate candidate model",
    )
    args = parser.parse_args()

    X, y = load_approved()

    print("Approved examples:", len(y))
    print("Class 0:", int(np.sum(y == 0)))
    print("Class 1:", int(np.sum(y == 1)))
    print("Feature count:", X.shape[1])

    if not args.train:
        print("DRY RUN: No model modified.")
        print("Use --train to create candidate model.")
        return

    if OUTPUT_MODEL.exists():
        raise RuntimeError(
            "Candidate model already exists; refusing to overwrite"
        )

    original = joblib.load(SOURCE_MODEL)
    candidate = copy.deepcopy(original)

    scaler = candidate.named_steps["standardscaler"]
    mlp = candidate.named_steps["mlpclassifier"]

    X_scaled = scaler.transform(X)

    mlp.partial_fit(X_scaled, y)

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate, OUTPUT_MODEL)

    print("TRAINING COMPLETE")
    print("Candidate:", OUTPUT_MODEL)
    print("Production model unchanged.")


if __name__ == "__main__":
    main()
