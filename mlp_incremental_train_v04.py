
#!/usr/bin/env python3
"""Consilium v0.4: approved, model-specific incremental training."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np

from consilium_router_v04 import CONFIG, ROUTES

ROOT = Path(__file__).resolve().parent

def display_path(path):
    """Скорочує шлях лише для відображення."""
    path = Path(path)
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


APPROVED = ROOT / "results/mlp_approved_training_v04.jsonl"

TRAINABLE = ("legacy", "context", "beacon")


def load_approved(path, model_id):
    if not path.exists():
        raise RuntimeError(f"Approved journal not found: {path}")

    names = list(CONFIG[model_id]["names"])
    X, y, event_ids = [], [], []
    seen = set()

    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("training_approved") is not True:
                continue

            target_id = record.get("model_id")

            if target_id not in TRAINABLE:
                raise ValueError(
                    f"Line {number}: invalid or unsupported model_id"
                )

            if target_id != model_id:
                continue

            event_id = record.get("event_id")
            scenario = record.get("scenario")
            features = record.get("features")
            label = record.get("label")

            if not isinstance(event_id, str) or not event_id:
                raise ValueError(f"Line {number}: invalid event_id")

            if event_id in seen:
                raise ValueError(f"Line {number}: duplicate event_id")

            if ROUTES.get(scenario) != model_id:
                raise ValueError(f"Line {number}: wrong scenario route")

            expected_type = (
                "periodicity" if target_id == "beacon"
                else "anomaly"
            )
            if record.get("label_type") != expected_type:
                raise ValueError(f"Line {number}: wrong label type")

            if record.get("label_source") != (
                "gemini_review_human_approved"
            ):
                raise ValueError(
                    f"Line {number}: missing human approval provenance"
                )

            if record.get("feature_names") != names:
                raise ValueError(f"Line {number}: feature schema mismatch")

            if (
                not isinstance(features, list)
                or len(features) != len(names)
                or not all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    for value in features
                )
            ):
                raise ValueError(f"Line {number}: invalid features")

            if type(label) is not int or label not in (0, 1):
                raise ValueError(f"Line {number}: invalid label")

            X.append(features)
            y.append(label)
            event_ids.append(event_id)
            seen.add(event_id)

    if not X:
        raise RuntimeError(
            f"No approved examples for model {model_id}"
        )

    return (
        np.asarray(X, dtype=float),
        np.asarray(y, dtype=int),
        event_ids,
    )


def train_copy(model_id, X, y):
    """Change only an in-memory copy; never the source model."""
    if model_id not in TRAINABLE:
        raise ValueError("Unsupported model for Gemini training")

    source_model = CONFIG[model_id]["path"]
    original = joblib.load(source_model)
    candidate = copy.deepcopy(original)

    scaler = candidate.named_steps["standardscaler"]
    mlp = candidate.named_steps["mlpclassifier"]

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)

    expected = len(CONFIG[model_id]["names"])

    if X.ndim != 2 or X.shape[1] != expected:
        raise ValueError("Incorrect feature count")

    if X.shape[0] != len(y) or not np.isfinite(X).all():
        raise ValueError("Invalid training array")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid labels")

    before = [
        weight.copy()
        for weight in list(mlp.coefs_) + list(mlp.intercepts_)
    ]

    # Reuse the fitted scaler; update only MLP weights.
    X_scaled = scaler.transform(X)
    mlp.partial_fit(X_scaled, y)

    after = list(mlp.coefs_) + list(mlp.intercepts_)

    difference = math.sqrt(sum(
        float(np.sum((a - b) ** 2))
        for a, b in zip(before, after)
    ))

    return candidate, difference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-id", required=True, choices=TRAINABLE
    )
    parser.add_argument("--train", action="store_true")
    parser.add_argument(
        "--approved",
        type=Path,
        default=APPROVED,
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    X, y, event_ids = load_approved(
        args.approved, args.model_id
    )

    print("=== CONSILIUM v0.4 INCREMENTAL TRAINING ===")
    print("Model:", args.model_id)
    print("Approved examples:", len(y))
    print("Class 0:", int(np.sum(y == 0)))
    print("Class 1:", int(np.sum(y == 1)))
    print("Feature count:", X.shape[1])

    if not args.train:
        print("DRY RUN: No model modified.")
        return

    output = args.output or (
        ROOT / "models" /
        f"consilium_v04_{args.model_id}_gemini_candidate.joblib"
    )
    metadata = output.with_suffix(".json")

    if output.exists() or metadata.exists():
        raise RuntimeError(
            "Candidate or metadata already exists. "
            "Overwrite prohibited."
        )

    candidate, difference = train_copy(
        args.model_id, X, y
    )

    print("Weight difference L2:", difference)

    if not math.isfinite(difference) or difference <= 0:
        raise RuntimeError("Weights did not change")

    info = {
        "model_id": args.model_id,
        "method": "MLPClassifier.partial_fit",
        "source_model": str(CONFIG[args.model_id]["path"]),
        "source_model_sha256": hashlib.sha256(
            CONFIG[args.model_id]["path"].read_bytes()
        ).hexdigest(),
        "approved_journal_sha256": hashlib.sha256(
            args.approved.read_bytes()
        ).hexdigest(),
        "training_event_ids": event_ids,
        "feature_names": list(CONFIG[args.model_id]["names"]),
        "approved_samples": len(y),
        "weight_difference_l2": difference,
        "independent_validation": False,
        "production_replaced": False,
    }

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("xb") as f:
        joblib.dump(candidate, f)

    with metadata.open("x", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print("Candidate saved:", display_path(output))
    print("Metadata saved:", display_path(metadata))
    print("Production model: unchanged")
    print("Candidate requires validation before use")


if __name__ == "__main__":
    main()
