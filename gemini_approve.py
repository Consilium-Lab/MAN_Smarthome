#!/usr/bin/env python3
"""Human approval of Gemini-reviewed events for MLP training."""
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from feature_extractor import FEATURE_NAMES, extract_features
from gemini_worker import CONSILIUM, REVIEWS, SOURCES, find_event

ROOT = Path(__file__).resolve().parent
APPROVED = ROOT / "results/mlp_approved_training.jsonl"


def latest_review(event_id):
    if not REVIEWS.exists():
        return None

    found = None
    with REVIEWS.open(encoding="utf-8") as source:
        for line in source:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                item.get("event_id") == event_id
                and (item.get("cloud_ai") or {}).get("status") == "ok"
            ):
                found = item
    return found


def already_approved(event_id):
    if not APPROVED.exists():
        return False

    with APPROVED.open(encoding="utf-8") as source:
        for line in source:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("event_id") == event_id:
                return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("event_id")
    args = parser.parse_args()

    event_id = args.event_id

    if already_approved(event_id):
        print("SKIPPED: Event already approved for training.")
        return

    review = latest_review(event_id)
    if review is None:
        print("ERROR: No successful Gemini review found.")
        return

    consilium = find_event(CONSILIUM, event_id)
    if consilium is None:
        print("ERROR: Consilium event not found.")
        return

    original = None
    for source_id in consilium.get("source_event_ids", [event_id]):
        for path in SOURCES:
            original = find_event(path, source_id)
            if original is not None:
                break
        if original is not None:
            break

    if original is None:
        print("ERROR: Original event not found.")
        return

    features = extract_features(original)
    if features is None:
        print("ERROR: Unsupported scenario; training prohibited.")
        return

    if (
        len(features) != len(FEATURE_NAMES)
        or not all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in features
        )
    ):
        print("ERROR: Invalid feature vector.")
        return

    analysis = (review.get("cloud_ai") or {}).get("analysis") or {}

    print("\n=== GEMINI HUMAN APPROVAL ===")
    print("Event:", event_id)
    print("Scenario:", consilium.get("scenario"))
    print("MLP prediction:", consilium.get("prediction"))
    print("MLP probability:", consilium.get("anomaly_probability"))
    print("Gemini risk:", analysis.get("risk_level"))
    print("Gemini threat:", analysis.get("threat_type"))
    print("Gemini explanation:", analysis.get("explanation"))
    print("Gemini escalation:", analysis.get("escalation_potential"))
    print("Features:", dict(zip(FEATURE_NAMES, features)))

    print("\n0 = normal | 1 = anomaly | r = reject")
    while True:
        choice = input("Human decision [0/1/r]: ").strip().lower()

        if choice in ("0", "1", "r"):
            break

        print("Помилка! Введіть 0, 1 або r.")

    if choice == "r":
        print("REJECTED: Nothing added to training.")
        return

    confirmation = input(
        f"Confirm training label {choice} for {event_id}? [yes/no]: "
    ).strip().lower()

    if confirmation != "yes":
        print("CANCELLED: No training data written.")
        return

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_id": event_id,
        "scenario": consilium.get("scenario"),
        "features": features,
        "feature_names": FEATURE_NAMES,
        "label": int(choice),
        "label_source": "gemini_review_human_approved",
        "gemini_model": (review.get("cloud_ai") or {}).get("model"),
        "gemini_analysis": analysis,
        "original_event": original,
        "training_approved": True,
    }

    APPROVED.parent.mkdir(parents=True, exist_ok=True)

    # Exclusive creation of the journal lock prevents concurrent approvals.
    lock = APPROVED.with_suffix(".lock")
    lock_acquired = False
    try:
        with lock.open("x", encoding="utf-8"):
            lock_acquired = True
            if already_approved(event_id):
                print("SKIPPED: Event already approved.")
                return
            with APPROVED.open("a", encoding="utf-8") as target:
                target.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                target.flush()
    except FileExistsError:
        print("BUSY: Another approval is in progress.")
        return
    finally:
        if lock_acquired:
            lock.unlink(missing_ok=True)

    print("APPROVED: Training example saved.")
    print("Journal:", APPROVED)
    print("Production MLP: unchanged.")


if __name__ == "__main__":
    main()
