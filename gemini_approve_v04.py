#!/usr/bin/env python3
"""Human approval of Gemini-reviewed events for MLP training."""
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from consilium_router_v04 import CONFIG, ROUTES
from gemini_compare_v04 import compare_reviews
from gemini_worker_v04 import CONSILIUM, REVIEWS, SOURCES, find_event

ROOT = Path(__file__).resolve().parent
APPROVED = ROOT / "results/mlp_approved_training_v04.jsonl"
PROPOSALS = ROOT / "results/gemini_training_proposals_v04.jsonl"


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



def verified_proposal(event_id, local, review, path=None):
    """Verify a pending proposal against the exact Gemini review."""

    path = path if path is not None else PROPOSALS

    if not path.exists():
        return None, "proposal_journal_missing"

    matches = []

    with path.open(encoding="utf-8") as source:
        for line in source:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            if item.get("event_id") == event_id:
                matches.append(item)

    if len(matches) != 1:
        return None, "proposal_missing_or_duplicated"

    proposal = matches[0]
    decision = compare_reviews(local, review)

    if decision.get("status") != "disagreement":
        return None, "current_review_is_not_disagreement"

    if (
        proposal.get("proposal_status") != "pending_human_review"
        or proposal.get("training_approved") is not False
        or proposal.get("training_proposed") is not True
        or proposal.get("requires_human_approval") is not True
    ):
        return None, "invalid_proposal_status"

    review_timestamp = review.get("timestamp")

    if (
        not isinstance(review_timestamp, str)
        or proposal.get("gemini_review_timestamp")
        != review_timestamp
    ):
        return None, "gemini_review_version_mismatch"

    checked_fields = (
        "event_id",
        "model_id",
        "scenario",
        "label_type",
        "mlp_prediction",
        "gemini_label",
        "proposed_training_label",
    )

    for field in checked_fields:
        if proposal.get(field) != decision.get(field):
            return None, "proposal_mismatch_" + field

    return proposal, "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("event_id")
    parser.add_argument("--proposal", action="store_true")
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


    model_id = consilium.get("model_id")
    scenario = consilium.get("scenario")

    label_types = {
        "legacy": "anomaly",
        "context": "anomaly",
        "beacon": "periodicity",
    }
    expected_type = label_types.get(model_id)

    if (
        consilium.get("status") != "ok"
        or expected_type is None
        or consilium.get("label_type") != expected_type
        or ROUTES.get(scenario) != model_id
        or type(consilium.get("prediction")) is not int
        or consilium["prediction"] not in (0, 1)
    ):
        print("ERROR: Unsupported model or label type.")
        return

    if (
        review.get("model_id") != model_id
        or review.get("scenario") != scenario
        or review.get("label_type") != expected_type
    ):
        print("ERROR: Gemini review does not match Consilium.")
        return

    feature_names = consilium.get("feature_names")
    expected_names = list(CONFIG[model_id]["names"])
    features = consilium.get("features")

    if (
        feature_names != expected_names
        or not isinstance(features, list)
        or len(features) != len(expected_names)
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in features
        )
    ):
        print("ERROR: Invalid or mismatched feature vector.")
        return

    # Перевіряємо наявність усіх вихідних записів.
    source_ids = consilium.get("source_event_ids") or [event_id]

    if (
        not isinstance(source_ids, list)
        or not source_ids
        or not all(
            isinstance(value, str) and value
            for value in source_ids
        )
    ):
        print("ERROR: Invalid source event identifiers.")
        return

    originals = []

    for source_id in source_ids:
        original = None

        for path in SOURCES:
            original = find_event(path, source_id)
            if original is not None:
                break

        if original is None:
            print("ERROR: Missing source event:", source_id)
            return

        originals.append(original)

    original = originals[0]

    analysis = (review.get("cloud_ai") or {}).get("analysis") or {}

    if args.proposal:
        proposal, reason = verified_proposal(
            event_id, consilium, review
        )

        if proposal is None:
            print("ERROR: Proposal verification failed:", reason)
            print("No training approval will be created.")
            return

        print("\nVERIFIED GEMINI TRAINING PROPOSAL")
        print("Event:", event_id)
        print("Proposed label:", proposal["gemini_label"])
        print("Human approval: REQUIRED")


    print("\n=== GEMINI HUMAN APPROVAL ===")
    print("Event:", event_id)
    print("Scenario:", consilium.get("scenario"))
    print("MLP prediction:", consilium.get("prediction"))
    gemini_label = None

    if expected_type == "periodicity":
        labels = {
            "IRREGULAR": 0,
            "REGULAR": 1,
        }
        gemini_label = labels.get(
            analysis.get("periodicity_label")
        )

        if gemini_label is None:
            print(
                "SKIPPED: Gemini has no definite "
                "periodicity label. No training."
            )
            return

        print(
            "MLP regularity probability:",
            consilium.get("regularity_probability")
        )
        print(
            "Gemini periodicity:",
            analysis.get("periodicity_label")
        )
        print(
            "Gemini confidence:",
            analysis.get("confidence")
        )
        print(
            "Gemini explanation:",
            analysis.get("explanation")
        )
        print(
            "MLP / Gemini agreement:",
            gemini_label == consilium["prediction"]
        )
    else:
        gemini_label = {
            "NORMAL": 0,
            "ANOMALY": 1,
        }.get(analysis.get("anomaly_label"))

        print("Gemini anomaly label:",
              analysis.get("anomaly_label"))
        print("MLP / Gemini agreement:",
              gemini_label == consilium["prediction"]
              if gemini_label is not None else "UNKNOWN")
        print(
            "MLP anomaly probability:",
            consilium.get("anomaly_probability")
        )
        print("Gemini risk:", analysis.get("risk_level"))
        print("Gemini threat:", analysis.get("threat_type"))
        print("Gemini explanation:", analysis.get("explanation"))
        print(
            "Gemini escalation:",
            analysis.get("escalation_potential")
        )
    print("Target model:", model_id)
    print("Features:", dict(zip(feature_names, features)))

    if expected_type == "periodicity":
        print(
            "\na = accept Gemini | "
            "0 = IRREGULAR | 1 = REGULAR | r = reject"
        )
        options = ("a", "0", "1", "r")
    else:
        if gemini_label is not None:
            print(
                "\na = accept Gemini | "
                "0 = NORMAL | 1 = ANOMALY | r = reject"
            )
            options = ("a", "0", "1", "r")
        else:
            print("\n0 = NORMAL | 1 = ANOMALY | r = reject")
            options = ("0", "1", "r")

    while True:
        choice = input(
            "Human decision [" + "/".join(options) + "]: "
        ).strip().lower()

        if choice in options:
            break

        print("Invalid choice.")

    if choice == "r":
        print("REJECTED: Nothing added to training.")
        return

    if choice == "a":
        choice = str(gemini_label)

    confirmation = input(
        f"Confirm training label {choice} for {event_id}? [yes/no]: "
    ).strip().lower()

    if confirmation != "yes":
        print("CANCELLED: No training data written.")
        return

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_id": event_id,
        "model_id": model_id,
        "label_type": expected_type,
        "scenario": scenario,
        "mlp_prediction_before_training": consilium["prediction"],
        "gemini_proposed_label": gemini_label,
        "features": features,
        "feature_names": feature_names,
        "label": int(choice),
        "label_source": "gemini_review_human_approved",
        "gemini_model": (review.get("cloud_ai") or {}).get("model"),
        "gemini_analysis": analysis,
        "original_event": original,
        "original_events": originals,
        "source_event_ids": source_ids,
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
