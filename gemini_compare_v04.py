
"""Compare Consilium MLP predictions with independent Gemini labels."""

LABEL_SCHEMAS = {
    ("legacy", "anomaly"): (
        "anomaly_label", ("NORMAL", "ANOMALY")
    ),
    ("context", "anomaly"): (
        "anomaly_label", ("NORMAL", "ANOMALY")
    ),
    ("beacon", "periodicity"): (
        "periodicity_label", ("IRREGULAR", "REGULAR")
    ),
}


def compare_reviews(local, review):
    """Return a decision without changing models or journals."""

    if not isinstance(local, dict) or not isinstance(review, dict):
        return {"status": "invalid", "reason": "invalid_records"}

    model_id = local.get("model_id")
    label_type = local.get("label_type")
    schema = LABEL_SCHEMAS.get((model_id, label_type))

    if schema is None:
        return {"status": "invalid", "reason": "unsupported_model"}

    if (
        local.get("status") != "ok"
        or review.get("event_id") != local.get("event_id")
        or review.get("model_id") != model_id
        or review.get("scenario") != local.get("scenario")
        or review.get("label_type") != label_type
        or (review.get("cloud_ai") or {}).get("status") != "ok"
    ):
        return {"status": "invalid", "reason": "review_mismatch"}

    prediction = local.get("prediction")

    if type(prediction) is not int or prediction not in (0, 1):
        return {"status": "invalid", "reason": "invalid_prediction"}

    field, labels = schema
    analysis = (review.get("cloud_ai") or {}).get("analysis")

    if not isinstance(analysis, dict):
        return {"status": "invalid", "reason": "invalid_analysis"}

    gemini_label = analysis.get(field)

    if gemini_label in (None, "INSUFFICIENT_DATA"):
        return {
            "status": "insufficient_data",
            "event_id": local["event_id"],
            "training_proposed": False,
        }

    if gemini_label not in labels:
        return {"status": "invalid", "reason": "invalid_gemini_label"}

    proposed_label = labels.index(gemini_label)
    agreement = proposed_label == prediction

    return {
        "status": "agreement" if agreement else "disagreement",
        "event_id": local["event_id"],
        "model_id": model_id,
        "scenario": local.get("scenario"),
        "label_type": label_type,
        "mlp_prediction": prediction,
        "mlp_label": labels[prediction],
        "gemini_label": gemini_label,
        "proposed_training_label": (
            None if agreement else proposed_label
        ),
        "training_proposed": not agreement,
        "requires_human_approval": not agreement,
        "training_approved": False,
    }
