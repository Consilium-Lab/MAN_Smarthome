"""Експериментальне контекстне оцінювання TCP-періодичності."""


def evaluate_beaconing_context(periodicity_status, authorization_status):
    valid_periodicity = {
        "REGULAR",
        "IRREGULAR",
        "INSUFFICIENT_DATA",
        "INVALID_TIMESTAMPS",
    }

    valid_authorization = {
        "authorized",
        "denied",
        "unknown",
    }

    if periodicity_status not in valid_periodicity:
        return {"status": "invalid_input", "reason": "unknown_periodicity"}

    if authorization_status not in valid_authorization:
        return {"status": "invalid_input", "reason": "unknown_authorization"}

    if periodicity_status in ("INSUFFICIENT_DATA", "INVALID_TIMESTAMPS"):
        return {"status": "insufficient_evidence", "reason": periodicity_status}

    if periodicity_status == "IRREGULAR":
        return {"status": "not_periodic", "reason": "cv_above_threshold"}

    if authorization_status == "authorized":
        return {"status": "authorized_periodic", "reason": "known_allowed_activity"}

    if authorization_status == "denied":
        return {"status": "suspicious_candidate", "reason": "periodic_denied_activity"}

    return {"status": "review_required", "reason": "authorization_unknown"}
