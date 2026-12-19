"""Controlled structural learning for Context graphs."""

import warnings
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from context_growth_guard import audit_growth


def transform_values(values, mode, scale, anchors=()):

    x = np.asarray(values, dtype=float)

    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid input values")

    scale = float(scale)

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid transformation scale")

    if mode == "identity":
        z = x / scale

    elif mode == "asinh":
        z = np.arcsinh(x / scale)

    elif mode == "anchor_distance":

        a = np.asarray(anchors, dtype=float)

        if (
            a.ndim != 1
            or len(a) == 0
            or not np.isfinite(a).all()
        ):
            raise ValueError("Invalid anchors")

        distance = np.min(
            np.abs(x[:, None] - a[None, :]),
            axis=1
        )

        z = np.arcsinh(distance / scale)

    else:
        raise ValueError("Unsupported transformation")

    if not np.isfinite(z).all():
        raise ValueError("Non-finite transformed values")

    return z.reshape(-1, 1)


def validate_samples(values, labels):

    x = np.asarray(values, dtype=float)
    y = np.asarray(labels)

    if (
        x.ndim != 1
        or len(x) == 0
        or not np.isfinite(x).all()
        or y.shape != x.shape
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid labelled samples")

    return x, y.astype(int)


def train_growth(
    parent,
    branch_id,
    feature_name,
    gate,
    training_values,
    training_labels,
    variants,
    controls,
    targets,
    branch_checks
):
    """Fit candidates without changing or deploying the parent."""

    x, y = validate_samples(
        training_values,
        training_labels
    )

    if set(y.tolist()) != {0, 1}:
        raise ValueError("Both training classes required")

    if np.intersect1d(x[y == 0], x[y == 1]).size:
        raise ValueError("Conflicting training labels")

    if feature_name not in parent.feature_names:
        raise ValueError("Unknown feature")

    variants = list(variants)
    controls = list(controls)
    targets = list(targets)
    branch_checks = list(branch_checks)

    if not variants or len(variants) > 32:
        raise ValueError("Invalid candidate search size")

    if not controls or not targets or not branch_checks:
        raise ValueError("Missing mandatory checks")

    checks = []

    for name, values, labels, minimum in branch_checks:

        cx, cy = validate_samples(values, labels)

        if (
            not isinstance(minimum, (int, np.integer))
            or not 0 <= minimum <= len(cx)
        ):
            raise ValueError("Invalid branch requirement")

        checks.append((name, cx, cy, minimum))

    if not any(c[3] > 0 for c in checks):
        raise ValueError("No branch accuracy requirement")

    results = []
    selected = None
    selected_graph = None

    for number, (mode, scale) in enumerate(variants, 1):

        scale = float(scale)

        anchors = (
            np.unique(x[y == 0])
            if mode == "anchor_distance"
            else np.asarray([], dtype=float)
        )

        Z = transform_values(
            x, mode, scale, anchors
        )

        model = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        )

        with warnings.catch_warnings():
            warnings.simplefilter(
                "error", ConvergenceWarning
            )

            model.fit(Z, y)

        weight = float(model.coef_[0, 0])
        bias = float(model.intercept_[0])

        predictions = model.predict(Z)

        record = {
            "number": number,
            "transform": mode,
            "scale": scale,
            "weight": weight,
            "bias": bias,
            "anchors": anchors.tolist(),
            "training_correct": int(
                np.sum(predictions == y)
            ),
            "training_total": len(y),
            "branch_checks": [],
            "issues": [],
            "guard": None,
            "accepted": False
        }

        if record["training_correct"] != len(y):
            record["issues"].append(
                "Incomplete training fit"
            )

        for name, cx, cy, minimum in checks:

            CZ = transform_values(
                cx, mode, scale, anchors
            )

            pred = model.predict(CZ)
            score = model.predict_proba(CZ)[:, 1]

            correct = int(np.sum(pred == cy))

            record["branch_checks"].append({
                "name": name,
                "correct": correct,
                "total": len(cy),
                "minimum": int(minimum),
                "training_value_overlap": int(
                    np.isin(cx, x).sum()
                ),
                "predictions": pred.tolist(),
                "scores": score.tolist()
            })

            if correct < minimum:
                record["issues"].append(
                    f"{name}: insufficient accuracy"
                )

        if not record["issues"]:

            candidate = parent.append_branch(
                branch_id=branch_id,
                feature_name=feature_name,
                weight=weight,
                bias=bias,
                scale=scale,
                transform=mode,
                gate=gate,
                enabled=True,
                anchors=anchors
            )

            audit = audit_growth(
                parent,
                candidate,
                controls,
                targets
            )

            record["guard"] = audit
            record["issues"].extend(audit["issues"])

            if audit["accepted"]:
                record["accepted"] = True
                selected = record
                selected_graph = candidate

        results.append(record)

        print(
            "[GROWTH]",
            number,
            mode,
            "| SCALE:", scale,
            "| TRAIN:", record["training_correct"],
            "/", len(y),
            "| DECISION:",
            "ACCEPT" if record["accepted"] else "REJECT"
        )

        if selected_graph is not None:
            break

    report = {
        "branch_id": branch_id,
        "feature_name": feature_name,
        "gate": list(gate),
        "training_values": x.tolist(),
        "training_labels": y.tolist(),
        "parent_parameters": parent.parameter_count,
        "results": results,
        "selected": selected,
        "accepted": selected_graph is not None,
        "production_changed": False
    }

    return selected_graph, report
