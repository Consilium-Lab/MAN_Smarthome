"""Regression guard for expandable Context graphs."""

import numpy as np


def audit_growth(parent, candidate, controls, targets):

    issues = []
    metrics = []

    def require(condition, message):
        if not condition:
            issues.append(message)

    controls = list(controls)
    targets = list(targets)

    require(
        bool(controls),
        "Missing protected controls"
    )

    require(
        bool(targets),
        "Missing labelled targets"
    )

    if issues:
        return {
            "accepted": False,
            "issues": issues,
            "metrics": metrics
        }

    for name, X in controls:
        require(
            len(X) > 0,
            f"{name}: empty protected control"
        )

    for name, X, y, min_gain, min_correct in targets:

        require(
            len(X) > 0,
            f"{name}: empty labelled target"
        )

        require(
            len(X) == len(y),
            f"{name}: label count mismatch"
        )

        require(
            isinstance(min_gain, (int, np.integer))
            and 0 <= min_gain <= len(X),
            f"{name}: invalid minimum gain"
        )

        require(
            isinstance(min_correct, (int, np.integer))
            and 0 <= min_correct <= len(X),
            f"{name}: invalid accuracy requirement"
        )

    require(
        any(t[3] > 0 for t in targets),
        "No mandatory improvement"
    )

    if issues:
        return {
            "accepted": False,
            "issues": issues,
            "metrics": metrics
        }

    k = parent.k

    require(
        candidate.k == k + 1,
        "Invalid branch count"
    )

    require(
        candidate.parameter_count ==
        parent.parameter_count + 2,
        "Invalid parameter growth"
    )

    require(
        parent.feature_names == candidate.feature_names,
        "Feature schema changed"
    )

    if issues:
        return {
            "accepted": False,
            "issues": issues,
            "metrics": metrics
        }

    p = parent.g
    c = candidate.g

    for key in (
        "mean", "scale",
        "W1", "b1", "W2", "b2",
        "source_sha256"
    ):
        require(
            np.array_equal(p[key], c[key]),
            f"Parent data changed: {key}"
        )

    require(
        np.array_equal(
            p["W_out"],
            c["W_out"][:8+k, :1+k]
        ),
        "Existing output weights changed"
    )

    require(
        np.array_equal(
            p["b_out"],
            c["b_out"][:1+k]
        ),
        "Existing output biases changed"
    )

    for key in (
        "branch_ids",
        "branch_features",
        "branch_scales",
        "branch_transforms",
        "branch_gates",
        "branch_enabled"
    ):
        require(
            np.array_equal(p[key], c[key][:k]),
            f"Existing branch metadata changed: {key}"
        )

    require(
        np.array_equal(
            p["anchor_values"],
            c["anchor_values"][:len(p["anchor_values"])]
        ),
        "Existing anchors changed"
    )

    require(
        np.array_equal(
            p["anchor_offsets"],
            c["anchor_offsets"][:k+1]
        ),
        "Existing anchor offsets changed"
    )

    require(
        bool(c["branch_enabled"][-1]),
        "New branch disabled"
    )

    if issues:
        return {
            "accepted": False,
            "issues": issues,
            "metrics": metrics
        }

    def compare(name, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or len(X) == 0:
            raise ValueError(
                f"Invalid evaluation dataset: {name}"
            )

        a = parent.forward(X)
        b = candidate.forward(X)

        require(
            np.allclose(
                a["base_score"],
                b["base_score"],
                rtol=0, atol=1e-12
            ),
            f"{name}: base scores changed"
        )

        require(
            np.array_equal(
                a["branch_active"],
                b["branch_active"][:, :k]
            ),
            f"{name}: previous activation changed"
        )

        require(
            np.allclose(
                a["branch_scores"],
                b["branch_scores"][:, :k],
                rtol=0, atol=1e-12
            ),
            f"{name}: previous branch scores changed"
        )

        active = b["branch_active"][:, -1]

        outside = ~active

        require(
            np.array_equal(
                a["prediction"][outside],
                b["prediction"][outside]
            ),
            f"{name}: decisions changed outside gate"
        )

        require(
            np.allclose(
                a["final_score"][outside],
                b["final_score"][outside],
                rtol=0, atol=1e-12
            ),
            f"{name}: scores changed outside gate"
        )

        return a, b, active

    for name, X in controls:

        a, b, active = compare(name, X)

        changed = int(np.sum(
            a["prediction"] != b["prediction"]
        ))

        require(
            changed == 0,
            f"{name}: {changed} protected decisions changed"
        )

        metrics.append({
            "dataset": name,
            "type": "protected",
            "total": len(X),
            "changed": changed,
            "activations": int(active.sum())
        })

    for name, X, y, min_gain, min_correct in targets:

        a, b, active = compare(name, X)

        y = np.asarray(y)

        if (
            y.shape != (len(X),)
            or not np.isin(y, [0, 1]).all()
        ):
            raise ValueError(
                f"Invalid target labels: {name}"
            )

        old_ok = a["prediction"] == y
        new_ok = b["prediction"] == y

        corrected = int(np.sum(~old_ok & new_ok))
        regressions = int(np.sum(old_ok & ~new_ok))
        gain = int(new_ok.sum() - old_ok.sum())

        require(
            regressions == 0,
            f"{name}: {regressions} regressions"
        )

        require(
            gain >= min_gain,
            f"{name}: insufficient improvement"
        )

        require(
            int(new_ok.sum()) >= min_correct,
            f"{name}: insufficient accuracy"
        )

        metrics.append({
            "dataset": name,
            "type": "labelled",
            "total": len(X),
            "parent_correct": int(old_ok.sum()),
            "candidate_correct": int(new_ok.sum()),
            "corrected": corrected,
            "regressions": regressions,
            "gain": gain,
            "activations": int(active.sum())
        })

    return {
        "accepted": len(issues) == 0,
        "issues": issues,
        "metrics": metrics
    }
