#!/usr/bin/env python3
"""RCIA v0.2 — Regression-Constrained Incremental Adaptation."""

import csv
import json
import copy
import hashlib
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parent

MARGIN = 0.1
TOL = 1e-7

NAMES = [
    "source_type",
    "scenario_id",
    "sensor_value",
    "sensor_present",
    "unique_port_count",
    "ports_present",
    "syn_count",
    "syn_present",
    "time_window_seconds",
    "window_present",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames or []

    label_col = next(
        c for c in (
            "label", "expected_label", "target",
            "y", "ground_truth", "anomaly_label",
            "is_anomaly"
        ) if c in columns
    )

    X = np.asarray([
        [float(r[n]) for n in NAMES]
        for r in rows
    ])

    y = np.asarray([
        int(r[label_col]) for r in rows
    ])

    if not np.isfinite(X).all():
        raise ValueError("Invalid CSV features")

    if not set(y).issubset({0, 1}):
        raise ValueError("Invalid CSV labels")

    return X, y


def load_approved(root):
    path = root / "results/mlp_approved_training_v04.jsonl"
    unique = {}
    count = 0

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        r = json.loads(line)

        if r.get("model_id") != "legacy":
            continue

        if r.get("training_approved") is not True:
            continue

        if r.get("feature_names") != NAMES:
            raise ValueError("Feature schema mismatch")

        v = tuple(float(i) for i in r["features"])
        label = int(r["label"])

        if len(v) != 10 or not np.isfinite(v).all():
            raise ValueError("Invalid approved vector")

        if label not in (0, 1):
            raise ValueError("Invalid approved label")

        if v in unique and unique[v] != label:
            raise ValueError("Conflicting approved labels")

        unique[v] = label
        count += 1

    if not unique:
        raise ValueError("No approved examples")

    return (
        np.asarray(list(unique), dtype=float),
        np.asarray(list(unique.values()), dtype=int),
        count
    )


def output_features(model, X):
    scaler = model.named_steps["standardscaler"]
    mlp = model.named_steps["mlpclassifier"]

    H = scaler.transform(X)

    for W, b in zip(
        mlp.coefs_[:-1],
        mlp.intercepts_[:-1]
    ):
        H = np.maximum(H @ W + b, 0.0)

    A = np.column_stack([H, np.ones(len(H))])

    weights = np.concatenate([
        mlp.coefs_[-1].ravel(),
        mlp.intercepts_[-1]
    ])

    return A, A @ weights


def build_candidate(root, active_path):
    original = joblib.load(active_path)
    trial = copy.deepcopy(original)

    mlp = original.named_steps["mlpclassifier"]

    if [w.shape for w in mlp.coefs_] != [
        (10, 16), (16, 8), (8, 1)
    ]:
        raise ValueError("Unexpected architecture")

    if mlp.activation != "relu":
        raise ValueError("Expected ReLU")

    if list(original.classes_) != [0, 1]:
        raise ValueError("Unexpected classes")

    HX, HY = load_csv(
        root / "consilium/data/synthetic_v03.csv"
    )

    CX, CY = load_csv(
        root / "consilium/data/holdout_b0_v01"
        / "legacy_holdout_b0_v02.csv"
    )

    NX, NY, approved_count = load_approved(root)

    if len(HX) != 1200 or len(CX) != 50:
        raise ValueError("Unexpected dataset size")

    if set(map(tuple, NX)) & set(map(tuple, CX)):
        raise ValueError("Approved/control overlap")

    HA, HZ = output_features(original, HX)
    NA, NZ = output_features(original, NX)

    old_h = original.predict(HX)
    old_c = original.predict(CX)

    HS = 2 * old_h - 1
    NS = 2 * NY - 1

    HM = np.minimum(np.abs(HZ), MARGIN)
    NM = np.full(len(NY), MARGIN)

    signed_A = np.vstack([
        HS[:, None] * HA,
        NS[:, None] * NA
    ])

    rhs = np.concatenate([
        HS * HZ - HM,
        NS * NZ - NM
    ])

    # RCIA_FULL_PROTECTION_V02
    temperature_mask = (
        (CX[:, 0] == 1) & (CX[:, 1] == 1)
    )

    protected = (old_c == CY) | temperature_mask

    PX = CX[protected]
    PS = 2 * old_c[protected] - 1

    PA, PZ = output_features(original, PX)

    PM = np.minimum(np.abs(PZ), MARGIN)

    # Previously verified LIVE generalization.
    # Source: NET-59b05b85bb19.
    live = np.asarray([
        [2,1,0,0,3,1,3,1,15,1]
    ], dtype=float)

    if int(original.predict(live)[0]) != 0:
        raise ValueError("Protected LIVE prediction mismatch")

    LA, LZ = output_features(original, live)

    PA = np.vstack([PA, LA])
    PZ = np.concatenate([PZ, LZ])
    PS = np.concatenate([PS, [-1]])

    PM = np.concatenate([
        PM, np.minimum(np.abs(LZ), MARGIN)
    ])

    protected_X = np.vstack([PX, live])

    signed_A = np.vstack([
        signed_A,
        PS[:, None] * PA
    ])

    rhs = np.concatenate([
        rhs,
        PS * PZ - PM
    ])

    # Delta = positive_part - negative_part.
    # Minimize L1 norm subject to protected margins.

    result = linprog(
        c=np.ones(18),
        A_ub=np.hstack([-signed_A, signed_A]),
        b_ub=rhs,
        bounds=(0, None),
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9
        }
    )

    print("LP status:", result.status)
    print("LP message:", result.message)

    if not result.success:
        raise RuntimeError("No feasible RCIA solution")

    delta = result.x[:9] - result.x[9:]

    new_mlp = trial.named_steps["mlpclassifier"]
    new_mlp.coefs_[-1][:, 0] += delta[:8]
    new_mlp.intercepts_[-1][0] += delta[8]

    new_h = trial.predict(HX)
    new_c = trial.predict(CX)
    new_n = trial.predict(NX)

    _, new_hz = output_features(trial, HX)
    _, new_nz = output_features(trial, NX)

    temperature = (
        (CX[:, 0] == 1) & (CX[:, 1] == 1)
    )

    report = {
        "approved_records": approved_count,
        "unique_vectors": len(NX),
        "approved_correct": int((new_n == NY).sum()),
        "historical_total": len(HX),
        "historical_class_changes": int(
            (new_h != old_h).sum()
        ),
        "control_before": int((old_c == CY).sum()),
        "control_after": int((new_c == CY).sum()),
        "control_total": len(CX),
        "control_new_errors": int(
            ((old_c == CY) & (new_c != CY)).sum()
        ),
        "temperature_class_changes": int(
            (new_c[temperature] != old_c[temperature]).sum()
        ),
        "historical_min_abs_logit": float(
            np.min(np.abs(new_hz))
        ),
        "historical_margin_violations": int(
            (HS * new_hz < HM - TOL).sum()
        ),
        "approved_min_signed_logit": float(
            np.min(NS * new_nz)
        ),
        "changed_parameters": int(
            (np.abs(delta) > 1e-10).sum()
        ),
        "delta_L1": float(np.linalg.norm(delta, 1)),
        "delta_L2": float(np.linalg.norm(delta)),
        "delta": delta.tolist(),
    }

    _, protected_z = output_features(
        trial, protected_X
    )

    protected_pred = trial.predict(protected_X)

    expected_protected = (PS + 1) // 2

    report["rcia_version"] = "0.2"

    report["protected_control_rows"] = int(
        protected.sum()
    )

    report["protected_live_vectors"] = 1

    report["protected_class_changes"] = int(
        (protected_pred != expected_protected).sum()
    )

    report["protected_margin_violations"] = int(
        (PS * protected_z < PM - TOL).sum()
    )

    remaining = ~protected

    report["remaining_diagnostic_rows"] = int(
        remaining.sum()
    )

    report["remaining_diagnostic_before"] = int(
        (old_c[remaining] == CY[remaining]).sum()
    )

    report["remaining_diagnostic_after"] = int(
        (new_c[remaining] == CY[remaining]).sum()
    )

    BX = np.asarray([
        [2,1,0,0,p,1,p,1,15,1]
        for p in range(1, 7)
    ], dtype=float)

    BY = np.asarray([0,0,0,0,1,1])

    report["boundary_correct"] = int(
        (trial.predict(BX) == BY).sum()
    )

    report["boundary_total"] = len(BY)

    report["control_is_independent_test"] = False

    report["validation_passed"] = bool(
        report["approved_correct"] == len(NX)
        and report["protected_class_changes"] == 0
        and report["protected_margin_violations"] == 0
        and report["boundary_correct"] == 6
        and report["historical_class_changes"] == 0
        and report["historical_margin_violations"] == 0
        and report["control_new_errors"] == 0
        and report["control_after"] >= report["control_before"]
        and report["temperature_class_changes"] == 0
        and report["approved_min_signed_logit"] >= MARGIN - TOL
    )

    print("\n=== APPROVED KNOWLEDGE ===")

    for i, vector in enumerate(NX):
        print(
            vector.tolist(),
            "| expected:", NY[i],
            "| before:", original.predict(NX[i:i+1])[0],
            "| after:", new_n[i],
            "| logit before:", NZ[i],
            "| logit after:", new_nz[i]
        )

    print("\n=== RCIA PARAMETER CHANGES ===")

    for i, d in enumerate(delta):
        name = f"W3[{i+1}]" if i < 8 else "B3"
        print(f"{name}: {d:+.16f}")

    return trial, report


if __name__ == "__main__":
    active = ROOT / "models/consilium_v03.joblib"
    before = sha(active)

    try:
        print("=== RCIA v0.2 DIAGNOSTIC ===")
        print("Source SHA256:", before)

        trial, report = build_candidate(ROOT, active)

        print("\n=== RCIA REPORT ===")
        print(json.dumps(report, indent=2))

        print("\nRESULT:",
              "PASS" if report["validation_passed"]
              else "FAIL")
    finally:
        after = sha(active)

        print("\n=== PRODUCTION INTEGRITY ===")
        print("SHA256 before:", before)
        print("SHA256 after: ", after)
        print("Production unchanged:", before == after)
        print("Model saved: NO")
        print("Model deployed: NO")
