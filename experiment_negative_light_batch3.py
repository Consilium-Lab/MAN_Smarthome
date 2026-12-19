#!/usr/bin/env python3

import csv
import json
import hashlib
import joblib
import numpy as np
from pathlib import Path
from datetime import datetime
from consilium_router_v04 import CONFIG

IDS = {
    "MQTT-d8ad554504e4": (-100.15, 1, 1),
    "MQTT-2e0c16c0939e": (-40, 0, 0),
    "MQTT-324e9c62ff47": (-0.1, 1, 0),
}

SHA = "e32dbf17e613bab1bc9fc784ad7e6e6a88e849f149c9842abcc91b9cd49c902a"

path = CONFIG["context"]["path"]
names = list(CONFIG["context"]["names"])
idx = {n: i for i, n in enumerate(names)}

def require(condition, message):
    if not condition:
        raise SystemExit("STOP: " + message)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

require(sha(path) == SHA, "Production model changed")

original = joblib.load(path)
trial = joblib.load(path)

journal = Path("results/mlp_approved_training_v04.jsonl")

records = [
    json.loads(line)
    for line in journal.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

new_x = []

for event_id, expected in IDS.items():
    found = [
        r for r in records
        if r.get("event_id") == event_id
        and r.get("training_approved") is True
    ]

    require(len(found) == 1, event_id)

    r = found[0]

    require(r["feature_names"] == names, "Feature schema")
    require(r["model_id"] == "context", "Model ID")
    require(r["scenario"] == "light", "Scenario")
    require(int(r["label"]) == 1, "Training label")

    v = np.asarray(r["features"], dtype=float)

    require(v.shape == (len(names),), "Feature shape")
    require(np.isfinite(v).all(), "Nonfinite features")

    actual = tuple(
        v[idx[n]] for n in (
            "sensor_value",
            "armed",
            "light_expected_off"
        )
    )

    require(actual == expected, "Context mismatch")
    new_x.append(v)

    print("APPROVED:", event_id, actual)

NX = np.asarray(new_x)

def read_csv(filename):
    with open(filename, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

        label = next(c for c in (
            "label", "expected_label", "target",
            "y", "ground_truth", "anomaly_label",
            "is_anomaly"
        ) if c in reader.fieldnames)

    X = np.asarray([
        [float(r[n]) for n in names] for r in rows
    ])

    y = np.asarray([int(r[label]) for r in rows])

    return rows, X, y

_, X, y = read_csv(
    "consilium/data/holdout_b0_v01/context_holdout_b0_v01.csv"
)

history, RX, Ry = read_csv(
    "consilium/data/synthetic_v04_core_v2.csv"
)

holdout = {tuple(v) for v in X}
groups = {}

for row, v, target in zip(history, RX, Ry):
    if target not in (0, 1) or not np.isfinite(v).all():
        continue

    if tuple(v) in holdout:
        continue

    key = (str(row.get("scenario_id", "all")), int(target))
    groups.setdefault(key, []).append(v)

replay_x, replay_y = [], []

for key in sorted(groups):
    vectors = groups[key]

    for i in np.linspace(
        0, len(vectors)-1,
        min(2, len(vectors)), dtype=int
    ):
        replay_x.append(vectors[i])
        replay_y.append(key[1])

require(len(replay_y) == 8, "Unexpected replay size")

BX = np.vstack([
    np.repeat(NX, 3, axis=0),
    replay_x
])

By = np.asarray([1] * 9 + replay_y)

require(len(By) == 17, "Batch size")
require(sum(By == 0) == 4, "Class 0 count")
require(sum(By == 1) == 13, "Class 1 count")

training_vectors = {tuple(v) for v in BX}

require(
    not training_vectors.intersection(holdout),
    "Training and holdout overlap"
)

baseline = json.loads(Path(
    "backups/before_negative_light_training_20261126/"
    "negative_light_probes_before.json"
).read_text())

require(baseline["sha256"] == SHA, "Baseline SHA")
require(baseline["feature_names"] == names, "Baseline schema")

probes = baseline["rows"]

PX = np.asarray([r["features"] for r in probes])
Py = np.asarray([r["expected"] for r in probes])

negative = np.asarray([r["light"] < 0 for r in probes])
nonnegative = ~negative

unseen = np.asarray([
    tuple(v) not in training_vectors for v in PX
])

# Original eight supplemental light controls.
SX = np.repeat(NX[:1], 8, axis=0)

SV = [25, 60, 85, 95, 108, 120, 180, 240]
Sy = np.asarray([0, 0, 0, 0, 1, 1, 1, 1])

SX[:, idx["sensor_value"]] = SV
SX[:, idx["light_value_in_context"]] = SV

ci = list(original.classes_).index(1)

old_pred = original.predict(X)
old_supp = original.predict(SX)
old_probes = original.predict(PX)

require(len(y) == 44, "Unexpected control size")
require(sum(old_pred == y) == 44, "Baseline control changed")
require(sum(old_probes == Py) == 36, "Probe baseline changed")

mlp = trial.named_steps["mlpclassifier"]
scaler = trial.named_steps["standardscaler"]

require(
    type(mlp._optimizer).__name__ == "AdamOptimizer",
    "Adam optimizer unavailable"
)

mlp.learning_rate_init = 0.00045
mlp._optimizer.learning_rate_init = 0.00045

old_mlp = original.named_steps["mlpclassifier"]

print("\n========== EXPERIMENT B ==========")
print("Approved unique samples:", len(NX))
print("Training batch:", len(By))
print("Class 0 / Class 1:", sum(By == 0), "/", sum(By == 1))
print("Learning rate:", mlp.learning_rate_init)
print("Max steps: 16")
print("SHA:", sha(path))

trajectory = []
first_safe = None

for step in range(17):

    if step > 0:
        mlp.partial_fit(
            scaler.transform(BX), By,
            classes=np.asarray([0, 1])
        )

    p = trial.predict_proba(NX)[:, ci]
    pred = trial.predict(NX)

    control = trial.predict(X)
    supp = trial.predict(SX)
    probe_pred = trial.predict(PX)

    correct = int(sum(control == y))

    regressions = int(sum(
        (old_pred == y) & (control != y)
    ))

    extra_regressions = int(sum(
        (old_supp == Sy) & (supp != Sy)
    ))

    probe_regressions = int(sum(
        (old_probes == Py) & (probe_pred != Py)
    ))

    neg_ok = int(sum(
        (probe_pred == Py) & negative
    ))

    nonneg_ok = int(sum(
        (probe_pred == Py) & nonnegative
    ))

    unseen_negative = negative & unseen

    unseen_neg_ok = int(sum(
        (probe_pred == Py) & unseen_negative
    ))

    dw = float(np.sqrt(sum(
        np.sum((a-b)**2)
        for a, b in zip(mlp.coefs_, old_mlp.coefs_)
    )))

    print(
        f"STEP {step:02d} | "
        f"P1={p[0]:.6f} "
        f"P2={p[1]:.6f} "
        f"P3={p[2]:.6f} | "
        f"new={sum(pred == 1)}/3 | "
        f"control={correct}/44 | "
        f"negative={neg_ok}/32 | "
        f"nonnegative={nonneg_ok}/36 | "
        f"regressions={regressions} | "
        f"extra={extra_regressions} | "
        f"probe_reg={probe_regressions} | "
        f"dW={dw:.8f}"
    )

    trajectory.append({
        "step": step,
        "probabilities": p.tolist(),
        "predictions": pred.tolist(),
        "control_correct": correct,
        "control_regressions": regressions,
        "supplemental_regressions": extra_regressions,
        "probe_regressions": probe_regressions,
        "negative_correct": neg_ok,
        "nonnegative_correct": nonneg_ok,
        "unseen_negative_correct": unseen_neg_ok,
        "unseen_negative_total": int(sum(unseen_negative)),
        "weight_difference_l2": dw
    })

    if (
        step > 0
        and np.all(pred == 1)
        and regressions == 0
        and extra_regressions == 0
        and probe_regressions == 0
    ):
        first_safe = step
        print("FIRST SAFE STEP:", step)
        break

print("\n========== FINAL RESULT ==========")
print("First safe step:", first_safe)
print("Unseen negative probes:",
      trajectory[-1]["unseen_negative_correct"],
      "/",
      trajectory[-1]["unseen_negative_total"])

print("\nREGRESSIONS:")

for i in np.flatnonzero(
    (old_pred == y) & (control != y)
):
    print(
        "Row:", i+1,
        "Scenario:", X[i, idx["scenario_id"]],
        "Value:", X[i, idx["sensor_value"]],
        "Expected:", y[i],
        "Predicted:", control[i]
    )

report = {
    "experiment": "negative_light_batch3",
    "source_sha256": SHA,
    "training_event_ids": list(IDS),
    "feature_names": names,
    "training_features": BX.tolist(),
    "training_labels": By.tolist(),
    "first_safe_step": first_safe,
    "trajectory": trajectory,
    "weights_after": [w.tolist() for w in mlp.coefs_],
    "biases_after": [b.tolist() for b in mlp.intercepts_],
    "probe_probabilities_after":
        trial.predict_proba(PX)[:, ci].tolist(),
    "probe_predictions_after":
        trial.predict(PX).tolist(),
}

out = Path("results/negative_light_batch3_" +
           datetime.now().strftime("%Y%m%d_%H%M%S") +
           ".json")

require(sha(path) == SHA, "Production model changed")

with out.open("x", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("REPORT:", out)
print("PRODUCTION MODEL UNCHANGED")
print("NO MODEL FILES WRITTEN")
