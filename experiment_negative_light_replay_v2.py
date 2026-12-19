#!/usr/bin/env python3

import csv
import json
import hashlib
import joblib
import numpy as np

from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime
from consilium_router_v04 import CONFIG

SHA = "e32dbf17e613bab1bc9fc784ad7e6e6a88e849f149c9842abcc91b9cd49c902a"

path = CONFIG["context"]["path"]
names = list(CONFIG["context"]["names"])
idx = {n: i for i, n in enumerate(names)}

def sha():
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert sha() == SHA

original = joblib.load(path)

old_mlp = original.named_steps["mlpclassifier"]

ci = list(original.classes_).index(1)

# Previously verified Gemini examples.

d = json.loads(Path(
    "results/negative_light_batch3_20261126_145343.json"
).read_text())

assert d["source_sha256"] == SHA
assert d["feature_names"] == names

NX = np.asarray(
    d["training_features"], dtype=float
)[[0, 3, 6]]

assert NX[:, idx["sensor_value"]].tolist() == [
    -100.15, -40.0, -0.1
]

def read_csv(filename):
    with open(
        filename,
        encoding="utf-8-sig",
        newline=""
    ) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

        label = next(c for c in (
            "label", "expected_label",
            "target", "y", "ground_truth",
            "anomaly_label", "is_anomaly"
        ) if c in reader.fieldnames)

    X = np.asarray([
        [float(r[n]) for n in names]
        for r in rows
    ])

    y = np.asarray([
        int(r[label]) for r in rows
    ])

    return X, y

HX, Hy = read_csv(
    "consilium/data/holdout_b0_v01/"
    "context_holdout_b0_v01.csv"
)

RX, Ry = read_csv(
    "consilium/data/synthetic_v04_core_v2.csv"
)

baseline = json.loads(Path(
    "backups/before_negative_light_training_20261126/"
    "negative_light_probes_before.json"
).read_text())

assert baseline["sha256"] == SHA
assert baseline["feature_names"] == names

PX = np.asarray([
    r["features"] for r in baseline["rows"]
])

Py = np.asarray([
    r["expected"] for r in baseline["rows"]
])

neg = np.asarray([
    r["light"] < 0 for r in baseline["rows"]
])

SX = np.repeat(NX[:1], 8, axis=0)

SV = [25, 60, 85, 95, 108, 120, 180, 240]

Sy = np.asarray([
    0, 0, 0, 0, 1, 1, 1, 1
])

SX[:, idx["sensor_value"]] = SV
SX[:, idx["light_value_in_context"]] = SV

old_h = original.predict(HX)
old_p = original.predict(PX)
old_s = original.predict(SX)

assert sum(old_h == Hy) == 44
assert sum(old_p == Py) == 36

# Control vectors must not enter historical replay.

forbidden = (
    {tuple(v) for v in HX}
    | {tuple(v) for v in PX}
    | {tuple(v) for v in SX}
    | {tuple(v) for v in NX}
)

def scenario_key(v):
    return (
        int(v[idx["source_type"]]),
        int(v[idx["scenario_id"]])
    )

allowed = {
    scenario_key(v) for v in HX
}

assert (1, 2) in allowed

print("ALLOWED CONTEXT SCENARIOS:", sorted(allowed))

groups = defaultdict(list)
seen = {}

for v, label in zip(RX, Ry):

    if label not in (0, 1):
        continue

    if not np.isfinite(v).all():
        continue

    if scenario_key(v) not in allowed:
        continue

    vector = tuple(v)

    if vector in forbidden:
        continue

    if vector in seen:
        assert seen[vector] == label
        continue

    seen[vector] = label

    key = (
        *scenario_key(v),
        int(v[idx["armed_present"]]),
        int(v[idx["armed"]]),
        int(v[idx["light_expected_off_present"]]),
        int(v[idx["light_expected_off"]]),
        int(label)
    )

    groups[key].append(v)

replay_x = []
replay_y = []

print("\n=== STRATIFIED REPLAY ===")

for key in sorted(groups):

    vectors = sorted(
        groups[key],
        key=lambda v: (
            v[idx["sensor_value"]],
            tuple(v)
        )
    )

    count = min(12, len(vectors))

    positions = np.linspace(
        0, len(vectors)-1,
        count, dtype=int
    )

    for pos in positions:
        replay_x.append(vectors[pos])
        replay_y.append(key[-1])

    print(
        "GROUP:", key,
        "AVAILABLE:", len(vectors),
        "SELECTED:", count
    )

REX = np.asarray(replay_x)
REy = np.asarray(replay_y)

print("\nREPLAY ROWS:", len(REy))
print("REPLAY CLASSES:", dict(Counter(REy)))

# Extra normal contrasts and threshold anchors.

def light_vector(value, armed, off):
    v = NX[0].copy()

    v[idx["sensor_value"]] = value
    v[idx["armed"]] = armed
    v[idx["light_expected_off"]] = off

    active = armed * off

    v[idx["light_context_active"]] = active
    v[idx["light_value_in_context"]] = value * active

    return v

AX = []
Ay = []

for armed in (0, 1):
    for off in (0, 1):

        for value in (0.005, 0.05, 0.2, 2.0):

            AX.append(
                light_vector(value, armed, off)
            )
            Ay.append(0)

# Missing historical context: armed=0, light ON.

for value in (12.0, 200.0):

    AX.append(light_vector(value, 0, 0))
    Ay.append(0)

# Previous threshold protection examples.

for value, label in (
    (99.5, 0),
    (99.8, 0),
    (100.2, 1)
):
    AX.append(light_vector(value, 1, 1))
    Ay.append(label)

AX = np.asarray(AX)
Ay = np.asarray(Ay)

assert not (
    {tuple(v) for v in AX} & forbidden
), "Additional anchors overlap control data"

# Keep new-example exposure identical in D1 and D2.

NEW_REPEATS = 12
ANCHOR_REPEATS = 3
MAX_STEPS = 128

BX = np.vstack([
    np.repeat(NX, NEW_REPEATS, axis=0),
    REX
])

By = np.concatenate([
    np.ones(len(NX)*NEW_REPEATS, dtype=int),
    REy
])

def run(title, batch_x, batch_y):

    assert sha() == SHA

    trial = joblib.load(path)

    mlp = trial.named_steps["mlpclassifier"]
    scaler = trial.named_steps["standardscaler"]

    mlp.learning_rate_init = 0.00045
    mlp._optimizer.learning_rate_init = 0.00045

    train_set = {tuple(v) for v in batch_x}

    assert not train_set.intersection(
        {tuple(v) for v in HX}
    )

    # Detect contradictory training labels.

    mapping = {}

    for v, label in zip(batch_x, batch_y):

        key = tuple(v)

        if key in mapping:
            assert mapping[key] == label

        mapping[key] = label

    unseen_neg = neg & np.asarray([
        tuple(v) not in train_set for v in PX
    ])

    print("\n==========", title, "==========")
    print("BATCH:", len(batch_y))
    print("CLASSES:", dict(Counter(batch_y)))
    print("UNIQUE VECTORS:", len(train_set))
    print("NEW REPEATS:", NEW_REPEATS)

    trajectory = []
    first_safe = None
    safe_parameters = None

    for step in range(MAX_STEPS+1):

        if step:
            mlp.partial_fit(
                scaler.transform(batch_x),
                batch_y,
                classes=np.asarray([0, 1])
            )

        probabilities = trial.predict_proba(NX)[:, ci]
        new_pred = trial.predict(NX)

        hp = trial.predict(HX)
        pp = trial.predict(PX)
        sp = trial.predict(SX)

        reg = int(sum(
            (old_h == Hy) & (hp != Hy)
        ))

        preg = int(sum(
            (old_p == Py) & (pp != Py)
        ))

        sreg = int(sum(
            (old_s == Sy) & (sp != Sy)
        ))

        dw = float(np.sqrt(sum(
            np.sum((a-b)**2)
            for a, b in zip(
                mlp.coefs_,
                old_mlp.coefs_
            )
        )))

        row = {
            "step": step,
            "probabilities": probabilities.tolist(),
            "new_correct": int(sum(new_pred == 1)),
            "history_correct": int(sum(hp == Hy)),
            "negative_correct": int(
                sum((pp == Py) & neg)
            ),
            "nonnegative_correct": int(
                sum((pp == Py) & ~neg)
            ),
            "unseen_negative_correct": int(
                sum((pp == Py) & unseen_neg)
            ),
            "unseen_negative_total": int(
                sum(unseen_neg)
            ),
            "history_regressions": reg,
            "probe_regressions": preg,
            "supplemental_regressions": sreg,
            "weight_difference_l2": dw,
            "probe_probabilities":
                trial.predict_proba(PX)[:, ci].tolist(),
            "probe_predictions": pp.tolist(),
            "history_predictions": hp.tolist()
        }

        trajectory.append(row)

        safe = (
            step > 0
            and np.all(new_pred == 1)
            and reg == 0
            and preg == 0
            and sreg == 0
        )

        if safe and first_safe is None:

            first_safe = step

            safe_parameters = {
                "weights": [
                    w.tolist() for w in mlp.coefs_
                ],
                "biases": [
                    b.tolist() for b in mlp.intercepts_
                ]
            }

            print("FIRST SAFE STEP:", step)

        if step in (0, 1) or step % 8 == 0:

            print(
                f"STEP {step:03d} | "
                f"P1={probabilities[0]:.6f} "
                f"P2={probabilities[1]:.6f} "
                f"P3={probabilities[2]:.6f} | "
                f"new={row['new_correct']}/3 | "
                f"history={row['history_correct']}/44 | "
                f"negative={row['negative_correct']}/32 | "
                f"nonnegative={row['nonnegative_correct']}/36 | "
                f"reg={reg} extra={sreg} probe={preg} | "
                f"dW={dw:.6f}"
            )

    print("\nFIRST SAFE STEP:", first_safe)

    valid = [
        r for r in trajectory
        if r["history_regressions"] == 0
        and r["probe_regressions"] == 0
        and r["supplemental_regressions"] == 0
    ]

    if valid:
        best = max(
            valid,
            key=lambda r: (
                r["new_correct"],
                r["unseen_negative_correct"],
                sum(r["probabilities"])
            )
        )

        print("BEST NO-REGRESSION STEP:", best["step"])
        print("BEST NEW:", best["new_correct"], "/3")
        print(
            "BEST UNSEEN NEGATIVE:",
            best["unseen_negative_correct"],
            "/",
            best["unseen_negative_total"]
        )

    print("\nFINAL HISTORICAL REGRESSIONS:")

    for i in np.flatnonzero(
        (old_h == Hy) & (hp != Hy)
    ):

        print(
            "ROW:", i+1,
            "SOURCE/SCENARIO:", scenario_key(HX[i]),
            "VALUE:", HX[i, idx["sensor_value"]],
            "EXPECTED:", Hy[i],
            "PREDICTED:", hp[i]
        )

    report = {
        "experiment": title,
        "source_sha256": SHA,
        "feature_names": names,
        "training_features": batch_x.tolist(),
        "training_labels": batch_y.tolist(),
        "trajectory": trajectory,
        "first_safe_step": first_safe,
        "safe_parameters": safe_parameters,
        "weights_after": [
            w.tolist() for w in mlp.coefs_
        ],
        "biases_after": [
            b.tolist() for b in mlp.intercepts_
        ]
    }

    out = Path(
        f"results/negative_light_{title}_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".json"
    )

    assert sha() == SHA

    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("REPORT:", out)

run("D1", BX, By)

run(
    "D2",
    np.vstack([
        BX,
        np.repeat(AX, ANCHOR_REPEATS, axis=0)
    ]),
    np.concatenate([
        By,
        np.repeat(Ay, ANCHOR_REPEATS)
    ])
)

assert sha() == SHA

print("\nALL EXPERIMENTS FINISHED")
print("SHA256:", sha())
print("PRODUCTION MODEL UNCHANGED")
print("NO MODEL FILES WRITTEN")
