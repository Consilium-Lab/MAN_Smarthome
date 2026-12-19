
import csv
import json
import os
import hashlib
import tempfile
import numpy as np

from pathlib import Path
from datetime import datetime

from consilium_router_v04 import (
    _growth_v3_config,
    _load_growth_v3,
    GROWTH_BASE_SHA,
)

from context_growth_runtime_v3 import ContextGraphV3
from context_growth_trainer import train_growth
from feature_extractor_v04_core_v2 import extract_features

ROOT = Path(__file__).resolve().parent

def display_path(path):
    """Скорочує шлях лише для відображення."""
    path = Path(path)
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path



def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_approved_growth(event_id):

    print("\n========== STRUCTURAL LEARNING ==========")

    flag = ROOT / "results/context_growth_active.flag"
    journal = ROOT / "results/mlp_approved_training_v04.jsonl"
    base = ROOT / "models/consilium_v04_context.joblib"

    flag_before = flag.read_bytes()

    parent_path, parent_sha, count = _growth_v3_config()

    assert sha(parent_path) == parent_sha
    assert sha(base) == GROWTH_BASE_SHA

    parent = _load_growth_v3(
        parent_path, parent_sha, count
    )

    rows = [
        json.loads(s)
        for s in journal.read_text().splitlines()
        if s.strip()
    ]

    matches = [
        r for r in rows
        if r.get("event_id") == event_id
        and r.get("training_approved") is True
    ]

    assert len(matches) == 1

    approved = matches[0]

    if (
        approved.get("model_id") != "context"
        or approved.get("scenario") != "light"
        or approved.get("label") != 1
        or approved.get("label_source")
            != "gemini_review_human_approved"
        or approved.get("feature_names")
            != parent.feature_names
    ):
        print("STOP: Unsupported structural learning task.")
        return

    x = np.asarray([approved["features"]], dtype=float)

    assert x.shape == (1, len(parent.feature_names))
    assert np.isfinite(x).all()

    value = float(x[0, parent.idx["sensor_value"]])

    assert float(
        approved["original_event"]["observations"]["light"]
    ) == value

    if value >= 0:
        print("STOP: This task supports negative light values.")
        return

    old = parent.forward(x)

    if int(old["prediction"][0]) == 1:
        print("ALREADY LEARNED: No expansion required.")
        return

    negative = sorted(set(
        float(r["features"][parent.idx["sensor_value"]])
        for r in rows
        if r.get("model_id") == "context"
        and r.get("scenario") == "light"
        and r.get("training_approved") is True
        and r.get("label") == 1
        and r.get("feature_names") == parent.feature_names
        and float(r["features"][parent.idx["sensor_value"]]) < 0
    ))

    normal = [
        0, 0.00001, 0.0001, 0.001,
        0.005, 0.05, 0.2
    ]

    print("Event:", event_id)
    print("Human approval: CONFIRMED")
    print("Active parameters:", parent.parameter_count)
    print("Sensor value:", value)
    print("Before:", float(old["final_score"][0]))
    print("Approved negative values:", negative)
    print("Synthetic normal values:", normal)

    def load_csv(relative, context_only=False):

        with (ROOT / relative).open() as f:
            data = list(csv.DictReader(f))

        X = np.asarray([
            [float(r[n]) for n in parent.feature_names]
            for r in data
        ])

        if context_only:
            X = X[
                (X[:, parent.idx["source_type"]] == 1)
                & np.isin(
                    X[:, parent.idx["scenario_id"]],
                    [2, 3, 4]
                )
            ]

        return X

    history = load_csv(
        "consilium/data/holdout_b0_v01/"
        "context_holdout_b0_v01.csv"
    )

    original = load_csv(
        "consilium/data/synthetic_v04_core_v2.csv",
        context_only=True
    )

    live = json.loads((ROOT /
        "results/context_growth_J5_20261127_102443.json"
    ).read_text())

    live_X = np.asarray([
        r["event"]["features"]
        for r in live["tests"]
    ])

    def features(v, a, o):

        return extract_features({
            "event_id": "MQTT-growth-diagnostic",
            "mqtt": {
                "topic": "smarthome/sensors/light"
            },
            "observations": {
                "light": v,
                "armed": a,
                "light_expected_off": o,
                "light_expected_state":
                    "OFF" if o else "ON"
            },
            "detected_rules": []
        })

    controls_X = np.asarray([
        features(v, a, o)
        for v in [
            0, 0.00001, 0.0001, 0.001,
            1, 50, 99.95, 250
        ]
        for a in (0, 1)
        for o in (0, 1)
    ])

    fresh = np.asarray([
        features(v, a, o)
        for v in [
            -0.00009, -0.00007, -0.00005
        ]
        for a in (0, 1)
        for o in (0, 1)
    ])

    labels = np.ones(len(fresh), dtype=int)

    gain = int(np.sum(
        parent.forward(fresh)["prediction"] != labels
    ))

    candidate, report = train_growth(
        parent=parent,
        branch_id="light_precision_" + event_id.replace("-", "_"),
        feature_name="sensor_value",
        gate=[1, 4, 1],
        training_values=negative + normal,
        training_labels=[1]*len(negative) + [0]*len(normal),

        variants=[
            ("asinh", 10.0 ** (-i))
            for i in range(4, 11)
        ],

        controls=[
            ("historical_holdout", history),
            ("original_context_data", original),
            ("active_live_J5", live_X),
            ("nonnegative_light_controls", controls_X)
        ],

        targets=[
            ("gemini_approved_event", x, [1], 1, 1),
            (
                "small_negative_values",
                fresh, labels, gain, len(fresh)
            )
        ],

        branch_checks=[
            (
                "near_zero_contrast",
                [
                    -0.000085, -0.00006, 0,
                    0.000025, 0.00015, 0.002
                ],
                [1, 1, 0, 0, 0, 0],
                6
            )
        ]
    )

    out = ROOT / "results" / (
        "context_growth_integrated_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + "_" + event_id
    )

    out.mkdir(exist_ok=False)

    report["approved_event_id"] = event_id
    report["parent_sha256"] = parent_sha
    report["approved_record"] = approved

    report_path = out / "report.json"

    if candidate is None or not report["accepted"]:

        report_path.write_text(
            json.dumps(report, indent=2, default=str)
        )

        print("ALL CANDIDATES REJECTED")
        print("PRODUCTION UNCHANGED")
        return

    assert candidate.parameter_count == count + 2

    new = candidate.forward(x)

    assert int(new["prediction"][0]) == 1

    graph_path = out / "context_candidate.npz"
    candidate.save(graph_path)

    loaded = ContextGraphV3.load(graph_path)

    assert np.array_equal(
        loaded.forward(x)["final_score"],
        new["final_score"]
    )

    digest = sha(graph_path)

    report["candidate_sha256"] = digest
    report["before_score"] = float(old["final_score"][0])
    report["after_score"] = float(new["final_score"][0])

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            default=str
        )
    )

    print("\n========== LEARNING RESULT ==========")

    for r in report["results"]:
        print(
            "Candidate:", r.get("number"),
            "| Scale:", r.get("scale"),
            "| Weight:", r.get("weight"),
            "| Bias:", r.get("bias"),
            "| Accepted:", r.get("accepted")
        )

    print("CANDIDATE ACCEPTED")
    print("REGRESSION CONTROL: PASSED")
    print("PRESERVED PARAMETERS:", count)
    print("NEW PARAMETERS: 2")
    print("CONTEXT:", count, "->", candidate.parameter_count)
    print("BEFORE: NORMAL", report["before_score"])
    print("AFTER: ANOMALY", report["after_score"])
    print("REPORT:", display_path(report_path))

    answer = input(
        "\nActivate trained Context? [yes/no]: "
    ).strip().lower()

    if answer != "yes":
        print("CANDIDATE SAVED. PRODUCTION UNCHANGED.")
        return

    assert flag.read_bytes() == flag_before
    assert sha(parent_path) == parent_sha
    assert sha(base) == GROWTH_BASE_SHA
    assert sha(graph_path) == digest

    manifest = {
        "graph_path": str(graph_path.relative_to(ROOT)),
        "graph_sha256": digest,
        "parameter_count": candidate.parameter_count,
        "parent_sha256": parent_sha,
        "approved_event_id": event_id,
        "human_approved_deployment": True
    }

    (out / "previous_activation.flag").write_bytes(
        flag_before
    )

    fd, temporary = tempfile.mkstemp(dir=flag.parent)

    try:
        with os.fdopen(fd, "w") as f:
            json.dump(manifest, f, indent=2)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temporary, flag)

    finally:
        Path(temporary).unlink(missing_ok=True)

    print("\n========== DEPLOYMENT ==========")
    print("NEW CONTEXT ACTIVATED:", candidate.parameter_count)
    print("PREVIOUS GRAPH PRESERVED")
    print("BASE MLP WEIGHTS UNCHANGED")
    print("HUMAN APPROVAL: CONFIRMED")
    print("READY FOR LIVE VERIFICATION")
    print("================================")
