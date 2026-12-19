#!/usr/bin/env python3
"""Consilium LIVE v0.3: обробка MQTT і мережевих подій."""

import json
import os
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import joblib
from feature_extractor import extract_features, extract_scenario

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/consilium_v03.joblib"
OUTPUT = ROOT / "results/consilium_live.jsonl"
INPUTS = [
    ROOT / "results/mqtt_events.jsonl",
    ROOT / "results/network_events.jsonl",
]

MERGE_DELAY = 1.0

model = joblib.load(MODEL)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

PROCESS_HISTORY = os.getenv("CONSILIUM_PROCESS_HISTORY", "0") == "1"

positions = {
    p: 0 if PROCESS_HISTORY else (p.stat().st_size if p.exists() else 0)
    for p in INPUTS
}

pending = {}


def load_processed_ids():
    processed = set()

    if not OUTPUT.exists():
        return processed

    with OUTPUT.open("r", encoding="utf-8") as source:
        for line in source:
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                continue

            processed.update(result.get("source_event_ids") or [])

            if result.get("event_id"):
                processed.add(result["event_id"])

    return processed


processed_ids = load_processed_ids()


def mqtt_key(event):
    # Group events originating from the same MQTT packet.
    # Observations may differ between sensor and context rules.
    net = event.get("network") or {}
    mqtt = event.get("mqtt") or {}

    return (
        event.get("timestamp"),
        net.get("client_ip"),
        net.get("client_port"),
        net.get("broker_ip"),
        net.get("broker_port"),
        mqtt.get("topic"),
    )


def analyze(event, event_ids, rules):
    scenario = extract_scenario(event)
    features = extract_features(event) if scenario is not None else None

    if scenario is None or features is None:
        observations = event.get("observations") or {}
        mqtt = event.get("mqtt") or {}

        result = {
            "event_id": event_ids[0],
            "source_event_ids": event_ids,
            "status": "unsupported",
            "scenario": scenario["scenario"] if scenario else None,
            "model": "Consilium v0.3",
            "prediction": None,
            "anomaly_probability": None,
            "detected_rules": rules,
            "reason": (
                "unsupported_scenario"
                if scenario is None else "unsupported_features"
            ),
            "mqtt_topic": mqtt.get("topic"),
            "sensor_type": observations.get("sensor_type"),
            "disagreement": None,
            "cloud_ai": {"status": "not_connected"},
        }

        with OUTPUT.open("a", encoding="utf-8") as out:
            out.write(json.dumps(result, ensure_ascii=False) + "\n")

        print(
            f"[CONSILIUM] {result['event_id']} | "
            f"UNSUPPORTED | reason={result['reason']} | "
            f"merged={len(event_ids)}",
            flush=True,
        )
        return

    prediction = int(model.predict([features])[0])
    probability = float(
        model.predict_proba([features])[0][
            list(model.classes_).index(1)
        ]
    )

    rule_alerts = [
        r for r in rules
        if r not in ("SENSOR_OBSERVATION",)
    ]
    disagreement = bool(rule_alerts) and prediction == 0

    result = {
        "event_id": event_ids[0],
        "source_event_ids": event_ids,
        "scenario": scenario["scenario"],
        "model": "Consilium v0.3",
        "prediction": prediction,
        "anomaly_probability": probability,
        "detected_rules": rules,
        "disagreement": disagreement,
        "cloud_ai": {"status": "not_connected"},
    }

    with OUTPUT.open("a", encoding="utf-8") as out:
        out.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(
        f"[CONSILIUM] {result['event_id']} | "
        f"{result['scenario']} | "
        f"prediction={prediction} | "
        f"P={probability:.3f} | "
        f"rules={rules} | "
        f"merged={len(event_ids)}",
        flush=True,
    )


print("=== CONSILIUM LIVE v0.3 ===", flush=True)
print("Очікування MQTT і NETWORK подій...", flush=True)
print("[GEMINI] g + Enter — відкрити меню Gemini", flush=True)
print("Для зупинки: Ctrl+C", flush=True)

try:
    while True:
        for path in INPUTS:
            if not path.exists():
                continue

            if path.stat().st_size < positions[path]:
                positions[path] = 0

            with path.open("r", encoding="utf-8") as source:
                source.seek(positions[path])

                while True:
                    start = source.tell()
                    line = source.readline()

                    if not line:
                        break

                    if not line.endswith("\n"):
                        source.seek(start)
                        break

                    positions[path] = source.tell()

                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    event_id = event.get("event_id") or ""

                    if not event_id or event_id in processed_ids:
                        continue

                    processed_ids.add(event_id)

                    if event_id.startswith("MQTT-"):
                        key = mqtt_key(event)

                        if key not in pending:
                            pending[key] = {
                                "event": event,
                                "ids": [],
                                "rules": [],
                                "created": time.monotonic(),
                            }

                        item = pending[key]
                        if event_id not in item["ids"]:
                            item["ids"].append(event_id)

                        for rule in event.get("detected_rules") or []:
                            if rule not in item["rules"]:
                                item["rules"].append(rule)

                    else:
                        analyze(
                            event,
                            [event_id],
                            event.get("detected_rules") or [],
                        )

        now = time.monotonic()
        ready = [
            key for key, item in pending.items()
            if now - item["created"] >= MERGE_DELAY
        ]

        for key in ready:
            item = pending.pop(key)
            analyze(item["event"], item["ids"], item["rules"])

        time.sleep(0.2)

except KeyboardInterrupt:
    for item in pending.values():
        analyze(item["event"], item["ids"], item["rules"])
    print("\nConsilium LIVE зупинено.")
