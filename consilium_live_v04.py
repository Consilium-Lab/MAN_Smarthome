#!/usr/bin/env python3
"""Consilium LIVE v0.4: три спеціалізовані MLP = один Consilium."""

import json
import os
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from consilium_router_v04 import classify_event

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/consilium_live_v04.jsonl"
INPUTS = [
    ROOT / "results/mqtt_events.jsonl",
    ROOT / "results/network_events.jsonl",
]

if os.environ.get("MAN_NETWORK_V3") == "1":
    INPUTS.append(
        ROOT / "results/network_events_v3_experiment.jsonl"
    )

MERGE_DELAY = 1.0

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



def verified_port_scan_observation(event):
    obs = event.get("observations") or {}
    source = event.get("source") or {}
    network = event.get("network") or {}

    count = obs.get("unique_port_count")
    syn = obs.get("syn_packet_count")

    return (
        event.get("scenario") == "port_scan"
        and source.get("type") == "live"
        and source.get("experimental") is True
        and network.get("client_ip") == "127.0.0.1"
        and network.get("target_ip") == "127.0.0.1"
        and event.get("detected_rules") == []
        and obs.get("window_complete") is True
        and obs.get("port_scan_overlap_verified") is True
        and obs.get("rule_triggered") is False
        and obs.get("port_threshold") == 5
        and obs.get("time_window_seconds") == 15.0
        and obs.get("verification_window_seconds") == 15.0
        and type(count) is int
        and 1 <= count < 5
        and type(syn) is int
        and syn >= count
    )


def analyze(event, event_ids, rules):
    """Класифікувати одну об'єднану подію через маршрутизатор."""
    local = classify_event(event)

    rule_alerts = [
        rule for rule in rules
        if rule != "SENSOR_OBSERVATION"
    ]

    disagreement = None
    if (
        local.get("status") == "ok"
        and local.get("label_type") == "anomaly"
    ):
        disagreement = (
            bool(rule_alerts)
            and local["prediction"] == 0
        )

        if (
            local.get("model_id") == "legacy"
            and local.get("scenario") == "port_scan"
            and verified_port_scan_observation(event)
        ):
            disagreement = local["prediction"] == 1

    result = {
        **local,
        "event_id": event_ids[0],
        "source_event_ids": list(event_ids),
        "model": "Consilium v0.4",
        "detected_rules": list(rules),
        "disagreement": disagreement,
        "cloud_ai": {"status": "not_connected"},
    }

    if local.get("status") != "ok":
        observations = event.get("observations") or {}
        mqtt = event.get("mqtt") or {}
        result["mqtt_topic"] = mqtt.get("topic")
        result["sensor_type"] = (
            observations.get("sensor_type")
            if isinstance(observations, dict)
            else None
        )

    with OUTPUT.open("a", encoding="utf-8") as out:
        out.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )

    scenario = result.get("scenario") or "unknown"

    scenario_titles = {
        "temperature": "ТЕМПЕРАТУРА",
        "door": "ДВЕРІ",
        "light": "ОСВІТЛЕННЯ",
        "motion": "РУХ",
        "port_scan": "СКАНУВАННЯ ПОРТІВ",
        "syn_flood": "SYN FLOOD",
        "beaconing": "BEACONING",
    }

    title = scenario_titles.get(scenario, str(scenario).upper())

    print(
        f"\n============ {title} | CONSILIUM v0.4 ============\n"
        f"[CONSILIUM v0.4] {result['event_id']} | "
        f"model={result.get('model_id')} | "
        f"scenario={result.get('scenario')} | "
        f"label={result.get('label')} | "
        f"status={result.get('status')} | "
        f"merged={len(event_ids)} | "
        f"disagreement={result.get('disagreement')}\n"
        "************************************************",
        flush=True,
    )


print("=== CONSILIUM LIVE v0.4 ===", flush=True)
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

                        # Об'єднуємо observations з усіх
                        # записів одного MQTT-повідомлення.
                        incoming = event.get("observations")
                        if isinstance(incoming, dict):
                            collected = item["event"].get(
                                "observations"
                            )
                            if not isinstance(collected, dict):
                                collected = {}
                                item["event"]["observations"] = collected

                            for name, value in incoming.items():
                                if (
                                    name not in collected
                                    or collected[name] is None
                                ):
                                    collected[name] = value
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
