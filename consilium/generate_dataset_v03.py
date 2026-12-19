#!/usr/bin/env python3
"""Consilium v0.3: контрольований синтетичний набір."""
import csv
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from feature_extractor import FEATURE_NAMES, extract_features

rng = random.Random(165)
rows = []

def add(name, value, label):
    topics = {
        "temperature": "home/temperature",
        "light": "home/light",
        "door": "home/door",
        "motion": "home/motion",
    }
    if name in topics:
        event = {
            "event_id": "MQTT-SYNTHETIC",
            "mqtt": {"topic": topics[name]},
            "observations": {name: value},
        }
    elif name == "port_scan":
        event = {
            "event_id": "NET-SYNTHETIC",
            "detected_rules": ["HUB_PORT_SCAN"],
            "observations": {
                "unique_port_count": value,
                "time_window_seconds": 15.0,
            },
        }
    else:
        event = {
            "event_id": "NET-SYNTHETIC",
            "detected_rules": ["SERVICE_CONNECTION_FLOOD"],
            "observations": {
                "syn_count": value,
                "time_window_seconds": 10.0,
            },
        }

    features = extract_features(event)
    if features is None:
        raise ValueError(f"Не розпізнано: {name}")

    rows.append([*features, int(label), name])

for _ in range(100):
    add("temperature", round(rng.uniform(16, 30), 2), 0)
    if _ % 2 == 0:
        add("temperature", round(rng.uniform(86, 130), 2), 1)
    else:
        add("temperature", round(rng.uniform(-100, -30), 2), 1)

    add("light", round(rng.uniform(0, 800), 2), 0)
    add("light", round(rng.uniform(801, 1200), 2), 1)

    add("door", rng.choice([0, 1]), 0)
    add("door", rng.choice([0, 1]), 0)

    add("motion", rng.choice([0, 1]), 0)
    add("motion", rng.choice([0, 1]), 0)

    add("port_scan", rng.randint(5, 8), 1)
    add("port_scan", rng.randint(12, 30), 1)

    add("syn_flood", rng.randint(20, 24), 1)
    add("syn_flood", rng.randint(40, 100), 1)

rng.shuffle(rows)

output = ROOT / "consilium/data/synthetic_v03.csv"
with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([*FEATURE_NAMES, "label", "scenario"])
    writer.writerows(rows)

print("Файл:", output)
print("Прикладів:", len(rows))
print("Ознак:", len(FEATURE_NAMES))
print("Мітки:", dict(Counter(row[-2] for row in rows)))
print("Сценарії:", dict(Counter(row[-1] for row in rows)))
print("OK: набір створено")
