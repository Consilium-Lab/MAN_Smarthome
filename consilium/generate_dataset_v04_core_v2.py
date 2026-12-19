
import csv
import random
import sys
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from feature_extractor_v04_core_v2 import (
    FEATURE_NAMES, extract_features
)

rng = random.Random(205)
rows = []

def add(name, label, obs=None, count=None):
    if obs is not None:
        event = {
            "event_id": "MQTT-SYNTHETIC-V04",
            "mqtt": {"topic": "home/" + name},
            "observations": obs,
        }
        features = extract_features(event)
    elif name == "port_scan":
        features = [
            2.0, 1.0, 0.0, 0.0,
            float(count), 1.0,
            0.0, 0.0, 15.0, 1.0,
        ] + [0.0] * (len(FEATURE_NAMES) - 10)
    else:
        features = [
            2.0, 2.0, 0.0, 0.0,
            0.0, 0.0,
            float(count), 1.0, 10.0, 1.0,
        ] + [0.0] * (len(FEATURE_NAMES) - 10)

    assert features is not None
    assert len(features) == len(FEATURE_NAMES)
    rows.append([*features, label, name])

for i in range(100):
    # Температура: правило < -40 або > 85.
    if i % 3 == 0:
        normal_temp = rng.uniform(16, 30)
    elif i % 3 == 1:
        normal_temp = rng.uniform(-40, 15)
    else:
        normal_temp = rng.uniform(30, 85)

    add("temperature", 0, {
        "temperature": round(normal_temp, 2),
        "armed": rng.randint(0, 1),
    })

    anomaly_temp = (
        rng.uniform(-55, -40.1)
        if i % 2 == 0
        else rng.uniform(85.1, 100)
    )
    add("temperature", 1, {
        "temperature": round(anomaly_temp, 2),
        "armed": rng.randint(0, 1),
    })

    # Світло: аномалія тільки в заданому контексті.
    if i % 3 == 0:
        normal_light = {
            "light": round(rng.uniform(0, 99), 2),
            "armed": 1,
            "light_expected_off": 1,
        }
    elif i % 3 == 1:
        normal_light = {
            "light": round(rng.uniform(100, 1000), 2),
            "armed": 0,
            "light_expected_off": 1,
        }
    else:
        normal_light = {
            "light": round(rng.uniform(100, 1000), 2),
            "armed": 1,
            "light_expected_off": 0,
        }

    add("light", 0, normal_light)
    add("light", 1, {
        "light": round(rng.uniform(100, 800), 2),
        "armed": 1,
        "light_expected_off": 1,
    })

    for name in ("door", "motion"):
        normal_state = (
            (0, 0), (0, 1), (1, 0)
        )[i % 3]

        add(name, 0, {
            name: normal_state[0],
            "armed": normal_state[1],
        })
        add(name, 1, {
            name: 1,
            "armed": 1,
        })

    add("port_scan", 0, count=rng.randint(1, 4))
    add("port_scan", 1, count=rng.randint(5, 15))

    add("syn_flood", 0, count=rng.randint(1, 19))
    add("syn_flood", 1, count=rng.randint(20, 60))

rng.shuffle(rows)

labels = defaultdict(set)
counts = defaultdict(Counter)

for row in rows:
    labels[tuple(row[:-2])].add(row[-2])
    counts[row[-1]][row[-2]] += 1

conflicts = sum(len(v) > 1 for v in labels.values())
assert conflicts == 0

output = ROOT / "consilium/data/synthetic_v04_core_v2.csv"

with output.open("x", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([*FEATURE_NAMES, "label", "scenario"])
    writer.writerows(rows)

print("=== КРОК 292.52: CORE v2 ===")
print("Файл:", output)
print("Прикладів:", len(rows))
print("Ознак:", len(FEATURE_NAMES))
print("Унікальних векторів:", len(labels))
print("Суперечливих міток:", conflicts)

for name in sorted(counts):
    print(
        name,
        "NORMAL:", counts[name][0],
        "ANOMALY:", counts[name][1]
    )

print("Температурні межі узгоджено: < -40 або > 85")
print("Світлове правило узгоджено: OK")
print("Контекстні ознаки додано: OK")
print("Старі моделі не змінено.")
