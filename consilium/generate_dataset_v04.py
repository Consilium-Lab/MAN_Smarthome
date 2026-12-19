
import csv
import random
import sys
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from feature_extractor_v04 import (
    FEATURE_NAMES, extract_features
)

rng = random.Random(204)
core_rows = []
beacon_rows = []

def add_core(name, label, features):
    assert len(features) == len(FEATURE_NAMES)
    core_rows.append([*features, label, name])

def sensor(name, label):
    obs = {}

    if name == "temperature":
        if label == 0:
            value = round(rng.uniform(16, 30), 2)
        elif rng.random() < 0.5:
            value = round(rng.uniform(-100, -30), 2)
        else:
            value = round(rng.uniform(86, 130), 2)
        obs = {"temperature": value, "armed": rng.randint(0, 1)}

    elif name == "light":
        if label == 1:
            if rng.random() < 0.8:
                obs = {
                    "light": round(rng.uniform(100, 800), 2),
                    "armed": 1,
                    "light_expected_off": 1
                }
            else:
                obs = {
                    "light": round(rng.uniform(801, 1200), 2),
                    "armed": rng.randint(0, 1),
                    "light_expected_off": 0
                }
        else:
            variant = rng.randrange(3)
            if variant == 0:
                obs = {
                    "light": round(rng.uniform(0, 99), 2),
                    "armed": 1,
                    "light_expected_off": 1
                }
            elif variant == 1:
                obs = {
                    "light": round(rng.uniform(100, 800), 2),
                    "armed": 0
                }
            else:
                obs = {
                    "light": round(rng.uniform(100, 800), 2),
                    "armed": 1,
                    "light_expected_off": 0
                }

    elif name in ("door", "motion"):
        if label == 1:
            value, armed = 1, 1
        else:
            value, armed = rng.choice([
                (0, 0), (0, 1), (1, 0)
            ])
        obs = {name: value, "armed": armed}

    event = {
        "event_id": "MQTT-SYNTHETIC-V04",
        "mqtt": {"topic": "home/" + name},
        "observations": obs
    }
    return extract_features(event)

def network(name, label):
    # Числові вектори створюємо без підстановки
    # правила тривоги у нормальні мережеві події.
    if name == "port_scan":
        count = rng.randint(5, 15) if label else rng.randint(1, 4)
        base = [
            2.0, 1.0, 0.0, 0.0,
            float(count), 1.0,
            0.0, 0.0, 15.0, 1.0
        ]
    else:
        count = rng.randint(20, 60) if label else rng.randint(1, 19)
        base = [
            2.0, 2.0, 0.0, 0.0,
            0.0, 0.0,
            float(count), 1.0, 10.0, 1.0
        ]

    return base + [0.0] * 10

SCENARIOS = (
    "temperature", "light", "door",
    "motion", "port_scan", "syn_flood"
)

for name in SCENARIOS:
    for label in (0, 1):
        for _ in range(100):
            if name in ("port_scan", "syn_flood"):
                features = network(name, label)
            else:
                features = sensor(name, label)
            add_core(name, label, features)

for label in (0, 1):
    for _ in range(200):
        count = rng.randint(5, 12)
        mean = round(rng.uniform(0.5, 4.0), 5)

        # 1 = REGULAR, 0 = IRREGULAR
        if label == 1:
            cv = round(rng.uniform(0.001, 0.07), 6)
        else:
            cv = round(rng.uniform(0.55, 1.2), 6)

        event = {
            "event_id": "NET-SYNTHETIC-V04",
            "observations": {
                "connection_count": count,
                "mean_interval_seconds": mean,
                "interval_cv": cv,
            }
        }

        features = extract_features(event)
        assert features is not None
        assert len(features) == len(FEATURE_NAMES)
        beacon_rows.append([*features, label, "beaconing"])

def verify(rows):
    labels = defaultdict(set)
    for row in rows:
        labels[tuple(row[:-2])].add(row[-2])

    conflicts = sum(len(v) > 1 for v in labels.values())
    assert conflicts == 0, "Суперечливі мітки!"

    return len(labels)

core_unique = verify(core_rows)
beacon_unique = verify(beacon_rows)

rng.shuffle(core_rows)
rng.shuffle(beacon_rows)

outputs = [
    (ROOT / "consilium/data/synthetic_v04_core.csv", core_rows),
    (ROOT / "consilium/data/synthetic_v04_beacon.csv", beacon_rows)
]

for path, rows in outputs:
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([*FEATURE_NAMES, "label", "scenario"])
        writer.writerows(rows)

print("=== CONSILIUM v0.4: НАВЧАЛЬНІ НАБОРИ ===")
print("Кількість ознак:", len(FEATURE_NAMES))
print("Основний набір:", len(core_rows))
print("Унікальних векторів:", core_unique)
print("Beaconing:", len(beacon_rows))
print("Унікальних векторів:", beacon_unique)
print("Суперечливі мітки: 0")

print("\nОсновний набір:")
for name in SCENARIOS:
    c = Counter(r[-2] for r in core_rows if r[-1] == name)
    print(name, "NORMAL=", c[0], "ANOMALY=", c[1])

print("\nBeaconing: REGULAR=200, IRREGULAR=200")
print("Створення завершено. v0.3 не змінено.")
