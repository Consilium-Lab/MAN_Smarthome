import csv
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[2]

with (ROOT / "consilium/data/synthetic_v01.csv").open(
    newline="", encoding="utf-8"
) as f:
    rows = list(csv.DictReader(f))

names = list(rows[0].keys())[:-2]
X = [[float(r[k]) for k in names] for r in rows]
y = [int(r["label"]) for r in rows]

model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        max_iter=1000,
        random_state=156,
        early_stopping=False,
        n_iter_no_change=20,
    ),
)

model.fit(X, y)

print("=== CONSILIUM: НЕЗАЛЕЖНІ ЗНАЧЕННЯ LIGHT ===")
print(f"{'Значення':>10} {'Очікується':>12} {'MLP':>6} {'P(1)':>8}")

for value in [
    700, 750, 790, 795, 799,
    800, 801, 805, 806, 810,
    820, 850, 900, 1000
]:
    event = {
        "source_type": 1,
        "scenario_id": 2,
        "sensor_value": value,
        "sensor_present": 1,
        "unique_port_count": 0,
        "ports_present": 0,
        "syn_count": 0,
        "syn_present": 0,
        "time_window_seconds": 0,
        "window_present": 0,
    }

    features = [[event[k] for k in names]]
    pred = int(model.predict(features)[0])
    probability = model.predict_proba(features)[0][
        list(model.classes_).index(1)
    ]
    expected = int(value > 800)

    print(
        f"{value:10.2f} {expected:12} "
        f"{pred:6} {probability:8.3f}"
    )

print("Модель НЕ збережена")
