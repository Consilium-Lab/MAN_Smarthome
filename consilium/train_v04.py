
import csv
import json
import hashlib
import os
from pathlib import Path
from collections import Counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

JOBS = [
    (
        "core",
        ROOT / "consilium/data/synthetic_v04_core.csv",
        MODELS / "consilium_v04_core.joblib",
        (32, 16),
    ),
    (
        "beacon",
        ROOT / "consilium/data/synthetic_v04_beacon.csv",
        MODELS / "consilium_v04_beacon.joblib",
        (16, 8),
    ),
]

META = MODELS / "consilium_v04_training.json"

for _, _, path, _ in JOBS:
    if path.exists():
        raise SystemExit(f"Модель уже існує: {path}")
if META.exists():
    raise SystemExit(f"Метадані вже існують: {META}")

trained = []
metadata = {"version": "0.4", "models": {}}

for name, dataset, destination, layers in JOBS:
    with dataset.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Порожній набір: {dataset}")

    feature_names = [
        k for k in rows[0]
        if k not in ("label", "scenario")
    ]

    if len(feature_names) != 20:
        raise ValueError("Очікується 20 ознак")

    X = [
        [float(r[k]) for k in feature_names]
        for r in rows
    ]
    y = [int(r["label"]) for r in rows]

    if set(y) != {0, 1}:
        raise ValueError("Некоректні класи")

    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=layers,
            activation="relu",
            max_iter=1500,
            random_state=204,
            early_stopping=False,
        )
    )

    model.fit(X, y)
    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)
    matrix = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).tolist()

    checksum = hashlib.sha256(
        dataset.read_bytes()
    ).hexdigest()

    metadata["models"][name] = {
        "dataset": str(dataset.relative_to(ROOT)),
        "dataset_sha256": checksum,
        "features": feature_names,
        "samples": len(rows),
        "labels": dict(Counter(str(v) for v in y)),
        "hidden_layers": list(layers),
        "random_state": 204,
        "training_accuracy": float(accuracy),
        "training_confusion_matrix": matrix,
        "independent_validation": False,
        "note": "Training fit only, not test accuracy",
    }

    trained.append((name, destination, model))

    print(f"\n=== {name.upper()} ===")
    print("Навчальних прикладів:", len(rows))
    print("Ознак:", len(feature_names))
    print("Ітерацій:", model[-1].n_iter_)
    print("Accuracy на навчальних даних:", round(accuracy, 4))
    print("Матриця навчання:", matrix)

metadata["models"]["beacon"]["label_meaning"] = {
    "0": "IRREGULAR",
    "1": "REGULAR",
}
metadata["models"]["core"]["label_meaning"] = {
    "0": "NORMAL",
    "1": "ANOMALY",
}

for name, destination, model in trained:
    with destination.open("xb") as f:
        joblib.dump(model, f)
    print("Збережено:", destination)

with META.open("x", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print("\n=== CONSILIUM v0.4 ===")
print("Обидві моделі навчені та збережені.")
print("Метадані:", META)
print("Consilium v0.3 не змінено.")
print("Незалежна перевірка ще попереду.")
