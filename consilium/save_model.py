import csv
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "consilium/data/synthetic_v01.csv"
MODEL = ROOT / "models/consilium_v01.joblib"
META = ROOT / "models/consilium_v01.json"

with DATA.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

names = list(rows[0].keys())[:-2]
X = [[float(r[k]) for k in names] for r in rows]
y = [int(r["label"]) for r in rows]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=156, stratify=y
)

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

model.fit(X_train, y_train)
pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)
matrix = confusion_matrix(y_test, pred).tolist()

MODEL.parent.mkdir(parents=True, exist_ok=True)

if MODEL.exists() or META.exists():
    raise SystemExit("Модель уже існує. Перезапис заборонено.")

joblib.dump(model, MODEL)

metadata = {
    "name": "Consilium",
    "version": "0.1",
    "features": names,
    "scenarios": [
        "temperature", "light", "door",
        "motion", "port_scan", "syn_flood"
    ],
    "training_samples": len(X_train),
    "test_samples": len(X_test),
    "accuracy": accuracy,
    "confusion_matrix": matrix,
    "dataset": "synthetic_v01.csv",
    "limitations": [
        "Synthetic training and testing",
        "Door and motion have no positive examples",
        "Not validated on real cyberattacks"
    ]
}

META.write_text(
    json.dumps(metadata, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

loaded = joblib.load(MODEL)
assert (loaded.predict(X_test) == pred).all()

print("=== CONSILIUM v0.1 SAVED ===")
print("Модель:", MODEL)
print("Метадані:", META)
print("Ітерацій:", model[-1].n_iter_)
print("Accuracy:", round(accuracy, 4))
print("Матриця:", matrix)
print("Перевірка завантаження: OK")
print("Стара модель seed11 не змінена")
