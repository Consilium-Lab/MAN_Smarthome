import csv
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from feature_extractor import FEATURE_NAMES
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
)

path = ROOT / "consilium/data/synthetic_v01.csv"

with path.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

X = [
    [float(row[name]) for name in FEATURE_NAMES]
    for row in rows
]
y = [int(row["label"]) for row in rows]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=156,
    stratify=y,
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

print("=== CONSILIUM EXPERIMENT 01 ===")
print("Навчальних:", len(X_train))
print("Тестових:", len(X_test))
print("Архітектура: 10 -> 16 -> 8 -> 1")
print("Ітерацій:", model[-1].n_iter_)
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Balanced accuracy:",
      round(balanced_accuracy_score(y_test, pred), 4))
print("Матриця помилок:")
print(confusion_matrix(y_test, pred))
print("Звіт:")
print(classification_report(y_test, pred, zero_division=0))

print("\n=== ПРОПУЩЕНІ АНОМАЛІЇ ===")
test_indices = train_test_split(
    list(range(len(rows))),
    test_size=0.25,
    random_state=156,
    stratify=y,
)[1]

for index, actual, predicted in zip(test_indices, y_test, pred):
    if actual == 1 and predicted == 0:
        row = rows[index]
        print(
            "Сценарій:", row["scenario"],
            "| Ознаки:",
            {name: row[name] for name in FEATURE_NAMES},
            "| Очікувалось: 1",
            "| Прогноз: 0",
        )

print("Модель поки НЕ збережена")

