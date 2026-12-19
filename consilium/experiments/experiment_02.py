import csv
import os
from pathlib import Path
from collections import defaultdict

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / "consilium/data/synthetic_v01.csv"

with path.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

feature_names = list(rows[0].keys())[:-2]
X = [[float(r[k]) for k in feature_names] for r in rows]
y = [int(r["label"]) for r in rows]
scenarios = [r["scenario"] for r in rows]

indices = list(range(len(rows)))
train, test = train_test_split(
    indices, test_size=0.25, random_state=156, stratify=y
)

model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        max_iter=500,
        random_state=156,
        early_stopping=True,
        n_iter_no_change=20,
    )
)

model.fit([X[i] for i in train], [y[i] for i in train])

stats = defaultdict(lambda: [0, 0, 0, 0])

for i in test:
    pred = int(model.predict([X[i]])[0])
    s = stats[scenarios[i]]
    s[0] += 1
    s[1] += pred != y[i]
    s[2] += y[i] == 0 and pred == 1
    s[3] += y[i] == 1 and pred == 0

print("=== CONSILIUM: ПОМИЛКИ ЗА СЦЕНАРІЯМИ ===")
print(f"{'Сценарій':15} {'Тестів':>7} {'Помилок':>8} {'FP':>5} {'FN':>5}")
for name, s in sorted(stats.items()):
    print(f"{name:15} {s[0]:7} {s[1]:8} {s[2]:5} {s[3]:5}")
print("FP = хибна тривога; FN = пропущена аномалія")
