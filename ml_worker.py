
#!/usr/bin/env python3
"""
MAN Smart Home — ML Worker v0.1

Повний JSON -> перевірка -> ознаки MLP
                         -> компактний JSON для Cloud AI

Shadow Mode: рішення Network Guard не змінюються.
"""

import argparse
import json
import math
import pickle
from datetime import datetime, timezone
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "results" / "network_events.jsonl"
DEFAULT_OUTPUT = BASE_DIR / "results" / "ml_worker_results.jsonl"
DEFAULT_MODEL = BASE_DIR / "models" / "mlp_seed11.pkl"

def display_path(path):
    """Скорочує шлях лише для відображення."""
    path = Path(path)
    try:
        return path.relative_to(BASE_DIR)
    except ValueError:
        return path


FEATURE_NAMES = [
    "ports",
    "syn",
    "window",
    "syn_per_second",
    "authorized",
]

def load_mlp_model(model_path=DEFAULT_MODEL):
    """Завантажує довірену локальну MLP без повторного навчання."""

    if not model_path.is_file():
        raise FileNotFoundError(
            f"MLP model not found: {model_path}"
        )

    with model_path.open("rb") as file:
        model = pickle.load(file)

    if model.n_features_in_ != len(FEATURE_NAMES):
        raise ValueError(
            "MLP feature count does not match worker configuration"
        )

    print(f"[MLP] Модель завантажена: {display_path(model_path)}", flush=True)

    return model

def now_iso():
    return datetime.now(timezone.utc).isoformat()


def valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def extract_event(event):
    """Витягує ознаки з повного JSON без вигадування даних."""

    observations = event.get("observations") or {}

    ports = observations.get("unique_port_count")
    syn = observations.get("syn_packet_count")
    window = observations.get("time_window_seconds")

    # Дозвіл повинен надходити з довіреного джерела.
    authorization = event.get("authorization") or {}
    authorized = authorization.get("authorized")

    missing = []

    if not isinstance(ports, int) or isinstance(ports, bool) or ports < 0:
        missing.append("observations.unique_port_count")

    if not isinstance(syn, int) or isinstance(syn, bool) or syn < 0:
        missing.append("observations.syn_packet_count")

    if not valid_number(window) or window <= 0:
        missing.append("observations.time_window_seconds")

    if not isinstance(authorized, bool):
        missing.append("authorization.authorized")

    # Для MLP використовуємо лише повні й коректні дані.
    features = None

    if not missing:
        features = [
            float(ports),
            float(syn),
            float(window),
            float(syn / window),
            float(int(authorized)),
        ]

    # Для Cloud AI допускаємо неповні події.
    cloud_event = {
        "event_id": event.get("event_id"),
        "network": event.get("network"),
        "ports": ports,
        "syn_count": syn,
        "window_seconds": window,
        "authorized": authorized,
        "detected_rules": event.get("detected_rules", []),
    }

    return features, cloud_event, missing



def process_event(event, model=None):
    features, cloud_event, missing = extract_event(event)

    prediction = None
    p_suspicious = None

    if features is None:
        mlp_status = "skipped_missing_features"

    elif model is None:
        mlp_status = "ready_for_model"

    else:
        prediction = int(model.predict([features])[0])

        probabilities = model.predict_proba([features])[0]
        classes = list(model.classes_)
        suspicious_index = classes.index(1)

        p_suspicious = float(
            probabilities[suspicious_index]
        )

        mlp_status = "predicted"

    return {
        "event_id": event.get("event_id"),
        "processed_at": now_iso(),
        "mode": "shadow",
        "mlp": {
            "status": mlp_status,
            "feature_names": FEATURE_NAMES,
            "features": features,
            "missing_fields": missing,
            "prediction": prediction,
            "p_suspicious": p_suspicious,
        },
        "cloud_ai": {
            "status": "prepared_not_sent",
            "event": cloud_event,
        },
    }




def process_file(input_path, output_path):
    model = load_mlp_model()
    if not input_path.exists():
        print(f"[ERROR] Файл не знайдено: {display_path(input_path)}")
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    ready = 0
    skipped = 0
    invalid = 0

    with input_path.open("r", encoding="utf-8") as source:
        with output_path.open("w", encoding="utf-8") as target:

            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue

                try:
                    event = json.loads(line)

                    if not isinstance(event, dict):
                        raise ValueError("JSON event must be an object")

                    result = process_event(event, model)

                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    invalid += 1
                    print(f"[WARNING] Рядок {line_number}: {exc}")
                    continue

                target.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )

                total += 1

                if result["mlp"]["status"] =="predicted" :
                    ready += 1
                else:
                    skipped += 1

                print(
                    f"[WORKER] {result['event_id']} | "
                    f"MLP={result['mlp']['status']} | "
                    f"Cloud={result['cloud_ai']['status']}"
                )

    print("\n=== ML WORKER SUMMARY ===")
    print("Оброблено:", total)
    print("Готові для MLP:", ready)
    print("Пропущені MLP:", skipped)
    print("Некоректні JSON:", invalid)
    print("Результат:", display_path(output_path))

    return 0

def process_live(input_path, output_path):
    import time

    input_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)


    existed_at_start = input_path.exists()

    model = load_mlp_model()
    print("[ML WORKER] LIVE mode started", flush=True)
    print(f"[ML WORKER] Watching: {display_path(input_path)}", flush=True)


    while not input_path.exists():
        time.sleep(0.5)

    with input_path.open("r", encoding="utf-8") as source:
        if existed_at_start:
            source.seek(0, 2)
        else:
            source.seek(0)
        with output_path.open("a", encoding="utf-8") as target:
            while True:
                line = source.readline()

                if not line:
                    time.sleep(0.3)
                    continue

                try:
                    event = json.loads(line)

                    if not isinstance(event, dict):
                        raise ValueError("JSON event must be an object")

                    result = process_event(event, model)

                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    print(f"[ML WORKER WARNING] {exc}", flush=True)
                    continue

                target.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )
                target.flush()

                print(
                    f"[ML WORKER] {result['event_id']} | "
                    f"MLP={result['mlp']['status']} | "
                    f"prediction={result['mlp']['prediction']}",
                    flush=True
                )

def main():
    parser = argparse.ArgumentParser(
        description="MAN Smart Home ML Worker"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    parser.add_argument(
        "--follow",
        action="store_true",
        help="Безперервно обробляти нові JSONL-події"
    )

    args = parser.parse_args()

    if args.follow:
        return process_live(args.input, args.output)

    return process_file(args.input, args.output)

if __name__ == "__main__":
    raise SystemExit(main())
