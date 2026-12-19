#!/usr/bin/env python3
"""Manual cloud review of a Consilium event."""
import argparse
import time
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from gemini_client import analyze_event
from gemini_setup import key_available, configure_key
from gemini_compare_v04 import compare_reviews

ROOT = Path(__file__).resolve().parent

def display_path(path):
    """Скорочує шлях лише для відображення."""
    path = Path(path)
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


CONSILIUM = ROOT / "results/consilium_live_v04.jsonl"
SOURCES = [
    ROOT / "results/mqtt_events.jsonl",
    ROOT / "results/network_events.jsonl",
]

from os import environ as network_environ

if network_environ.get("MAN_NETWORK_V3") == "1":
    SOURCES.append(
        ROOT / "results/network_events_v3_experiment.jsonl"
    )
REVIEWS = ROOT / "results/gemini_reviews_v04.jsonl"


def find_event(path, event_id):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("event_id") == event_id:
                return item
    return None




def build_cloud_event(result):
    """Collect context from every merged source event."""
    source_ids = (
        result.get("source_event_ids")
        or [result.get("event_id")]
    )
    originals = []

    for source_id in source_ids:
        original = None
        for path in SOURCES:
            original = find_event(path, source_id)
            if original is not None:
                break

        if original is None:
            raise ValueError(
                f"Missing source event: {source_id}"
            )
        originals.append(original)

    if not originals:
        raise ValueError("No source events")

    observations = {}

    for original in originals:
        for key, value in (
            original.get("observations") or {}
        ).items():
            if key in ("evidence", "confidence"):
                continue

            if (
                key in observations
                and observations[key] != value
            ):
                raise ValueError(
                    f"Conflicting observation: {key}"
                )

            observations[key] = value

    cloud_event = dict(originals[0])
    cloud_event["observations"] = observations
    cloud_event["scenario"] = result["scenario"]
    cloud_event["detected_rules"] = (
        result.get("detected_rules") or []
    )

    return cloud_event


def has_successful_review(event_id):
    """Check whether Gemini already reviewed this event successfully."""
    if not REVIEWS.exists():
        return False

    with REVIEWS.open(encoding="utf-8") as source:
        for line in source:
            try:
                review = json.loads(line)
            except json.JSONDecodeError:
                continue

            if (
                review.get("event_id") == event_id
                and (review.get("cloud_ai") or {}).get("status") == "ok"
            ):
                return True

    return False



PENDING = ROOT / "results/gemini_pending_v04.jsonl"
MAX_PENDING = 300


def queue_pending_event(event_id, error_type):
    """Store an event for manually approved retry."""
    PENDING.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    if PENDING.exists():
        with PENDING.open(encoding="utf-8") as source:
            for line in source:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if (
                    item.get("event_id") == event_id
                    and item.get("status") == "pending"
                ):
                    return False

                if item.get("status") == "pending":
                    count += 1

    if count >= MAX_PENDING:
        print(f"QUEUE FULL: {count}/{MAX_PENDING}")
        return "full"

    pending = {
        "event_id": event_id,
        "reason": error_type,
        "status": "pending",
    }

    with PENDING.open("a", encoding="utf-8") as target:
        target.write(json.dumps(pending, ensure_ascii=False) + "\n")

    return True



def complete_pending_event(event_id):
    """Mark a queued event as completed after successful cloud review."""
    if not PENDING.exists():
        return False

    updated = False
    lines = []

    with PENDING.open(encoding="utf-8") as source:
        for line in source:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                lines.append(line)
                continue

            if (
                item.get("event_id") == event_id
                and item.get("status") == "pending"
            ):
                item["status"] = "completed"
                updated = True
                line = json.dumps(item, ensure_ascii=False) + "\n"

            lines.append(line)

    if updated:
        import os
        import tempfile

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=PENDING.parent,
                prefix=".gemini_pending_",
                suffix=".tmp",
                delete=False,
            ) as target:
                temp_path = Path(target.name)
                target.writelines(lines)
                target.flush()
                os.fsync(target.fileno())

            os.replace(temp_path, PENDING)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    return updated



def is_reviewable(result):
    """Check model and label compatibility before Gemini review."""
    if not isinstance(result, dict):
        return False

    allowed = {
        ("legacy", "anomaly"),
        ("context", "anomaly"),
        ("beacon", "periodicity"),
    }

    return (
        result.get("status") == "ok"
        and bool(result.get("scenario"))
        and type(result.get("prediction")) is int
        and result["prediction"] in (0, 1)
        and (
            result.get("model_id"),
            result.get("label_type"),
        ) in allowed
    )



COMPARISONS = ROOT / "results/gemini_comparisons_v04.jsonl"
PROPOSALS = ROOT / "results/gemini_training_proposals_v04.jsonl"


def save_review_comparison(local, review):
    """Compare Gemini and MLP; never train automatically."""

    decision = compare_reviews(local, review)
    status = decision.get("status")

    if status == "invalid":
        print("COMPARISON ERROR:", decision.get("reason"))
        return decision

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gemini_review_timestamp": review.get("timestamp"),
        **decision,
    }

    COMPARISONS.parent.mkdir(parents=True, exist_ok=True)

    with COMPARISONS.open("a", encoding="utf-8") as output:
        output.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

    print("\n========== AI COMPARISON ==========")
    print("Event:", local.get("event_id"))
    print("Model:", local.get("model_id"))
    print("MLP:", decision.get("mlp_label"))
    print("Gemini:", decision.get("gemini_label"))
    print("Result:", status.upper())

    if status != "disagreement":
        print("Training proposal: NO")
        print("===================================\n")
        return decision

    event_id = local["event_id"]

    # Never create duplicate pending proposals for one event.
    duplicate = False

    if PROPOSALS.exists():
        with PROPOSALS.open(encoding="utf-8") as source:
            for line in source:
                try:
                    previous = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if previous.get("event_id") == event_id:
                    duplicate = True
                    break

    if duplicate:
        print("Training proposal: ALREADY EXISTS")
        print("===================================\n")
        return decision

    proposal = {
        **record,
        "proposal_status": "pending_human_review",
        "training_approved": False,
        "proposed_training_label": decision[
            "proposed_training_label"
        ],
        "source_event_ids": local.get(
            "source_event_ids", [event_id]
        ),
        "gemini_analysis": (
            review.get("cloud_ai") or {}
        ).get("analysis"),
        "note": (
            "Gemini disagreement is not proof of "
            "a correct training label."
        ),
    }

    with PROPOSALS.open("a", encoding="utf-8") as output:
        output.write(
            json.dumps(proposal, ensure_ascii=False) + "\n"
        )

    print("Training proposal: CREATED")
    print("Human approval: REQUIRED")
    print("MLP weights: UNCHANGED")
    print("===================================\n")

    return decision




def finalize_training_candidate(event_id):
    """Check one approved example, tune copy, validate, and offer promotion."""
    import csv
    import hashlib
    import joblib
    import numpy as np
    import os
    import re
    import shutil
    import tempfile
    from datetime import datetime, timezone
    from consilium_router_v04 import CONFIG, ROUTES

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    journal = ROOT / "results/mlp_approved_training_v04.jsonl"
    if not journal.exists():
        print("STOP: немає журналу схвалення.")
        return
    approvals = []
    with journal.open(encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("event_id") == event_id and record.get("training_approved") is True:
                approvals.append(record)
    if len(approvals) != 1:
        print("STOP: потрібен рівно один схвалений запис для цієї події.")
        return
    approved = approvals[0]
    model_id = approved.get("model_id")

    if (
        model_id == "context"
        and (ROOT / "results/context_growth_active.flag").exists()
    ):
        print("STOP: Expanded Context is active.")
        print("Legacy Context partial_fit is disabled.")
        print("Approved training record retained.")
        return

    if model_id not in CONFIG or ROUTES.get(approved.get("scenario")) != model_id:
        print("STOP: маршрут моделі або сценарій не збігається.")
        return
    names = list(CONFIG[model_id]["names"])
    if approved.get("feature_names") != names:
        print("STOP: порядок ознак схваленого прикладу не збігається.")
        return
    try:
        x = np.asarray([approved["features"]], dtype=float)
        label = int(approved["label"])
    except (KeyError, ValueError, TypeError):
        print("STOP: нечитабельний навчальний приклад.")
        return
    if x.shape != (1, len(names)) or not np.isfinite(x).all() or label not in (0, 1):
        print("STOP: некоректні ознаки або мітка.")
        return

    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", event_id)
    candidate_path = ROOT / "models" / f"consilium_v04_{model_id}_{safe_id}_candidate.joblib"
    metadata_path = candidate_path.with_suffix(".json")
    active_path = CONFIG[model_id]["path"]
    if not all(p.is_file() for p in (candidate_path, metadata_path, active_path)):
        print("STOP: кандидат, метадані або робоча модель відсутні.")
        return
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        print("STOP: неможливо прочитати метадані кандидата.")
        return
    if (metadata.get("model_id") != model_id
            or metadata.get("feature_names") != names
            or metadata.get("training_event_ids") != [event_id]
            or metadata.get("approved_samples") != 1
            or metadata.get("source_model_sha256") != sha(active_path)):
        print("STOP: кандидат не походить від поточної робочої MLP або метадані не збігаються.")
        return
    batch_file = ROOT / "results/training_batches_v04" / f"{model_id}_{safe_id}.jsonl"
    if not batch_file.is_file() or metadata.get("approved_journal_sha256") != sha(batch_file):
        print("STOP: контрольна сума навчального прикладу не збігається.")
        return

    controls = {
        "legacy": ROOT / "consilium/data/holdout_b0_v01/legacy_holdout_b0_v02.csv",
        "context": ROOT / "consilium/data/holdout_b0_v01/context_holdout_b0_v01.csv",
        "beacon": ROOT / "consilium/data/holdout_b0_v01/beacon_holdout_b0_v01.csv",
    }
    control_path = controls.get(model_id)
    if control_path is None or not control_path.is_file():
        print("STOP: немає перевіреного регресійного контролю для", model_id)
        print("Автоматичне застосування вимкнено; робоча MLP не змінена.")
        return
    with control_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames or []
    label_col = next((c for c in (
        "label", "expected_label", "target", "y", "ground_truth",
        "anomaly_label", "is_anomaly") if c in columns), None)
    if len(rows) < 10 or label_col is None or any(n not in columns for n in names):
        print("STOP: контрольний CSV не відповідає схемі.")
        return
    try:
        X = np.asarray([[float(row[n]) for n in names] for row in rows], dtype=float)
        y = np.asarray([int(row[label_col]) for row in rows], dtype=int)
    except (ValueError, TypeError):
        print("STOP: некоректні дані контролю.")
        return
    if not np.isfinite(X).all() or not set(y).issubset({0, 1}):
        print("STOP: некоректні мітки або числові ознаки контролю.")
        return

    # BALANCED_REPLAY_29418 — use the CURRENT production weights as starting
    # point, not the one-example candidate. That candidate was checked above
    # for provenance and ties this operation to the human-approved event.
    original = joblib.load(active_path)
    trial = joblib.load(active_path)

    # RCIA_INTEGRATION_V01
    if model_id == "legacy":
        from rcia_adapter import build_candidate, load_approved, load_csv

        history_path = ROOT / "consilium/data/synthetic_v03.csv"

        rcia_paths = [
            active_path, journal, history_path, control_path,
            ROOT / "rcia_adapter.py",
        ]

        rcia_hashes = {
            str(path): sha(path) for path in rcia_paths
        }

        if rcia_hashes[str(active_path)] != metadata["source_model_sha256"]:
            print("STOP: source model changed.")
            return

        print("\n========== RCIA v0.2 ==========")
        print("Legacy MLP: constrained output-layer adaptation")
        print("Historical protection: 1200 examples")
        print("Approved knowledge: deduplicated journal")
        print("Control: separate diagnostic dataset")
        print("Adam: not used for RCIA optimization")

        if input("Запустити RCIA? [yes/no]: ").strip().lower() != "yes":
            print("Скасовано. Робочу MLP не змінено.")
            return

        try:
            trial, rcia_report = build_candidate(ROOT, active_path)
        except Exception as exc:
            print("RCIA STOP:", type(exc).__name__, str(exc))
            return

        print(json.dumps(rcia_report, indent=2, ensure_ascii=False))

        if not rcia_report["validation_passed"]:
            print("RCIA STOP: regression validation failed.")
            return

        if int(trial.predict(x)[0]) != label:
            print("RCIA STOP: selected event not corrected.")
            return

        if rcia_report["changed_parameters"] == 0:
            print("RCIA STOP: no new parameter adaptation.")
            return

        if any(sha(path) != rcia_hashes[str(path)] for path in rcia_paths):
            print("RCIA STOP: input files changed.")
            return

        RX, RY, _ = load_approved(ROOT)
        HX, HY = load_csv(history_path)

        old_correct = rcia_report["control_before"]
        correct = rcia_report["control_after"]
        selected_step = 0
        supplemental_result = "not_applicable_rcia"

        print("\nRCIA VALIDATION: PASS")
        print("Control:", old_correct, "->", correct)
        print("Historical class changes:",
              rcia_report["historical_class_changes"])
        print("Changed parameters:",
              rcia_report["changed_parameters"])
        print("Production model: unchanged")
        print("Diagnostic control is not a blind test.")

    else:
        # EXP29720: lower Adam learning rate only for Context MLP.
        # The active production model is never modified here.
        # LEGACY EXPERIMENT 6: intermediate Adam learning rate.
        if model_id == 'legacy':
            legacy_mlp = trial.named_steps['mlpclassifier']
            optimizer = getattr(legacy_mlp, '_optimizer', None)

            if type(optimizer).__name__ != 'AdamOptimizer':
                print('STOP: expected saved Adam optimizer')
                return

            legacy_mlp.learning_rate_init = 0.003
            optimizer.learning_rate_init = 0.003

            print('[ADAM] Legacy partial_fit LR=0.003')

        if model_id == 'context':
            context_mlp = trial.named_steps['mlpclassifier']
            optimizer = getattr(context_mlp, '_optimizer', None)
            if type(optimizer).__name__ != 'AdamOptimizer':
                print('STOP: expected saved Adam optimizer')
                return
            context_mlp.learning_rate_init = 0.00045
            optimizer.learning_rate_init = 0.00045
            print('[ADAM] Context partial_fit LR=0.00045')

        old_pred = np.asarray(original.predict(X), dtype=int)
        old_correct = int((old_pred == y).sum())
        old_event_prob = float(original.predict_proba(x)[0, list(original.classes_).index(1)])
        holdout_vectors = {tuple(v.tolist()) for v in X}

        if model_id == "legacy":
            if tuple(x[0].tolist()) in holdout_vectors:
                print("STOP: training event overlaps control.")
                return

            temperature_mask = (
                (X[:, names.index("source_type")] == 1)
                & (X[:, names.index("scenario_id")] == 1)
            )

            print(
                "[LEGACY] Protected temperature predictions:",
                int(temperature_mask.sum())
            )

        # Replay uses original TRAINING data, never the diagnostic holdout CSV.
        # These are original synthetic labels, not Gemini/human reviewed events.
        replay_paths = {
            "legacy": ROOT / "consilium/data/synthetic_v03.csv",
            "context": ROOT / "consilium/data/synthetic_v04_core_v2.csv",
            "beacon": ROOT / "consilium/data/synthetic_v04_beacon.csv",
        }
        replay_file = replay_paths[model_id]
        if not replay_file.is_file():
            print("STOP: немає початкового навчального набору:", display_path(replay_file))
            return
        with replay_file.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            replay_rows = list(reader)
            replay_columns = reader.fieldnames or []
        replay_label = next((c for c in (
            "label", "expected_label", "target", "y", "ground_truth",
            "anomaly_label", "is_anomaly"
        ) if c in replay_columns), None)
        if replay_label is None or any(n not in replay_columns for n in names):
            print("STOP: схема початкового навчального CSV не відповідає моделі.")
            return

        groups = {}
        for row in replay_rows:
            try:
                v = np.asarray([float(row[n]) for n in names], dtype=float)
                target = int(row[replay_label])
                scenario = str(row.get("scenario_id", "all"))
            except (ValueError, TypeError, KeyError):
                continue
            if target not in (0, 1) or not np.isfinite(v).all():
                continue
            if tuple(v.tolist()) in holdout_vectors:
                continue  # no direct re-use of diagnostic holdout records
            groups.setdefault((scenario, target), []).append(v)

        # Keep a small, deterministic, stratified sample to reduce forgetting.
        # At most two records per scenario/class; never persist a new model here.
        replay_x, replay_y = [], []
        for key in sorted(groups):
            values = groups[key]
            for index in np.linspace(0, len(values)-1, min(2, len(values)), dtype=int):
                replay_x.append(values[int(index)])
                replay_y.append(key[1])
        if len(replay_x) < 4 or set(replay_y) != {0, 1}:
            print("STOP: недостатньо історичних прикладів обох класів.")
            return

        # Rule-derived examples are additional LABORATORY labels, not Gemini
        # labels. They apply only to the verified armed+expected-off light rule.
        anchor_x, anchor_y = [x[0].copy()], [label]
        rule_anchors = 0
        if model_id == "context" and approved.get("scenario") == "light":
            indexes = {name: i for i, name in enumerate(names)}
            required = ("sensor_value", "light_value_in_context",
                        "armed", "light_expected_off")
            if any(n not in indexes for n in required):
                print("STOP: відсутні ознаки світла для збалансованого навчання.")
                return
            light_value = float(x[0, indexes["sensor_value"]])
            is_rule_case = (
                float(x[0, indexes["armed"]]) == 1
                and float(x[0, indexes["light_expected_off"]]) == 1
                and light_value >= 100 and label == 1
            )
            if is_rule_case:
                analyzer_path = ROOT / "src/analyzer.py"
                analyzer_source = analyzer_path.read_text(encoding="utf-8") if analyzer_path.exists() else ""
                if ("100 <= value < float(\"inf\")" not in analyzer_source
                        or "UNEXPECTED_LIGHT_WHILE_OFF" not in analyzer_source):
                    print("STOP: лабораторне правило 100 лк не підтверджене кодом аналізатора.")
                    return
                for value, target in ((99.5, 0), (99.8, 0), (100.2, 1)):
                    vector = x[0].copy()
                    vector[indexes["sensor_value"]] = value
                    vector[indexes["light_value_in_context"]] = value
                    if tuple(vector.tolist()) in holdout_vectors:
                        print("STOP: навчальний пороговий приклад збігається з контролем.")
                        return
                    anchor_x.append(vector)
                    anchor_y.append(target)
                    rule_anchors += 1

        # Weight the recent approved and (where applicable) laboratory examples
        # without overwhelmingly replacing prior experience.
        batch_x = np.vstack([np.repeat(np.asarray(anchor_x), 3, axis=0),
                             np.asarray(replay_x, dtype=float)])
        batch_y = np.concatenate([np.repeat(np.asarray(anchor_y, dtype=int), 3),
                                  np.asarray(replay_y, dtype=int)])
        if batch_x.shape[1] != len(names) or set(batch_y.tolist()) != {0, 1}:
            print("STOP: некоректний збалансований навчальний пакет.")
            return
        if not np.isfinite(batch_x).all():
            print("STOP: нечислові значення у навчальному пакеті.")
            return

        # These eight fixed observations supplement the existing 44 controls.
        # Both sets are diagnostics (NOT a blind independent validation).
        supplemental_result = "not_available"
        PX = None
        if model_id == "context" and approved.get("scenario") == "light":
            probes = [(25, 0), (60, 0), (85, 0), (95, 0),
                      (108, 1), (120, 1), (180, 1), (240, 1)]
            indexes = {name: i for i, name in enumerate(names)}
            PX = np.repeat(x, len(probes), axis=0)
            expected = np.asarray([target for _, target in probes], dtype=int)
            for row_index, (value, _) in enumerate(probes):
                PX[row_index, indexes["sensor_value"]] = value
                PX[row_index, indexes["light_value_in_context"]] = value
            old_px = np.asarray(original.predict(PX), dtype=int)
            old_px_ok = int((old_px == expected).sum())

        print("\n========== ЗБАЛАНСОВАНЕ ДОНАВЧАННЯ ==========")
        print("Подія:", event_id, "| MLP:", model_id)
        print("Gemini + людина: 1 підтверджений приклад")
        print("Порогові лабораторні приклади:", rule_anchors)
        print("Повторення початкових синтетичних прикладів:", len(replay_y))
        print("Історичний набір:", replay_file.name)
        print("Всього рядків у навчальному пакеті:", len(batch_y))
        print("Класи 0 / 1:", int((batch_y==0).sum()), "/", int((batch_y==1).sum()))
        print("Контрольний набір не використовується для partial_fit().")
        print("Поточна MLP: P(class 1)={:.4f}, контроль={}/{}".format(
            old_event_prob, old_correct, len(y)))
        if input("Дозволити збалансоване навчання з цими додатковими даними? [yes/no]: ").strip().lower() != "yes":
            print("Скасовано. Робочу MLP не змінено.")
            return

        selected_step = None
        max_steps = 16  # finite cap; early stop on the FIRST safe result
        for step in range(1, max_steps + 1):
            scaler = trial.named_steps["standardscaler"]
            mlp = trial.named_steps["mlpclassifier"]
            mlp.partial_fit(scaler.transform(batch_x), batch_y, classes=np.asarray([0, 1]))
            probability = float(trial.predict_proba(x)[0, list(trial.classes_).index(1)])
            predicted = int(trial.predict(x)[0])
            control_pred = np.asarray(trial.predict(X), dtype=int)
            correct = int((control_pred == y).sum())
            new_errors = int(((old_pred == y) & (control_pred != y)).sum())
            extra_errors = 0
            if PX is not None:
                new_px = np.asarray(trial.predict(PX), dtype=int)
                extra_errors = int(((old_px == expected) & (new_px != expected)).sum())
                supplemental_result = f"{old_px_ok}/{len(expected)} -> {int((new_px == expected).sum())}/{len(expected)}"
            if model_id == "legacy":
                temperature_changes = int(
                    (control_pred[temperature_mask]
                     != old_pred[temperature_mask]).sum()
                )

                extra_errors += temperature_changes

                print(
                    "[LEGACY] Temperature class changes:",
                    temperature_changes
                )

            print(f"Крок {step:>2}: label={predicted}, P(class 1)={probability:.16f}, "
                  f"контроль={correct}/{len(y)}, нових помилок={new_errors}, "
                  f"додаткових регресій={extra_errors}")
            if predicted == label and correct >= old_correct and new_errors == 0 and extra_errors == 0:
                selected_step = step
                break

        if selected_step is None:
            print("STOP: за", max_steps, "кроків немає виправлення без регресій.")
            print("Поточна робоча MLP не змінена. Зберіть нові перевірені приклади.")
            return

        print("\nПеревірку пройдено. Кроків збалансованого навчання:", selected_step)
        print("Діагностичний контроль:", old_correct, "->", correct, "з", len(y))
        print("Додаткові порогові тести:", supplemental_result)
        print("ВАЖЛИВО: діагностичні синтетичні набори не є сліпою незалежною перевіркою.")
        print("УВАГА: 44/48 прикладів — діагностичні синтетичні набори, не сліпий тест.")
        print("Вісім перевірок світла — теж синтетичні; реальні нові події слід перевірити окремо.")
    choice = input("Замінити ваги робочої MLP перевіреними вагами? [yes/no]: ").strip().lower()
    if choice != "yes":
        print("Не застосовано. Кандидат збережено для рішення пізніше.")
        return
    confirm = input("Остаточне підтвердження застосування [yes/no]: ").strip().lower()
    if confirm != "yes":
        print("Скасовано. Робоча MLP не змінена.")
        return
    if model_id == "legacy":
        if any(sha(path) != rcia_hashes[str(path)] for path in rcia_paths):
            print("RCIA STOP: input files changed before deployment.")
            return

    # Keep one rolling rollback snapshot. Immutable research baseline untouched.
    rollback_path = active_path.with_name(active_path.stem + "_previous.joblib")
    stage_model = None
    stage_backup = None
    try:
        descriptor, stage_name = tempfile.mkstemp(prefix=".consilium_new_", suffix=".joblib", dir=active_path.parent)
        os.close(descriptor)
        stage_model = Path(stage_name)
        os.chmod(stage_model, active_path.stat().st_mode)
        joblib.dump(trial, stage_model)
        verified = joblib.load(stage_model)
        if int(verified.predict(x)[0]) != label:
            raise RuntimeError("Saved model failed sample verification")
        if not np.array_equal(verified.predict(X), trial.predict(X)):
            raise RuntimeError("Saved model failed regression verification")
        if model_id == "legacy":
            if not np.array_equal(verified.predict(RX), RY):
                raise RuntimeError("Saved RCIA model failed approved knowledge check")
            if not np.array_equal(verified.predict(HX), original.predict(HX)):
                raise RuntimeError("Saved RCIA model failed historical protection")
            if any(sha(path) != rcia_hashes[str(path)] for path in rcia_paths):
                raise RuntimeError("RCIA input files changed")

        descriptor, backup_name = tempfile.mkstemp(prefix=".consilium_prev_", suffix=".joblib", dir=active_path.parent)
        os.close(descriptor)
        stage_backup = Path(backup_name)
        shutil.copy2(active_path, stage_backup)
        os.replace(stage_backup, rollback_path)
        stage_backup = None
        before_sha = sha(active_path)
        os.replace(stage_model, active_path)
        stage_model = None
        after_sha = sha(active_path)
    finally:
        for leftover in (stage_model, stage_backup):
            if leftover is not None:
                leftover.unlink(missing_ok=True)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_id": event_id,
        "model_id": model_id,
        "steps_total": selected_step,
        "source_sha256": before_sha,
        "applied_sha256": after_sha,
        "diagnostic_before": old_correct,
        "diagnostic_after": correct,
        "diagnostic_total": len(y),
        "supplemental_synthetic_light": supplemental_result,
        "human_approved_deployment": True,
    }
    if model_id == "legacy":
        report["method"] = "RCIA_v" + rcia_report["rcia_version"]
        report["rcia"] = rcia_report
        report["rcia_input_sha256"] = rcia_hashes
        report["adam_used_for_rcia"] = False

    activation_log = ROOT / "results/mlp_deployments_v04.jsonl"
    activation_log.parent.mkdir(parents=True, exist_ok=True)
    with activation_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(report, ensure_ascii=False) + "\n")
    candidate_path.unlink(missing_ok=True)
    metadata_path.unlink(missing_ok=True)
    print("\n[CONSILIUM] Робочі ваги оновлено атомарно:", display_path(active_path))
    print("[CONSILIUM] Попередні ваги (1 копія):", display_path(rollback_path))
    print("[CONSILIUM] Файли тимчасового кандидата прибрані.")
    print("[LIVE] УВАГА: уже запущений Consilium ще має стару модель у пам'яті.")
    print("[LIVE] Потрібен ОДИН перезапуск Consilium для завантаження цього патча маршрутизатора.")
    print("[LIVE] Після такого перезапуску наступні оновлення перечитуються автоматично.")


def choose_candidate_to_finalize():
    """Resume previously approved training without a Gemini API call."""
    import re
    journal = ROOT / "results/mlp_approved_training_v04.jsonl"
    if not journal.exists():
        print("Немає схвалених прикладів.")
        return
    records = {}
    with journal.open(encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("training_approved") is True and record.get("event_id"):
                records[record["event_id"]] = record
    candidates = []
    for event_id, record in records.items():
        model_id = record.get("model_id", "")
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", event_id)
        path = ROOT / "models" / f"consilium_v04_{model_id}_{safe_id}_candidate.joblib"
        if path.exists():
            candidates.append((event_id, model_id))
    print("\n=== ЗАВЕРШИТИ СХВАЛЕНЕ НАВЧАННЯ ===")
    if not candidates:
        print("Немає кандидатів, які очікують перевірки.")
        return
    for index, (event_id, model_id) in enumerate(candidates, 1):
        print(f"{index}. {event_id} | {model_id}")
    selection = input(f"Номер (1..{len(candidates)} = навчання, 0 = назад): ").strip()
    if not selection.isdigit() or not 0 <= int(selection) <= len(candidates):
        print("Неправильний номер.")
        return
    if int(selection) == 0:
        return
    finalize_training_candidate(candidates[int(selection) - 1][0])

def start_proposal_training(event_id):
    """Human approval and incremental training via Smart Home UI."""
    import os
    import re
    import subprocess
    import sys

    def records(path):
        if not path.exists():
            return []
        result = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    result.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return result

    approved_path = (
        ROOT / "results/mlp_approved_training_v04.jsonl"
    )
    rejected_path = (
        ROOT / "results/gemini_rejected_proposals_v04.jsonl"
    )

    proposals = [
        p for p in records(PROPOSALS)
        if p.get("event_id") == event_id
    ]

    if len(proposals) != 1:
        print("STOP: Proposal missing or duplicated.")
        return

    proposal = proposals[0]

    if (
        proposal.get("proposal_status")
        != "pending_human_review"
        or proposal.get("training_approved") is not False
    ):
        print("STOP: Invalid proposal state.")
        return

    if any(
        r.get("event_id") == event_id
        for r in records(approved_path)
    ):
        print("Already approved. No duplicate training.")
        return

    if any(
        r.get("event_id") == event_id
        and r.get("decision") == "rejected"
        for r in records(rejected_path)
    ):
        print("Human previously rejected this proposal.")
        return

    print("\n========== НАВЧАННЯ CONSILIUM ==========")
    print("Подія:", event_id)
    print("Модель:", proposal.get("model_id"))
    print("MLP:", proposal.get("mlp_label"))
    print("Gemini:", proposal.get("gemini_label"))
    print("Запропонована мітка:",
          proposal.get("proposed_training_label"))

    answer = input(
        "\nСтворити навчальний модуль і передати "
        "його до Consilium? [yes/no]: "
    ).strip().lower()

    if answer != "yes":
        print("Навчання не розпочато.")
        return

    approval_script = ROOT / "gemini_approve_v04.py"
    trainer_script = ROOT / "mlp_incremental_train_v04.py"

    print("\n[HUMAN] Перевірка та схвалення мітки...")

    completed = subprocess.run(
        [
            sys.executable, "-B",
            str(approval_script),
            "--proposal", event_id,
        ],
        cwd=str(ROOT),
        check=False,
    )

    if completed.returncode != 0:
        print("STOP: Approval program failed.")
        return

    matches = [
        r for r in records(approved_path)
        if r.get("event_id") == event_id
        and r.get("training_approved") is True
    ]

    if len(matches) != 1:
        print("STOP: Human approval not recorded.")
        return

    approved = matches[0]
    model_id = approved.get("model_id")

    if (
        model_id == "context"
        and (ROOT / "results/context_growth_active.flag").exists()
    ):
        try:
            from context_growth_workflow import run_approved_growth
            run_approved_growth(event_id)
        except Exception as exc:
            print("STRUCTURAL LEARNING ERROR:", exc)
        return


    if model_id not in ("legacy", "context", "beacon"):
        print("STOP: Unsupported MLP.")
        return

    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", event_id)

    batch_dir = ROOT / "results/training_batches_v04"
    batch_file = (
        batch_dir / f"{model_id}_{safe_id}.jsonl"
    )

    candidate = (
        ROOT / "models" /
        f"consilium_v04_{model_id}_{safe_id}_candidate.joblib"
    )

    if (
        batch_file.exists()
        or candidate.exists()
        or candidate.with_suffix(".json").exists()
    ):
        print("STOP: Training output already exists.")
        print("No files overwritten.")
        return

    batch_dir.mkdir(parents=True, exist_ok=True)

    # One human-approved example, retained for reproducibility.
    with batch_file.open("x", encoding="utf-8") as f:
        f.write(
            json.dumps(approved, ensure_ascii=False) + "\n"
        )

    batch_file.chmod(0o444)

    print("\n[TRAINING] Навчальний запис створено.")
    print("[TRAINING] Модель:", model_id)
    print("[TRAINING] Мітка:", approved["label"])
    print("[TRAINING] Запускаємо partial_fit()...")

    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    training = subprocess.run(
        [
            sys.executable, "-B", str(trainer_script),
            "--model-id", model_id,
            "--approved", str(batch_file),
            "--train",
            "--output", str(candidate),
        ],
        cwd=str(ROOT),
        env=env,
        check=False,
    )

    if training.returncode != 0 or not candidate.exists():
        print("TRAINING FAILED: Candidate not produced.")
        print("Approved sample retained:", display_path(batch_file))
        return

    print("\n========== РЕЗУЛЬТАТ НАВЧАННЯ ==========")
    print("MLP:", model_id)
    print("Навчальна подія:", event_id)
    print("Кандидат з новими вагами:", candidate.name)
    print("Початкова робоча MLP: НЕ ЗМІНЕНА")
    print("Наступний етап: автоматична перевірка й рішення людини.")
    finalize_training_candidate(event_id)
    print("=======================================")


def choose_proposal_for_training():
    """Show pending disagreements without calling Gemini again."""
    approved = (
        ROOT / "results/mlp_approved_training_v04.jsonl"
    )
    rejected = (
        ROOT / "results/gemini_rejected_proposals_v04.jsonl"
    )

    def decided_ids(path):
        if not path.exists():
            return set()
        ids = set()
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get("event_id"):
                    ids.add(item["event_id"])
        return ids

    excluded = decided_ids(approved) | decided_ids(rejected)
    available = []

    if PROPOSALS.exists():
        with PROPOSALS.open(encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue

                event_id = item.get("event_id")
                if (
                    event_id
                    and event_id not in excluded
                    and item.get("proposal_status")
                    == "pending_human_review"
                ):
                    available.append(item)

    print("\n=== ПРОПОЗИЦІЇ НАВЧАННЯ GEMINI ===")

    if not available:
        print("Нерозглянутих пропозицій немає.")
        return

    for number, item in enumerate(available, 1):
        print(
            f"{number}. {item['event_id']} | "
            f"{item.get('model_id')} | "
            f"MLP={item.get('mlp_label')} | "
            f"Gemini={item.get('gemini_label')}"
        )

    choice = input(
        "Номер пропозиції (0 = назад): "
    ).strip()

    if not choice.isdigit():
        print("Невірний номер.")
        return

    number = int(choice)
    if number == 0:
        return

    if not 1 <= number <= len(available):
        print("Номер поза списком.")
        return

    start_proposal_training(
        available[number - 1]["event_id"]
    )


def send_one_event(event_id, force=False):
    result = find_event(CONSILIUM, event_id)
    if result is None:
        print("ERROR: Event not found:", event_id)
        return "error"

    if not is_reviewable(result):
        print("SKIPPED: Unsupported model or label type:", event_id)
        return "skipped"

    if has_successful_review(event_id) and not force:
        print("SKIPPED: Already reviewed:", event_id)
        return "skipped"

    try:
        cloud_event = build_cloud_event(result)
    except ValueError as error:
        print("ERROR:", error)
        return "error"

    response = analyze_event(cloud_event, result)

    if response.get("status") == "error":
        error_type = response.get("error_type", "unknown")
        print("GEMINI ERROR:", event_id, error_type)
        print("DETAIL:", response.get("error_detail", "not provided"))

        if (
            error_type == "http"
            and response.get("http_status") == 429
        ):
            print("GEMINI RATE LIMIT: HTTP 429")
            return "rate_limited"

        if error_type in ("URLError", "TimeoutError"):
            queue_pending_event(event_id, error_type)
            return "offline"

        return "error"

    review = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_id": event_id,
        "model_id": result.get("model_id"),
        "scenario": result.get("scenario"),
        "label_type": result.get("label_type"),
        "local_mlp": {
            "prediction": result["prediction"],
            "anomaly_probability": result.get("anomaly_probability"),
            "regularity_probability": result.get("regularity_probability"),
        },
        "cloud_ai": response,
        "training_approved": False,
    }

    REVIEWS.parent.mkdir(parents=True, exist_ok=True)
    with REVIEWS.open("a", encoding="utf-8") as output:
        output.write(json.dumps(review, ensure_ascii=False) + "\n")

    save_review_comparison(result, review)
    complete_pending_event(event_id)
    print("GEMINI SAVED:", event_id)

    analysis = response.get("analysis") or {}

    print("\n=== ВИСНОВОК GEMINI ===")
    print("Подія:", event_id)
    print("Рівень ризику:", analysis.get("risk_level", "невідомо"))
    print("Тип загрози:", analysis.get("threat_type", "невідомо"))
    print("Пояснення:", analysis.get("explanation", "відсутнє"))
    print(
        "Рекомендація:",
        analysis.get("recommended_monitoring", "відсутня")
    )
    print(
        "Потенціал ескалації:",
        analysis.get("escalation_potential", "unknown")
    )
    print("======================\n")

    return "ok"


MAX_BATCH_SEND = 10



def select_batch_candidates(eligible, network_by_id, reviewed_ids):
    """Keep distinct Beacon behaviors; preserve other event types."""
    order = {
        event_id: index
        for index, (event_id, _) in enumerate(eligible)
    }

    selected = []
    groups = []
    incomplete = 0

    for event_id, item in eligible:
        if item.get("model_id") != "beacon":
            if event_id not in reviewed_ids:
                selected.append(event_id)
            continue

        original = network_by_id.get(event_id) or {}
        network = original.get("network") or {}
        features = dict(zip(
            item.get("feature_names") or [],
            item.get("features") or [],
        ))

        flow = (
            network.get("client_ip"),
            network.get("target_ip"),
            network.get("target_port"),
        )
        mean = features.get("mean_interval_seconds")
        cv = features.get("interval_cv")

        try:
            timestamp = datetime.fromisoformat(
                original["timestamp"].replace("Z", "+00:00")
            )
            if timestamp.tzinfo is None:
                raise ValueError("Missing timezone")
            timestamp = timestamp.astimezone(timezone.utc)
        except (KeyError, TypeError, ValueError):
            timestamp = None

        valid = (
            timestamp is not None
            and all(value is not None for value in flow)
            and type(mean) in (int, float)
            and type(cv) in (int, float)
            and math.isfinite(mean)
            and math.isfinite(cv)
            and mean > 0
            and cv >= 0
        )

        if not valid:
            # Missing evidence must not silently remove an event.
            incomplete += 1
            if event_id not in reviewed_ids:
                selected.append(event_id)
            continue

        matched = False

        for group in reversed(groups):
            seconds = (
                timestamp - group["timestamp"]
            ).total_seconds()

            if not 0 <= seconds <= 600:
                continue

            if (
                flow != group["flow"]
                or item["prediction"] != group["prediction"]
            ):
                continue

            relative = abs(mean - group["mean"]) / max(
                abs(group["mean"]), 0.001
            )

            if (
                relative <= 0.10
                and abs(cv - group["cv"]) <= 0.05
            ):
                group["members"].append(event_id)
                matched = True
                break

        if not matched:
            groups.append({
                "timestamp": timestamp,
                "flow": flow,
                "prediction": item["prediction"],
                "mean": mean,
                "cv": cv,
                "members": [event_id],
            })

    reviewed_groups = 0

    for group in groups:
        # One successful Gemini review covers the matched group.
        if any(
            event_id in reviewed_ids
            for event_id in group["members"]
        ):
            reviewed_groups += 1
            continue

        selected.append(group["members"][0])

    # Distinct scenario/class combinations go before repeats.
    ordered = sorted(
        selected,
        key=lambda event_id: order[event_id],
    )
    indexed = dict(eligible)
    first_examples = []
    repeated_examples = []
    seen = set()

    for event_id in ordered:
        item = indexed[event_id]
        signature = (
            item.get("scenario"),
            item.get("prediction"),
        )
        if signature in seen:
            repeated_examples.append(event_id)
        else:
            seen.add(signature)
            first_examples.append(event_id)

    selected = first_examples + repeated_examples

    stats = {
        "eligible": len(eligible),
        "beacon_groups": len(groups),
        "beacon_duplicates": sum(
            len(group["members"]) - 1 for group in groups
        ),
        "reviewed_beacon_groups": reviewed_groups,
        "incomplete_beacon_metadata": incomplete,
    }

    return selected, stats


def batch_review(anomalies_only=False, limit=None):
    if not CONSILIUM.exists():
        print("No Consilium events found.")
        return

    events = {}
    with CONSILIUM.open(encoding="utf-8") as source:
        for line in source:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_id = item.get("event_id")
            if event_id:
                events[event_id] = item

    eligible = [
        (event_id, item)
        for event_id, item in events.items()
        if is_reviewable(item)
        and (
            not anomalies_only
            or (
                item.get("label_type") == "anomaly"
                and item["prediction"] == 1
            )
        )
    ]

    reviewed_ids = set()
    if REVIEWS.exists():
        with REVIEWS.open(encoding="utf-8") as f:
            for line in f:
                try:
                    review = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    (review.get("cloud_ai") or {}).get("status")
                    == "ok"
                ):
                    reviewed_ids.add(review.get("event_id"))

    network_by_id = {}
    for network_path in SOURCES[1:]:
        if not network_path.exists():
            continue

        with network_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    original = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event_id = original.get("event_id")
                if event_id:
                    network_by_id[event_id] = original

    selected, filter_stats = select_batch_candidates(
        eligible, network_by_id, reviewed_ids
    )

    total_available = len(selected)
    effective_limit = min(
        MAX_BATCH_SEND,
        limit if limit is not None else MAX_BATCH_SEND,
    )
    selected = selected[:effective_limit]

    print("=== GEMINI BATCH REVIEW ===")
    print("Mode:", "ANOMALIES" if anomalies_only else "ALL")
    print("Eligible before filtering:", filter_stats["eligible"])
    print("Beacon behavior groups:", filter_stats["beacon_groups"])
    print("Beacon duplicate windows:", filter_stats["beacon_duplicates"])
    print("Already reviewed Beacon groups:",
          filter_stats["reviewed_beacon_groups"])
    print("Beacon events without metadata (retained):",
          filter_stats["incomplete_beacon_metadata"])
    print("Available:", total_available)
    print("Selected for this batch:", len(selected))
    print("Hard limit:", MAX_BATCH_SEND)

    if not selected:
        return

    try:
        answer = input("Send batch to Gemini? Type yes: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\\nCancelled.")
        return

    if answer != "yes":
        print("Cancelled.")
        return

    results = {"ok": 0, "error": 0, "skipped": 0}

    try:
        for index, event_id in enumerate(selected, 1):
            print(f"[{index}/{len(selected)}] {event_id}", flush=True)
            status = send_one_event(event_id)
            if status in ("offline", "rate_limited"):
                print("BATCH STOPPED:", status)
                break
            results[status] = results.get(status, 0) + 1
            if index < len(selected):
                time.sleep(2)
    except KeyboardInterrupt:
        print("\\nBATCH INTERRUPTED")

    print("BATCH RESULT:", results)


HIDDEN_EVENTS = ROOT / "results/gemini_hidden_events.json"

def load_hidden_events():
    if not HIDDEN_EVENTS.exists():
        return set()
    return set(json.loads(HIDDEN_EVENTS.read_text(encoding="utf-8")))

def available_gemini_events():
    events = {}
    with CONSILIUM.open(encoding="utf-8") as source:
        for line in source:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_id = item.get("event_id")
            if event_id:
                events[event_id] = item

    hidden = load_hidden_events()
    return [
        (event_id, item)
        for event_id, item in events.items()
        if event_id not in hidden
        and is_reviewable(item)
        and not has_successful_review(event_id)
    ]

def hide_gemini_event_range_v04():
    if not CONSILIUM.exists():
        print("Журнал подій не знайдено.")
        return

    available = available_gemini_events()
    if not available:
        print("Немає доступних подій.")
        return

    print("Доступні події:", len(available))
    try:
        start = int(input("Від номера: ").strip())
        end = int(input("До номера: ").strip())
    except ValueError:
        print("Некоректний номер.")
        return
    except (KeyboardInterrupt, EOFError):
        print("Скасовано.")
        return

    if not 1 <= start <= end <= len(available):
        print("Неправильний діапазон.")
        return

    print("Буде приховано:", end - start + 1)
    answer = input("Підтвердити? [y/n]: ").strip().lower()
    if answer != "y":
        print("Скасовано.")
        return

    hidden = load_hidden_events()
    hidden.update(
        event_id for event_id, _ in available[start-1:end]
    )
    HIDDEN_EVENTS.parent.mkdir(parents=True, exist_ok=True)
    temporary = HIDDEN_EVENTS.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(sorted(hidden), ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    temporary.replace(HIDDEN_EVENTS)
    print("Готово. Події приховано з меню вибору.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("event_id", nargs="?")
    parser.add_argument(
        "--send", action="store_true",
        help="Explicitly send one event to Gemini"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Allow another cloud review of an already reviewed event"
    )
    parser.add_argument(
        "--list-pending", action="store_true",
        help="List queued events without sending cloud requests"
    )
    parser.add_argument(
        "--list-events", action="store_true",
        help="List Consilium events and Gemini review status"
    )
    parser.add_argument(
        "--select", action="store_true",
        help="Interactively select one event for Gemini review"
    )
    parser.add_argument(
        "--batch", choices=("all", "anomalies"),
        help="Batch review: all or anomalies"
    )
    parser.add_argument(
        "--menu", action="store_true",
        help="Interactive Gemini review menu"
    )
    parser.add_argument(
        "--limit", type=int,
        help="Maximum events in batch (positive integer)"
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.limit is not None and not args.batch:
        parser.error("--limit requires --batch")

    if args.menu:
        if any((
            args.event_id, args.send, args.force, args.select,
            args.list_events, args.list_pending, args.batch
        )):
            parser.error("--menu must be used alone")

        print("========== GEMINI REVIEW ==========")
        if not key_available():
            print("[GEMINI] API-ключ не налаштовано.")
            print("Локальні функції доступні.")
        print("1. Надіслати одну подію")
        print("2. Надіслати до 10 неперевірених")
        print("3. Надіслати до 10 аномальних")
        print("4. Переглянути всі події")
        print("5. Розглянути пропозиції навчання")
        print("6. Завершити схвалене донавчання")
        print("7. Приховати події за діапазоном")
        print("8. Налаштувати API-ключ Gemini")
        print("0. Вихід")

        try:
            choice = input("Ваш вибір: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\\nCancelled.")
            return

        if choice == "0":
            print("Вихід.")
            return
        if choice == "8":
            configure_key()
            return
        if choice in ("1", "2", "3") and not key_available():
            print("[GEMINI] Спочатку налаштуйте ключ (пункт 8).")
            return
        if choice == "7":
            hide_gemini_event_range_v04()
            return
        if choice == "6":
            choose_candidate_to_finalize()
            return
        if choice == "5":
            choose_proposal_for_training()
            return
        if choice == "2":
            batch_review(anomalies_only=False)
            return
        if choice == "3":
            batch_review(anomalies_only=True)
            return
        if choice in ("1", "4"):
            import sys
            import subprocess
            command = [
                sys.executable, "-B", str(Path(__file__).resolve())
            ]
            command.append("--select" if choice == "1" else "--list-events")
            subprocess.run(command, check=False)
            return

        print("Невідомий пункт меню.")
        return

    if args.batch:
        if args.event_id or args.send or args.force or args.select or args.list_events or args.list_pending:
            parser.error("--batch must be used alone")
        batch_review(anomalies_only=(args.batch == "anomalies"), limit=args.limit)
        return

    if args.select:
        if args.event_id or args.send or args.force or args.list_events or args.list_pending:
            parser.error("--select must be used alone")

        if not CONSILIUM.exists():
            print("No Consilium events found.")
            return

        available = available_gemini_events()

        print("=== SELECT EVENT FOR GEMINI ===")
        for number, (event_id, item) in enumerate(available, 1):
            print(
                f"{number:>3}. {event_id:<24} "
                f"{str(item['scenario']):<14} "
                f"MLP={item['prediction']}"
            )

        if not available:
            print("No events available for review.")
            return

        try:
            choice = input("Event number (0 = cancel): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\\nCancelled.")
            return

        if not choice.isdigit():
            print("Invalid number.")
            return

        number = int(choice)
        if number == 0:
            print("Cancelled.")
            return
        if not 1 <= number <= len(available):
            print("Number out of range.")
            return

        selected_id, selected = available[number - 1]
        print("Selected:", selected_id)
        print("Scenario:", selected["scenario"])
        print("MLP prediction:", selected["prediction"])

        try:
            confirmation = input("Send to Gemini? Type yes: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\\nCancelled.")
            return

        if confirmation != "yes":
            print("Cancelled.")
            return

        args.event_id = selected_id
        args.send = True

    if args.list_events:
        reviewed = set()

        if REVIEWS.exists():
            with REVIEWS.open(encoding="utf-8") as source:
                for line in source:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (item.get("cloud_ai") or {}).get("status") == "ok":
                        reviewed.add(item.get("event_id"))

        if not CONSILIUM.exists():
            print("No Consilium events found.")
            return

        events = {}
        with CONSILIUM.open(encoding="utf-8") as source:
            for line in source:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event_id = item.get("event_id")
                if event_id:
                    events[event_id] = item

        print("=== CONSILIUM EVENTS ===")
        print(f"{'№':>3}  {'EVENT ID':<24} {'SCENARIO':<14} {'MLP':<8} {'SCORE':<8} GEMINI")

        for number, (event_id, item) in enumerate(events.items(), 1):
            prediction = item.get("prediction")
            mlp = (
                "UNSUPPORTED"
                if item.get("status") == "unsupported"
                else {0: "NORMAL", 1: "ANOMALY"}.get(prediction, "?")
            )
            score = item.get("anomaly_probability")
            score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "—"
            status = "REVIEWED" if event_id in reviewed else "NOT REVIEWED"

            print(
                f"{number:>3}  {event_id:<24} "
                f"{str(item.get('scenario') or 'unsupported'):<14} "
                f"{mlp:<8} {score_text:<8} {status}"
            )

        print(f"Total: {len(events)} | Reviewed: {len(set(events) & reviewed)}")
        return

    if args.list_pending:
        pending = []
        if PENDING.exists():
            with PENDING.open(encoding="utf-8") as source:
                for line in source:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get("status") == "pending":
                        pending.append(item)

        print(f"GEMINI PENDING: {len(pending)}/{MAX_PENDING}")
        for item in pending:
            print(
                item.get("event_id", "unknown"),
                "| reason:", item.get("reason", "unknown")
            )
        return

    if not args.event_id:
        parser.error("event_id is required unless --list-pending is used")


    result = find_event(CONSILIUM, args.event_id)
    if result is None:
        print("ERROR: Event not found in Consilium")
        return

    print("Event:", args.event_id)
    print("Scenario:", result["scenario"])
    print("MLP prediction:", result["prediction"])
    score = (
        result.get("anomaly_probability")
        if result.get("label_type") == "anomaly"
        else result.get(
            "regularity_probability",
            result.get("periodicity_probability"),
        )
    )
    print("MLP score:", score)

    if not args.send:
        print("DRY RUN: No cloud request sent.")
        print("Use --send to request Gemini review.")
        return

    try:
        cloud_event = build_cloud_event(result)
    except ValueError as error:
        print("ERROR:", error)
        return

    if has_successful_review(args.event_id) and not args.force:
        print("SKIPPED: Gemini already reviewed this event.")
        print("Use --force --send to explicitly request another review.")
        return

    # Gemini supports anomaly and periodicity reviews.
    if not is_reviewable(result):
        print("SKIPPED: Unsupported model or label type.")
        return

    response = analyze_event(cloud_event, result)

    if response.get("status") == "error":
        error_type = response.get("error_type", "unknown")

        if error_type in ("URLError", "TimeoutError"):
            added = queue_pending_event(args.event_id, error_type)
            if added == "full":
                print("GEMINI OFFLINE: Queue full; event not queued.")
            elif added:
                print("GEMINI OFFLINE: Event queued.")
            else:
                print("GEMINI OFFLINE: Event already in queue.")
        else:
            print("GEMINI ERROR:", error_type, "| HTTP:", response.get("http_status", "N/A"), "| DETAIL:", response.get("error_detail", "N/A"))

        return


    review = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_id": args.event_id,
        "model_id": result.get("model_id"),
        "scenario": result.get("scenario"),
        "label_type": result.get("label_type"),
        "local_mlp": {
            "prediction": result["prediction"],
            "anomaly_probability": result.get("anomaly_probability"),
            "regularity_probability": result.get("regularity_probability"),
        },
        "cloud_ai": response,
        "training_approved": False,
    }

    REVIEWS.parent.mkdir(parents=True, exist_ok=True)
    with REVIEWS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(review, ensure_ascii=False) + "\n")

    decision = save_review_comparison(result, review)
    completed = complete_pending_event(args.event_id)
    if decision.get("status") == "disagreement":
        start_proposal_training(args.event_id)
    if completed:
        print("GEMINI QUEUE: Event marked as completed.")

    print(json.dumps(review, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
