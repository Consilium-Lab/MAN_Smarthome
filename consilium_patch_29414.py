#!/usr/bin/env python3
"""One-time source patch: in-menu safe MLP candidate validation and deployment.

Run from MAN_SmartHome_Portable root. No Gemini calls, training or deployment
happen when this patch is installed. It edits existing worker and router only.
"""
from pathlib import Path
import ast
import os

ROOT = Path.cwd()
worker_path = ROOT / "gemini_worker_v04.py"
router_path = ROOT / "consilium_router_v04.py"

for path in (worker_path, router_path):
    if not path.is_file():
        raise SystemExit(f"STOP: not found: {path}")

worker_src = worker_path.read_text(encoding="utf-8")
router_src = router_path.read_text(encoding="utf-8")

if "def finalize_training_candidate(event_id):" in worker_src:
    raise SystemExit("STOP: patch already installed. No modifications.")

helper = r'''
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

    original = joblib.load(active_path)
    trial = joblib.load(candidate_path)
    old_pred = np.asarray(original.predict(X), dtype=int)
    old_correct = int((old_pred == y).sum())
    old_event_prob = float(original.predict_proba(x)[0, list(original.classes_).index(1)])

    print("\n========== АВТОПЕРЕВІРКА ДОНАВЧАННЯ ==========")
    print("Подія:", event_id, "| модель:", model_id)
    print(f"Поточна MLP: P(class 1)={old_event_prob:.4f}, контроль={old_correct}/{len(y)}")
    selected_step = None
    for step in range(1, 4):
        probability = float(trial.predict_proba(x)[0, list(trial.classes_).index(1)])
        predicted = int(trial.predict(x)[0])
        control_pred = np.asarray(trial.predict(X), dtype=int)
        correct = int((control_pred == y).sum())
        new_errors = int(((old_pred == y) & (control_pred != y)).sum())
        print(f"Після кроку {step}: label={predicted}, P(class 1)={probability:.4f}, "
              f"контроль={correct}/{len(y)}, нових помилок={new_errors}")
        if predicted == label and correct >= old_correct and new_errors == 0:
            selected_step = step
            break
        if step < 3:
            scaler = trial.named_steps["standardscaler"]
            mlp = trial.named_steps["mlpclassifier"]
            mlp.partial_fit(scaler.transform(x), np.asarray([label]), classes=np.asarray([0, 1]))

    if selected_step is None:
        print("STOP: виправлення не пройшло регресійний контроль за 3 кроки.")
        print("Робочу MLP не змінено.")
        return

    # A predefined, distinct set of synthetic light measurements, not used
    # in choosing the number of partial_fit steps above.
    supplemental_result = "not_available"
    if model_id == "context" and approved.get("scenario") == "light":
        probes = [(25, 0), (60, 0), (85, 0), (95, 0),
                  (108, 1), (120, 1), (180, 1), (240, 1)]
        indices = {name: index for index, name in enumerate(names)}
        if "sensor_value" not in indices or "light_value_in_context" not in indices:
            print("STOP: бракує ознак для додаткової перевірки світла.")
            return
        PX = np.repeat(x, len(probes), axis=0)
        expected = np.asarray([target for _, target in probes], dtype=int)
        for row_index, (value, _) in enumerate(probes):
            PX[row_index, indices["sensor_value"]] = value
            PX[row_index, indices["light_value_in_context"]] = value
        old_px = np.asarray(original.predict(PX), dtype=int)
        new_px = np.asarray(trial.predict(PX), dtype=int)
        old_ok = int((old_px == expected).sum())
        new_ok = int((new_px == expected).sum())
        regressions = int(((old_px == expected) & (new_px != expected)).sum())
        supplemental_result = f"{old_ok}/{len(probes)} -> {new_ok}/{len(probes)}"
        print("Додаткові 8 синтетичних вимірювань світла:", supplemental_result)
        print("Нових помилок на них:", regressions)
        if new_ok < old_ok or regressions:
            print("STOP: додаткова перевірка виявила погіршення.")
            print("Робочу MLP не змінено.")
            return

    print("\nПеревірку пройдено, додаткових кроків:", selected_step - 1)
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
    activation_log = ROOT / "results/mlp_deployments_v04.jsonl"
    activation_log.parent.mkdir(parents=True, exist_ok=True)
    with activation_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(report, ensure_ascii=False) + "\n")
    candidate_path.unlink(missing_ok=True)
    metadata_path.unlink(missing_ok=True)
    print("\n[CONSILIUM] Робочі ваги оновлено атомарно:", active_path)
    print("[CONSILIUM] Попередні ваги (1 копія):", rollback_path)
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
    selection = input("Номер (0 = назад): ").strip()
    if not selection.isdigit() or not 0 <= int(selection) <= len(candidates):
        print("Неправильний номер.")
        return
    if int(selection) == 0:
        return
    finalize_training_candidate(candidates[int(selection) - 1][0])

'''


def replace_once(source, old, new, desc):
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"STOP: {desc}: expected 1 anchor, found {count}")
    return source.replace(old, new, 1)

new_worker = replace_once(worker_src,
    "def start_proposal_training(event_id):",
    helper + "def start_proposal_training(event_id):",
    "training helpers")
new_worker = replace_once(new_worker,
    '        print("5. Розглянути пропозиції навчання")',
    '        print("5. Розглянути пропозиції навчання")\n'
    '        print("6. Завершити схвалене донавчання")',
    "main menu entry")
new_worker = replace_once(new_worker,
    '        if choice == "5":\n            choose_proposal_for_training()',
    '        if choice == "6":\n            choose_candidate_to_finalize()\n            return\n'
    '        if choice == "5":\n            choose_proposal_for_training()',
    "main menu action")
new_worker = replace_once(new_worker,
    '    print("Наступний етап: перевірка до/після.")',
    '    print("Наступний етап: автоматична перевірка й рішення людини.")\n'
    '    finalize_training_candidate(event_id)',
    "auto-verify after new training")

old_router = '''@lru_cache(maxsize=1)
def load_models():
    return {
        key: joblib.load(config["path"])
        for key, config in CONFIG.items()
    }
'''
new_router_loader = '''@lru_cache(maxsize=1)
def _load_models_for_files(signature):
    """Cache only the latest on-disk model generation."""
    return {
        key: joblib.load(config["path"])
        for key, config in CONFIG.items()
    }


def load_models():
    """Reload models when an approved production file changes on disk."""
    signature = tuple(
        (key, config["path"].stat().st_mtime_ns, config["path"].stat().st_size)
        for key, config in CONFIG.items()
    )
    return _load_models_for_files(signature)
'''
new_router = replace_once(router_src, old_router, new_router_loader, "model loader")

for path, src in ((worker_path, new_worker), (router_path, new_router)):
    ast.parse(src, filename=str(path))
    compile(src, str(path), "exec")

backups = [p.with_name(p.name + ".before_29414.bak") for p in (worker_path, router_path)]
if any(p.exists() for p in backups):
    raise SystemExit("STOP: patch backups already exist. No changes.")

for original, backup, src in zip((worker_path, router_path), backups, (worker_src, router_src)):
    backup.write_text(src, encoding="utf-8")

# Both are syntax-checked. Update each using atomic file replacement.
for path, content in ((worker_path, new_worker), (router_path, new_router)):
    temp = path.with_name(path.name + ".29414.tmp")
    if temp.exists():
        raise SystemExit(f"STOP: temporary patch file already exists: {temp}")
    temp.write_text(content, encoding="utf-8")
    os.chmod(temp, path.stat().st_mode)
    os.replace(temp, path)

print("=== КРОК 294.14: PASS ===")
print("Gemini API requests: 0")
print("Training now: NO")
print("Production MLP modified now: NO")
print("Gemini menu: [6] Завершити схвалене донавчання")
print("Future new approvals: auto-check then human activation prompt")
print("Maximum training steps per approved example: 3")
print("Gate: approved example corrected + no new errors on diagnostic suite")
print("Extra: 8 fresh synthetic light probes (not blind field validation)")
print("On activation: one previous model backup; candidate removed")
print("Router: reload model files by timestamp on later events (after one restart)")
print("Backups:")
for path in backups:
    print(" ", path)
