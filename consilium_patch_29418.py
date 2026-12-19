#!/usr/bin/env python3
"""One-time patch: balanced/replay incremental training in the existing Gemini UI.

Run from MAN_SmartHome_Portable root. Does not call Gemini, train, or
change model weights when installing; it edits gemini_worker_v04.py only.
"""
from pathlib import Path
import ast
import os

root = Path.cwd()
path = root / 'gemini_worker_v04.py'
backup = root / 'gemini_worker_v04.py.before_29418.bak'
stage = root / 'gemini_worker_v04.py.29418.tmp'

if not path.is_file():
    raise SystemExit('STOP: gemini_worker_v04.py not found')
if backup.exists() or stage.exists():
    raise SystemExit('STOP: patch 294.18 backup/temp already exists')

source = path.read_text(encoding='utf-8')
if 'BALANCED_REPLAY_29418' in source:
    raise SystemExit('STOP: patch 294.18 already installed')
start = source.find('def finalize_training_candidate(event_id):')
end = source.find('\ndef choose_candidate_to_finalize():', start)
if start < 0 or end < 0:
    raise SystemExit('STOP: expected patch 294.14 was not found')
segment = source[start:end]

old_begin = '''    original = joblib.load(active_path)
    trial = joblib.load(candidate_path)
    old_pred = np.asarray(original.predict(X), dtype=int)
'''
old_end_marker = '''    # A predefined, distinct set of synthetic light measurements, not used
'''
old_end = '''    print("\\nПеревірку пройдено, додаткових кроків:", selected_step - 1)
'''
if segment.count(old_begin) != 1 or segment.count(old_end_marker) != 1 or segment.count(old_end) != 1:
    raise SystemExit('STOP: validation/training code has unexpected structure')

# The replacements include the former three-step algorithm AND its extra
# probe gate. Other integrity checks and the atomic activation code remain.
start_pos = segment.index(old_begin)
end_pos = segment.index(old_end) + len(old_end)
new_training = r'''    # BALANCED_REPLAY_29418 — use the CURRENT production weights as starting
    # point, not the one-example candidate. That candidate was checked above
    # for provenance and ties this operation to the human-approved event.
    original = joblib.load(active_path)
    trial = joblib.load(active_path)
    old_pred = np.asarray(original.predict(X), dtype=int)
    old_correct = int((old_pred == y).sum())
    old_event_prob = float(original.predict_proba(x)[0, list(original.classes_).index(1)])
    holdout_vectors = {tuple(v.tolist()) for v in X}

    # Replay uses original TRAINING data, never the diagnostic holdout CSV.
    # These are original synthetic labels, not Gemini/human reviewed events.
    replay_paths = {
        "legacy": ROOT / "consilium/data/synthetic_v03.csv",
        "context": ROOT / "consilium/data/synthetic_v04_core_v2.csv",
        "beacon": ROOT / "consilium/data/synthetic_v04_beacon.csv",
    }
    replay_file = replay_paths[model_id]
    if not replay_file.is_file():
        print("STOP: немає початкового навчального набору:", replay_file)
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
        print(f"Крок {step:>2}: label={predicted}, P(class 1)={probability:.4f}, "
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
'''
new_segment = segment[:start_pos] + new_training + segment[end_pos:]
if 'selected_step = None' not in new_segment:
    raise SystemExit('STOP: validation logic not installed')

updated = source[:start] + new_segment + source[end:]
old_hint = '    selection = input("Номер (0 = назад): ").strip()'
new_hint = '    selection = input(f"Номер (1..{len(candidates)} = навчання, 0 = назад): ").strip()'
if updated.count(old_hint) != 1:
    raise SystemExit('STOP: expected training-menu prompt not found')
updated = updated.replace(old_hint, new_hint, 1)

ast.parse(updated, filename=str(path))
compile(updated, str(path), 'exec')

# Atomic replace after a source backup. No model files touched.
backup.write_text(source, encoding='utf-8')
stage.write_text(updated, encoding='utf-8')
os.chmod(stage, path.stat().st_mode)
os.replace(stage, path)
print('=== КРОК 294.18: PASS ===')
print('Changed: gemini_worker_v04.py only')
print('Gemini API calls: 0 | Training steps now: 0')
print('Production models: UNCHANGED')
print('Max future training steps: 16, with early stopping')
print('Added: balanced approved+rule anchors+original train replay')
print('Protection: zero new diagnostic errors; human deploy approval')
print('Menu 6: existing candidate can be resumed; no new Gemini call')
print('Backup:', backup)
