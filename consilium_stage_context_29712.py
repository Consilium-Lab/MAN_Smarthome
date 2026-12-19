#!/usr/bin/env python3
"""Consilium Context MLP experiment 297.12; STAGED candidate, never production.

Run from ~/MAN_SmartHome_Portable with .venv/bin/python.
Uses original production model and reproduces balanced replay exactly as in
observed gemini_worker_v04.py (lines 434-577). No cloud API; saves only a research candidate and diagnostic metadata outside production.
"""
import csv
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np

ROOT = Path.cwd()
EID = 'MQTT-0d569da36485'
LR_VALUES = (0.00045, 0.00050)
PREFIX = 'consilium_v04_context'
MODEL = ROOT / 'models' / (PREFIX + '.joblib')
META = ROOT / 'models' / (PREFIX + '_' + EID + '_candidate.json')
JOURNAL = ROOT / 'results/mlp_approved_training_v04.jsonl'
HOLDOUT = ROOT / 'consilium/data/holdout_b0_v01/context_holdout_b0_v01.csv'
REPLAY = ROOT / 'consilium/data/synthetic_v04_core_v2.csv'


def require(cond, message):
    if not cond:
        raise RuntimeError('STOP: ' + message)


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        return list(reader), (reader.fieldnames or [])


def predictions(model, X):
    return np.asarray(model.predict(X), dtype=int)


def p1(model, X):
    return np.asarray(model.predict_proba(X)[:, list(model.classes_).index(1)], dtype=float)


def main():
    for p in (MODEL, META, JOURNAL, HOLDOUT, REPLAY):
        require(p.is_file(), f'немає файлу {p}')
    meta = json.loads(META.read_text(encoding='utf-8'))
    names = list(meta['feature_names'])
    require(len(names) == 24 and len(set(names)) == 24, 'очікується 24 унікальні ознаки')
    require(meta.get('source_model_sha256') == file_sha(MODEL), 'джерельна MLP відрізняється від метаданих кандидата')

    approvals = []
    with JOURNAL.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('event_id') == EID and r.get('training_approved') is True:
                approvals.append(r)
    require(len(approvals) == 1, f'має бути один схвалений запис, знайдено {len(approvals)}')
    approved = approvals[0]
    require(approved.get('feature_names') == names, 'порядок ознак не збігається')
    require(approved.get('model_id') == 'context' and approved.get('scenario') == 'light', 'не той сценарій/модель')
    require(int(approved.get('label', -1)) == 1, 'схвалена мітка не ANOMALY')
    x = np.asarray([approved['features']], dtype=float)
    require(x.shape == (1, 24) and np.isfinite(x).all(), 'некоректні навчальні ознаки')

    controls, columns = read_csv(HOLDOUT)
    label_col = next((key for key in ('label', 'expected_label', 'target', 'y', 'ground_truth', 'anomaly_label', 'is_anomaly') if key in columns), None)
    require(label_col is not None and all(n in columns for n in names), 'схема контрольного CSV не відповідає моделі')
    X = np.asarray([[float(r[n]) for n in names] for r in controls], dtype=float)
    y = np.asarray([int(r[label_col]) for r in controls], dtype=int)
    require(len(y) == 44 and np.isfinite(X).all(), 'контрольний набір не 44 рядки або містить некоректні дані')
    holdout_vectors = {tuple(v.tolist()) for v in X}

    source, rcols = read_csv(REPLAY)
    replay_label = next((key for key in ('label', 'expected_label', 'target', 'y', 'ground_truth', 'anomaly_label', 'is_anomaly') if key in rcols), None)
    require(replay_label is not None and all(n in rcols for n in names), 'схема початкового CSV не відповідає моделі')
    groups = {}
    for r in source:
        try:
            v = np.asarray([float(r[n]) for n in names], dtype=float)
            target = int(r[replay_label])
            scenario = str(r.get('scenario_id', 'all'))
        except (ValueError, TypeError, KeyError):
            continue
        if target not in (0, 1) or not np.isfinite(v).all() or tuple(v.tolist()) in holdout_vectors:
            continue
        groups.setdefault((scenario, target), []).append(v)
    replay_x, replay_y = [], []
    for key in sorted(groups):
        values = groups[key]
        for index in np.linspace(0, len(values) - 1, min(2, len(values)), dtype=int):
            replay_x.append(values[int(index)])
            replay_y.append(key[1])
    require(len(replay_y) == 8 and set(replay_y) == {0, 1}, f'історичний replay не з 8 прикладів, а з {len(replay_y)}')

    idx = {n: i for i, n in enumerate(names)}
    for name in ('sensor_value', 'light_value_in_context', 'armed', 'light_expected_off', 'light_context_active'):
        require(name in idx, 'відсутня ознака ' + name)
    require(float(x[0, idx['sensor_value']]) == 100.1 and float(x[0, idx['armed']]) == 1 and float(x[0, idx['light_expected_off']]) == 1, 'контекст схваленої події змінився')
    anchor_x, anchor_y = [x[0].copy()], [1]
    for value, label in ((99.5, 0), (99.8, 0), (100.2, 1)):
        vec = x[0].copy()
        vec[idx['sensor_value']] = value
        vec[idx['light_value_in_context']] = value
        require(tuple(vec.tolist()) not in holdout_vectors, 'навчальний приклад перекривається з holdout')
        anchor_x.append(vec)
        anchor_y.append(label)
    batch_x = np.vstack([np.repeat(np.asarray(anchor_x), 3, axis=0), np.asarray(replay_x)])
    batch_y = np.concatenate([np.repeat(np.asarray(anchor_y, dtype=int), 3), np.asarray(replay_y)])
    require(batch_x.shape == (20, 24) and int((batch_y == 0).sum()) == 10 and int((batch_y == 1).sum()) == 10, 'навчальний пакет не 20 = 10+10')

    baseline = joblib.load(MODEL)
    old_pred = predictions(baseline, X)
    old_ok = int((old_pred == y).sum())
    print('=== CONSILIUM 297.10: READ-ONLY SCENARIO VALIDATION ===')
    print('Model SHA256:', file_sha(MODEL))
    print('Approved event:', EID, '| batch: 20, classes: 10/10')
    print('Diagnostic holdout:', old_ok, '/', len(y))
    print('No Gemini API calls; production weights unchanged; saves research candidate only')
    print('Scenario codes: light=2.0, door=3.0, motion=4.0')

    near_values = (99.70, 99.92, 99.95, 99.99, 99.999, 100.001, 100.01, 100.05, 100.12, 100.25, 101.50)
    def probe_vector(value, armed, expected_off):
        v = x.copy()
        v[0, idx['sensor_value']] = value
        v[0, idx['armed']] = armed
        v[0, idx['light_expected_off']] = expected_off
        v[0, idx['light_context_active']] = float(armed == 1 and expected_off == 1)
        v[0, idx['light_value_in_context']] = value if armed == 1 and expected_off == 1 else 0.0
        return v

    # These additional light conditions reuse the approved light template.
    # They are synthetic sensitivity probes, not independent external ground truth.
    conditions = [('OFF + armed', 1, 1), ('OFF + disarmed', 0, 1), ('not OFF + armed (legacy semantics)', 1, 0)]
    for lr in LR_VALUES:
        trial = joblib.load(MODEL)
        mlp = trial.named_steps['mlpclassifier']
        require(getattr(mlp, 'solver', None) == 'adam' and getattr(mlp, '_optimizer', None) is not None, 'немає збереженого Adam')
        mlp.learning_rate_init = lr
        mlp._optimizer.learning_rate_init = lr
        scaler = trial.named_steps['standardscaler']
        mlp.partial_fit(scaler.transform(batch_x), batch_y, classes=np.asarray([0, 1]))

        pred = predictions(trial, X)
        ok = int((pred == y).sum())
        regressions = np.where((old_pred == y) & (pred != y))[0].tolist()
        improvements = np.where((old_pred != y) & (pred == y))[0].tolist()
        print('\n' + '=' * 56)
        print('LR=', lr, '| actual Adam rate=', format(mlp._optimizer.learning_rate, '.9f'))
        print('44-row diagnostic:', old_ok, '->', ok, '| new-errors rows (1-based):', [i+1 for i in regressions], '| corrected rows:', [i+1 for i in improvements])
        print('Light values are numeric illuminance, not lamp ON/OFF states.')
        print('Columns: light | expected | P_before | P_after | after_label')
        for desc, armed, expected_off in conditions:
            print('\n  CONDITION:', desc, f'(armed={armed}, legacy_expected_off={expected_off})')
            misses = 0
            for value in near_values:
                v = probe_vector(value, armed, expected_off)
                expected = int(armed == 1 and expected_off == 1 and value >= 100)
                before = float(p1(baseline, v)[0]); after = float(p1(trial, v)[0]); label = int(predictions(trial, v)[0])
                misses += int(label != expected)
                print(f'  {value:8.3f} | {expected} | {before:.7f} | {after:.7f} | {label}' + ('  <-- MISMATCH' if label != expected else ''))
            print('  MISMATCHES:', misses, '/', len(near_values))
        # Door/motion must be evaluated using native holdout vectors, not
        # fabricated combinations of light features.
        for sc, sid in (('door', 3), ('motion', 4)):
            ids = [i for i, r in enumerate(controls) if str(r.get('scenario_id', '')).strip() in (str(sid), str(float(sid)))]
            if not ids:
                print(f'  {sc}: no scenario_id={sid} in diagnostic CSV; skipped')
                continue
            before_ok = int((old_pred[ids] == y[ids]).sum())
            after_ok = int((pred[ids] == y[ids]).sum())
            newbad = [i+1 for i in ids if old_pred[i] == y[i] and pred[i] != y[i]]
            print(f'  {sc}: {before_ok}/{len(ids)} -> {after_ok}/{len(ids)}, new error rows: {newbad}')
            for truth in (0, 1):
                cls_ids = [i for i in ids if y[i] == truth]
                if cls_ids:
                    b_ok = int((old_pred[cls_ids] == y[cls_ids]).sum())
                    a_ok = int((pred[cls_ids] == y[cls_ids]).sum())
                    print(f'    label={truth}: {b_ok}/{len(cls_ids)} -> {a_ok}/{len(cls_ids)}')
            for i in ids:
                print(f'    control row {i+1}: expected={y[i]}, before={old_pred[i]}, after={pred[i]}')
        # Stage only the preselected LR=0.00045 candidate, without deployment.
        if lr == 0.00045:
            require(ok == 44 and not regressions, 'expected regression diagnostic failed')
            outdir = ROOT / 'models' / 'research_candidates_29712'
            require(not outdir.exists(), 'research directory already exists; refusing to overwrite')
            outdir.mkdir(parents=True, exist_ok=False)
            output = outdir / 'context_lr00045_approved_MQTT-0d569da36485.joblib'
            joblib.dump(trial, output)
            check = joblib.load(output)
            require(np.array_equal(check.predict(X), pred), 'saved candidate failed roundtrip validation')
            report = {
                'experiment': '297.12',
                'origin_event_id': EID,
                'baseline_sha256': file_sha(MODEL),
                'staged_candidate_sha256': file_sha(output),
                'learning_rate_init': lr,
                'adam_current_lr_after_fit': float(mlp._optimizer.learning_rate),
                'training_batch_total': len(batch_y),
                'class_0': int((batch_y == 0).sum()),
                'class_1': int((batch_y == 1).sum()),
                'baseline_diagnostic_correct': old_ok,
                'candidate_diagnostic_correct': ok,
                'diagnostic_total': len(y),
                'new_regression_rows': [i+1 for i in regressions],
                'corrected_rows': [i+1 for i in improvements],
                'independent_validation': False,
                'deployment_approved': False,
                'production_replaced': False,
                'note': 'Synthetic diagnostic data was previously used for LR tuning; candidate fails 99.999 light.'
            }
            (outdir / 'diagnostic_metadata.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
            print('\n[STAGED] Candidate:', output)
            print('[STAGED] SHA256:', file_sha(output))
            print('[STAGED] Independent validation: NOT DONE; production untouched')
    print('\n=== END: RESEARCH CANDIDATE SAVED; NO PRODUCTION DEPLOYMENT ===')
    print('Note: all new near-threshold probes are synthetic and selected after earlier diagnostics.')


if __name__ == '__main__':
    main()
