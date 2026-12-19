from pathlib import Path
import ast
import shutil
import os

ROOT = Path.cwd()
paths = [Path('src/analyzer.py'), Path('traffic_generator.py'), Path('gemini_client.py')]
source = {p: (ROOT / p).read_text(encoding='utf-8') for p in paths}
updated = source.copy()

def replace_one(path, old, new):
    s = updated[path]
    n = s.count(old)
    if n != 1:
        raise SystemExit(f'STOP: {path}: expected exactly 1 match, got {n}. Nothing changed.')
    updated[path] = s.replace(old, new, 1)

p = Path('src/analyzer.py')
replace_one(p,
'''                            if (
                                sensor_name == "light"
                                and type(obj.get("light_expected_off")) is int
                                and obj["light_expected_off"] in (0, 1)
                            ):
                                observations["light_expected_off"] = (
                                    obj["light_expected_off"]
                                )''',
'''                            if sensor_name == "light":
                                state = obj.get("light_expected_state")
                                if type(state) is str and state in ("ON", "OFF"):
                                    observations["light_expected_state"] = state
                                    observations["light_expected_off"] = int(
                                        state == "OFF"
                                    )
                                elif (
                                    type(obj.get("light_expected_off")) is int
                                    and obj["light_expected_off"] in (0, 1)
                                ):
                                    observations["light_expected_off"] = (
                                        obj["light_expected_off"]
                                    )
                                    if obj["light_expected_off"] == 1:
                                        observations["light_expected_state"] = "OFF"''')
replace_one(p,
'''                            and type(obj.get("light_expected_off")) is int
                            and obj["light_expected_off"] == 1''',
'''                            and (
                                obj.get("light_expected_state") == "OFF"
                                if obj.get("light_expected_state") in ("ON", "OFF")
                                else (
                                    type(obj.get("light_expected_off")) is int
                                    and obj["light_expected_off"] == 1
                                )
                            )''')
replace_one(p,
'''                                            {"light_expected_off": 1}''',
'''                                            {
                                                "light_expected_off": 1,
                                                "light_expected_state": "OFF",
                                            }''')

p = Path('traffic_generator.py')
replace_one(p,
'''    if number == 2 and armed:
        payload["light_expected_off"] = 1''',
'''    if number == 2 and armed:
        # Existing simulator condition, now expressed as text.
        # Do not invent ON for disarmed events.
        payload["light_expected_state"] = "OFF"''')

p = Path('gemini_client.py')
replace_one(p,
'''                "light_expected_off",''',
'''                "light_expected_state",''')
replace_one(p,
'''    # Independent cloud assessment: do not expose the MLP verdict.''',
'''    # Translate only unambiguous old records; legacy 0 is NOT proven ON.
    if safe_event["scenario"] == "light":
        state = observations.get("light_expected_state")
        if type(state) is not str or state not in ("ON", "OFF"):
            old_off = observations.get("light_expected_off")
            state = "OFF" if type(old_off) is int and old_off == 1 else None
        if state is None:
            safe_event["observations"].pop("light_expected_state", None)
        else:
            safe_event["observations"]["light_expected_state"] = state
        safe_event["laboratory_rule"] = {
            "name": "UNEXPECTED_LIGHT_WHILE_OFF",
            "condition": "armed=1 AND light_expected_state=OFF AND light>=100",
            "meaning": "laboratory alert, not proof of a cyberattack",
        }

    # Independent cloud assessment: do not expose the MLP verdict.''')
replace_one(p,
'''        "Treat armed and light_expected_off as unverified MQTT "
        "payload claims, not authenticated security state. "''',
'''        "Light is a numeric illuminance reading, not a binary lamp state. "
        "light_expected_state=ON means the lamp is expected ON; "
        "light_expected_state=OFF means it is expected OFF. "
        "Do not infer the physical lamp state from a light sensor alone. "
        "Treat armed and light_expected_state as unverified MQTT "
        "payload claims, not authenticated security state. "''')

for p, s in updated.items():
    ast.parse(s, filename=str(p))

backup_dir = ROOT / 'backups' / 'before_light_state_29603'
if backup_dir.exists():
    raise SystemExit('STOP: backup dir exists, no changes made')
backup_dir.mkdir(parents=True)
for p in paths:
    dst = backup_dir / p
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / p, dst)

for p in paths:
    original = ROOT / p
    temp = original.with_name(original.name + '.29603.tmp')
    temp.write_text(updated[p], encoding='utf-8')
    os.chmod(temp, original.stat().st_mode)
    os.replace(temp, original)

print('296.03 PASS: 3 files updated, syntax checked, backups saved')
print('Backup:', backup_dir)
print('Model weights: unchanged; no API calls')
print('Restart LIVE system for analyzer/generator changes')
