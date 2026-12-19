import json
import math
import statistics
import subprocess
from pathlib import Path

BASE = Path.home() / "MAN_SmartHome"
OUT = Path.home() / "MAN_SmartHome_Portable/experiments/accelerometer_abc"

FILES = {
    "A": "accelerometer_A_stationary.pcapng",
    "B": "accelerometer_B_slow_rotation.pcapng",
    "C": "accelerometer_C_sharp_movements.pcapng",
}

for key, filename in FILES.items():
    result = subprocess.run(
        [
            "tshark", "-r", str(BASE / "pcap" / filename),
            "-Y", 'mqtt.msgtype == 3 && mqtt.topic == "android/sensor"',
            "-T", "fields",
            "-e", "frame.time_relative",
            "-e", "mqtt.msg_text",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    samples = []

    for line in result.stdout.splitlines():
        try:
            t, payload = line.split("\t", 1)
            obj = json.loads(payload)

            if obj.get("type") != "android.sensor.accelerometer_uncalibrated":
                continue

            values = [float(v) for v in obj["values"][:3]]
            if not all(math.isfinite(v) for v in values):
                continue

            samples.append((float(t), values))

        except (ValueError, TypeError, KeyError, IndexError):
            continue

    if len(samples) < 2:
        raise RuntimeError(f"{key}: недостатньо вимірювань")

    def stats(values):
        return {
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "mean": round(statistics.mean(values), 4),
            "std": round(statistics.pstdev(values), 4),
        }

    axes = {
        axis: stats([s[1][i] for s in samples])
        for i, axis in enumerate("xyz")
    }

    magnitudes = [
        math.sqrt(sum(v * v for v in values))
        for _, values in samples
    ]

    event = {
        "event_id": f"ACC-{key}",
        "source": {"type": "pcap"},
        "mqtt": {
            "message_type": "PUBLISH",
            "topic": "android/sensor",
        },
        "observations": {
            "sensor_type": "android.sensor.accelerometer_uncalibrated",
            "measurement_unit": "m/s^2",
            "sample_count": len(samples),
            "duration_seconds": round(samples[-1][0] - samples[0][0], 3),
            "axes": axes,
            "acceleration_magnitude": stats(magnitudes),
        },
        "detected_rules": [],
    }

    output = OUT / f"{key}_event.json"
    output.write_text(
        json.dumps(event, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"{key}: {len(samples)} вимірювань -> {output.name}; "
        f"std(X,Y,Z) = "
        f"{axes['x']['std']}, "
        f"{axes['y']['std']}, "
        f"{axes['z']['std']}"
    )
