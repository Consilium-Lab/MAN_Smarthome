"""Перекладач структурованих подій MQTT/NET для майбутньої MLP."""

SCENARIOS = {
    (1, 1): "temperature",
    (1, 2): "light",
    (1, 3): "door",
    (1, 4): "motion",
    (2, 1): "port_scan",
    (2, 2): "syn_flood",
}

MQTT_TOPICS = {
    "temperature": 1,
    "light": 2,
    "door": 3,
    "motion": 4,
}


def extract_scenario(event):
    """Повертає два коди та назву сценарію або None."""
    event_id = event.get("event_id", "")
    observations = event.get("observations") or {}
    rules = event.get("detected_rules") or []

    if not isinstance(event_id, str):
        return None

    if event_id.startswith("MQTT-"):
        mqtt = event.get("mqtt") or {}
        topic = mqtt.get("topic", "")

        if not isinstance(topic, str):
            return None

        for name, scenario_id in MQTT_TOPICS.items():
            if topic.split("/")[-1].lower() == name:
                return {
                    "source_type": 1,
                    "scenario_id": scenario_id,
                    "scenario": SCENARIOS[(1, scenario_id)],
                }

        # Деякі старі MQTT-події мають числові
        # спостереження, але не містять назви теми.
        if "temperature" in observations:
            return {
                "source_type": 1,
                "scenario_id": 1,
                "scenario": "temperature",
            }

    elif event_id.startswith("NET-"):
        # Explicit scenario for network observations.
        explicit = event.get("scenario")

        if explicit in ("port_scan", "syn_flood"):
            scenario_id = 1 if explicit == "port_scan" else 2

            return {
                "source_type": 2,
                "scenario_id": scenario_id,
                "scenario": explicit,
            }

        # Backward compatibility with historical events.
        if "HUB_PORT_SCAN" in rules:
            return {
                "source_type": 2,
                "scenario_id": 1,
                "scenario": "port_scan",
            }

        if "SERVICE_CONNECTION_FLOOD" in rules:
            return {
                "source_type": 2,
                "scenario_id": 2,
                "scenario": "syn_flood",
            }

    return None


FEATURE_NAMES = [
    "source_type",
    "scenario_id",
    "sensor_value",
    "sensor_present",
    "unique_port_count",
    "ports_present",
    "syn_count",
    "syn_present",
    "time_window_seconds",
    "window_present",
]


def extract_features(event):
    """Перетворює підтримувану JSON-подію на числовий вектор."""
    scenario = extract_scenario(event)

    if scenario is None:
        return None

    obs = event.get("observations") or {}
    name = scenario["scenario"]

    sensor_keys = {
        "temperature": "temperature",
        "light": "light",
        "door": "door",
        "motion": "motion",
    }

    sensor_key = sensor_keys.get(name)
    sensor = obs.get(sensor_key) if sensor_key else None
    ports = obs.get("unique_port_count")
    syn = obs.get("syn_count", obs.get("syn_packet_count"))
    window = obs.get("time_window_seconds")

    def numeric(value):
        if isinstance(value, bool):
            return float(value)
        if isinstance(value, (int, float)):
            return float(value)
        return None

    sensor = numeric(sensor)
    ports = numeric(ports)
    syn = numeric(syn)
    window = numeric(window)

    return [
        float(scenario["source_type"]),
        float(scenario["scenario_id"]),
        sensor if sensor is not None else 0.0,
        float(sensor is not None),
        ports if ports is not None else 0.0,
        float(ports is not None),
        syn if syn is not None else 0.0,
        float(syn is not None),
        window if window is not None else 0.0,
        float(window is not None),
    ]
