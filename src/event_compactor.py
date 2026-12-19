"""Компактне представлення подій для локальної LLM."""


def compact_event(event):
    if not isinstance(event, dict):
        raise ValueError("Подія повинна бути словником")

    mqtt = event.get("mqtt")
    observations = event.get("observations")
    rules = event.get("detected_rules")

    if not isinstance(mqtt, dict):
        raise ValueError("Поки підтримуються лише MQTT-події")
    if not isinstance(observations, dict):
        raise ValueError("Відсутні observations")
    if not isinstance(rules, list):
        raise ValueError("Некоректні detected_rules")

    result = {
        "type": "mqtt_sensor",
        "topic": mqtt.get("topic"),
    }

    if "temperature" in observations:
        result["temperature"] = observations["temperature"]

    result["rule"] = rules[0] if len(rules) == 1 else rules

    if observations.get("confidence") is not None:
        result["confidence"] = observations["confidence"]

    return result
