def check_sensor_values(mqtt):
    """Перевіряє значення температури та вологості."""

    if not isinstance(mqtt, dict):
        return []

    payload = mqtt.get("payload", {})

    if not isinstance(payload, dict):
        return []

    anomalies = []

    temperature = payload.get("temperature")
    humidity = payload.get("humidity")

    if (
        isinstance(temperature, (int, float))
        and not isinstance(temperature, bool)
        and (temperature < -40 or temperature > 85)
    ):
        anomalies.append({
            "rule": "EXTREME_SENSOR_VALUE",
            "evidence": f"temperature={temperature}",
            "confidence": "medium"
        })

    if (
        isinstance(humidity, (int, float))
        and not isinstance(humidity, bool)
        and (humidity < 0 or humidity > 100)
    ):
        anomalies.append({
            "rule": "EXTREME_SENSOR_VALUE",
            "evidence": f"humidity={humidity}",
            "confidence": "medium"
        })

    return anomalies
