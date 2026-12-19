
"""Розширені контекстні ознаки Consilium v0.4 CORE."""

from feature_extractor_v04 import (
    FEATURE_NAMES as BASE_NAMES,
    extract_features as base_extract,
    extract_scenario,
)

EXTRA_NAMES = [
    "binary_sensor_value",
    "sensor_armed_interaction",
    "light_context_active",
    "light_value_in_context",
]

FEATURE_NAMES = BASE_NAMES + EXTRA_NAMES

def extract_features(event):
    base = base_extract(event)
    scenario = extract_scenario(event)

    if base is None or scenario is None:
        return None

    name = scenario["scenario"]
    armed = base[10] if base[11] else 0.0
    expected_off = base[12] if base[13] else 0.0

    binary = (
        base[2] if name in ("door", "motion")
        else 0.0
    )

    light_active = (
        armed * expected_off
        if name == "light" else 0.0
    )

    light_value = (
        base[2] * light_active
        if name == "light" else 0.0
    )

    return base + [
        binary,
        binary * armed,
        light_active,
        light_value,
    ]
