
"""Consilium v0.4: розширені ознаки IoT-подій."""

from feature_extractor import (
    FEATURE_NAMES as BASE_FEATURE_NAMES,
    extract_features as base_features,
    extract_scenario as base_scenario,
)

EXTRA_FEATURE_NAMES = [
    "armed",
    "armed_present",
    "light_expected_off",
    "light_expected_off_present",
    "connection_count",
    "connection_count_present",
    "mean_interval_seconds",
    "mean_interval_present",
    "interval_cv",
    "interval_cv_present",
]

FEATURE_NAMES = BASE_FEATURE_NAMES + EXTRA_FEATURE_NAMES


def numeric(value):
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def extract_scenario(event):
    observations = event.get("observations") or {}
    event_id = event.get("event_id", "")

    if (
        isinstance(event_id, str)
        and event_id.startswith("NET-")
        and isinstance(observations, dict)
        and all(
            key in observations
            for key in (
                "connection_count",
                "mean_interval_seconds",
                "interval_cv",
            )
        )
    ):
        return {
            "source_type": 2,
            "scenario_id": 3,
            "scenario": "beaconing",
        }

    return base_scenario(event)


def extract_features(event):
    scenario = extract_scenario(event)

    if scenario is None:
        return None

    observations = event.get("observations") or {}
    if not isinstance(observations, dict):
        return None

    if scenario["scenario"] == "beaconing":
        features = [
            2.0, 3.0,
            0.0, 0.0,
            0.0, 0.0,
            0.0, 0.0,
            0.0, 0.0,
        ]
    else:
        features = base_features(event)

    if features is None:
        return None

    extra_keys = [
        "armed",
        "light_expected_off",
        "connection_count",
        "mean_interval_seconds",
        "interval_cv",
    ]

    for key in extra_keys:
        value = numeric(observations.get(key))
        features.extend([
            value if value is not None else 0.0,
            float(value is not None),
        ])

    return features
