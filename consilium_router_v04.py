
"""Consilium v0.4: три спеціалізовані MLP = один Consilium."""

from functools import lru_cache
from pathlib import Path
import joblib
import os
import hashlib
import json
import math

from feature_extractor import (
    FEATURE_NAMES as LEGACY_NAMES,
    extract_features as legacy_features,
)
from feature_extractor_v04 import (
    FEATURE_NAMES as BEACON_NAMES,
    extract_features as beacon_features,
    extract_scenario,
)
from feature_extractor_v04_core_v2 import (
    FEATURE_NAMES as CONTEXT_NAMES,
    extract_features as context_features,
)

ROOT = Path(__file__).resolve().parent

CONFIG = {
    "legacy": {
        "path": ROOT / "models/consilium_v03.joblib",
        "names": LEGACY_NAMES,
        "extract": legacy_features,
        "type": "anomaly",
    },
    "context": {
        "path": ROOT / "models/consilium_v04_context.joblib",
        "names": CONTEXT_NAMES,
        "extract": context_features,
        "type": "anomaly",
    },
    "beacon": {
        "path": ROOT / "models/consilium_v04_beacon.joblib",
        "names": BEACON_NAMES,
        "extract": beacon_features,
        "type": "periodicity",
    },
}

ROUTES = {
    "temperature": "legacy",
    "port_scan": "legacy",
    "syn_flood": "legacy",
    "door": "context",
    "motion": "context",
    "light": "context",
    "beaconing": "beacon",
}

@lru_cache(maxsize=1)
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



# H2: experimental expanded Context diagnostics.

GROWTH_PATH = ROOT / (
    "results/context_growth_G_20261126_210137/"
    "context_expanded.npz"
)

GROWTH_BASE_SHA = 'e32dbf17e613bab1bc9fc784ad7e6e6a88e849f149c9842abcc91b9cd49c902a'
GROWTH_GRAPH_SHA = 'dcd15e6d944a4ce9a3319f7dd2cf72ef0f3384609a5cb7345ab43c785f109bb1'


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _load_context_growth(graph_sha):

    from context_growth_runtime import ContextGraph

    if _sha256(GROWTH_PATH) != graph_sha:
        raise ValueError("Expanded graph checksum mismatch")

    graph = ContextGraph(GROWTH_PATH)

    if _sha256(GROWTH_PATH) != graph_sha:
        raise ValueError("Graph changed during loading")

    if graph.g["source_sha256"].item() != GROWTH_BASE_SHA:
        raise ValueError("Unexpected source model")

    if graph.feature_names != list(CONFIG["context"]["names"]):
        raise ValueError("Feature schema mismatch")

    return graph


def _context_growth_shadow(local):

    base_path = CONFIG["context"]["path"]

    if _sha256(base_path) != GROWTH_BASE_SHA:
        raise ValueError("Incompatible production Context version")

    if _sha256(GROWTH_PATH) != GROWTH_GRAPH_SHA:
        raise ValueError("Unexpected expanded graph version")

    graph = _load_context_growth(GROWTH_GRAPH_SHA)

    output = graph.forward([local["features"]])

    base_score = float(output["base_score"][0])
    base_prediction = int(output["base_prediction"][0])

    if base_prediction != local["prediction"]:
        raise ValueError("Base prediction mismatch")

    if not math.isclose(
        base_score,
        local["anomaly_probability"],
        rel_tol=0,
        abs_tol=1e-12
    ):
        raise ValueError("Base score mismatch")

    if _sha256(base_path) != GROWTH_BASE_SHA:
        raise ValueError("Base model changed during evaluation")

    if _sha256(GROWTH_PATH) != GROWTH_GRAPH_SHA:
        raise ValueError("Graph changed during evaluation")

    prediction = int(output["prediction"][0])

    return {
        "status": "ok",
        "mode": "shadow",
        "graph_sha256": GROWTH_GRAPH_SHA,
        "base_model_sha256": GROWTH_BASE_SHA,
        "parameter_count": graph.parameter_count,
        "base_score": base_score,
        "base_prediction": base_prediction,
        "branch_active": bool(output["branch_active"][0]),
        "branch_score": float(output["branch_score"][0]),
        "branch_prediction": int(output["branch_prediction"][0]),
        "expanded_score": float(output["final_score"][0]),
        "expanded_prediction": prediction,
        "expanded_label": "ANOMALY" if prediction else "NORMAL",
        "decision_difference": prediction != base_prediction,
        "production_decision_changed": False
    }




# J4: verified expanded Context.

GROWTH_V3_ENABLE = ROOT / "results/context_growth_active.flag"


def _growth_v3_config():

    raw = GROWTH_V3_ENABLE.read_text().strip()

    if raw == "Context 549 enabled":
        return (
            ROOT / (
                "results/context_growth_I3_20261126_221826/"
                "context_expanded_549.npz"
            ),
            "050f174195daf8d3c01e1f54ccdf8742d"
            "38fefe23c9e36266a233bb976cd6887",
            549
        )

    data = json.loads(raw)

    path = (ROOT / data["graph_path"]).resolve()
    path.relative_to(ROOT)

    count = data["parameter_count"]

    if type(count) is not int or count < 547:
        raise ValueError("Invalid parameter count")

    return path, data["graph_sha256"], count


@lru_cache(maxsize=1)
def _load_growth_v3(path, digest, parameter_count):

    from context_growth_runtime_v3 import ContextGraphV3

    if _sha256(path) != digest:
        raise ValueError("Graph checksum mismatch")

    graph = ContextGraphV3.load(path)

    if _sha256(path) != digest:
        raise ValueError("Graph changed during loading")

    if graph.g["source_sha256"].item() != GROWTH_BASE_SHA:
        raise ValueError("Source model mismatch")

    if graph.feature_names != list(CONTEXT_NAMES):
        raise ValueError("Feature schema mismatch")

    if graph.parameter_count != parameter_count:
        raise ValueError("Unexpected parameter count")

    return graph


def _apply_growth_v3(local):
    path, digest, parameter_count = _growth_v3_config()


    base_path = CONFIG["context"]["path"]

    if _sha256(base_path) != GROWTH_BASE_SHA:
        raise ValueError("Base model checksum mismatch")

    if _sha256(path) != digest:
        raise ValueError("Expanded graph checksum mismatch")

    graph = _load_growth_v3(path, digest, parameter_count)

    out = graph.forward([local["features"]])

    base_score = float(out["base_score"][0])
    base_prediction = local["prediction"]

    if not math.isclose(
        base_score,
        local["anomaly_probability"],
        rel_tol=0,
        abs_tol=1e-12
    ):
        raise ValueError("Base score mismatch")

    if _sha256(base_path) != GROWTH_BASE_SHA:
        raise ValueError("Base model changed")

    if _sha256(path) != digest:
        raise ValueError("Expanded graph changed")

    prediction = int(out["prediction"][0])
    score = float(out["final_score"][0])

    result = dict(local)

    result["prediction"] = prediction
    result["label"] = "ANOMALY" if prediction else "NORMAL"
    result["anomaly_probability"] = score
    result["score_kind"] = "maximum_sigmoid_score"

    result["context_growth"] = {
        "status": "ok",
        "mode": "active",
        "parameter_count": graph.parameter_count,
        "graph_sha256": digest,
        "base_model_sha256": GROWTH_BASE_SHA,
        "base_prediction": base_prediction,
        "base_score": base_score,
        "branch_ids": graph.g["branch_ids"].tolist(),
        "branch_scores": out["branch_scores"][0].tolist(),
        "branch_active": out["branch_active"][0].tolist(),
        "expanded_prediction": prediction,
        "expanded_score": score,
        "production_decision_changed":
            prediction != base_prediction
    }

    return result


def classify_event(event):
    scenario_info = extract_scenario(event)
    scenario = (
        scenario_info.get("scenario")
        if scenario_info else None
    )
    model_id = ROUTES.get(scenario)

    def unsupported(reason):
        return {
            "status": "unsupported",
            "scenario": scenario,
            "model_id": model_id,
            "reason": reason,
            "prediction": None,
        }

    if model_id is None:
        return unsupported("unknown_scenario")

    observations = event.get("observations") or {}
    if not isinstance(observations, dict):
        return unsupported("invalid_observations")

    if model_id == "context":
        required = {
            "door": ("door", "armed"),
            "motion": ("motion", "armed"),
            "light": (
                "light", "armed", "light_expected_off"
            ),
        }[scenario]

        if not all(key in observations for key in required):
            return unsupported("missing_context")

    if model_id == "beacon":
        for key in (
            "connection_count",
            "mean_interval_seconds",
            "interval_cv",
        ):
            value = observations.get(key)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not 0 <= value < float("inf")
            ):
                return unsupported("invalid_beacon_features")

    config = CONFIG[model_id]
    features = config["extract"](event)

    if features is None:
        return unsupported("unsupported_features")

    if len(features) != len(config["names"]):
        return unsupported("feature_count_mismatch")

    model = load_models()[model_id]
    prediction = int(model.predict([features])[0])
    classes = list(model.classes_)

    probability = float(
        model.predict_proba([features])[0][
            classes.index(1)
        ]
    )

    label_type = config["type"]

    if label_type == "periodicity":
        label = "REGULAR" if prediction else "IRREGULAR"
    else:
        label = "ANOMALY" if prediction else "NORMAL"

    result = {
        "status": "ok",
        "scenario": scenario,
        "model_id": model_id,
        "label_type": label_type,
        "prediction": prediction,
        "label": label,
        "anomaly_probability": (
            probability if label_type == "anomaly"
            else None
        ),
        "regularity_probability": (
            probability if label_type == "periodicity"
            else None
        ),
        "feature_names": list(config["names"]),
        "features": [float(x) for x in features],
    }

    if model_id == "context" and GROWTH_V3_ENABLE.exists():

        try:
            return _apply_growth_v3(result)

        except Exception as exc:
            return unsupported(
                "expanded_context_error: " + str(exc)
            )

    if (
        model_id == "context"
        and os.getenv("CONSILIUM_CONTEXT_SHADOW", "0") == "1"
    ):
        try:
            result["context_growth_shadow"] = (
                _context_growth_shadow(result)
            )
        except Exception as exc:
            result["context_growth_shadow"] = {
                "status": "error",
                "mode": "shadow",
                "error": str(exc),
                "production_decision_changed": False
            }

    return result

