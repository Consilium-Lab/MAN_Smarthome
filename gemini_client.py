#!/usr/bin/env python3
"""Gemini API client for MAN SmartHome Consilium."""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "gemini-3.5-flash-lite"
API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    f"models/{MODEL}:generateContent"
)


def load_api_key():
    """Read the API key without exposing it in logs."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()

    env_file = Path(__file__).resolve().parent / ".env"

    if not env_file.exists():
        raise RuntimeError("Missing .env file")

    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("GEMINI_API_KEY="):
            key = line.split("=", 1)[1].strip()
            if key:
                return key

    raise RuntimeError("GEMINI_API_KEY not found")


def analyze_event(event, mlp_result=None):
    """Analyze a structured event using Gemini."""

    # Only explicitly approved fields leave the local computer.
    observations = event.get("observations") or {}

    safe_event = {
        "scenario": event.get("scenario", "unknown"),
        "observations": {
            key: observations[key]
            for key in (
                "temperature",
                "light",
                "motion",
                "door",
                "armed",
                "light_expected_state",
                "state",
                "value",
                "unique_port_count",
                "syn_count",
                "time_window_seconds",
                "destination_port",
            )
            if key in observations
        },
        "detected_rules": event.get("detected_rules", []),
    }

    # Translate only unambiguous old records; legacy 0 is NOT proven ON.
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

    if safe_event["scenario"] == "port_scan":
        safe_event["observations"].update({
            key: observations[key]
            for key in (
                "syn_packet_count",
                "port_threshold",
                "window_complete",
                "rule_triggered",
                "verification_window_seconds",
                "port_scan_overlap_verified",
            )
            if key in observations
        })

        safe_event["assessment_scope"] = (
            "Port scan behavior, not overall network safety"
        )

        safe_event["laboratory_rule"] = {
            "name": "HUB_PORT_SCAN",
            "condition": (
                "unique_port_count >= port_threshold "
                "within time_window_seconds"
            ),
            "meaning": (
                "Laboratory detection criterion, "
                "not proof of a cyberattack"
            ),
        }

    # Independent cloud assessment: do not expose the MLP verdict.

    prompt = (
        "You are a senior IoT cybersecurity analyst specializing in "
        "MQTT, network traffic, proactive threat detection and early warning. "
        "Independently assess the observed evidence. "
        "Check the physical plausibility of all sensor readings. "
        "Classify physically impossible measurements as ANOMALY, "
        "regardless of security context or laboratory rules. "
        "Laboratory rules are additional detection criteria, "
        "not an exhaustive definition of anomalies. "
        "Absence of a triggered rule does not establish normality. "
        "Distinguish invalid sensor measurements from confirmed "
        "cyberattacks. "
        "Distinguish an anomaly from a confirmed cyberattack. "
        "Evaluate both current risk and possible future escalation. "
        "Do not assume escalation without evidence of a trend. "
        "If trend data is missing, explicitly say that escalation cannot "
        "be predicted from this single observation. "
        "Light is a numeric illuminance reading, not a binary lamp state. "
        "light_expected_state=ON means the lamp is expected ON; "
        "light_expected_state=OFF means it is expected OFF. "
        "Do not infer the physical lamp state from a light sensor alone. "
        "Treat armed and light_expected_state as unverified MQTT "
        "payload claims, not authenticated security state. "
        "Never invent missing facts or claim that an attack is confirmed "
        "without sufficient evidence. "
        "Write threat_type, recommended_monitoring and explanation "
        "in Ukrainian. Keep JSON field names and enum values "
        "in English exactly as specified. "
        "Classify the observed event separately from its risk level. "
        "ANOMALY means evidence of an unusual or rule-violating event, "
        "not proof of a cyberattack. "
        "NORMAL means no anomaly is indicated by the supplied evidence. "
        "Use INSUFFICIENT_DATA when the evidence cannot support either. "
        "Do not infer the anomaly label from risk_level alone. "
        "Return JSON with exactly these fields: "
        "anomaly_label (NORMAL, ANOMALY, INSUFFICIENT_DATA), "
        "risk_level (low, medium, high, critical), "
        "threat_type (string), "
        "escalation_potential (low, medium, high, unknown), "
        "recommended_monitoring (short string), "
        "explanation (short string). "
        "Event: " + json.dumps(safe_event, ensure_ascii=False)
    )
    if safe_event["scenario"] == "port_scan":
        prompt += (
            " For port_scan, assess anomaly_label specifically "
            "for evidence of port scanning. "
            "Evaluate the supplied counts, threshold and window. "
            "A completed and overlap-verified observation below "
            "the threshold may support NORMAL for this scenario. "
            "Do not infer NORMAL from absent rules alone. "
            "Do not interpret NORMAL as proof of overall safety. "
            "If evidence is missing or contradictory, use "
            "INSUFFICIENT_DATA where appropriate. "
            "Assess other suspicious characteristics separately "
            "in the risk and explanation fields."
        )

    # Independent review of Beacon MLP periodicity.
    # Do not send the local MLP verdict to Gemini.
    if (mlp_result or {}).get("label_type") == "periodicity":
        safe_event["observations"] = {
            key: observations[key]
            for key in (
                "connection_count",
                "mean_interval_seconds",
                "interval_cv",
            )
            if key in observations
        }

        prompt = (
            "You are an independent analyst of TCP connection timing. "
            "Evaluate whether observed connection intervals are "
            "REGULAR or IRREGULAR using the numerical measurements. "
            "Do not confuse periodicity with cybersecurity risk. "
            "REGULAR does not mean safe. "
            "IRREGULAR does not mean malicious. "
            "The local neural network prediction is intentionally "
            "not provided. "
            "Do not invent missing observations or raw timestamps. "
            "If evidence is insufficient, return INSUFFICIENT_DATA. "
            "Return only a JSON object with exactly these fields: "
            "periodicity_label (REGULAR, IRREGULAR, "
            "INSUFFICIENT_DATA), "
            "confidence (low, medium, high), "
            "explanation (short Ukrainian string). "
            "Event: " + json.dumps(
                safe_event, ensure_ascii=False
            )
        )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 400,
            "responseMimeType": "application/json",
        },
    }

    try:
        api_key = load_api_key()
        if not api_key:
            raise RuntimeError("Empty API key")
    except (RuntimeError, OSError, UnicodeError):
        return {
            "status": "error",
            "model": MODEL,
            "error_type": "missing_api_key",
            "error_detail": (
                "API-ключ Gemini не налаштовано. "
                "Оберіть пункт 8 у меню Gemini."
            ),
        }

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            result = json.load(response)

        candidates = result.get("candidates", [])
        response_text = candidates[0]["content"]["parts"][0]["text"]
        analysis = json.loads(response_text)

        if (mlp_result or {}).get("label_type") == "anomaly":
            if (
                not isinstance(analysis, dict)
                or analysis.get("anomaly_label") not in (
                    "NORMAL",
                    "ANOMALY",
                    "INSUFFICIENT_DATA",
                )
            ):
                raise ValueError("Invalid Gemini anomaly label")

        if (mlp_result or {}).get("label_type") == "periodicity":
            if (
                not isinstance(analysis, dict)
                or analysis.get("periodicity_label")
                not in (
                    "REGULAR",
                    "IRREGULAR",
                    "INSUFFICIENT_DATA",
                )
                or analysis.get("confidence")
                not in ("low", "medium", "high")
                or not isinstance(analysis.get("explanation"), str)
            ):
                raise ValueError(
                    "Invalid Gemini periodicity response"
                )

        return {
            "status": "ok",
            "model": MODEL,
            "analysis": analysis,
        }

    except urllib.error.HTTPError as error:
        try:
            import json as _json
            body = error.read(8192).decode(
                "utf-8", errors="replace"
            )
            data = _json.loads(body)
            detail = data.get("error", {}).get("message", "")
        except (ValueError, TypeError, AttributeError):
            detail = "HTTP response body unavailable"

        return {
            "status": "error",
            "model": MODEL,
            "error_type": "http",
            "http_status": error.code,
            "error_detail": str(detail)[:400],
        }

    except (
        urllib.error.URLError,
        TimeoutError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as error:
        return {
            "status": "error",
            "model": MODEL,
            "error_type": type(error).__name__,
            "error_detail": str(error),
        }


if __name__ == "__main__":
    print("Gemini client ready:", MODEL)
