import uuid
from beaconing_context_experiment import evaluate_beaconing_context
from datetime import datetime, timezone


def create_beaconing_event(
    source_ip,
    target_ip,
    target_port,
    timestamp,
    analysis,
    authorization_status="unknown",
    source_type="synthetic",
    direction="unknown",
):
    """Формує експериментальну NET-подію про TCP-періодичність."""

    return {
        "event_id": f"NET-{uuid.uuid4().hex[:12]}",
        "timestamp": datetime.fromtimestamp(
            timestamp, tz=timezone.utc
        ).isoformat().replace("+00:00", "Z"),
        "source": {"type": source_type},
        "network": {
            "client_ip": source_ip,
            "target_ip": target_ip,
            "target_port": target_port,
            "direction": direction,
        },
        "mqtt": None,
        "observations": {
            "connection_count": analysis["connection_count"],
            "mean_interval_seconds": analysis["mean_interval_seconds"],
            "interval_cv": analysis["interval_cv"],
            "periodicity_status": analysis["status"],
            "authorization_status": authorization_status,
            "context_assessment": evaluate_beaconing_context(
                analysis["status"], authorization_status
            ),
        },
        "detected_rules": [],
        "initial_risk": None,
        "ai_analysis": {
            "local_qwen": None,
            "remote_gpt": None,
            "remote_gemini": None,
        },
        "final_decision": None,
    }
