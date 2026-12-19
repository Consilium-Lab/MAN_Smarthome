import uuid
import json
from datetime import datetime, timezone


def create_network_event(source_ip, target_ip, ports, timestamp, pcap_filename):
    """Створює структурований запис мережевої події."""


    event = {
        "event_id": f"NET-{uuid.uuid4().hex[:12]}",
        "timestamp": datetime.fromtimestamp(
         timestamp, tz=timezone.utc
         ).isoformat().replace("+00:00", "Z"),
        "source": None,
        "network": {
            "client_ip": source_ip,
            "target_ip": target_ip
        },
        "mqtt": None,
        "observations": {
            "unique_ports": sorted(ports),
            "unique_port_count": len(ports),
            "time_window_seconds": 15.0
        },
        "detected_rules": ["HUB_PORT_SCAN"],
        "initial_risk": None,
        "ai_analysis": {
            "local_qwen": None,
            "remote_gpt": None,
            "remote_gemini": None
        },
        "final_decision": None
    }

    return event

def event_to_json(event):
    """Перетворює словник події на JSON."""

    return json.dumps(event, indent=4, ensure_ascii=False)
