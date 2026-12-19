import json
import socketserver
from mqtt_rules import check_sensor_values
from event_exporter import create_mqtt_event, event_to_json
from datetime import datetime, timezone

HOST = "127.0.0.1"
PORT = 8765


class EventHandler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            try:
                event = json.loads(line)

                if not isinstance(event, dict):
                    raise ValueError("Очікується JSON-об'єкт")

                received_at = datetime.now(timezone.utc).isoformat()

                print(
                    f"[{received_at}] Отримано подію: "
                    f"{event.get('event_id', 'без ID')}",
                    flush=True
                )

                anomalies = check_sensor_values(event.get("mqtt"))

                for anomaly in anomalies:
                    print(
                        f"[ALERT] {anomaly['rule']}: "
                        f"{anomaly['evidence']}",
                        flush=True
                    )

                if anomalies:
                    result = create_mqtt_event(event, anomalies)
                    print(
                        "[STRUCTURED EVENT]\n" + event_to_json(result),
                        flush=True
                    )

            except (json.JSONDecodeError, ValueError) as error:
                print(f"Помилка формату: {error}", flush=True)


class LiveServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    with LiveServer((HOST, PORT), EventHandler) as server:
        print(f"LIVE-приймач запущено: {HOST}:{PORT}", flush=True)
        server.serve_forever()
