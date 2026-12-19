
#!/usr/bin/env python3
"""
Smart Home Network Guard
Виявлення HUB_PORT_SCAN у PCAP та LIVE-трафіку.

Потрібні:
    tshark
    event_exporter.py (у тій самій папці)

Приклади:
    python network_guard_tshark_ready.py --hub-ip 192.0.2.61 --live --iface wlo1

    python network_guard_tshark_ready.py --hub-ip 192.0.2.61 --pcap test.pcapng
"""

import argparse
import json
import shutil
import subprocess
import sys
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from ipaddress import ip_address

from event_exporter import create_network_event


PROJECT_DIR = Path(__file__).resolve().parent.parent

def display_path(path):
    """Скорочує шлях лише для відображення."""
    path = Path(path)
    try:
        return path.relative_to(PROJECT_DIR)
    except ValueError:
        return path


DEFAULT_OUTPUT = PROJECT_DIR / "results" / "network_events.jsonl"

PORT_THRESHOLD = 5
TIME_WINDOW = 15.0
SERVICE_PORTS = {1883: "Mosquitto", 8080: "openHAB HTTP",
                 8443: "openHAB HTTPS"}
FLOOD_THRESHOLD = 20
FLOOD_WINDOW = 10.0


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Smart Home Network Guard: PCAP / LIVE"
    )

    parser.add_argument(
        "--hub-ip",
        required=True,
        help="IP-адреса Smart Home-хаба"
    )

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "--pcap",
        help="Шлях до PCAP або PCAPNG-файлу"
    )

    mode.add_argument(
        "--live",
        action="store_true",
        help="Моніторинг мережі в реальному часі"
    )

    parser.add_argument(
        "--iface",
        help="Мережевий інтерфейс для LIVE-режиму"
    )

    parser.add_argument(
        "--threshold",
        type=int,
        default=PORT_THRESHOLD,
        help="Кількість різних портів для спрацювання"
    )

    parser.add_argument(
        "--window",
        type=float,
        default=TIME_WINDOW,
        help="Часове вікно в секундах"
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Шлях до JSONL-журналу"
    )

    args = parser.parse_args()

    try:
        ip_address(args.hub_ip)
    except ValueError:
        parser.error("Некоректна IP-адреса хаба")

    if args.threshold < 2:
        parser.error("--threshold має бути не менше 2")

    if args.window <= 0:
        parser.error("--window має бути більше нуля")

    if args.live and not args.iface:
        parser.error("Для LIVE-режиму вкажіть --iface")

    if args.pcap and not Path(args.pcap).is_file():
        parser.error("PCAP-файл не знайдено")

    return args


class NetworkGuard:
    def __init__(self, args):
        self.args = args
        self.connections = defaultdict(deque)
        self.service_attempts = defaultdict(deque)
        self.service_reported = {}
        self.reported = {}
        self.event_count = 0

        self.output = Path(args.output).expanduser()
        self.output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    def process_record(self, line):
        fields = line.rstrip("\r\n").split("\t")

        if len(fields) != 3:
            return

        try:
            timestamp = float(fields[0])
            source_ip = fields[1]
            destination_port = int(fields[2])

            ip_address(source_ip)

            if not (0 <= destination_port <= 65535):
                return

        except (ValueError, OverflowError):
            return

        self.check_service_flood(
            source_ip, destination_port, timestamp
        )

        history = self.connections[source_ip]

        # Зберігаємо лише SYN-пакети в часовому вікні.
        history.append((timestamp, destination_port))

        while (
            history
            and timestamp - history[0][0] > self.args.window
        ):
            history.popleft()

        unique_ports = {
            port for _, port in history
        }

        # Якщо попередня активність уже вийшла за межі
        # часового вікна, дозволяємо нове попередження.
        previous_alert = self.reported.get(source_ip)

        if (
            previous_alert is not None
            and timestamp - previous_alert >= self.args.window
        ):
            self.reported.pop(source_ip, None)

        if (
            len(unique_ports) >= self.args.threshold
            and source_ip not in self.reported
        ):
            self.reported[source_ip] = timestamp

            self.create_alert(
                source_ip,
                unique_ports,
                timestamp,
                len(history)
            )

        # Періодично прибираємо неактивні джерела.
        # Це обмежує накопичення стану під час
        # тривалого моніторингу.
        if len(self.connections) > 1000:
            for ip in list(self.connections):
                records = self.connections[ip]

                while (
                    records
                    and timestamp - records[0][0] > self.args.window
                ):
                    records.popleft()

                if not records:
                    del self.connections[ip]
                    self.reported.pop(ip, None)

    def check_service_flood(self, source_ip, port, timestamp):
        if port not in SERVICE_PORTS:
            return

        key = (source_ip, port)
        history = self.service_attempts[key]
        history.append(timestamp)

        while history and timestamp - history[0] > FLOOD_WINDOW:
            history.popleft()

        previous = self.service_reported.get(key)
        if previous is not None:
            if timestamp - previous < FLOOD_WINDOW:
                return

        if len(history) < FLOOD_THRESHOLD:
            return

        self.service_reported[key] = timestamp

        event = create_network_event(
            source_ip=source_ip,
            target_ip=self.args.hub_ip,
            ports={port},
            timestamp=timestamp,
            pcap_filename=self.args.pcap
        )

        event["source"] = (
            {"type": "live"} if self.args.live
            else {"type": "pcap", "filename": Path(self.args.pcap).name}
        )
        event["detected_rules"] = ["SERVICE_CONNECTION_FLOOD"]
        event["observations"] = {
            "service": SERVICE_PORTS[port],
            "destination_port": port,
            "syn_count": len(history),
            "time_window_seconds": FLOOD_WINDOW,
            "threshold": FLOOD_THRESHOLD,
            "evidence": (
                f"{len(history)} TCP SYN до порту {port} "
                f"за інтервал до {FLOOD_WINDOW} с"
            ),
            "confidence": "medium"
        }

        with self.output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")

        self.event_count += 1
        print(
            f"\n[NETWORK ALERT] SERVICE_CONNECTION_FLOOD "
            f"({SERVICE_PORTS[port]})",
            flush=True
        )
        print(f"Source: {source_ip}", flush=True)
        print(f"Target port: {port}", flush=True)
        print(f"SYN count: {len(history)}", flush=True)
        print(f"[JSONL] Подію збережено: {display_path(self.output)}", flush=True)

    def create_alert(self, source_ip, ports, timestamp, syn_count):
        print(
            "\n[NETWORK ALERT] HUB_PORT_SCAN",
            flush=True
        )
        print(f"Source: {source_ip}", flush=True)
        print(
            f"Target: {self.args.hub_ip}",
            flush=True
        )
        print(
            f"Unique ports: {sorted(ports)}",
            flush=True
        )
        print(
            f"Window: {self.args.window} s",
            flush=True
        )

        event = create_network_event(
            source_ip=source_ip,
            target_ip=self.args.hub_ip,
            ports=ports,
            timestamp=timestamp,
            pcap_filename=self.args.pcap
        )

        # Узгоджуємо джерело з форматом MQTT-подій.
        if self.args.live:
            event["source"] = {
                "type": "live"
            }
        else:
            event["source"] = {
                "type": "pcap",
                "filename": Path(self.args.pcap).name
            }

        # Додаємо параметри фактичного запуску.
        event["observations"]["time_window_seconds"] = (
            self.args.window
        )
        event["observations"]["port_threshold"] = (
            self.args.threshold
        )

        event["observations"]["syn_packet_count"] = syn_count

        event["observations"]["evidence"] = (
            f"{len(ports)} різних TCP-портів "
            f"за інтервал до {self.args.window} с"
        )

        event["observations"]["confidence"] = "medium"

        # Записуємо кожну подію негайно.
        with self.output.open(
            "a",
            encoding="utf-8"
        ) as file:
            file.write(
                json.dumps(event, ensure_ascii=False)
                + "\n"
            )

        self.event_count += 1

        print(
            f"[JSONL] Подію збережено: {self.output}",
            flush=True
        )


def build_command(args):
    # Використовуємо фільтр захоплення для LIVE,
    # щоб не передавати зайвий трафік у Python.
    capture_filter = (
        f"dst host {args.hub_ip} "
        "and tcp "
        "and tcp[13] & 0x12 == 0x02"
    )

    # Display filter використовується для PCAP.
    display_filter = (
        f"ip.dst == {args.hub_ip} && "
        "tcp.flags.syn == 1 && "
        "tcp.flags.ack == 0"
    )

    if args.live:
        command = [
            "tshark",
            "-l",
            "-n",
            "-i", args.iface,
            "-f", capture_filter,
        ]
    else:
        command = [
            "tshark",
            "-n",
            "-r", args.pcap,
            "-Y", display_filter,
        ]

    command.extend([
        "-T", "fields",
        "-e", "frame.time_epoch",
        "-e", "ip.src",
        "-e", "tcp.dstport",
    ])

    return command


def main():
    args = parse_arguments()

    if shutil.which("tshark") is None:
        print(
            "[ERROR] TShark не встановлено",
            file=sys.stderr
        )
        sys.exit(1)

    guard = NetworkGuard(args)
    command = build_command(args)

    print("=" * 55)
    print("Smart Home Network Guard")
    print("=" * 55)
    print(f"Hub IP: {args.hub_ip}")
    print(f"Threshold: {args.threshold} ports")
    print(f"Window: {args.window} seconds")
    print(f"Output: {display_path(guard.output)}")

    if args.live:
        print(f"Mode: LIVE ({args.iface})")
        print("Для завершення натисніть Ctrl+C")
    else:
        print(f"Mode: PCAP ({args.pcap})")

    print("=" * 55, flush=True)

    process = None
    interrupted = False

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1
        )

        for line in process.stdout:
            guard.process_record(line)

        return_code = process.wait()

        if return_code != 0:
            print(
                f"[ERROR] TShark завершився "
                f"з кодом {return_code}",
                file=sys.stderr
            )
            sys.exit(1)

    except KeyboardInterrupt:
        interrupted = True
        print(
            "\n[NETWORK] Зупиняємо моніторинг...",
            flush=True
        )

    finally:
        if process is not None:
            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

            if process.stdout:
                process.stdout.close()

        print("\nПідсумок Network Guard")
        print(f"Виявлено подій: {guard.event_count}")
        print(f"JSONL: {display_path(guard.output)}")

        if not interrupted and guard.event_count == 0:
            print("HUB_PORT_SCAN не виявлено")


if __name__ == "__main__":
    main()

