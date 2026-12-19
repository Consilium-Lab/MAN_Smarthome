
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
import math
import os
import select
import time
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
EXPERIMENT_OUTPUT = PROJECT_DIR / "results" / "network_events_v3_experiment.jsonl"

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
        default=None,
        help="Шлях до JSONL-журналу"
    )

    parser.add_argument(
        "--emit-observations",
        action="store_true",
        help="Експериментальні завершені спостереження"
    )

    args = parser.parse_args()

    if args.emit_observations and not args.live:
        parser.error("--emit-observations requires LIVE mode")

    if args.output is None:
        args.output = str(
            EXPERIMENT_OUTPUT
            if args.emit_observations
            else DEFAULT_OUTPUT
        )

    if args.emit_observations:
        output = Path(args.output).expanduser().resolve()
        production = DEFAULT_OUTPUT.resolve()

        same_file = (
            output.exists()
            and production.exists()
            and output.samefile(production)
        )

        if output == production or same_file:
            parser.error(
                "Experimental mode cannot use production network log"
            )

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
        self.observation_windows = {}
        self.pending_observations = []
        self.observation_count = 0

        self.output = Path(args.output).expanduser()
        self.output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    def collect_observation(self, source_ip, port, timestamp):
        self.flush_observations(timestamp)

        window = self.observation_windows.setdefault(
            source_ip,
            {
                "start": timestamp,
                "ports": set(),
                "syn_count": 0,
                "alert_seen": False,
            }
        )

        window["ports"].add(port)
        window["syn_count"] += 1

    def flush_observations(self, now):
        for source_ip, window in list(
            self.observation_windows.items()
        ):
            end = window["start"] + self.args.window

            if now < end:
                continue

            del self.observation_windows[source_ip]

            ports = window["ports"]

            if (
                window["alert_seen"]
                or len(ports) >= self.args.threshold
            ):
                continue

            self.pending_observations.append(
                (source_ip, window)
            )

        remaining = []

        for source_ip, window in self.pending_observations:
            end = window["start"] + self.args.window
            verification_end = end + self.args.window

            if window["alert_seen"]:
                continue

            if now < verification_end:
                remaining.append((source_ip, window))
                continue

            ports = window["ports"]

            event = create_network_event(
                source_ip=source_ip,
                target_ip=self.args.hub_ip,
                ports=ports,
                timestamp=end,
                pcap_filename=None,
                scenario="port_scan",
                detected_rules=[]
            )

            event["source"] = {
                "type": "live",
                "experimental": True
            }

            event["observations"].update({
                "time_window_seconds": self.args.window,
                "port_threshold": self.args.threshold,
                "syn_packet_count": window["syn_count"],
                "window_complete": True,
                "window_start_epoch": window["start"],
                "window_end_epoch": end,
                "rule_triggered": False,
                "verification_window_seconds": self.args.window,
                "verification_end_epoch": verification_end,
                "port_scan_overlap_verified": True,
            })

            with self.output.open(
                "a", encoding="utf-8"
            ) as file:
                file.write(
                    json.dumps(event, ensure_ascii=False)
                    + "\n"
                )

            self.observation_count += 1

            print(
                "[NETWORK OBSERVATION]",
                "ports=", len(ports),
                "SYN=", window["syn_count"],
                "event=", event["event_id"],
                flush=True
            )

        self.pending_observations = remaining

    def process_record(self, line):
        fields = line.rstrip("\r\n").split("\t")

        if len(fields) != 3:
            return

        try:
            timestamp = float(fields[0])
            source_ip = fields[1]
            destination_port = int(fields[2])

            ip_address(source_ip)

            if not math.isfinite(timestamp):
                return

            if not (0 <= destination_port <= 65535):
                return

        except (ValueError, OverflowError):
            return

        if self.args.emit_observations:
            self.collect_observation(
                source_ip, destination_port, timestamp
            )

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

        threshold_reached = (
            len(unique_ports) >= self.args.threshold
        )

        if threshold_reached:
            if source_ip in self.observation_windows:
                self.observation_windows[source_ip][
                    "alert_seen"
                ] = True

        if threshold_reached:
            for pending_ip, pending in self.pending_observations:
                if pending_ip != source_ip:
                    continue

                start = pending["start"]
                end = start + self.args.window

                if any(
                    start <= ts < end
                    for ts, _ in history
                ):
                    pending["alert_seen"] = True

        if (
            threshold_reached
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


def run_live_observations(
    process,
    guard,
    poll_interval=0.25,
    lateness=3.0
):
    fd = process.stdout.fileno()
    buffer = b""
    watermark = -math.inf
    last_timestamp = -math.inf

    wall_start = time.time()
    monotonic_start = time.monotonic()

    while True:
        ready, _, _ = select.select(
            [fd], [], [], poll_interval
        )

        if ready:
            chunk = os.read(fd, 65536)

            if not chunk:
                if buffer:
                    raise RuntimeError(
                        "Incomplete capture record"
                    )
                return

            buffer += chunk

            while b"\n" in buffer:
                raw, _, buffer = buffer.partition(b"\n")
                line = raw.decode("utf-8").rstrip("\r")

                fields = line.split("\t")

                if len(fields) != 3:
                    raise RuntimeError(
                        "Invalid capture record"
                    )

                try:
                    timestamp = float(fields[0])
                    ip_address(fields[1])
                    port = int(fields[2])

                    if not math.isfinite(timestamp):
                        raise ValueError()

                    if not 0 <= port <= 65535:
                        raise ValueError()

                except (ValueError, OverflowError):
                    raise RuntimeError(
                        "Invalid capture fields"
                    )

                if (
                    timestamp < watermark
                    or timestamp < last_timestamp
                ):
                    raise RuntimeError(
                        "Late or unordered capture record"
                    )

                if timestamp > time.time() + lateness:
                    raise RuntimeError(
                        "Future capture timestamp"
                    )

                last_timestamp = timestamp
                guard.process_record(line)

        elif not buffer and process.poll() is None:
            now = time.time()

            estimated = wall_start + (
                time.monotonic() - monotonic_start
            )

            if abs(now - estimated) > 1.0:
                raise RuntimeError(
                    "System clock changed"
                )

            watermark = max(
                watermark,
                now - lateness
            )

            guard.flush_observations(watermark)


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

        if args.emit_observations:
            run_live_observations(process, guard)
        else:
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

    except RuntimeError as exc:
        print(
            "[ERROR] Experimental capture:", exc,
            file=sys.stderr,
            flush=True
        )
        print(
            "[ERROR] Do not use this session for training",
            file=sys.stderr,
            flush=True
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
        print(
            f"Завершених спостережень: "
            f"{guard.observation_count}"
        )
        print(
            f"Незавершених вікон: "
            f"{len(guard.observation_windows)}"
        )
        print(
            f"Очікують верифікації: "
            f"{len(guard.pending_observations)}"
        )
        print(f"JSONL: {display_path(guard.output)}")

        if not interrupted and guard.event_count == 0:
            print("HUB_PORT_SCAN не виявлено")


if __name__ == "__main__":
    main()

