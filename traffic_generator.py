#!/usr/bin/env python3
"""MAN Smart Home — laboratory MQTT/TCP traffic generator."""

import ipaddress
import json
import random
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "results/generator_events.jsonl"

SENSORS = {
    1: "temperature",
    2: "light",
    3: "door",
    4: "motion",
}

LABELS = {
    1: "Температура",
    2: "Освітлення",
    3: "Двері",
    4: "Рух",
    5: "Сканування портів",
    6: "Контрольована SYN-активність",
    7: "Beaconing",
}


def log_event(scenario, details):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario,
        "details": details,
    }
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def remaining_length(value):
    result = bytearray()
    while True:
        digit = value % 128
        value //= 128
        if value:
            digit |= 128
        result.append(digit)
        if not value:
            return bytes(result)


def mqtt_string(value):
    data = value.encode("utf-8")
    return len(data).to_bytes(2, "big") + data


def send_mqtt(host, port, topic, payload):
    client_id = f"man{random.randint(100000, 999999)}"

    variable = (
        mqtt_string("MQTT")
        + bytes([4, 2, 0, 30])
    )
    connect_payload = mqtt_string(client_id)
    body = variable + connect_payload
    connect_packet = bytes([0x10]) + remaining_length(len(body)) + body

    message = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    publish_body = mqtt_string(topic) + message
    publish_packet = (
        bytes([0x30])
        + remaining_length(len(publish_body))
        + publish_body
    )

    with socket.create_connection((host, port), timeout=3) as sock:
        sock.settimeout(3)
        sock.sendall(connect_packet)
        reply = sock.recv(4)
        if len(reply) < 4 or reply[0] != 0x20 or reply[3] != 0:
            raise RuntimeError(f"MQTT CONNECT rejected: {reply!r}")
        sock.sendall(publish_packet)
        time.sleep(0.15)
        sock.sendall(bytes([0xE0, 0x00]))


def run_sensor(number, host, port, armed=False, mode="normal"):
    sensor = SENSORS[number]
    requested_mode = mode

    if mode not in ("normal", "anomaly", "random"):
        raise ValueError("Invalid generation mode")

    if number in (2, 3, 4) and not armed:
        if mode in ("anomaly", "random"):
            raise RuntimeError(
                "Спочатку увімкніть ОХОРОНУ (пункт 9)."
            )

    if mode == "random":
        mode = random.choice(["normal", "anomaly"])

    if number == 1:
        if mode == "anomaly":
            value = random.choice([-50.0, 90.0])
        else:
            value = random.choice([18.5, 22.5, 25.0])

    elif number == 2:
        if mode == "anomaly":
            value = 250
        elif armed:
            value = random.choice([0, 20, 50])
        else:
            value = random.choice([0, 50, 200, 500])

    else:
        if mode == "anomaly":
            value = 1
        elif armed:
            value = 0
        else:
            value = random.choice([0, 1])

    topic = f"smarthome/sensors/{sensor}"

    payload = {
        sensor: value,
        "armed": int(armed),
    }

    if number == 2:
        payload["light_expected_state"] = (
            "OFF" if armed else random.choice(["ON", "OFF"])
        )

    rules = {
        1: "EXTREME_SENSOR_VALUE",
        2: "UNEXPECTED_LIGHT_WHILE_OFF",
        3: "DOOR_OPEN_WHILE_ARMED",
        4: "MOTION_WHILE_ARMED",
    }

    expected_rule = rules[number] if mode == "anomaly" else None

    send_mqtt(host, port, topic, payload)

    print(f"[MQTT {mode.upper()}] {topic} -> {payload}")

    log_event(sensor, {
        "topic": topic,
        "payload": payload,
        "target": host,
        "port": port,
        "test_class": mode,
        "selection_mode": requested_mode,
        "expected_rule": expected_rule,
        "security_armed": int(armed),
    })


def tcp_attempt(host, port):
    try:
        with socket.create_connection((host, port), timeout=0.4):
            return "connected"
    except (OSError, TimeoutError):
        return "attempted"


def _network_mode(mode):
    if mode not in ("normal", "anomaly", "random"):
        raise RuntimeError("Некоректний режим генерації")
    return random.choice(("normal", "anomaly")) if mode == "random" else mode


def port_scan(host, mode="anomaly"):
    requested = mode
    mode = _network_mode(mode)

    ports = (
        [21, 22, 23, 25, 53, 80, 81, 443, 445,
         1883, 1884, 8080, 8081, 8883, 9001]
        if mode == "anomaly" else [1883]
    )

    print(f"[NETWORK {mode.upper()}] TCP-порти: {ports}")

    for port in ports:
        tcp_attempt(host, port)
        time.sleep(0.07 if mode == "anomaly" else 1.0)

    log_event("port_scan", {
        "target": host,
        "ports": ports,
        "test_class": mode,
        "selection_mode": requested,
        "expected_rule": "HUB_PORT_SCAN" if mode == "anomaly" else None,
    })
    print("[NETWORK] Завершено")


def syn_activity(host, port, mode="anomaly"):
    requested = mode
    mode = _network_mode(mode)

    count = 25 if mode == "anomaly" else 3
    interval = 0.08 if mode == "anomaly" else 1.3

    print(f"[NETWORK {mode.upper()}] TCP-з'єднань: {count}")

    for _ in range(count):
        tcp_attempt(host, port)
        time.sleep(interval)

    log_event("syn_activity", {
        "target": host,
        "port": port,
        "attempts": count,
        "interval": interval,
        "test_class": mode,
        "selection_mode": requested,
        "expected_rule": (
            "SERVICE_CONNECTION_FLOOD"
            if mode == "anomaly" else None
        ),
    })
    print("[NETWORK] Завершено")


def beaconing(host, port, mode="anomaly"):
    requested = mode
    mode = _network_mode(mode)

    # NORMAL: нерегулярні інтервали.
    # ANOMALY: регулярний шаблон, але не доказ кібератаки.
    planned = (
        [2.0, 2.0, 2.0, 2.0]
        if mode == "anomaly"
        else [0.7, 3.7, 1.0, 4.0]
    )

    print(f"[BEACON {mode.upper()}] TCP-з'єднання 1/5")
    timestamps = [time.monotonic()]
    tcp_attempt(host, port)

    for index, interval in enumerate(planned, start=2):
        time.sleep(interval)
        timestamps.append(time.monotonic())
        tcp_attempt(host, port)
        print(f"[BEACON] З'єднання {index}/5")

    intervals = [
        round(b - a, 4)
        for a, b in zip(timestamps, timestamps[1:])
    ]

    log_event("beaconing", {
        "target": host,
        "port": port,
        "attempts": 5,
        "intervals": intervals,
        "test_class": mode,
        "selection_mode": requested,
        "expected_periodicity": (
            "REGULAR" if mode == "anomaly" else "IRREGULAR"
        ),
        "confirmed_attack": False,
    })


def choose_interface():
    # Shared interface when launched by smarthome-start.
    # Independent generator launch keeps the original menu.
    from os import environ

    shared_iface = environ.get("MAN_SH_IFACE")
    shared_host = environ.get("MAN_SH_HUB_IP")

    if shared_iface is not None or shared_host is not None:

        if shared_iface == "lo" and shared_host == "127.0.0.1":
            print("[SYNC] Інтерфейс: lo")
            print("[SYNC] Ціль: 127.0.0.1")
            return "lo", "127.0.0.1"

        if shared_iface == "wlo1":
            if environ.get("MAN_SH_TEST_APPROVED") != "yes":
                raise SystemExit(
                    "[ERROR] Немає підтвердження дозволу на тестування"
                )

            try:
                address = ipaddress.ip_address(shared_host)

                if (
                    address.version != 4
                    or not address.is_private
                    or address.is_loopback
                ):
                    raise ValueError()

                route = subprocess.check_output(
                    ["ip", "-4", "route", "get", shared_host],
                    text=True,
                    stderr=subprocess.STDOUT,
                )

                if " dev wlo1 " not in f" {route.strip()} ":
                    raise ValueError()

            except (
                ValueError,
                TypeError,
                OSError,
                subprocess.CalledProcessError,
            ):
                raise SystemExit(
                    "[ERROR] Некоректна ціль або маршрут не через wlo1"
                )

            print("[SYNC] Інтерфейс: wlo1")
            print(f"[SYNC] Дозволена ціль: {shared_host}")
            return "wlo1", shared_host

        raise SystemExit(
            "[ERROR] Некоректні спільні параметри інтерфейсу"
        )

    print("\nОберіть інтерфейс:")
    print("[1] lo")
    print("[2] wlo1")

    while True:
        choice = input("Ваш вибір: ").strip()
        if choice == "1":
            return "lo", "127.0.0.1"
        if choice == "2":
            host = input("IP дозволеного тестового хаба: ").strip()
            try:
                address = ipaddress.ip_address(host)
                if address.version != 4 or not address.is_private or address.is_loopback:
                    raise ValueError()
                route = subprocess.check_output(
                    ["ip", "-4", "route", "get", host],
                    text=True,
                    stderr=subprocess.STDOUT,
                )
                if " dev wlo1 " not in f" {route.strip()} ":
                    print("ПОМИЛКА: маршрут не проходить через wlo1.")
                    continue
            except (ValueError, OSError, subprocess.CalledProcessError):
                print("ПОМИЛКА: потрібна приватна IPv4-адреса, доступна через wlo1.")
                continue
            confirm = input("Підтвердіть дозвіл на тестування цієї адреси [yes]: ")
            if confirm.strip() == "yes":
                return "wlo1", host
        print("Некоректний вибір.")


def run_scenario(number, host, mqtt_port, tcp_port, mode="anomaly"):
    if number in SENSORS:
        run_sensor(number, host, mqtt_port)
    elif number == 5:
        port_scan(host, mode=mode)
    elif number == 6:
        syn_activity(host, tcp_port, mode=mode)
    elif number == 7:
        beaconing(host, tcp_port, mode=mode)


def auto_mode(host, mqtt_port, tcp_port):
    print("\n[1] Послідовний порядок")
    print("[2] Випадковий порядок")

    order = input("Режим AUTO: ").strip()
    if order not in ("1", "2"):
        print("Некоректний режим.")
        return

    print("[AUTO] Баланс: 80% NORMAL / 20% ANOMALY")
    print("[AUTO] Кожен п'ятий цикл повністю NORMAL.")
    print("[AUTO] Охорона автоматично перемикається.")
    print("[AUTO] Ctrl+C — повернення до меню.")

    # 7 аномалій на 35 сценаріїв (5 повних циклів).
    anomaly_counts = (1, 2, 2, 2, 0)
    cycle = 0

    while True:
        cycle += 1
        armed = cycle % 2 == 1

        anomaly_count = anomaly_counts[(cycle - 1) % 5]

        # Контекстні аномалії можливі лише за охорони.
        eligible = list(range(1, 8))
        if not armed:
            eligible = [1, 5, 6, 7]

        chosen = set()

        # Зберігаємо контекстну аномалію в охоронних
        # циклах, за винятком повністю нормального.
        if armed and anomaly_count:
            chosen.add(random.choice([2, 3, 4]))

        remaining = [
            number for number in eligible
            if number not in chosen
        ]

        chosen.update(
            random.sample(
                remaining,
                anomaly_count - len(chosen),
            )
        )

        modes = {
            number: (
                "anomaly" if number in chosen else "normal"
            )
            for number in range(1, 8)
        }

        sequence = list(range(1, 8))
        if order == "2":
            random.shuffle(sequence)

        normal_count = sum(
            mode == "normal" for mode in modes.values()
        )

        print(f"\n{'=' * 42}")
        print(f"[AUTO] ЦИКЛ {cycle}")
        print(
            "[AUTO] ОХОРОНА:",
            "УВІМКНЕНО" if armed else "ВИМКНЕНО"
        )
        print(
            f"[AUTO] NORMAL={normal_count}, "
            f"ANOMALY={len(chosen)}"
        )
        print(f"[AUTO] Порядок: {sequence}")

        log_event("security_mode", {
            "source": "auto",
            "cycle": cycle,
            "armed": int(armed),
        })

        log_event("auto_plan", {
            "cycle": cycle,
            "security_armed": int(armed),
            "sequence": sequence,
            "modes": {
                str(number): modes[number]
                for number in range(1, 8)
            },
            "normal_count": normal_count,
            "anomaly_count": len(chosen),
            "expected_attack_confirmed": False,
        })

        for number in sequence:
            mode = modes[number]

            print(
                f"\n[AUTO] {LABELS[number]} "
                f"| {mode.upper()}"
            )

            try:
                if number in SENSORS:
                    run_sensor(
                        number,
                        host,
                        mqtt_port,
                        armed=armed,
                        mode=mode,
                    )
                else:
                    run_scenario(
                        number,
                        host,
                        mqtt_port,
                        tcp_port,
                        mode=mode,
                    )

            except (OSError, RuntimeError) as error:
                print(f"[ERROR] {error}")
                log_event("generator_error", {
                    "scenario": number,
                    "cycle": cycle,
                    "mode": mode,
                    "error": str(error),
                })

            # Пауза перевищує 15-секундне вікно
            # виявлення Port Scan у Network Guard.
            time.sleep(random.uniform(16, 18))

        log_event("auto_cycle_complete", {
            "cycle": cycle,
            "security_armed": int(armed),
            "normal_count": normal_count,
            "anomaly_count": len(chosen),
        })


def main():
    print("=" * 48)
    print("MAN SMART HOME — TRAFFIC GENERATOR")
    print("=" * 48)

    iface, host = choose_interface()

    mqtt_port = 1883
    tcp_port = 1883
    armed = False

    print(f"\nІнтерфейс: {iface}")
    print(f"Ціль: {host}")
    print(f"MQTT: {mqtt_port}")
    print(f"TCP: {tcp_port}")

    while True:
        print("\n========== МЕНЮ ==========")
        print(
            "ОХОРОНА:",
            "УВІМКНЕНО" if armed else "ВИМКНЕНО"
        )
        print("Для перемикання натисніть O")
        print("-" * 40)

        print("MQTT-ДАТЧИКИ:")
        for number in range(1, 5):
            print(f"[{number}] {LABELS[number]}")

        print("\nМЕРЕЖЕВІ СЦЕНАРІЇ:")
        for number in range(5, 8):
            print(f"[{number}] {LABELS[number]}")

        print("\nАВТОМАТИЧНИЙ РЕЖИМ:")
        print("[8] AUTO — змішаний IoT-трафік")
        print("\n[0] Вихід")

        try:
            choice = input("Ваш вибір: ").strip().lower()

            if choice == "0":
                break

            if choice in ("o", "о"):
                armed = not armed
                print(
                    "[SECURITY]",
                    "ARMED" if armed else "DISARMED"
                )
                log_event("security_mode", {
                    "source": "manual",
                    "armed": int(armed),
                })
                continue

            if choice == "8":
                auto_mode(host, mqtt_port, tcp_port)
                continue

            if choice.isdigit() and 1 <= int(choice) <= 7:
                number = int(choice)

                if number in SENSORS:
                    print("[1] NORMAL")
                    print("[2] ANOMALY")
                    print("[3] RANDOM")

                    selected = input("Тип події: ").strip()
                    modes = {
                        "1": "normal",
                        "2": "anomaly",
                        "3": "random",
                    }

                    if selected not in modes:
                        print("Некоректний режим.")
                        continue

                    run_sensor(
                        number,
                        host,
                        mqtt_port,
                        armed=armed,
                        mode=modes[selected],
                    )
                else:
                    print("[1] NORMAL")
                    print("[2] ANOMALY")
                    print("[3] RANDOM")

                    selected = input("Тип мережевої події: ").strip()
                    modes = {
                        "1": "normal",
                        "2": "anomaly",
                        "3": "random",
                    }

                    if selected not in modes:
                        print("Некоректний режим.")
                        continue

                    run_scenario(
                        number, host, mqtt_port, tcp_port,
                        mode=modes[selected],
                    )
            else:
                print("Невідомий пункт меню.")

        except KeyboardInterrupt:
            print("\n[STOP] Зупинено користувачем.")
        except (OSError, RuntimeError) as error:
            print(f"[ERROR] {error}")

    print("[EXIT] Генератор завершено.")


if __name__ == "__main__":
    main()
