from event_exporter import create_analyzer_event
#!/usr/bin/env python3
import argparse
import csv
import json
import subprocess
import signal
import struct
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from scapy.utils import PcapReader
from scapy.sendrecv import sniff
from scapy.config import conf
from scapy.layers.inet import IP, TCP
from scapy.layers.inet6 import IPv6
from scapy.packet import Raw

def display_path(path):
    """Скорочує шлях лише для відображення."""
    path = Path(path)
    try:
        return path.relative_to(Path(__file__).resolve().parent.parent)
    except ValueError:
        return path



MQTT_TYPES = {
    1: "CONNECT", 2: "CONNACK", 3: "PUBLISH",
    4: "PUBACK", 5: "PUBREC", 6: "PUBREL",
    7: "PUBCOMP", 8: "SUBSCRIBE", 9: "SUBACK",
    10: "UNSUBSCRIBE", 11: "UNSUBACK",
    12: "PINGREQ", 13: "PINGRESP",
    14: "DISCONNECT", 15: "AUTH",
}

# Завантаження налаштувань MQTT із конфігураційного файлу.
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.json"

with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
    CONFIG = json.load(config_file)

MQTT_PORTS = set(CONFIG["mqtt"]["ports"])

# Максимальний розмір TCP-буфера для одного напрямку.
MAX_TCP_BUFFER = 64 * 1024  # 64 КіБ

def decode_remaining_length(data, offset=1):
    value = 0
    multiplier = 1

    for i in range(4):
        if offset + i >= len(data):
            return None, offset + i, "incomplete"

        byte = data[offset + i]
        value += (byte & 127) * multiplier

        if not byte & 128:
            return value, offset + i + 1, None

        multiplier *= 128

    return None, offset + 4, "invalid"
def mqtt5_properties_bounds(body, offset):
    """Повертає початок і кінець MQTT 5.0 Properties."""
    length, start, error = decode_remaining_length(body, offset)

    if error is not None:
        return None, None, error

    end = start + length

    if end > len(body):
        return None, None, "properties_length_exceeds_body"

    return start, end, None

def mqtt5_topic_alias(body, start, end):
    """Читає Topic Alias з блоку, що містить лише цю властивість."""
    properties = body[start:end]

    if len(properties) == 3 and properties[0] == 0x23:
        alias = int.from_bytes(properties[1:3], "big")

        if alias > 0:
            return alias

    return None

def mqtt_message_length(data):
    """Повертає повну довжину MQTT-повідомлення або None."""
    if not data:
        return None

    remaining, body_start, error = decode_remaining_length(data, 1)

    if error == "incomplete":
        return None

    if error:
        raise ValueError(f"Некоректна MQTT-довжина: {error}")

    total_length = body_start + remaining

    if len(data) < total_length:
        return None

    return total_length


def parse_mqtt(data, mqtt_version=None):
    """Розбирає MQTT-повідомлення, що починаються в TCP payload."""
    offset = 0

    while offset < len(data):
        first = data[offset]
        packet_type = first >> 4

        if packet_type not in MQTT_TYPES:
            break

        remaining, body_start, error = decode_remaining_length(
            data[offset:], 1
        )

        if error:
            yield {
                "type": MQTT_TYPES[packet_type],
                "error": error,
                "flags": first & 15,
            }
            break

        end = offset + body_start + remaining

        if end > len(data):
            yield {
                "type": MQTT_TYPES[packet_type],
                "error": "remaining_length_exceeds_tcp_payload",
                "flags": first & 15,
            }
            break

        body = data[offset + body_start:end]
               # Перевірка структурної довжини MQTT CONNECT
        if packet_type == 1:
            start = offset + body_start
            available = len(data) - start

            if remaining < 2 or available < 2:
                yield {
                    "type": "CONNECT",
                    "error": "connect_structure_incomplete",
                    "flags": first & 15,
                }
                break

            name_len = int.from_bytes(data[start:start + 2], "big")
            flags_pos = start + 2 + name_len + 1

            if flags_pos + 3 > len(data):
                yield {
                    "type": "CONNECT",
                    "error": "connect_structure_incomplete",
                    "flags": first & 15,
                }
                break

            connect_flags = data[flags_pos]
            client_len_pos = flags_pos + 3

            if client_len_pos + 2 > len(data):
                yield {
                    "type": "CONNECT",
                    "error": "connect_structure_incomplete",
                    "flags": first & 15,
                }
                break

            client_len = int.from_bytes(
                data[client_len_pos:client_len_pos + 2], "big"
            )

            minimum_length = (
                client_len_pos + 2 + client_len - start
            )

            if remaining < minimum_length:
                yield {
                    "type": "CONNECT",
                    "error": "connect_length_mismatch",
                    "flags": first & 15,
                }
                break
        result = {
            "type": MQTT_TYPES[packet_type],
            "flags": first & 15,
            "body": body,
            "error": None,
        }

        if packet_type == 1 and len(body) >= 7:
            # CONNECT: protocol name, level, connect flags
            name_len = int.from_bytes(body[0:2], "big")
            flags_pos = 2 + name_len + 1

            if flags_pos < len(body):
                result["connect_flags"] = body[flags_pos]
                client_pos = flags_pos + 3

                # MQTT 5.0: після Keep Alive є поле Properties.
                version_pos = 2 + name_len
                mqtt_version = body[version_pos]

                if mqtt_version == 5:
                    properties_length, properties_start, error = (
                        decode_remaining_length(body, client_pos)
                    )

                    if error is None:
                        client_pos = properties_start + properties_length
                    else:
                        client_pos = len(body)

                if client_pos + 2 <= len(body):
                    client_len = int.from_bytes(
                        body[client_pos:client_pos + 2], "big"
                    )
                    start = client_pos + 2

                    if start + client_len <= len(body):
                        result["client_id"] = body[
                            start:start + client_len
                        ].decode("utf-8", errors="replace")


            name_len = int.from_bytes(body[0:2], "big")
            version_pos = 2 + name_len
            if version_pos < len(body):
                result["mqtt_version"] = body[version_pos]
          # CONNACK: код відповіді MQTT-брокера.
        if packet_type == 2 and len(body) >= 2:
            result["connack_code"] = body[1]

        if packet_type == 3 and len(body) >= 2:
            topic_len = int.from_bytes(body[0:2], "big")
            if 2 + topic_len <= len(body):
                result["topic"] = body[
                    2:2 + topic_len
                ].decode("utf-8", errors="replace")

                qos = (first >> 1) & 3
                payload_start = 2 + topic_len + (2 if qos else 0)

                if mqtt_version == 5:
                    prop_start, prop_end, prop_error = (
                        mqtt5_properties_bounds(body, payload_start)
                    )

                    if prop_error is not None:
                        result["error"] = prop_error
                    else:
                        result["topic_alias"] = mqtt5_topic_alias(
                            body, prop_start, prop_end
                        )
                        result["payload"] = body[prop_end:]
                else:
                    result["payload"] = body[payload_start:]

        yield result
        offset = end
def append_tcp_data(buffers, next_seq, key, seq, payload):
    """Додає послідовні TCP-байти без дублювання."""
    if not payload:
        return True

    if key not in next_seq:
        next_seq[key] = seq

    expected = next_seq[key]

    if seq > expected:
        # Пропуск TCP-байтів: не склеюємо несуміжні дані.
        return "TCP_GAP"

    if seq < expected:
        # Відкидаємо вже отриману частину сегмента.
        overlap = expected - seq
        if overlap >= len(payload):
            return "OK"
        payload = payload[overlap:]

    # Перевірка ліміту перед додаванням нових байтів.
    if len(buffers[key]) + len(payload) > MAX_TCP_BUFFER:
        return "MQTT_BUFFER_OVERFLOW"

    buffers[key].extend(payload)
    next_seq[key] += len(payload)
    return "OK"

def extract_complete_mqtt(buffer):
    """Виділяє повні MQTT-повідомлення з TCP-буфера."""
    messages = []

    while buffer:
        try:
            length = mqtt_message_length(buffer)
        except ValueError:
            # Некоректний заголовок: залишаємо дані
            # для подальшої діагностики.
            break

        if length is None:
            # Чекаємо наступного TCP-сегмента.
            break

        if length <= 0:
            break

        messages.append(bytes(buffer[:length]))
        del buffer[:length]

    return messages

def main():
    parser = argparse.ArgumentParser(
        description="Початковий офлайн-аналізатор MQTT PCAP"
    )
    parser.add_argument("pcap", nargs="?", help="Шлях до PCAP або PCAPNG")
    parser.add_argument("--live", action="store_true", help="Захоплення MQTT-трафіку в реальному часі")
    parser.add_argument("--iface", help="Мережевий інтерфейс (необов'язково)")
    parser.add_argument(
        "-o", "--output",
        help="Шлях до CSV; за замовчуванням ~/MAN_SmartHome/results/"
    )
    args = parser.parse_args()

    if args.live:
        if args.pcap:
            parser.error("Не можна одночасно використовувати --live і PCAP-файл")
        source = None
        source_name = "LIVE"
    else:
        if not args.pcap:
            parser.error("Вкажіть PCAP-файл або використайте --live")
        source = Path(args.pcap).expanduser().resolve()
        if not source.is_file():
            parser.error(f"Файл не знайдено: {source}")
        source_name = source.name

    output = (
        Path(args.output).expanduser()
        if args.output
        else Path(__file__).resolve().parent.parent / "results"
             / f"{source.stem if source else 'live'}_analysis.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    events = []
    counts = Counter()
    publishes = Counter()
    publish_times = defaultdict(list)
    live_rate_alerted = set()
    connected = set()
    seen_flows = set()
    live_syn_seen = {}
    # Буфери для складання MQTT-повідомлень із TCP-сегментів.
    tcp_buffers = defaultdict(bytearray)

    # Очікуваний наступний TCP sequence number.
    tcp_next_seq = {}

    # Версія MQTT для кожного з'єднання.
    mqtt_versions = {}

    # Таблиця Topic Alias для кожного з'єднання.
    topic_aliases = defaultdict(dict)

    structured_events = []
    mqtt_live_events_path = output.parent / 'mqtt_events.jsonl'

    def add_event(ts, src, dst, kind, rule, evidence, confidence, details=None, network=None):
        event = {
            "timestamp": ts,
            "source_file": source_name,
            "src_ip": src,
            "dst_ip": dst,
            "event": kind,
            "rule": rule,
            "evidence": evidence,
            "confidence": confidence,
        }
        if details is not None:
            event["details"] = details
        if network is not None:
            event["network"] = network
        events.append(event)

        if rule != "NEW_MQTT_CLIENT_CONNECTION":
            structured_event = create_analyzer_event(event)
            structured_events.append(structured_event)
            if args.live:
                with mqtt_live_events_path.open('a', encoding='utf-8') as file:
                    file.write(json.dumps(structured_event, ensure_ascii=False) + '\n')

        if args.live:
            print(
                f"[LIVE EVENT] {ts} | {rule} | {src} -> {dst} | {evidence}",
                flush=True,
            )

    def process_packet(packet):
        if TCP not in packet:
            return
        tcp = packet[TCP]
        if tcp.sport not in MQTT_PORTS and tcp.dport not in MQTT_PORTS:
            return
        if IP in packet:
            src, dst = (packet[IP].src, packet[IP].dst)
        elif IPv6 in packet:
            src, dst = (packet[IPv6].src, packet[IPv6].dst)
        else:
            return
        if tcp.dport in MQTT_PORTS and tcp.flags & 2 and (not tcp.flags & 16):
            syn_key = (src, tcp.sport, dst, tcp.dport, int(tcp.seq))
            now = float(packet.time)

            if args.live:
                last_seen = live_syn_seen.get(syn_key)
                live_syn_seen[syn_key] = now

                if last_seen is not None and now - last_seen < 0.1:
                    return

                if len(live_syn_seen) > 1000:
                    live_syn_seen.clear()

            # Новий TCP-сеанс: очищаємо тимчасовий стан попереднього
            # сеансу з тією самою комбінацією IP-адрес і портів.
            flow_key = (src, tcp.sport, dst, tcp.dport)
            publish_times.pop(flow_key, None)
            live_rate_alerted.discard(flow_key)
            connected.discard(flow_key)
            mqtt_versions.pop(flow_key, None)
            topic_aliases.pop(flow_key, None)

            forward_key = flow_key
            reverse_key = (dst, tcp.dport, src, tcp.sport)

            for direction in (forward_key, reverse_key):
                tcp_buffers.pop(direction, None)
                tcp_next_seq.pop(direction, None)

            ts = datetime.fromtimestamp(now, timezone.utc).isoformat()
            add_event(ts, src, dst, 'TCP_SYN', 'NEW_MQTT_CLIENT_CONNECTION', f'Спроба TCP-підключення до MQTT: {src}:{tcp.sport} -> {dst}:{tcp.dport}', 'info')
        if Raw not in packet:
            return
        data = bytes(packet[Raw].load)
        if not data:
            return
        ts = datetime.fromtimestamp(float(packet.time), timezone.utc).isoformat()
        if tcp.dport in MQTT_PORTS:
            flow = (src, tcp.sport, dst, tcp.dport)
        else:
            flow = (dst, tcp.dport, src, tcp.sport)
        direction_key = (src, tcp.sport, dst, tcp.dport)
        status = append_tcp_data(tcp_buffers, tcp_next_seq, direction_key, int(tcp.seq), data)
        if status != 'OK':
            add_event(ts, src, dst, 'TCP', status, f'TCP SEQ={tcp.seq}; payload={len(data)} байтів', 'medium')
            return
        complete_messages = extract_complete_mqtt(tcp_buffers[direction_key])
        mqtt_data = b''.join(complete_messages)
        for msg in parse_mqtt(mqtt_data, mqtt_version=mqtt_versions.get(flow)):
            kind = msg['type']
            counts[kind] += 1
            seen_flows.add(flow)
            if msg['error']:
                add_event(ts, src, dst, kind, 'MQTT_LENGTH_ERROR', msg['error'], 'medium')
                continue
            if kind == 'CONNECT':
                connected.add(flow)
                mqtt_versions[flow] = msg.get('mqtt_version')
                topic_aliases[flow].clear()
                fixed_flags = msg.get('flags', 0)
                if fixed_flags != 0:
                    add_event(ts, src, dst, kind, 'INVALID_MQTT_FIXED_HEADER_FLAGS', f'CONNECT: fixed_header_flags=0x{fixed_flags:01x}; очікується 0x0', 'high')
                flags = msg.get('connect_flags')
                if flags is not None and flags & 1:
                    add_event(ts, src, dst, kind, 'CONNECT_RESERVED_FLAG', f'connect_flags=0x{flags:02x}', 'high')
                if msg.get('client_id') == '' and (not (flags is not None and flags & 2)):
                    add_event(ts, src, dst, kind, 'EMPTY_CLIENT_ID', 'Client ID порожній', 'medium')
            elif kind == 'CONNACK':
                if msg.get('connack_code') == 5:
                    add_event(ts, src, dst, kind, 'MQTT_AUTH_FAILURE', 'Брокер відхилив MQTT-підключення: CONNACK return code = 5 (Not authorized)', 'high')
            elif kind == 'PUBLISH':
                topic = msg.get('topic', '')
                alias = msg.get('topic_alias')

                if mqtt_versions.get(flow) == 5 and topic and alias is not None:
                    topic_aliases[flow][alias] = topic
                if mqtt_versions.get(flow) == 5 and not topic:
                    if alias is not None and alias in topic_aliases[flow]:
                        topic = topic_aliases[flow][alias]
                        msg['topic'] = topic
                publishes[flow] += 1
                publish_times[flow].append(float(packet.time))

                if args.live:
                    current_time = float(packet.time)
                    recent = [
                        t for t in publish_times[flow]
                        if 0 <= current_time - t < 1.0
                    ]
                    publish_times[flow] = recent

                    if publishes[flow] in (21, 100, 500, 1000):
                        print(
                            f"[MEMORY TEST] PUBLISH={publishes[flow]}, "
                            f"timestamps={len(publish_times[flow])}, "
                            f"flow={flow}",
                            flush=True,
                        )

                    if flow not in live_rate_alerted and len(recent) > 20:
                        live_rate_alerted.add(flow)
                        add_event(
                            ts, flow[0], flow[2], 'PUBLISH',
                            'HIGH_PUBLISH_RATE',
                            f'{len(recent)} PUBLISH за інтервал до 1 с; '
                            f'потік {flow[0]}:{flow[1]} -> '
                            f'{flow[2]}:{flow[3]}',
                            'medium',
                            network={
                                'client_ip': flow[0],
                                'client_port': flow[1],
                                'broker_ip': flow[2],
                                'broker_port': flow[3],
                            },
                            details={
                                'mqtt': {
                                    'message_type': 'PUBLISH',
                                    'topic': topic,
                                },
                                'observations': {
                                    'publish_count': len(recent),
                                    'time_window_seconds': 1.0,
                                    'publish_rate_threshold': 20,
                                },
                            },
                        )

                if topic == '':
                    add_event(ts, src, dst, kind, 'EMPTY_PUBLISH_TOPIC', 'Назва MQTT-теми порожня', 'high')
                if flow not in connected:
                    add_event(ts, src, dst, kind, 'PUBLISH_WITHOUT_CONNECT', f'topic={topic!r}; CONNECT не спостерігався', 'medium')
                payload = msg.get('payload', b'')
                try:
                    obj = json.loads(payload.decode('utf-8'))

                    # Consilium: спостереження чотирьох MQTT-датчиків.
                    sensor_fields = {
                        "temperature": "temperature",
                        "light": "light",
                        "door": "door",
                        "motion": "motion",
                    }
                    sensor_name = topic.rsplit("/", 1)[-1].lower()
                    sensor_field = sensor_fields.get(sensor_name)

                    if sensor_field and sensor_field in obj:
                        sensor_value = obj[sensor_field]
                        valid = (
                            isinstance(sensor_value, (int, float))
                            and not isinstance(sensor_value, bool)
                        )

                        # Preserve finite numeric observations for Consilium.
                        # Binary sensor validity is evaluated by Context.
                        if sensor_name in ("door", "motion"):
                            valid = valid and (
                                -float("inf") < sensor_value < float("inf")
                            )

                        if valid:
                            observations = {
                                sensor_field: sensor_value
                            }

                            # Контекст надходить із MQTT payload.
                            # Не підміняємо відсутні значення нулем.
                            if (
                                type(obj.get("armed")) is int
                                and obj["armed"] in (0, 1)
                            ):
                                observations["armed"] = obj["armed"]

                            if sensor_name == "light":
                                state = obj.get("light_expected_state")
                                if type(state) is str and state in ("ON", "OFF"):
                                    observations["light_expected_state"] = state
                                    observations["light_expected_off"] = int(
                                        state == "OFF"
                                    )
                                elif (
                                    type(obj.get("light_expected_off")) is int
                                    and obj["light_expected_off"] in (0, 1)
                                ):
                                    observations["light_expected_off"] = (
                                        obj["light_expected_off"]
                                    )
                                    if obj["light_expected_off"] == 1:
                                        observations["light_expected_state"] = "OFF"

                            add_event(
                                ts, src, dst, kind,
                                "SENSOR_OBSERVATION",
                                f"{sensor_name}={sensor_value}",
                                "high",
                                network={
                                    "client_ip": flow[0],
                                    "client_port": flow[1],
                                    "broker_ip": flow[2],
                                    "broker_port": flow[3],
                                },
                                details={
                                    "mqtt": {
                                        "message_type": "PUBLISH",
                                        "topic": topic,
                                    },
                                    "observations": observations,
                                },
                            )

                    # Laboratory security-context detection.
                    # The armed flag is supplied by the test generator,
                    # not by a trusted security controller.
                    if sensor_field and sensor_field in obj:
                        value = obj[sensor_field]
                        armed = (
                            type(obj.get("armed")) is int
                            and obj["armed"] == 1
                        )

                        rule = None
                        description = None

                        if armed and sensor_name == "door" and value == 1:
                            rule = "DOOR_OPEN_WHILE_ARMED"
                            description = "Відкриття дверей за активної охорони"

                        elif armed and sensor_name == "motion" and value == 1:
                            rule = "MOTION_WHILE_ARMED"
                            description = "Рух за активної охорони"

                        elif (
                            armed
                            and sensor_name == "light"
                            and (
                                obj.get("light_expected_state") == "OFF"
                                if obj.get("light_expected_state") in ("ON", "OFF")
                                else (
                                    type(obj.get("light_expected_off")) is int
                                    and obj["light_expected_off"] == 1
                                )
                            )
                            and type(value) in (int, float)
                            and 100 <= value < float("inf")
                        ):
                            rule = "UNEXPECTED_LIGHT_WHILE_OFF"
                            description = "Освітленість перевищує лабораторний поріг 100 лк"

                        if rule:
                            add_event(
                                ts, src, dst, kind,
                                rule,
                                description,
                                "medium",
                                network={
                                    "client_ip": flow[0],
                                    "client_port": flow[1],
                                    "broker_ip": flow[2],
                                    "broker_port": flow[3],
                                },
                                details={
                                    "mqtt": {
                                        "message_type": "PUBLISH",
                                        "topic": topic,
                                    },
                                    "observations": {
                                        sensor_field: value,
                                        "armed": 1,
                                        **(
                                            {
                                                "light_expected_off": 1,
                                                "light_expected_state": "OFF",
                                            }
                                            if sensor_name == "light"
                                            else {}
                                        ),
                                    },
                                },
                            )

                    values = obj.get('values', [])
                    extreme_fields = []
                    # Масив values може належати акселерометру або іншому
                    # сенсору. Без визначення типу не застосовуємо
                    # до нього температурні пороги.
                    temperature = obj.get('temperature')
                    humidity = obj.get('humidity')
                    if isinstance(temperature, (int, float)) and (not isinstance(temperature, bool)) and (temperature < -40 or temperature > 85):
                        extreme_fields.append(f'temperature={temperature}')
                    if isinstance(humidity, (int, float)) and (not isinstance(humidity, bool)) and (humidity < 0 or humidity > 100):
                        extreme_fields.append(f'humidity={humidity}')
                    if extreme_fields:
                        add_event(
                            ts, src, dst, kind,
                            'EXTREME_SENSOR_VALUE',
                            f'topic={topic!r}; ' + '; '.join(extreme_fields),
                            'medium',
                            network={
                                'client_ip': flow[0],
                                'client_port': flow[1],
                                'broker_ip': flow[2],
                                'broker_port': flow[3],
                            },
                            details={
                                'mqtt': {
                                    'message_type': 'PUBLISH',
                                    'topic': topic,
                                },
                                'observations': {
                                    **({'temperature': temperature} if 'temperature' in obj else {}),
                                    **({'humidity': humidity} if 'humidity' in obj else {}),
                                    **({'values': values} if 'values' in obj else {}),
                                    **({'sensor_type': obj['type']} if isinstance(obj.get('type'), str) else {}),
                                },
                            },
                        )
                except (ValueError, UnicodeDecodeError, AttributeError):
                    pass

    if args.live:
        ports = " or ".join(
            f"tcp port {port}" for port in sorted(MQTT_PORTS)
        )
        interface = args.iface or "any"

        command = [
            "dumpcap", "-i", interface,
            "-f", ports,
            "-P", "-w", "-"
        ]

        print(f"[LIVE] Захоплення MQTT-трафіку: {ports}", flush=True)
        print(f"[LIVE] Інтерфейс: {interface}", flush=True)
        print("[LIVE] Джерело пакетів: dumpcap → Scapy", flush=True)
        print("[LIVE] Для зупинки натисніть Ctrl+C", flush=True)

        capture_process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=None,
            start_new_session=True,
        )

        try:
            with PcapReader(capture_process.stdout) as capture:
                for packet in capture:
                    process_packet(packet)
        except KeyboardInterrupt:
            print("\n[LIVE] Захоплення зупинено", flush=True)
        finally:
            if capture_process.poll() is None:
                capture_process.send_signal(signal.SIGINT)
            try:
                capture_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                capture_process.terminate()
                try:
                    capture_process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    capture_process.kill()
                    capture_process.wait()
            if capture_process.stdout:
                capture_process.stdout.close()

    else:
        with PcapReader(str(source)) as capture:
            for packet in capture:
                process_packet(packet)

    if not args.live:
        # Підсумкове правило: багато PUBLISH в одному напрямленому потоці.
        # Виявлення надмірної частоти MQTT PUBLISH
        RATE_THRESHOLD = 20
        WINDOW_SECONDS = 1.0

        for flow, timestamps in publish_times.items():
            timestamps.sort()
            left = 0

            for right, current_time in enumerate(timestamps):
                while current_time - timestamps[left] >= WINDOW_SECONDS:
                    left += 1

                count = right - left + 1

                if count > RATE_THRESHOLD:
                    event_time = datetime.fromtimestamp(
                        current_time, timezone.utc
                    ).isoformat()

                    add_event(
                        event_time, flow[0], flow[2], "PUBLISH",
                        "HIGH_PUBLISH_RATE",
                        f"{count} PUBLISH за інтервал до 1 с; "
                        f"потік {flow[0]}:{flow[1]} -> "
                        f"{flow[2]}:{flow[3]}",
                        "medium",
                        network={
                            "client_ip": flow[0],
                            "client_port": flow[1],
                            "broker_ip": flow[2],
                            "broker_port": flow[3],
                        },
                        details={
                            "mqtt": {
                                "message_type": "PUBLISH",
                            },
                            "observations": {
                                "publish_count": count,
                                "time_window_seconds": WINDOW_SECONDS,
                                "publish_rate_threshold": RATE_THRESHOLD,
                            },
                        },
                    )
                    break

    fields = [
        "timestamp", "source_file", "src_ip", "dst_ip",
        "event", "rule", "evidence", "confidence",
    ]

    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(events)

    jsonl_path = output.with_suffix(".jsonl")
    with jsonl_path.open("w", encoding="utf-8") as file:
        for structured_event in structured_events:
            file.write(
                json.dumps(structured_event, ensure_ascii=False) + "\n"
            )

    print(f"\nДжерело: {source_name}")
    print(f"TCP-потоків із даними на порту 1883: {len(seen_flows)}")
    print("Розпізнані MQTT-повідомлення:")
    for name, total in sorted(counts.items()):
        print(f"  {name}: {total}")
    print(f"Знайдено подій для перевірки: {len(events)}")
    print(f"CSV збережено: {display_path(output)}")
    print(f"JSONL збережено: {display_path(jsonl_path)}")
    print(f"Структурованих подій: {len(structured_events)}")
   
# Попередження тимчасово вимкнено


if __name__ == "__main__":
    main()
