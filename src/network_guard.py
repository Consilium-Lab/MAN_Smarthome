
from collections import defaultdict, deque
import argparse
from scapy.all import PcapReader, IP, TCP


parser = argparse.ArgumentParser(
    description="Smart Home Network Guard"
)

parser.add_argument(
    "--hub-ip",
    required=True,
    help="IP-адреса Smart Home-хаба у PCAP-файлі"
)

parser.add_argument(
    "--pcap",
    required=True,
    help="Шлях до PCAP або PCAPNG-файлу"
)

args = parser.parse_args()
HUB_IP = args.hub_ip
PCAP_FILE = args.pcap

PORT_THRESHOLD = 5
TIME_WINDOW = 15.0

# Окремо зберігаємо звернення кожного джерела
connections = defaultdict(deque)
reported = set()

with PcapReader(PCAP_FILE) as packets:
    for packet in packets:
        if IP not in packet or TCP not in packet:
            continue

        ip = packet[IP]
        tcp = packet[TCP]

        # Аналізуємо лише початкові SYN до хаба
        if ip.dst != HUB_IP:
            continue

        if not (tcp.flags & 0x02) or (tcp.flags & 0x10):
            continue

        source = ip.src
        timestamp = float(packet.time)
        destination_port = int(tcp.dport)

        history = connections[source]
        history.append((timestamp, destination_port))

        # Видаляємо записи за межами часового вікна
        while history and timestamp - history[0][0] > TIME_WINDOW:
            history.popleft()

        unique_ports = {port for _, port in history}

        if len(unique_ports) >= PORT_THRESHOLD and source not in reported:
            print("ALERT: HUB_PORT_SCAN")
            print(f"Source: {source}")
            print(f"Target: {HUB_IP}")
            print(f"Unique ports: {sorted(unique_ports)}")
            print(f"Time window: {TIME_WINDOW} seconds")
            reported.add(source)
