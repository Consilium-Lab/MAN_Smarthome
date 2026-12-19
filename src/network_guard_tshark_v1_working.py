
from collections import defaultdict, deque
import argparse
import subprocess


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


# TShark відбирає початкові TCP SYN до нашого хаба
display_filter = (
    f"ip.dst == {HUB_IP} && "
    "tcp.flags.syn == 1 && tcp.flags.ack == 0"
)

command = [
    "tshark",
    "-r", PCAP_FILE,
    "-Y", display_filter,
    "-T", "fields",
    "-e", "frame.time_epoch",
    "-e", "ip.src",
    "-e", "tcp.dstport",
]

process = subprocess.Popen(
    command,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True
)

for line in process.stdout:
    fields = line.strip().split("\t")

    if len(fields) != 3:
        continue

    timestamp = float(fields[0])
    source = fields[1]
    destination_port = int(fields[2])

    history = connections[source]
    history.append((timestamp, destination_port))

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

stderr_output = process.stderr.read()
return_code = process.wait()

if return_code != 0:
    print(f"TShark error: {stderr_output}")

elif not reported:
    print("OK: No HUB_PORT_SCAN detected")
