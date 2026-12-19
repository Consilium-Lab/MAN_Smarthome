#!/usr/bin/env python3
"""Незалежний LIVE-експеримент аналізу періодичності TCP SYN."""

import argparse
import subprocess
import sys
from pathlib import Path
from collections import defaultdict, deque

import json
from beaconing_experiment import analyze_beaconing
from beaconing_event_context_test import create_beaconing_event

MAX_HISTORY = 5
TIME_WINDOW = 15.0
DUPLICATE_WINDOW = 10.0


def process_syn_record(line, histories, seen_syn):
    fields = line.strip().split("\t")

    if len(fields) != 6:
        return

    try:
        timestamp = float(fields[0])
        src = fields[1]
        dst = fields[2]
        port = int(fields[3])
        srcport = int(fields[4])
        seq = int(fields[5])
    except ValueError:
        return

    # Видаляємо застарілі ключі SYN.
    for old_key, old_time in list(seen_syn.items()):
        if timestamp - old_time > DUPLICATE_WINDOW:
            del seen_syn[old_key]

    dedup_key = (src, srcport, dst, port, seq)

    if dedup_key in seen_syn:
        print(
            f"[DUPLICATE SYN] {src}:{srcport} -> {dst}:{port}",
            flush=True,
        )
        return

    seen_syn[dedup_key] = timestamp

    key = (src, dst, port)
    history = histories[key]

    history.append(timestamp)

    while history and timestamp - history[0] > TIME_WINDOW:
        history.popleft()

    result = analyze_beaconing(list(history))

    print(
        f"[SYN] {src} -> {dst}:{port} "
        f"COUNT={result['connection_count']} "
        f"STATUS={result['status']} "
        f"CV={result['interval_cv']}",
        flush=True,
    )

    return timestamp, src, dst, port, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iface", required=True)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("Некоректний TCP-порт")

    histories = defaultdict(lambda: deque(maxlen=MAX_HISTORY))
    seen_syn = {}

    command = [
        "tshark",
        "-i", args.iface,
        "-l", "-n",
        "-f", f"tcp dst port {args.port}" if args.port is not None else "tcp",
        "-Y", "tcp.flags.syn == 1 && tcp.flags.ack == 0",
        "-T", "fields",
        "-e", "frame.time_epoch",
        "-e", "ip.src",
        "-e", "ip.dst",
        "-e", "tcp.dstport",
        "-e", "tcp.srcport",
        "-e", "tcp.seq_raw",
    ]

    print("[BEACONING] Starting LIVE capture", flush=True)
    print(f"Interface: {args.iface}", flush=True)
    print(f"Port: {args.port if args.port is not None else 'ALL TCP'}", flush=True)

    log_path = (
        Path(__file__).resolve().parent.parent
        / "results" / "beaconing_tshark.log"
    )

    log_file = log_path.open("a", encoding="utf-8")

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=log_file,
            text=True,
            bufsize=1,
        )
    finally:
        log_file.close()

    stopped_by_user = False

    try:
        for line in process.stdout:
            data = process_syn_record(line, histories, seen_syn)

            if data is None:
                continue

            timestamp, src, dst, port, result = data

            if result["status"] not in ("REGULAR", "IRREGULAR"):
                continue

            event = create_beaconing_event(
                source_ip=src,
                target_ip=dst,
                target_port=port,
                timestamp=timestamp,
                analysis=result,
                source_type="live",
                direction="unknown",
            )

            encoded = json.dumps(event, ensure_ascii=False)

            output_path = (
                Path(__file__).resolve().parent.parent
                / "results" / "network_events.jsonl"
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)

            with output_path.open("a", encoding="utf-8") as output:
                output.write(encoded + "\n")

            # JSON уже записано до журналу. У терміналі його не дублюємо.

    except KeyboardInterrupt:
        stopped_by_user = True
        print("\n[BEACONING] Stopping", flush=True)

    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    if not stopped_by_user and process.returncode != 0:
        print(
            f"[BEACONING ERROR] tshark exited with code "
            f"{process.returncode}. Check results/beaconing_tshark.log",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
