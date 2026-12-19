#!/usr/bin/env python3
"""Manual cloud review of a Consilium event."""
import argparse
import time
import json
from datetime import datetime, timezone
from pathlib import Path

from gemini_client import analyze_event

ROOT = Path(__file__).resolve().parent
CONSILIUM = ROOT / "results/consilium_live.jsonl"
SOURCES = [
    ROOT / "results/mqtt_events.jsonl",
    ROOT / "results/network_events.jsonl",
]
REVIEWS = ROOT / "results/gemini_reviews.jsonl"


def find_event(path, event_id):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("event_id") == event_id:
                return item
    return None




def build_cloud_event(result):
    """Collect context from every merged source event."""
    source_ids = (
        result.get("source_event_ids")
        or [result.get("event_id")]
    )
    originals = []

    for source_id in source_ids:
        original = None
        for path in SOURCES:
            original = find_event(path, source_id)
            if original is not None:
                break

        if original is None:
            raise ValueError(
                f"Missing source event: {source_id}"
            )
        originals.append(original)

    if not originals:
        raise ValueError("No source events")

    observations = {}

    for original in originals:
        for key, value in (
            original.get("observations") or {}
        ).items():
            if key in ("evidence", "confidence"):
                continue

            if (
                key in observations
                and observations[key] != value
            ):
                raise ValueError(
                    f"Conflicting observation: {key}"
                )

            observations[key] = value

    cloud_event = dict(originals[0])
    cloud_event["observations"] = observations
    cloud_event["scenario"] = result["scenario"]
    cloud_event["detected_rules"] = (
        result.get("detected_rules") or []
    )

    return cloud_event


def has_successful_review(event_id):
    """Check whether Gemini already reviewed this event successfully."""
    if not REVIEWS.exists():
        return False

    with REVIEWS.open(encoding="utf-8") as source:
        for line in source:
            try:
                review = json.loads(line)
            except json.JSONDecodeError:
                continue

            if (
                review.get("event_id") == event_id
                and (review.get("cloud_ai") or {}).get("status") == "ok"
            ):
                return True

    return False



PENDING = ROOT / "results/gemini_pending.jsonl"
MAX_PENDING = 300


def queue_pending_event(event_id, error_type):
    """Store an event for manually approved retry."""
    PENDING.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    if PENDING.exists():
        with PENDING.open(encoding="utf-8") as source:
            for line in source:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if (
                    item.get("event_id") == event_id
                    and item.get("status") == "pending"
                ):
                    return False

                if item.get("status") == "pending":
                    count += 1

    if count >= MAX_PENDING:
        print(f"QUEUE FULL: {count}/{MAX_PENDING}")
        return "full"

    pending = {
        "event_id": event_id,
        "reason": error_type,
        "status": "pending",
    }

    with PENDING.open("a", encoding="utf-8") as target:
        target.write(json.dumps(pending, ensure_ascii=False) + "\n")

    return True



def complete_pending_event(event_id):
    """Mark a queued event as completed after successful cloud review."""
    if not PENDING.exists():
        return False

    updated = False
    lines = []

    with PENDING.open(encoding="utf-8") as source:
        for line in source:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                lines.append(line)
                continue

            if (
                item.get("event_id") == event_id
                and item.get("status") == "pending"
            ):
                item["status"] = "completed"
                updated = True
                line = json.dumps(item, ensure_ascii=False) + "\n"

            lines.append(line)

    if updated:
        import os
        import tempfile

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=PENDING.parent,
                prefix=".gemini_pending_",
                suffix=".tmp",
                delete=False,
            ) as target:
                temp_path = Path(target.name)
                target.writelines(lines)
                target.flush()
                os.fsync(target.fileno())

            os.replace(temp_path, PENDING)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    return updated



def send_one_event(event_id, force=False):
    result = find_event(CONSILIUM, event_id)
    if result is None:
        print("ERROR: Event not found:", event_id)
        return "error"

    if (result.get("status") == "unsupported"
            or result.get("prediction") not in (0, 1)
            or not result.get("scenario")):
        print("SKIPPED: Unsupported event:", event_id)
        return "skipped"

    if has_successful_review(event_id) and not force:
        print("SKIPPED: Already reviewed:", event_id)
        return "skipped"

    try:
        cloud_event = build_cloud_event(result)
    except ValueError as error:
        print("ERROR:", error)
        return "error"

    response = analyze_event(cloud_event, result)

    if response.get("status") == "error":
        error_type = response.get("error_type", "unknown")
        print("GEMINI ERROR:", event_id, error_type)
        print("DETAIL:", response.get("error_detail", "not provided"))

        if error_type in ("URLError", "TimeoutError"):
            queue_pending_event(event_id, error_type)
            return "offline"

        return "error"

    review = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_id": event_id,
        "local_mlp": {
            "prediction": result["prediction"],
            "anomaly_probability": result.get("anomaly_probability"),
        },
        "cloud_ai": response,
        "training_approved": False,
    }

    REVIEWS.parent.mkdir(parents=True, exist_ok=True)
    with REVIEWS.open("a", encoding="utf-8") as output:
        output.write(json.dumps(review, ensure_ascii=False) + "\n")

    complete_pending_event(event_id)
    print("GEMINI SAVED:", event_id)

    analysis = response.get("analysis") or {}

    print("\n=== ВИСНОВОК GEMINI ===")
    print("Подія:", event_id)
    print("Рівень ризику:", analysis.get("risk_level", "невідомо"))
    print("Тип загрози:", analysis.get("threat_type", "невідомо"))
    print("Пояснення:", analysis.get("explanation", "відсутнє"))
    print(
        "Рекомендація:",
        analysis.get("recommended_monitoring", "відсутня")
    )
    print(
        "Потенціал ескалації:",
        analysis.get("escalation_potential", "unknown")
    )
    print("======================\n")

    return "ok"


def batch_review(anomalies_only=False, limit=None):
    if not CONSILIUM.exists():
        print("No Consilium events found.")
        return

    events = {}
    with CONSILIUM.open(encoding="utf-8") as source:
        for line in source:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_id = item.get("event_id")
            if event_id:
                events[event_id] = item

    selected = [
        event_id for event_id, item in events.items()
        if item.get("status") != "unsupported"
        and item.get("scenario")
        and item.get("prediction") in (0, 1)
        and (not anomalies_only or item["prediction"] == 1)
        and not has_successful_review(event_id)
    ]

    if limit is not None:
        selected = selected[:limit]

    print("=== GEMINI BATCH REVIEW ===")
    print("Mode:", "ANOMALIES" if anomalies_only else "ALL")
    print("Events:", len(selected))

    if not selected:
        return

    try:
        answer = input("Send batch to Gemini? Type yes: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\\nCancelled.")
        return

    if answer != "yes":
        print("Cancelled.")
        return

    results = {"ok": 0, "error": 0, "skipped": 0}

    try:
        for index, event_id in enumerate(selected, 1):
            print(f"[{index}/{len(selected)}] {event_id}", flush=True)
            status = send_one_event(event_id)
            if status == "offline":
                print("BATCH STOPPED: Gemini offline.")
                break
            results[status] = results.get(status, 0) + 1
            if index < len(selected):
                time.sleep(2)
    except KeyboardInterrupt:
        print("\\nBATCH INTERRUPTED")

    print("BATCH RESULT:", results)



HIDDEN_EVENTS = ROOT / "results/gemini_hidden_events.json"

def load_hidden_events():
    if not HIDDEN_EVENTS.exists():
        return set()
    return set(json.loads(HIDDEN_EVENTS.read_text(encoding="utf-8")))

def available_gemini_events():
    events = {}
    with CONSILIUM.open(encoding="utf-8") as source:
        for line in source:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_id = item.get("event_id")
            if event_id:
                events[event_id] = item

    hidden = load_hidden_events()
    return [
        (event_id, item)
        for event_id, item in events.items()
        if event_id not in hidden
        and item.get("status") != "unsupported"
        and item.get("scenario")
        and item.get("prediction") in (0, 1)
        and not has_successful_review(event_id)
    ]

def hide_event_range():
    if not CONSILIUM.exists():
        print("Журнал подій не знайдено.")
        return

    available = available_gemini_events()
    if not available:
        print("Немає доступних подій.")
        return

    print("Доступні події:", len(available))
    try:
        start = int(input("Від номера: ").strip())
        end = int(input("До номера: ").strip())
    except ValueError:
        print("Некоректний номер.")
        return
    except (KeyboardInterrupt, EOFError):
        print("Скасовано.")
        return

    if not 1 <= start <= end <= len(available):
        print("Неправильний діапазон.")
        return

    print("Буде приховано:", end - start + 1)
    answer = input("Підтвердити? [y/n]: ").strip().lower()
    if answer != "y":
        print("Скасовано.")
        return

    hidden = load_hidden_events()
    hidden.update(
        event_id for event_id, _ in available[start-1:end]
    )
    HIDDEN_EVENTS.parent.mkdir(parents=True, exist_ok=True)
    temporary = HIDDEN_EVENTS.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(sorted(hidden), ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    temporary.replace(HIDDEN_EVENTS)
    print("Готово. Події приховано з меню вибору.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("event_id", nargs="?")
    parser.add_argument(
        "--send", action="store_true",
        help="Explicitly send one event to Gemini"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Allow another cloud review of an already reviewed event"
    )
    parser.add_argument(
        "--list-pending", action="store_true",
        help="List queued events without sending cloud requests"
    )
    parser.add_argument(
        "--list-events", action="store_true",
        help="List Consilium events and Gemini review status"
    )
    parser.add_argument(
        "--select", action="store_true",
        help="Interactively select one event for Gemini review"
    )
    parser.add_argument(
        "--batch", choices=("all", "anomalies"),
        help="Batch review: all or anomalies"
    )
    parser.add_argument(
        "--menu", action="store_true",
        help="Interactive Gemini review menu"
    )
    parser.add_argument(
        "--limit", type=int,
        help="Maximum events in batch (positive integer)"
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.limit is not None and not args.batch:
        parser.error("--limit requires --batch")

    if args.menu:
        if any((
            args.event_id, args.send, args.force, args.select,
            args.list_events, args.list_pending, args.batch
        )):
            parser.error("--menu must be used alone")

        print("========== GEMINI REVIEW ==========")
        print("1. Надіслати одну подію")
        print("2. Надіслати всі неперевірені")
        print("3. Надіслати лише аномальні")
        print("4. Переглянути всі події")
        print("5. Приховати події за діапазоном")
        print("0. Вихід")

        try:
            choice = input("Ваш вибір: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\\nCancelled.")
            return

        if choice == "5":
            hide_event_range()
            return
        if choice == "0":
            print("Вихід.")
            return
        if choice == "2":
            batch_review(anomalies_only=False)
            return
        if choice == "3":
            batch_review(anomalies_only=True)
            return
        if choice in ("1", "4"):
            import sys
            import subprocess
            command = [
                sys.executable, "-B", str(Path(__file__).resolve())
            ]
            command.append("--select" if choice == "1" else "--list-events")
            subprocess.run(command, check=False)
            return

        print("Невідомий пункт меню.")
        return

    if args.batch:
        if args.event_id or args.send or args.force or args.select or args.list_events or args.list_pending:
            parser.error("--batch must be used alone")
        batch_review(anomalies_only=(args.batch == "anomalies"), limit=args.limit)
        return

    if args.select:
        if args.event_id or args.send or args.force or args.list_events or args.list_pending:
            parser.error("--select must be used alone")

        if not CONSILIUM.exists():
            print("No Consilium events found.")
            return

        available = available_gemini_events()

        print("=== SELECT EVENT FOR GEMINI ===")
        for number, (event_id, item) in enumerate(available, 1):
            print(
                f"{number:>3}. {event_id:<24} "
                f"{str(item['scenario']):<14} "
                f"MLP={item['prediction']}"
            )

        if not available:
            print("No events available for review.")
            return

        try:
            choice = input("Event number (0 = cancel): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\\nCancelled.")
            return

        if not choice.isdigit():
            print("Invalid number.")
            return

        number = int(choice)
        if number == 0:
            print("Cancelled.")
            return
        if not 1 <= number <= len(available):
            print("Number out of range.")
            return

        selected_id, selected = available[number - 1]
        print("Selected:", selected_id)
        print("Scenario:", selected["scenario"])
        print("MLP prediction:", selected["prediction"])

        try:
            confirmation = input("Send to Gemini? Type yes: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\\nCancelled.")
            return

        if confirmation != "yes":
            print("Cancelled.")
            return

        args.event_id = selected_id
        args.send = True

    if args.list_events:
        reviewed = set()

        if REVIEWS.exists():
            with REVIEWS.open(encoding="utf-8") as source:
                for line in source:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (item.get("cloud_ai") or {}).get("status") == "ok":
                        reviewed.add(item.get("event_id"))

        if not CONSILIUM.exists():
            print("No Consilium events found.")
            return

        events = {}
        with CONSILIUM.open(encoding="utf-8") as source:
            for line in source:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event_id = item.get("event_id")
                if event_id:
                    events[event_id] = item

        print("=== CONSILIUM EVENTS ===")
        print(f"{'№':>3}  {'EVENT ID':<24} {'SCENARIO':<14} {'MLP':<8} {'SCORE':<8} GEMINI")

        for number, (event_id, item) in enumerate(events.items(), 1):
            prediction = item.get("prediction")
            mlp = (
                "UNSUPPORTED"
                if item.get("status") == "unsupported"
                else {0: "NORMAL", 1: "ANOMALY"}.get(prediction, "?")
            )
            score = item.get("anomaly_probability")
            score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "—"
            status = "REVIEWED" if event_id in reviewed else "NOT REVIEWED"

            print(
                f"{number:>3}  {event_id:<24} "
                f"{str(item.get('scenario') or 'unsupported'):<14} "
                f"{mlp:<8} {score_text:<8} {status}"
            )

        print(f"Total: {len(events)} | Reviewed: {len(set(events) & reviewed)}")
        return

    if args.list_pending:
        pending = []
        if PENDING.exists():
            with PENDING.open(encoding="utf-8") as source:
                for line in source:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get("status") == "pending":
                        pending.append(item)

        print(f"GEMINI PENDING: {len(pending)}/{MAX_PENDING}")
        for item in pending:
            print(
                item.get("event_id", "unknown"),
                "| reason:", item.get("reason", "unknown")
            )
        return

    if not args.event_id:
        parser.error("event_id is required unless --list-pending is used")


    result = find_event(CONSILIUM, args.event_id)
    if result is None:
        print("ERROR: Event not found in Consilium")
        return

    print("Event:", args.event_id)
    print("Scenario:", result["scenario"])
    print("MLP prediction:", result["prediction"])
    print("MLP score:", result["anomaly_probability"])

    if not args.send:
        print("DRY RUN: No cloud request sent.")
        print("Use --send to request Gemini review.")
        return

    try:
        cloud_event = build_cloud_event(result)
    except ValueError as error:
        print("ERROR:", error)
        return

    if has_successful_review(args.event_id) and not args.force:
        print("SKIPPED: Gemini already reviewed this event.")
        print("Use --force --send to explicitly request another review.")
        return

    response = analyze_event(cloud_event, result)

    if response.get("status") == "error":
        error_type = response.get("error_type", "unknown")

        if error_type in ("URLError", "TimeoutError"):
            added = queue_pending_event(args.event_id, error_type)
            if added == "full":
                print("GEMINI OFFLINE: Queue full; event not queued.")
            elif added:
                print("GEMINI OFFLINE: Event queued.")
            else:
                print("GEMINI OFFLINE: Event already in queue.")
        else:
            print("GEMINI ERROR:", error_type)

        return


    review = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_id": args.event_id,
        "local_mlp": {
            "prediction": result["prediction"],
            "anomaly_probability": result["anomaly_probability"],
        },
        "cloud_ai": response,
        "training_approved": False,
    }

    REVIEWS.parent.mkdir(parents=True, exist_ok=True)
    with REVIEWS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(review, ensure_ascii=False) + "\n")

    completed = complete_pending_event(args.event_id)
    if completed:
        print("GEMINI QUEUE: Event marked as completed.")

    print(json.dumps(review, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
