#!/usr/bin/env bash
set -euo pipefail

ROOT="$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
cd "$ROOT"

echo "========================================"
echo " SMART HOME SECURITY — PORTABLE"
echo "========================================"

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] Python 3 не встановлено"
    exit 1
fi

if ! command -v tshark >/dev/null 2>&1; then
    echo "[ERROR] TShark не встановлено"
    exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
    echo "[SETUP] Створення Python-середовища..."
    python3 -m venv .venv
fi

if ! .venv/bin/python -c "import scapy, numpy, sklearn, scipy, joblib, cloudpickle, narwhals, threadpoolctl" 2>/dev/null; then
    echo "[SETUP] Встановлення Python-залежностей..."
    .venv/bin/python -m pip install -r requirements.snapshot.txt
fi

# Налаштування Ollama для переносимого запуску
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"

OLLAMA_API_BASE="$OLLAMA_HOST"
if [[ "$OLLAMA_API_BASE" != http://* && "$OLLAMA_API_BASE" != https://* ]]; then
    OLLAMA_API_BASE="http://$OLLAMA_API_BASE"
fi
OLLAMA_API_BASE="${OLLAMA_API_BASE%/}"

OLLAMA_TAGS_URL="$OLLAMA_API_BASE/api/tags"

# Запускаємо лише локальну Ollama, якщо вона ще не працює
if ! curl -fsS --max-time 2 "$OLLAMA_TAGS_URL" >/dev/null 2>&1; then
    if [[ "$OLLAMA_HOST" == "127.0.0.1:"* || "$OLLAMA_HOST" == "localhost:"* ]]; then
        if command -v ollama >/dev/null 2>&1; then
            echo "[OLLAMA] Запускаємо сервер перед вибором моделей..."
            ollama serve > /tmp/man_smarthome_ollama.log 2>&1 &

            for attempt in {1..15}; do
                if curl -fsS --max-time 2 "$OLLAMA_TAGS_URL" >/dev/null 2>&1; then
                    echo "[OLLAMA] Сервер готовий"
                    break
                fi
                sleep 1
            done
        else
            echo "[OLLAMA] Не встановлена — доступний Consilium"
        fi
    else
        echo "[OLLAMA] Налаштований сервер недоступний — доступний Consilium"
    fi
fi

# Вибір локального аналізатора
if [[ -z "${AI_BACKEND:-}" ]]; then
    SELECTED_MODEL="$(
        .venv/bin/python src/model_selector.py </dev/tty
    )"
else
    SELECTED_MODEL="${OLLAMA_MODEL:-mlp}"
fi

if [[ "$SELECTED_MODEL" == "mlp" ]]; then
    export AI_BACKEND="mlp"
    unset OLLAMA_MODEL || true
    CONSILIUM_VERSION="${CONSILIUM_VERSION:-v04}"

    case "$CONSILIUM_VERSION" in
        v03)
            CONSILIUM_LABEL="v0.3"
            CONSILIUM_RESULT_FILE="consilium_live.jsonl"
            ;;
        v04)
            CONSILIUM_LABEL="v0.4"
            CONSILIUM_RESULT_FILE="consilium_live_v04.jsonl"
            ;;
        *)
            echo "[ERROR] Невідома версія Consilium: $CONSILIUM_VERSION"
            exit 2
            ;;
    esac

    export CONSILIUM_VERSION CONSILIUM_RESULT_FILE

    echo "[CONSILIUM] Обрано Consilium $CONSILIUM_LABEL"

    PENDING_COUNT="$(
        .venv/bin/python - <<'COUNT_PY'
import json
import os
from pathlib import Path

root = Path("results")
processed = set()

output = root / os.environ["CONSILIUM_RESULT_FILE"]
if output.exists():
    for line in output.open(encoding="utf-8"):
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            continue
        processed.update(result.get("source_event_ids") or [])
        if result.get("event_id"):
            processed.add(result["event_id"])

pending = set()
for filename in ("mqtt_events.jsonl", "network_events.jsonl"):
    path = root / filename
    if not path.exists():
        continue
    for line in path.open(encoding="utf-8"):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        event_id = event.get("event_id")
        if event_id and event_id not in processed:
            pending.add(event_id)

print(len(pending))
COUNT_PY
    )"

    export CONSILIUM_PROCESS_HISTORY=0

    if [[ "$PENDING_COUNT" -gt 0 ]]; then
        echo "[CONSILIUM] Необроблених подій: $PENDING_COUNT"
        read -r -p "Обробити попередні події? [y/N]: " ANSWER </dev/tty

        if [[ "${ANSWER,,}" == "y" ]]; then
            export CONSILIUM_PROCESS_HISTORY=1
            echo "[CONSILIUM] Обробка історії увімкнена"
        else
            echo "[CONSILIUM] Тільки нові події"
        fi
    fi
else
    export AI_BACKEND="ollama"
    export OLLAMA_MODEL="$SELECTED_MODEL"

    if ! curl -fsS --max-time 3 "$OLLAMA_TAGS_URL" >/dev/null 2>&1; then
        echo "[OLLAMA] Запускаємо сервер..."
        ollama serve > /tmp/man_smarthome_ollama.log 2>&1 &

        for attempt in {1..20}; do
            if curl -fsS --max-time 2 "$OLLAMA_TAGS_URL" >/dev/null 2>&1; then
                break
            fi
            sleep 1
        done
    fi

    if ! curl -fsS --max-time 3 "$OLLAMA_TAGS_URL" >/dev/null 2>&1; then
        echo "[ERROR] Сервер Ollama недоступний"
        exit 1
    fi

    echo "[OLLAMA] Обрана модель: $OLLAMA_MODEL"

    # Перевірка необроблених подій
    PENDING_IDS="$(
        .venv/bin/python - <<'COUNT_PY'
import sys
sys.path.insert(0, "src")
from ai_worker import load_processed_ids, load_pending_events
import json
pending = load_pending_events(load_processed_ids())
print(json.dumps([e["event_id"] for e in pending]))
COUNT_PY
    )"

    export AI_OLD_EVENT_IDS="$PENDING_IDS"
    PENDING_COUNT="$(
        .venv/bin/python -c 'import json,os; print(len(json.loads(os.environ["AI_OLD_EVENT_IDS"])))'
    )"

    export AI_SKIP_OLD_EVENTS=0

    if [[ "$PENDING_COUNT" -gt 0 ]]; then
        echo "[AI] Необроблених подій: $PENDING_COUNT"
        read -r -p "Обробити попередні події? [y/N]: " ANSWER </dev/tty

        if [[ "${ANSWER,,}" != "y" ]]; then
            export AI_SKIP_OLD_EVENTS=1
            echo "[AI] Старі події буде пропущено"
        else
            echo "[AI] Старі події буде оброблено"
        fi
    fi
fi


# MAN_SHARED_NETWORK_SELECTION
# Єдиний мережевий режим для main.py і генератора.
# Параметри --iface/--hub-ip також можна передавати вручну.

SH_ARGS=("$@")
CLI_IFACE=""
CLI_HUB=""
idx=0

while (( idx < ${#SH_ARGS[@]} )); do
    case "${SH_ARGS[idx]}" in
        --iface)
            if (( idx + 1 >= ${#SH_ARGS[@]} )); then
                echo "[ERROR] Відсутнє значення --iface"
                exit 2
            fi
            CLI_IFACE="${SH_ARGS[idx+1]}"
            idx=$((idx + 1))
            ;;
        --iface=*)
            CLI_IFACE="${SH_ARGS[idx]#--iface=}"
            ;;
        --hub-ip)
            if (( idx + 1 >= ${#SH_ARGS[@]} )); then
                echo "[ERROR] Відсутнє значення --hub-ip"
                exit 2
            fi
            CLI_HUB="${SH_ARGS[idx+1]}"
            idx=$((idx + 1))
            ;;
        --hub-ip=*)
            CLI_HUB="${SH_ARGS[idx]#--hub-ip=}"
            ;;
    esac
    idx=$((idx + 1))
done

if [[ -z "$CLI_IFACE" && -n "$CLI_HUB" ]]; then
    echo "[ERROR] Для --hub-ip потрібно також задати --iface"
    exit 2
fi

if [[ -n "$CLI_IFACE" ]]; then
    MAN_SH_IFACE="$CLI_IFACE"
else
    echo
    echo "========== МЕРЕЖЕВИЙ РЕЖИМ =========="
    echo "[1] lo — локальні лабораторні експерименти"
    echo "[2] wlo1 — мережевий інтерфейс Wi-Fi"

    while true; do
        read -r -p "Ваш вибір: " NETWORK_CHOICE </dev/tty

        case "$NETWORK_CHOICE" in
            1) MAN_SH_IFACE="lo"; break ;;
            2) MAN_SH_IFACE="wlo1"; break ;;
            *) echo "Некоректний вибір." ;;
        esac
    done
fi

MAN_SH_TEST_APPROVED="no"

case "$MAN_SH_IFACE" in
    lo)
        MAN_SH_HUB_IP="${CLI_HUB:-127.0.0.1}"

        if [[ "$MAN_SH_HUB_IP" != "127.0.0.1" ]]; then
            echo "[ERROR] Для lo потрібна адреса 127.0.0.1"
            exit 2
        fi
        ;;

    wlo1)
        if [[ -n "$CLI_HUB" ]]; then
            MAN_SH_HUB_IP="$CLI_HUB"
        else
            read -r -p \
                "IP дозволеного тестового хаба: " \
                MAN_SH_HUB_IP </dev/tty
        fi

        if ! .venv/bin/python - "$MAN_SH_HUB_IP" <<'VERIFY_IP'
import ipaddress
import subprocess
import sys

try:
    address = ipaddress.ip_address(sys.argv[1])

    if (
        address.version != 4
        or not address.is_private
        or address.is_loopback
    ):
        raise ValueError("Not a private non-loopback IPv4")

    route = subprocess.check_output(
        ["ip", "-4", "route", "get", str(address)],
        text=True,
        stderr=subprocess.STDOUT,
    )

    if " dev wlo1 " not in f" {route.strip()} ":
        raise ValueError("Route does not use wlo1")

except (ValueError, OSError, subprocess.CalledProcessError) as error:
    print(f"[ERROR] Некоректна тестова ціль: {error}")
    sys.exit(2)
VERIFY_IP
        then
            exit 2
        fi

        read -r -p \
            "Підтверджую дозвіл на тестування [yes]: " \
            APPROVAL </dev/tty

        if [[ "$APPROVAL" != "yes" ]]; then
            echo "[CANCEL] Дозвіл не підтверджено"
            exit 2
        fi

        MAN_SH_TEST_APPROVED="yes"
        ;;

    *)
        echo "[ERROR] Непідтримуваний інтерфейс: $MAN_SH_IFACE"
        exit 2
        ;;
esac

export MAN_SH_IFACE MAN_SH_HUB_IP MAN_SH_TEST_APPROVED

NET_ARGS=()

if [[ -z "$CLI_IFACE" ]]; then
    NET_ARGS+=(--iface "$MAN_SH_IFACE")
fi

if [[ -z "$CLI_HUB" ]]; then
    NET_ARGS+=(--hub-ip "$MAN_SH_HUB_IP")
fi

echo "[NETWORK] Спільний інтерфейс: $MAN_SH_IFACE"
echo "[NETWORK] IP хаба: $MAN_SH_HUB_IP"

echo "[START] Запуск системи..."
# SMART_HOME_GENERATOR_AUTOSTART
# Генератор запускається окремо та очікує вибору сценарію.
# Відсутність графічного термінала не блокує основну систему.
if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    if command -v xfce4-terminal >/dev/null 2>&1; then
        echo "[GENERATOR] Відкриваємо окремий термінал..."
        xfce4-terminal \
            --title="Smart Home Generator" \
            --execute env "MAN_SH_IFACE=$MAN_SH_IFACE" "MAN_SH_HUB_IP=$MAN_SH_HUB_IP" "MAN_SH_TEST_APPROVED=$MAN_SH_TEST_APPROVED" "$ROOT/generator_sh-start" \
            >/dev/null 2>&1 &
    elif command -v x-terminal-emulator >/dev/null 2>&1; then
        echo "[GENERATOR] Відкриваємо окремий термінал..."
        x-terminal-emulator \
            -e env "MAN_SH_IFACE=$MAN_SH_IFACE" "MAN_SH_HUB_IP=$MAN_SH_HUB_IP" "MAN_SH_TEST_APPROVED=$MAN_SH_TEST_APPROVED" "$ROOT/generator_sh-start" \
            >/dev/null 2>&1 &
    else
        echo "[GENERATOR] Термінал не знайдено; використайте generator_sh-start"
    fi
else
    echo "[GENERATOR] Немає графічної сесії; автоматичний запуск пропущено"
fi

exec .venv/bin/python -u main.py "${NET_ARGS[@]}" "$@"
