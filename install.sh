#!/usr/bin/env bash
set -euo pipefail

ROOT="$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
cd "$ROOT"

echo "========================================"
echo " SMART HOME SECURITY — INSTALLER"
echo "========================================"

if [[ "$EUID" -eq 0 ]]; then
    echo "[ERROR] Запускайте без sudo."
    echo "Інсталятор сам запросить необхідні права."
    exit 1
fi

if ! command -v apt-get >/dev/null; then
    echo "[ERROR] Потрібна Debian/Ubuntu-сумісна Linux."
    exit 1
fi

PACKAGES=(
    python3
    python3-venv
    python3-pip
    tshark
    wireshark-common
    mosquitto
    mosquitto-clients
    curl
    iproute2
)

MISSING=()

for pkg in "${PACKAGES[@]}"; do
    if [[ "$pkg" == "python3-venv" ]]; then
        if command -v python3 >/dev/null 2>&1 &&
           python3 -c "import venv, ensurepip" 2>/dev/null; then
            continue
        fi
    fi

    if ! dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null \
        | grep -qx 'install ok installed'; then
        MISSING+=("$pkg")
    fi
done

if (( ${#MISSING[@]} > 0 )); then
    echo "[SETUP] Відсутні пакети:"
    printf ' - %s\n' "${MISSING[@]}"

    read -r -p "Встановити пакети? [y/N]: " answer

    if [[ "${answer,,}" != "y" ]]; then
        echo "[CANCEL] Встановлення перервано."
        exit 1
    fi

    sudo apt-get update
    sudo apt-get install "${MISSING[@]}"
else
    echo "[OK] Системні пакети встановлено."
fi

echo "[SETUP] Python-середовище..."

if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi

.venv/bin/python -m pip install -r requirements.snapshot.txt
.venv/bin/python -m pip check

echo "[OK] Python-залежності готові."

echo
echo "=== ДОЗВОЛИ ЗАХОПЛЕННЯ ==="

if dumpcap -i lo -L >/dev/null 2>&1; then
    echo "[OK] Захоплення трафіку доступне."
else
    echo "[INFO] Потрібно налаштувати дозволи dumpcap."

    read -r -p "Налаштувати дозволи? [y/N]: " answer

    if [[ "${answer,,}" == "y" ]]; then
        sudo dpkg-reconfigure wireshark-common
        sudo usermod -aG wireshark "$USER"
        echo "[INFO] Може знадобитися повторний вхід у систему."
    else
        echo "[WARNING] Захоплення трафіку може не працювати."
    fi
fi

echo
echo "=== MQTT-БРОКЕР ==="

if systemctl is-active --quiet mosquitto; then
    echo "[OK] Mosquitto працює."
else
    read -r -p "Запустити Mosquitto? [y/N]: " answer

    if [[ "${answer,,}" == "y" ]]; then
        sudo systemctl enable --now mosquitto
    else
        echo "[WARNING] MQTT-брокер не запущено."
    fi
fi

echo
echo "=== OLLAMA ==="

if command -v ollama >/dev/null; then
    echo "[OK] Ollama встановлена."
else
    echo "[INFO] Ollama не встановлена."
    echo "[INFO] Локальна MLP працює без Ollama."
fi

chmod +x start.sh generator_sh-start
chmod +x bin/SmartHome-start bin/generator_SH-start

echo
echo "=== КОМАНДИ ЗАПУСКУ ==="

mkdir -p "$HOME/.local/bin"

register_command() {
    local name="$1"
    local target="$2"
    local destination="$HOME/.local/bin/$name"

    if [[ -L "$destination" ]] &&
       [[ "$(readlink -f "$destination")" == "$target" ]]; then
        echo "[OK] $name вже налаштовано."
        return
    fi

    if [[ -e "$destination" || -L "$destination" ]] ||
       command -v "$name" >/dev/null 2>&1; then
        echo "[SKIP] Команда $name вже існує."
        echo "Наявну команду не змінено."
        return
    fi

    ln -s "$target" "$destination"
    echo "[OK] Зареєстровано: $name"
}

if [[ "${MAN_INSTALL_TEST:-0}" == "1" ]]; then
    echo "[TEST] Реєстрацію команд пропущено."
else
    register_command smarthome-start "$ROOT/start.sh"
    register_command generator-start "$ROOT/generator_sh-start"
fi

echo
echo "========================================"
echo " ПІДГОТОВКУ ЗАВЕРШЕНО"
echo "========================================"

if [[ ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
    echo 'Додайте ~/.local/bin до PATH:'
    echo 'export PATH="$HOME/.local/bin:$PATH"'
fi

echo
echo "Команда запуску: smarthome-start"
echo "Команда генератора: generator-start"
echo
echo "Якщо команда вже існувала, запускайте цю копію:"
echo "bash \"$ROOT/start.sh\""
echo
echo "Для лабораторних експериментів обирайте lo."
echo "Gemini та Ollama є необов'язковими."

