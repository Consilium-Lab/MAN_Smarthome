#!/usr/bin/env python3
"""Вибір локального аналізатора: MLP або Ollama LLM."""

import json
import os
import urllib.error
import urllib.request


OLLAMA_HOST = os.getenv("OLLAMA_HOST", "127.0.0.1:11434")
OLLAMA_BASE = (
    OLLAMA_HOST if OLLAMA_HOST.startswith(("http://", "https://"))
    else "http://" + OLLAMA_HOST
).rstrip("/")
OLLAMA_URL = OLLAMA_BASE + "/api/tags"


def get_models():
    """Отримати моделі Ollama, якщо сервер доступний."""
    try:
        with urllib.request.urlopen(OLLAMA_URL, timeout=2) as response:
            data = json.load(response)
    except (OSError, ValueError, urllib.error.URLError):
        return []

    return [
        model["name"]
        for model in data.get("models", [])
        if isinstance(model, dict)
        and isinstance(model.get("name"), str)
    ]


def select_model():
    """Показати меню та повернути mlp або назву Ollama-моделі."""
    models = ["mlp"] + get_models()

    with open("/dev/tty", "r", encoding="utf-8") as terminal_input, \
         open("/dev/tty", "w", encoding="utf-8") as terminal:

        print("\n=== ВИБІР ЛОКАЛЬНОЇ НЕЙРОМЕРЕЖІ ===",
              file=terminal, flush=True)

        print(" 1. Consilium v0.4 — навчена локальна MLP",
              file=terminal)

        for number, name in enumerate(models[1:], 2):
            print(f" {number}. {name} (Ollama)", file=terminal)

        if len(models) == 1:
            print(" [INFO] Ollama недоступна або моделей немає",
                  file=terminal)

        while True:
            print(
                f"\nОберіть модель [1-{len(models)}]: ",
                end="", file=terminal, flush=True
            )

            choice = terminal_input.readline().strip()

            if not choice:
                raise RuntimeError("Вибір моделі перервано")

            if choice.isdigit() and 1 <= int(choice) <= len(models):
                return models[int(choice) - 1]

            print("[ERROR] Введіть номер зі списку",
                  file=terminal, flush=True)


if __name__ == "__main__":
    try:
        print(select_model())
    except (OSError, RuntimeError) as error:
        print(f"[ERROR] {error}")
        raise SystemExit(1)
