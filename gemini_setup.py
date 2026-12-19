"""Local Gemini API key configuration."""

import os
import getpass
import warnings
from pathlib import Path

from gemini_client import load_api_key


def key_available():
    try:
        return bool(load_api_key().strip())
    except (RuntimeError, OSError, UnicodeError):
        return False


def configure_key():
    print("\n=== НАЛАШТУВАННЯ GEMINI ===")
    print("Отримати ключ можна за адресою:")
    print("https://aistudio.google.com/apikey")
    print("Введення ключа приховане.")
    print("Порожнє введення — скасування.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error", getpass.GetPassWarning
            )
            key = getpass.getpass("API-ключ: ").strip()
    except (EOFError, KeyboardInterrupt,
            getpass.GetPassWarning):
        print("\nНалаштування скасовано.")
        return False

    if not key:
        print("Налаштування скасовано.")
        return False

    if any(c.isspace() for c in key):
        print("Ключ не повинен містити пробілів.")
        return False

    return save_key(key)

def save_key(key):
    import tempfile

    env_file = Path(__file__).resolve().parent / ".env"
    temporary = None

    try:
        lines = []

        if env_file.exists():
            lines = env_file.read_text(
                encoding="utf-8"
            ).splitlines()

        lines = [
            line for line in lines
            if not line.startswith("GEMINI_API_KEY=")
        ]
        lines.append("GEMINI_API_KEY=" + key)

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=env_file.parent,
            prefix=".env.tmp.",
            delete=False
        ) as f:
            temporary = Path(f.name)
            os.fchmod(f.fileno(), 0o600)
            f.write("\n".join(lines) + "\n")

        temporary.replace(env_file)
        os.environ["GEMINI_API_KEY"] = key

    except (OSError, UnicodeError):
        print("Не вдалося зберегти налаштування.")
        return False

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    print("[OK] API-ключ збережено локально.")
    print("Дійсність ключа ще не перевірено.")
    return True
