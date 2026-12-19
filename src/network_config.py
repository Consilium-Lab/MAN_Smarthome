#!/usr/bin/env python3
"""Визначення мережевих параметрів Smart Home Security."""

import ipaddress
import subprocess


def detect_default_interface():
    """Визначає інтерфейс основного IPv4-маршруту."""
    result = subprocess.run(
        ["ip", "-4", "route", "show", "default"],
        capture_output=True,
        text=True,
        check=True
    )

    for line in result.stdout.splitlines():
        fields = line.split()
        if "dev" in fields:
            index = fields.index("dev")
            if index + 1 < len(fields):
                return fields[index + 1]

    raise RuntimeError("Не знайдено основний мережевий інтерфейс")


def detect_interface_ip(interface):
    """Визначає IPv4-адресу заданого інтерфейсу."""
    result = subprocess.run(
        ["ip", "-o", "-4", "addr", "show", "dev", interface],
        capture_output=True,
        text=True,
        check=True
    )

    for line in result.stdout.splitlines():
        fields = line.split()
        if "inet" in fields:
            index = fields.index("inet")
            if index + 1 < len(fields):
                address = fields[index + 1].split("/")[0]
                return str(ipaddress.IPv4Address(address))

    raise RuntimeError(
        f"Інтерфейс {interface} не має IPv4-адреси"
    )


if __name__ == "__main__":
    interface = detect_default_interface()
    address = detect_interface_ip(interface)

    print("Інтерфейс:", interface)
    print("IPv4-адреса:", address)
