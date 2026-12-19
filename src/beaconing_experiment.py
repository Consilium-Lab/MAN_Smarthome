#!/usr/bin/env python3
"""Експериментальний аналіз регулярності TCP-з'єднань."""

import statistics

MIN_CONNECTIONS = 5
CV_THRESHOLD = 0.10


def analyze_beaconing(timestamps):
    """Аналізує часові позначки послідовних TCP SYN."""

    if len(timestamps) < MIN_CONNECTIONS:
        return {
            "status": "INSUFFICIENT_DATA",
            "connection_count": len(timestamps),
            "mean_interval_seconds": None,
            "interval_cv": None,
        }

    intervals = [
        timestamps[i] - timestamps[i - 1]
        for i in range(1, len(timestamps))
    ]

    if any(interval <= 0 for interval in intervals):
        return {
            "status": "INVALID_TIMESTAMPS",
            "connection_count": len(timestamps),
            "mean_interval_seconds": None,
            "interval_cv": None,
        }

    mean = statistics.mean(intervals)
    cv = statistics.pstdev(intervals) / mean

    return {
        "status": "REGULAR" if cv <= CV_THRESHOLD else "IRREGULAR",
        "connection_count": len(timestamps),
        "mean_interval_seconds": round(mean, 6),
        "interval_cv": round(cv, 6),
    }


if __name__ == "__main__":
    cases = {
        "REGULAR": [0, 2, 4, 6, 8],
        "IRREGULAR": [0, 0.5, 3.5, 4.5, 9],
        "INSUFFICIENT": [0, 2, 4],
    }

    for name, timestamps in cases.items():
        print(name, analyze_beaconing(timestamps))
