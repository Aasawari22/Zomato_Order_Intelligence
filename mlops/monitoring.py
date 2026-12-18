
"""Structured prediction logging and monitoring for Part E Task 4."""

import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
LOG_FILE = LOG_DIR / "predictions.jsonl"

# Retain the latest 100 cancellation decisions for the gauge.
RECENT_CANCEL_FLAGS = 100


class PredictionMonitor:
    """Track prediction metrics and write privacy-safe JSONL logs."""

    def __init__(self, log_file=LOG_FILE):
        self.log_file = Path(log_file)
        self.lock = threading.Lock()

        self.total_predictions = 0
        self.total_errors = 0

        self.recent_cancel_flags = deque(
            maxlen=RECENT_CANCEL_FLAGS
        )

        self.latencies_ms = []

    @staticmethod
    def percentile(values, percentile):
        """Calculate a percentile using linear interpolation."""

        if not values:
            return None

        ordered = sorted(values)

        if len(ordered) == 1:
            return float(ordered[0])

        position = (len(ordered) - 1) * percentile / 100
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)

        weight = position - lower

        return float(
            ordered[lower] * (1 - weight)
            + ordered[upper] * weight
        )

    def record(
        self,
        endpoint,
        model_version,
        prediction,
        confidence,
        latency_ms,
        error=False,
        cancel_flag=None,
    ):
        """Record one prediction request without personal data."""

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(float(latency_ms), 4),
        }

        with self.lock:

            self.total_predictions += 1

            if error:
                self.total_errors += 1

            if cancel_flag is not None:
                self.recent_cancel_flags.append(
                    bool(cancel_flag)
                )

            self.latencies_ms.append(float(latency_ms))

            self.log_file.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with self.log_file.open(
                "a",
                encoding="utf-8",
            ) as file:

                file.write(
                    json.dumps(entry, allow_nan=False) + "\n"
                )

    def snapshot(self):
        """Return a consistent snapshot of current metrics."""

        with self.lock:

            flags = list(self.recent_cancel_flags)
            latencies = list(self.latencies_ms)

            if flags:
                cancel_flag_share = (
                    sum(flags) / len(flags)
                )
            else:
                cancel_flag_share = 0.0

            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_flag_share_last_100": (
                    cancel_flag_share
                ),
                "cancel_predictions_in_gauge": len(flags),
                "latency_ms": {
                    "count": len(latencies),
                    "p50": self.percentile(latencies, 50),
                    "p95": self.percentile(latencies, 95),
                    "p99": self.percentile(latencies, 99),
                },
            }


# One shared monitor for the running API process.
monitor = PredictionMonitor()
