
"""Part E Task 4: 200-request API monitoring verification."""

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app, MODEL_INPUT_COLUMNS
from mlops.monitoring import monitor


ROOT = Path(__file__).resolve().parents[1]
TEST_DATA_PATH = ROOT / "data" / "test.csv"


def build_payload(row):
    """Convert a test row into a valid API request."""

    values = row[MODEL_INPUT_COLUMNS]
    return values.where(pd.notna(values), None).to_dict()


def main():
    print("=" * 65)
    print("PART E TASK 4 - 200 REQUEST MONITORING TEST")
    print("=" * 65)

    test_df = pd.read_csv(TEST_DATA_PATH)

    assert len(test_df) >= 100
    assert all(
        column in test_df.columns
        for column in MODEL_INPUT_COLUMNS
    )

    eta_success = 0
    cancel_success = 0
    failures = []

    with TestClient(app) as client:

        for index in range(100):

            payload = build_payload(test_df.iloc[index])

            # One ETA request.
            eta_response = client.post(
                "/predict/eta",
                json=payload,
            )

            if eta_response.status_code == 200:
                eta_success += 1
            else:
                failures.append(
                    ("ETA", index, eta_response.status_code)
                )

            # One cancellation-risk request.
            cancel_response = client.post(
                "/predict/cancel-risk",
                json=payload,
            )

            if cancel_response.status_code == 200:
                cancel_success += 1
            else:
                failures.append(
                    (
                        "Cancellation",
                        index,
                        cancel_response.status_code,
                    )
                )

        metrics_response = client.get("/metrics")

        assert metrics_response.status_code == 200

        metrics = metrics_response.json()

    total_requests = eta_success + cancel_success

    print("\nREQUEST RESULTS")
    print("-" * 65)
    print("ETA successful requests:", eta_success)
    print("Cancellation successful requests:", cancel_success)
    print("Total successful requests:", total_requests)
    print("Failed requests:", len(failures))

    if failures:
        print("Failure details:", failures[:10])

    print("\nMONITORING METRICS")
    print("-" * 65)
    print("Total predictions:", metrics["total_predictions"])
    print("Total errors:", metrics["total_errors"])
    print(
        "Cancellation flag share (latest 100):",
        metrics["cancel_flag_share_last_100"],
    )
    print(
        "Cancellation predictions in gauge:",
        metrics["cancel_predictions_in_gauge"],
    )

    latency = metrics["latency_ms"]

    print("\nLATENCY DISTRIBUTION")
    print("-" * 65)
    print("Count:", latency["count"])
    print("P50 latency (ms):", latency["p50"])
    print("P95 latency (ms):", latency["p95"])
    print("P99 latency (ms):", latency["p99"])

    assert total_requests == 200
    assert not failures
    assert metrics["total_predictions"] == 200
    assert metrics["total_errors"] == 0
    assert latency["count"] == 200
    assert metrics["cancel_predictions_in_gauge"] == 100

    print("\nPASS: Exactly 200 API prediction requests completed.")
    print("PASS: Monitoring counters and latency metrics verified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
