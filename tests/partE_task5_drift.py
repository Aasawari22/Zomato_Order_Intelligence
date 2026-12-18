
"""Part E Task 5: Normal and deliberately shifted drift comparisons."""

import numpy as np
import pandas as pd

from mlops.drift import compare_datasets


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    print("=" * 70)
    print("PART E TASK 5 - DRIFT DETECTION")
    print("=" * 70)

    print("\n1. NORMAL TEST DATA COMPARISON")
    normal_results = compare_datasets(
        train,
        test,
        comparison_name="normal_test",
    )
    print(normal_results.to_string(index=False))

    # Create a separate copy; never modify the original test dataset.
    shifted = test.copy(deep=True)

    # Deliberately increase every available distance by 4 km.
    shifted["distance_km"] = (
        pd.to_numeric(shifted["distance_km"], errors="coerce") + 4
    )

    # Set exactly 25% of test rows to heavy_rain.
    target_heavy_rain = round(0.25 * len(shifted))

    weather = (
        shifted["weather"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    current_heavy_rain = int((weather == "heavy_rain").sum())
    additional_needed = target_heavy_rain - current_heavy_rain

    eligible_indices = weather[weather != "heavy_rain"].index

    if additional_needed < 0 or additional_needed > len(eligible_indices):
        raise ValueError("Cannot create the requested heavy_rain proportion.")

    rng = np.random.default_rng(42)
    selected_indices = rng.choice(
        eligible_indices.to_numpy(),
        size=additional_needed,
        replace=False,
    )

    shifted.loc[selected_indices, "weather"] = "heavy_rain"

    actual_heavy_rain = int(
        (shifted["weather"].astype("string").str.lower() == "heavy_rain").sum()
    )

    assert actual_heavy_rain == target_heavy_rain

    print("\n2. SHIFTED DATASET VERIFICATION")
    print("Original test rows:", len(test))
    print("Target heavy_rain rows:", target_heavy_rain)
    print("Actual heavy_rain rows:", actual_heavy_rain)
    print("Heavy_rain share:", actual_heavy_rain / len(shifted))
    print("Distance shift: +4 km")

    print("\nShifted weather distribution:")
    print(shifted["weather"].value_counts(dropna=False).to_string())

    print("\n3. DELIBERATELY SHIFTED DATA COMPARISON")
    shifted_results = compare_datasets(
        train,
        shifted,
        comparison_name="shifted_test",
    )
    print(shifted_results.to_string(index=False))

    # Basic experiment assertions.
    distance_psi = shifted_results.loc[
        shifted_results["feature"] == "distance_km", "psi"
    ].iloc[0]

    weather_psi = shifted_results.loc[
        shifted_results["feature"] == "weather", "psi"
    ].iloc[0]

    assert distance_psi > 0.20, "Expected significant distance drift."
    assert weather_psi > 0.20, "Expected significant weather drift."

    print("\nPASS: Deliberate distance and weather drift detected.")


if __name__ == "__main__":
    main()
