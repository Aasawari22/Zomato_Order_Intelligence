
"""Drift detection for Part E Task 5.

Compares reference training data with a comparison dataset using:
- Kolmogorov-Smirnov two-sample test for numeric features.
- Population Stability Index (PSI) for numeric and weather features.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


PROJECT_ROOT = Path(__file__).resolve().parents[1]

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

PSI_EPSILON = 1e-4

# These columns are deliberately monitored even if they are not
# used as model inputs.
MODEL_FEATURES = {
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
}

WEATHER_CATEGORIES = [
    "clear",
    "rain",
    "heavy_rain",
    "missing",
]


def clean_numeric(series):
    """Convert a numeric series and exclude missing/infinite values."""
    values = pd.to_numeric(series, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)
    return values.dropna().astype(float)


def calculate_psi(reference, comparison, epsilon=PSI_EPSILON):
    """Calculate PSI using reference quantile bins.

    Duplicate quantile edges are removed. This allows discrete
    features to use fewer than ten bins.
    """
    reference = clean_numeric(reference)
    comparison = clean_numeric(comparison)

    if reference.empty or comparison.empty:
        raise ValueError("PSI requires non-empty reference and comparison data.")

    quantiles = np.linspace(0, 1, 11)
    edges = np.unique(reference.quantile(quantiles).to_numpy())

    # A constant reference distribution has only one bin.
    if len(edges) < 2:
        return 0.0, 1

    # Extend the outer edges to include all comparison values.
    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_bins = pd.cut(
        reference,
        bins=edges,
        include_lowest=True,
        duplicates="drop",
    )

    comparison_bins = pd.cut(
        comparison,
        bins=edges,
        include_lowest=True,
        duplicates="drop",
    )

    number_of_bins = len(edges) - 1

    reference_counts = (
        reference_bins.value_counts(sort=False)
        .to_numpy(dtype=float)
    )
    comparison_counts = (
        comparison_bins.value_counts(sort=False)
        .to_numpy(dtype=float)
    )

    reference_share = reference_counts / reference_counts.sum()
    comparison_share = comparison_counts / comparison_counts.sum()

    # Small smoothing value avoids log(0) for empty bins.
    reference_share = np.where(
        reference_share == 0,
        epsilon,
        reference_share,
    )
    comparison_share = np.where(
        comparison_share == 0,
        epsilon,
        comparison_share,
    )

    psi = np.sum(
        (comparison_share - reference_share)
        * np.log(comparison_share / reference_share)
    )

    return float(psi), number_of_bins


def calculate_weather_psi(reference, comparison, epsilon=PSI_EPSILON):
    """Calculate categorical PSI for weather, treating missing as a category."""
    reference_weather = (
        reference.astype("string").str.strip().str.lower().fillna("missing")
    )
    comparison_weather = (
        comparison.astype("string").str.strip().str.lower().fillna("missing")
    )

    reference_counts = (
        reference_weather.value_counts()
        .reindex(WEATHER_CATEGORIES, fill_value=0)
        .to_numpy(dtype=float)
    )
    comparison_counts = (
        comparison_weather.value_counts()
        .reindex(WEATHER_CATEGORIES, fill_value=0)
        .to_numpy(dtype=float)
    )

    reference_share = reference_counts / reference_counts.sum()
    comparison_share = comparison_counts / comparison_counts.sum()

    reference_share = np.where(
        reference_share == 0,
        epsilon,
        reference_share,
    )
    comparison_share = np.where(
        comparison_share == 0,
        epsilon,
        comparison_share,
    )

    psi = np.sum(
        (comparison_share - reference_share)
        * np.log(comparison_share / reference_share)
    )

    return float(psi)


def interpret_psi(psi):
    """Return a human-readable PSI drift category."""
    if psi < 0.10:
        return "Low drift"
    if psi <= 0.20:
        return "Monitor"
    return "Significant drift"


def compare_datasets(reference, comparison, comparison_name="comparison"):
    """Generate numeric KS/PSI results and categorical weather PSI."""
    results = []

    for feature in NUMERIC_FEATURES:
        reference_values = clean_numeric(reference[feature])
        comparison_values = clean_numeric(comparison[feature])

        if reference_values.empty or comparison_values.empty:
            raise ValueError(f"Feature {feature} has no usable values.")

        ks_result = ks_2samp(
            reference_values,
            comparison_values,
            alternative="two-sided",
            method="auto",
        )

        psi, bin_count = calculate_psi(
            reference_values,
            comparison_values,
        )

        results.append({
            "comparison": comparison_name,
            "feature": feature,
            "model_feature": feature in MODEL_FEATURES,
            "reference_count": len(reference_values),
            "comparison_count": len(comparison_values),
            "ks_statistic": float(ks_result.statistic),
            "ks_p_value": float(ks_result.pvalue),
            "psi": psi,
            "bin_count": bin_count,
            "drift_status": interpret_psi(psi),
        })

    weather_psi = calculate_weather_psi(
        reference["weather"],
        comparison["weather"],
    )

    weather_result = {
        "comparison": comparison_name,
        "feature": "weather",
        "model_feature": True,
        "reference_count": len(reference),
        "comparison_count": len(comparison),
        "ks_statistic": np.nan,
        "ks_p_value": np.nan,
        "psi": weather_psi,
        "bin_count": len(WEATHER_CATEGORIES),
        "drift_status": interpret_psi(weather_psi),
    }

    results.append(weather_result)

    return pd.DataFrame(results)
