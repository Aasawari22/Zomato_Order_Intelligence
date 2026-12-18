
from pathlib import Path
from sklearn.model_selection import train_test_split

import numpy as np
import pandas as pd


# Locate restaurants.csv relative to this Python file.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESTAURANTS_PATH = PROJECT_ROOT / "data" / "restaurants.csv"


def build_features(df, freq_counts):
    """
    Build ETA features using restaurant information and
    frequency counts calculated from the training dataset.

    Parameters
    ----------
    df : pandas.DataFrame
        Input order data.
    freq_counts : dict
        Training-set restaurant frequency dictionary.

    Returns
    -------
    pandas.DataFrame
        Feature-engineered order data.
    """

    data = df.copy()

    # 1. Join restaurant information.
    restaurants = pd.read_csv(RESTAURANTS_PATH)

    data["restaurant_id"] = data["restaurant_id"].astype(str)
    restaurants["restaurant_id"] = restaurants["restaurant_id"].astype(str)

    data = data.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    # 2. Extract order hour.
    order_timestamp = pd.to_datetime(
        data["order_ts"],
        errors="coerce"
    )

    data["order_hour"] = order_timestamp.dt.hour

    # 3. Peak-hour indicator: 19:00 to 21:59.
    data["is_peak_hour"] = (
        data["order_hour"].between(19, 21)
    ).astype(int)

    # 4. Cyclical encoding of hour.
    data["hour_sin"] = np.sin(
        2 * np.pi * data["order_hour"] / 24
    )

    data["hour_cos"] = np.cos(
        2 * np.pi * data["order_hour"] / 24
    )

    # 5. Frequency encoding from training-set counts only.
    # Unseen restaurant IDs receive frequency 0.
    normalized_counts = {
        str(key): value for key, value in freq_counts.items()
    }

    data["restaurant_frequency"] = (
        data["restaurant_id"]
        .map(normalized_counts)
        .fillna(0)
        .astype(float)
    )
        # Ensure distance remains numeric.
    # Missing API values are converted to NaN for pipeline imputation.
    data["distance_km"] = pd.to_numeric(
        data["distance_km"],
        errors="coerce"
    )
    # 6. Rain indicator and distance-rain interaction.
    weather = (
        data["weather"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    data["is_rain"] = weather.isin(
        ["rain", "heavy_rain"]
    ).astype(int)

    data["distance_rain_interaction"] = (
        data["distance_km"] * data["is_rain"]
    )

    # 7. Distance-binned feature.
    data["distance_band"] = pd.cut(
        data["distance_km"],
        bins=[-np.inf, 2, 5, np.inf],
        labels=["short", "medium", "long"]
    )

    return data


def make_eta_validation_split(train):
    """
    Create the fixed 80/20 ETA validation split.
    This function must be reused in Tasks 5 and 6.
    """
    eta_train, eta_validation = train_test_split(
        train,
        test_size=0.20,
        random_state=42
    )

    return eta_train.copy(), eta_validation.copy()
