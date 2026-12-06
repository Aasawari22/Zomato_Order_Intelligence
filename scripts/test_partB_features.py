
import pandas as pd

from src.features import build_features


# Load training data
train = pd.read_csv("data/train.csv")

# Calculate restaurant frequencies from training data only
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Test the feature function on a small sample
sample = train.head(10).copy()

features = build_features(sample, freq_counts)

# Required feature checks
required_features = [
    "order_hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "is_rain",
    "distance_rain_interaction",
    "distance_band",
    "cuisine",
    "rating",
    "avg_prep_min",
    "price_tier"
]

print("FEATURE SHAPE:", features.shape)

print("\nREQUIRED FEATURE CHECKS:")
for column in required_features:
    print(f"{column}: {column in features.columns}")
    assert column in features.columns, f"Missing feature: {column}"

print("\nFEATURE SAMPLE:")
print(
    features[
        [
            "restaurant_id",
            "order_hour",
            "is_peak_hour",
            "restaurant_frequency",
            "is_rain",
            "distance_rain_interaction",
            "distance_band",
            "cuisine"
        ]
    ].head()
)

# Frequency values must match the training dictionary
expected_frequency = (
    sample["restaurant_id"].astype(str)
    .map({str(k): v for k, v in freq_counts.items()})
    .fillna(0)
)

assert (
    features["restaurant_frequency"].to_numpy()
    == expected_frequency.to_numpy()
).all()

print("\nAll feature engineering checks passed.")
