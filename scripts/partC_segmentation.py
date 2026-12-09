
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------
# 1. Load and validate customer data
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "customers.csv"
REPORTS_DIR = ROOT / "reports"

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

customers = pd.read_csv(DATA_PATH)

assert customers.shape == (1800, 6), (
    f"Unexpected customer dataset shape: {customers.shape}"
)
assert customers["customer_id"].is_unique, "Duplicate customer IDs found."
assert customers[FEATURES].notna().all().all(), (
    "Missing values found in behavioural features."
)

X_original = customers[FEATURES].copy()

print("Customer rows:", len(customers))
print("Behavioural features:", FEATURES)


# ---------------------------------------------------------
# 2. Standardise the four behavioural features
# ---------------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_original)

assert X_scaled.shape == (1800, 4)
assert np.allclose(X_scaled.mean(axis=0), 0, atol=1e-9)
assert np.allclose(X_scaled.std(axis=0), 1, atol=1e-9)

print("\nStandardisation checks passed.")
print("Standardised feature shape:", X_scaled.shape)


# ---------------------------------------------------------
# 3. Calculate the Dunn index from point-to-point distances
# ---------------------------------------------------------

def calculate_dunn_index(X, labels):
    """
    Dunn index =
    minimum distance between points in different clusters
    divided by
    maximum distance between two points in the same cluster.
    """

    cluster_ids = np.unique(labels)

    maximum_intra_cluster_distance = 0.0
    minimum_inter_cluster_distance = np.inf

    for cluster_id in cluster_ids:
        cluster_points = X[labels == cluster_id]

        if len(cluster_points) >= 2:
            distances = pdist(cluster_points, metric="euclidean")
            cluster_diameter = float(np.max(distances))
            maximum_intra_cluster_distance = max(
                maximum_intra_cluster_distance,
                cluster_diameter,
            )

    for i, cluster_a in enumerate(cluster_ids):
        points_a = X[labels == cluster_a]

        for cluster_b in cluster_ids[i + 1:]:
            points_b = X[labels == cluster_b]

            distances = cdist(
                points_a,
                points_b,
                metric="euclidean",
            )

            minimum_distance = float(np.min(distances))
            minimum_inter_cluster_distance = min(
                minimum_inter_cluster_distance,
                minimum_distance,
            )

    if maximum_intra_cluster_distance == 0:
        raise ValueError("Maximum intra-cluster distance is zero.")

    return (
        minimum_inter_cluster_distance
        / maximum_intra_cluster_distance
    )


# ---------------------------------------------------------
# 4. Run K-Means for K = 2 to 7
# ---------------------------------------------------------

results = []

for k in range(2, 8):
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42,
    )

    labels = model.fit_predict(X_scaled)

    wcss = float(model.inertia_)
    dunn_index = calculate_dunn_index(X_scaled, labels)

    results.append({
        "K": k,
        "WCSS": wcss,
        "Dunn_Index": dunn_index,
    })

    print(
        f"K={k} | "
        f"WCSS={wcss:.6f} | "
        f"Dunn Index={dunn_index:.6f}"
    )


# ---------------------------------------------------------
# 5. Save the K-selection results
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

output_path = REPORTS_DIR / "partC_k_selection.csv"
results_df.to_csv(output_path, index=False)

print("\nK-SELECTION RESULTS")
print(results_df.to_string(index=False))

print("\nSaved:", output_path.relative_to(ROOT))
print("\nTask 1 K-selection calculations completed.")


# ---------------------------------------------------------
# 6. Finalise K=3 and generate segment profiles
# ---------------------------------------------------------

CHOSEN_K = 3

final_model = KMeans(
    n_clusters=CHOSEN_K,
    n_init=10,
    random_state=42,
)

final_labels = final_model.fit_predict(X_scaled)

profile_data = X_original.copy()
profile_data["segment"] = final_labels

segment_profiles = (
    profile_data
    .groupby("segment")
    .agg(
        customer_count=("monthly_orders", "size"),
        monthly_orders_mean=("monthly_orders", "mean"),
        avg_order_value_inr_mean=("avg_order_value_inr", "mean"),
        promo_share_mean=("promo_share", "mean"),
        late_night_share_mean=("late_night_share", "mean"),
    )
    .reset_index()
)

assert segment_profiles["customer_count"].sum() == len(customers)
assert len(segment_profiles) == CHOSEN_K

profile_path = REPORTS_DIR / "partC_segment_profiles.csv"
segment_profiles.to_csv(profile_path, index=False)

print("\nSEGMENT PROFILES (ORIGINAL UN SCALED FEATURES)")
print(segment_profiles.to_string(index=False))


# ---------------------------------------------------------
# 7. PCA on the four standardised features
# ---------------------------------------------------------

from sklearn.decomposition import PCA

pca = PCA(n_components=4)
X_pca = pca.fit_transform(X_scaled)

explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

pca_components = pd.DataFrame({
    "Component": ["PC1", "PC2", "PC3", "PC4"],
    "Explained_Variance_Ratio": explained_variance,
    "Cumulative_Explained_Variance": cumulative_variance,
})

assert np.isclose(explained_variance.sum(), 1.0, atol=1e-6)

components_for_95 = int(
    np.searchsorted(cumulative_variance, 0.95) + 1
)

print("\nPCA EXPLAINED VARIANCE")
print(pca_components.to_string(index=False))
print("\nComponents needed for at least 95% variance:",
      components_for_95)

pca_path = REPORTS_DIR / "partC_pca_variance.csv"
pca_components.to_csv(pca_path, index=False)


# ---------------------------------------------------------
# 8. Two-dimensional PCA coordinates of cluster centroids
# ---------------------------------------------------------

centroid_rows = []

for segment_id in range(CHOSEN_K):
    segment_points = X_scaled[final_labels == segment_id]

    original_centroid = segment_points.mean(axis=0)

    pca_centroid = pca.transform(
        original_centroid.reshape(1, -1)
    )[0]

    centroid_rows.append({
        "segment": segment_id,
        "PC1": pca_centroid[0],
        "PC2": pca_centroid[1],
    })

centroid_df = pd.DataFrame(centroid_rows)

centroid_path = REPORTS_DIR / "partC_pca_centroids.csv"
centroid_df.to_csv(centroid_path, index=False)

print("\nPCA CLUSTER CENTROIDS")
print(centroid_df.to_string(index=False))

print("\nSaved:")
print(profile_path.relative_to(ROOT))
print(pca_path.relative_to(ROOT))
print(centroid_path.relative_to(ROOT))

print("\nTask 2 numerical calculations completed.")
