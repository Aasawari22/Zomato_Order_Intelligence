
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TOP_K_NEIGHBOURS = 10
TOP_N_RECOMMENDATIONS = 5


# ---------------------------------------------------------
# 1. Load and validate interaction data
# ---------------------------------------------------------

interactions = pd.read_csv(DATA_DIR / "interactions.csv")

required_columns = {"user_id", "restaurant_id", "rating"}

assert required_columns.issubset(interactions.columns)
assert not interactions[list(required_columns)].isnull().any().any()
assert interactions["rating"].between(1, 5).all()
assert not interactions.duplicated(
    ["user_id", "restaurant_id"]
).any()

print("Total interactions:", len(interactions))
print("Unique users:", interactions["user_id"].nunique())
print("Unique restaurants:", interactions["restaurant_id"].nunique())

n_users = interactions["user_id"].nunique()
n_restaurants = interactions["restaurant_id"].nunique()

matrix_sparsity = 1 - (
    len(interactions) / (n_users * n_restaurants)
)

print(f"Matrix sparsity: {matrix_sparsity:.6f}")
print(f"Matrix sparsity percentage: {matrix_sparsity * 100:.2f}%")


# ---------------------------------------------------------
# 2. Create a random 80/20 holdout split
# ---------------------------------------------------------

train_interactions, test_interactions = train_test_split(
    interactions,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    shuffle=True,
)

train_interactions = train_interactions.reset_index(drop=True)
test_interactions = test_interactions.reset_index(drop=True)

assert len(train_interactions) + len(test_interactions) == len(interactions)

print("\nTRAIN-TEST SPLIT")
print("Training interactions:", len(train_interactions))
print("Testing interactions:", len(test_interactions))


# ---------------------------------------------------------
# 3. Build the item-based collaborative filtering model
# ---------------------------------------------------------

def fit_item_model(ratings):
    """
    Fit user means and item-item cosine similarities
    using only the ratings supplied to this function.
    """

    user_item = ratings.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating",
    )

    user_means = user_item.mean(axis=1)

    # Mean-centre each user's ratings.
    centred = user_item.sub(user_means, axis=0)

    # Unrated entries contribute zero after centring.
    centred = centred.fillna(0.0)

    # Similarity between restaurant columns.
    item_similarity = cosine_similarity(centred.T)

    similarity_df = pd.DataFrame(
        item_similarity,
        index=user_item.columns,
        columns=user_item.columns,
    )

    global_mean = float(ratings["rating"].mean())

    return user_item, user_means, similarity_df, global_mean


# ---------------------------------------------------------
# 4. Predict one user's rating for one restaurant
# ---------------------------------------------------------

def predict_rating(
    user_id,
    restaurant_id,
    user_item,
    user_means,
    item_similarity,
    global_mean,
):
    # If the user has no training ratings, use global mean.
    if user_id not in user_item.index:
        return global_mean

    user_mean = float(user_means.loc[user_id])

    # If the target restaurant was absent from training,
    # no item similarity is available: use user mean.
    if restaurant_id not in item_similarity.index:
        return user_mean

    # Restaurants rated by this user in training.
    user_ratings = user_item.loc[user_id].dropna()

    candidates = []

    for rated_restaurant, rating in user_ratings.items():

        if rated_restaurant == restaurant_id:
            continue

        similarity = float(
            item_similarity.loc[
                restaurant_id, rated_restaurant
            ]
        )

        if similarity > 0:
            candidates.append(
                (int(rated_restaurant), similarity, float(rating))
            )

    # Sort by similarity descending; restaurant ID ascending
    # resolves ties deterministically.
    candidates.sort(key=lambda x: (-x[1], x[0]))

    neighbours = candidates[:TOP_K_NEIGHBOURS]

    if not neighbours:
        return user_mean

    numerator = sum(
        similarity * (rating - user_mean)
        for _, similarity, rating in neighbours
    )

    denominator = sum(
        abs(similarity)
        for _, similarity, _ in neighbours
    )

    if denominator == 0:
        return user_mean

    return user_mean + numerator / denominator


# ---------------------------------------------------------
# 5. Evaluate on the held-out 20% test ratings
# ---------------------------------------------------------

(
    train_matrix,
    train_user_means,
    train_similarity,
    train_global_mean,
) = fit_item_model(train_interactions)

y_true = test_interactions["rating"].to_numpy()

global_predictions = np.full(
    len(test_interactions),
    train_global_mean,
    dtype=float,
)

item_predictions = np.array([
    predict_rating(
        row.user_id,
        row.restaurant_id,
        train_matrix,
        train_user_means,
        train_similarity,
        train_global_mean,
    )
    for row in test_interactions.itertuples(index=False)
])

global_rmse = float(
    np.sqrt(mean_squared_error(y_true, global_predictions))
)

item_rmse = float(
    np.sqrt(mean_squared_error(y_true, item_predictions))
)

print("\nHELD-OUT MODEL EVALUATION")
print(f"Global mean baseline RMSE: {global_rmse:.6f}")
print(f"Item-based CF RMSE:        {item_rmse:.6f}")

assert item_rmse < global_rmse, (
    "Item-based recommender RMSE must be lower "
    "than the global-mean baseline."
)


# ---------------------------------------------------------
# 6. Refit the model using all available ratings
# ---------------------------------------------------------

(
    full_matrix,
    full_user_means,
    full_similarity,
    full_global_mean,
) = fit_item_model(interactions)


# ---------------------------------------------------------
# 7. Generate top-five recommendations for users 1, 2, 3
# ---------------------------------------------------------

recommendation_rows = []

for user_id in [1, 2, 3]:

    if user_id not in full_matrix.index:
        raise AssertionError(
            f"Expected user {user_id} is missing from interactions."
        )

    # Exclude every restaurant the user rated in the full dataset.
    already_rated = set(
        interactions.loc[
            interactions["user_id"] == user_id,
            "restaurant_id",
        ]
    )

    unseen_restaurants = sorted(
        set(interactions["restaurant_id"]) - already_rated
    )

    predictions = []

    for restaurant_id in unseen_restaurants:

        predicted_rating = predict_rating(
            user_id,
            restaurant_id,
            full_matrix,
            full_user_means,
            full_similarity,
            full_global_mean,
        )

        predictions.append(
            (int(restaurant_id), round(float(predicted_rating), 6))
        )

    # Sort by rounded prediction descending, then restaurant ID.
    predictions.sort(key=lambda x: (-x[1], x[0]))

    top_recommendations = predictions[:TOP_N_RECOMMENDATIONS]

    assert len(top_recommendations) == TOP_N_RECOMMENDATIONS

    for rank, (restaurant_id, predicted_rating) in enumerate(
        top_recommendations, start=1
    ):
        recommendation_rows.append({
            "user_id": user_id,
            "rank": rank,
            "restaurant_id": restaurant_id,
            "predicted_rating": predicted_rating,
        })


# ---------------------------------------------------------
# 8. Save evaluation and recommendation outputs
# ---------------------------------------------------------

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

evaluation = pd.DataFrame([
    {
        "Model": "Global mean baseline",
        "RMSE": global_rmse,
    },
    {
        "Model": "Item-based collaborative filtering",
        "RMSE": item_rmse,
    },
])

recommendations = pd.DataFrame(recommendation_rows)

evaluation.to_csv(
    REPORTS_DIR / "partC_recommender_evaluation.csv",
    index=False,
)

recommendations.to_csv(
    REPORTS_DIR / "partC_top_recommendations.csv",
    index=False,
)

print("\nTOP FIVE RECOMMENDATIONS")
print(recommendations.to_string(index=False))

print("\nSaved: reports/partC_recommender_evaluation.csv")
print("Saved: reports/partC_top_recommendations.csv")

print("\nTask 5 recommender completed.")
