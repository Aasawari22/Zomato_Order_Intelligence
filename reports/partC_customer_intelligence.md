
# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation

## 1. Introduction

Part C develops the customer intelligence layer of the Zomato Order Intelligence Platform. It applies customer segmentation, dimensionality reduction, anomaly detection and item-based collaborative filtering.

The objective is to identify customer behavioural groups, detect abnormal orders and recommend restaurants using historical user-rating interactions.

---

## 2. Task 1 — Customer Segmentation

### 2.1 Dataset and preprocessing

The `customers.csv` dataset contains 1,800 customers and six columns.

The following four behavioural features were selected for segmentation:

- monthly_orders
- avg_order_value_inr
- promo_share
- late_night_share

The four features were standardised using `StandardScaler` before applying K-Means. Standardisation ensures that features with larger numerical scales do not dominate distance-based clustering.

K-Means was executed for K values from 2 to 7, using 10 initialisations (`n_init=10`) and random seed 42.

### 2.2 WCSS and Dunn index

The Dunn index was calculated from its definition:

Minimum distance between points belonging to different clusters divided by the maximum distance between two points within the same cluster.

| K | WCSS | Dunn Index |
|---:|---:|---:|
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.013770 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

### 2.3 Selection of K

K=3 was selected.

The WCSS decreases sharply between K=2 and K=3, after which the reduction becomes considerably smaller, indicating an elbow around K=3. The Dunn index is also highest at K=3 (0.334182), indicating better separation relative to within-cluster diameter than the other tested values.

Therefore, both the elbow method and Dunn index support three customer segments.

---

## 3. Task 2 — Segment Profiles and PCA

### 3.1 Customer segment profiles

K-Means was fitted again with the selected K=3 configuration.

The following table reports the customer counts and means of the original, unscaled features.

| Segment | Customers | Monthly Orders Mean | Average Order Value (INR) | Promo Share | Late-Night Share |
|---|---:|---:|---:|---:|---:|
| 0 | 338 | 5.075976 | 647.267929 | 0.150118 | 0.401598 |
| 1 | 842 | 3.063040 | 280.618480 | 0.100843 | 0.054454 |
| 2 | 620 | 9.007887 | 421.313806 | 0.450790 | 0.097419 |

### 3.2 Business interpretation and actions

**Segment 0 — Premium Night Owls**

These customers have the highest average order value (₹647.27) and the highest late-night ordering share (0.401598).

Recommended action: Provide personalised premium restaurant recommendations during late-night hours and prioritise reliable late-night delivery.

**Segment 1 — Occasional Value Seekers**

These customers have the lowest average monthly order frequency (3.06) and lowest average order value (₹280.62).

Recommended action: Offer affordable meal bundles and targeted repeat-order incentives to increase ordering frequency.

**Segment 2 — Promotion-Driven Regulars**

These customers have the highest average monthly order frequency (9.01) and the highest promotional usage share (0.450790).

Recommended action: Use personalised loyalty rewards and targeted promotions to retain frequent customers and encourage larger baskets.

### 3.3 Principal Component Analysis

PCA was fitted using the four standardised behavioural features.

| Component | Explained Variance Ratio | Cumulative Explained Variance |
|---|---:|---:|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

The explained variance ratios sum to 1.0. Three principal components are required to retain at least 95% of the total variance.

### 3.4 Two-dimensional PCA cluster centroid coordinates

| Segment | PC1 | PC2 |
|---|---:|---:|
| 0 | 1.433960 | 2.230463 |
| 1 | -1.510578 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

### 3.5 PCA limitation

PCA is a linear dimensionality-reduction technique, so it may not preserve nonlinear relationships or all behavioural differences between customers. Reducing these four features to two components loses approximately 6.13% of the total variance, so the two-dimensional representation does not retain all the information used by K-Means.

---

## 4. Task 3 — Anomaly Detection Using Three Methods

### 4.1 Dataset preparation

The cleaned training and test datasets were combined, producing 11,960 orders.

The `anomaly_truth.csv` file contained 120 known abnormal order IDs. These labels were used as the reference for evaluating the three anomaly-detection methods.

Missing values in the five numerical Isolation Forest features were imputed using the median.

The five Isolation Forest features were:

- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load

### 4.2 Detection methods

**Method 1 — Z-score**

An order was flagged when the absolute Z-score of `order_value_inr` exceeded 3.

**Method 2 — Interquartile Range**

An order was flagged when its order value was below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR.

The calculated bounds were:

- Lower bound: -583.5
- Upper bound: 2052.5

**Method 3 — Isolation Forest**

Isolation Forest was fitted using the five numerical features, contamination 0.01 and random seed 42.

### 4.3 Anomaly detection comparison

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score (|z| > 3) | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR (1.5 × IQR) | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest (0.01) | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |

The Z-score method identified all 120 known anomalies without false positives against the supplied labels. The IQR method also identified all 120 but flagged 36 additional orders. Isolation Forest identified 117 known anomalies and missed three.

These metrics measure agreement with the supplied anomaly labels; unlabelled orders are not independently verified as normal.

---

## 5. Task 4 — Isolation Forest Sensitivity and Limitations

### 5.1 Contamination sensitivity analysis

Isolation Forest was evaluated using contamination values 0.005, 0.01 and 0.02, keeping the random seed and input features unchanged.

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.000 | 0.500 | 0.666667 |
| 0.010 | 120 | 117 | 0.975 | 0.975 | 0.975000 |
| 0.020 | 240 | 120 | 0.500 | 1.000 | 0.666667 |

### 5.2 Deployment recommendation and Z-score limitations

For deployment, Isolation Forest with contamination 0.01 is the preferred balanced option: it achieves 0.975 precision, 0.975 recall and 0.975 F1, identifying 117 of 120 known anomalies. At 0.005, recall falls to 0.50, while at 0.02, precision falls to 0.50. Although Z-score achieves perfect metrics on this labelled dataset, the order-value distribution has strong positive skewness (10.4566). With strong skew, mean and standard deviation may be unrepresentative and can be masked by extreme values. Therefore, Z-score should not be the sole production detector; flagged orders should receive further review.

---

## 6. Task 5 — Item-Based Collaborative Filtering

### 6.1 Interaction dataset and matrix sparsity

The `interactions.csv` dataset contains 19,694 user-restaurant rating interactions.

- Unique users: 2,996
- Unique restaurants: 80
- User-restaurant matrix dimensions: 2,996 × 80

Matrix sparsity was calculated as:

1 − (number of observed ratings / total possible user-restaurant pairs)

The resulting matrix sparsity was 0.917832, or 91.78%.

This indicates that most possible user-restaurant ratings are missing, making recommendation more challenging.

### 6.2 Training and testing split

The ratings were randomly divided into training and testing subsets using an 80/20 split and random seed 42.

| Dataset | Number of Interactions |
|---|---:|
| Training | 15,755 |
| Testing | 3,939 |
| Total | 19,694 |

### 6.3 Item-based collaborative filtering methodology

The user-restaurant rating matrix was constructed using only the training ratings.

Each user's ratings were mean-centred using that user's training mean. Unrated entries were treated as zero after centring.

Item-item cosine similarity was computed between the mean-centred restaurant columns.

For a user and target restaurant, the prediction used the user's positively similar rated restaurants, retaining at most the 10 highest-similarity neighbours. Ties were resolved by smaller restaurant ID.

The predicted rating was calculated as the user's mean rating plus the similarity-weighted sum of centred neighbour ratings divided by the sum of absolute similarities.

If no positive-similarity neighbours were available, the user's mean rating was used. If the user had no training ratings, the global training mean was used.

### 6.4 RMSE evaluation

The model was evaluated on the held-out 20% ratings.

| Model | Test RMSE |
|---|---:|
| Global mean baseline | 1.175105 |
| Item-based collaborative filtering | 1.005450 |

The item-based model achieved a lower RMSE than the global-mean baseline, demonstrating improved rating prediction on the held-out data.

The RMSE reduction relative to the baseline was approximately 14.44%.

The high matrix sparsity of 91.78% means most user-restaurant pairs are unobserved. Despite this sparsity, item-based collaborative filtering improves prediction by using similarity patterns between restaurants and individual user preferences.

### 6.5 Final top-five restaurant recommendations

After evaluation, the recommender was refitted using all ratings in `interactions.csv`.

Restaurants already rated by each user anywhere in the full dataset were excluded from that user's recommendation candidates.

Predicted ratings were rounded to six decimal places before sorting in descending order. Ties were resolved by smaller restaurant ID.

**User 1**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

User 3 has very few ratings, so the predicted ratings are equal to the user's mean. The restaurant ID tie-break rule determines the recommendation order.

---

## 7. Conclusion

Part C implemented three customer intelligence capabilities.

K-Means identified three behavioural customer segments, supported by both the WCSS elbow and Dunn index. PCA provided a reduced representation of customer behaviour, with three components retaining more than 95% of the variance.

Anomaly detection compared Z-score, IQR and Isolation Forest against the supplied anomaly labels. Isolation Forest with contamination 0.01 provided the strongest balanced F1 score among its tested contamination settings.

Finally, item-based collaborative filtering achieved a lower test RMSE than the global-mean baseline and generated the required top-five restaurant recommendations for users 1, 2 and 3.

The results demonstrate how customer segmentation, anomaly detection and personalised recommendations can support data-driven decisions in the Zomato Order Intelligence Platform.

---

## 8. Generated Files

### Scripts

- `scripts/partC_segmentation.py`
- `scripts/partC_anomaly_detection.py`
- `scripts/partC_anomaly_sensitivity.py`
- `scripts/partC_recommender.py`

### Result files

- `reports/partC_k_selection.csv`
- `reports/partC_segment_profiles.csv`
- `reports/partC_pca_variance.csv`
- `reports/partC_pca_centroids.csv`
- `reports/partC_anomaly_comparison.csv`
- `reports/partC_anomaly_sensitivity.csv`
- `reports/partC_recommender_evaluation.csv`
- `reports/partC_top_recommendations.csv`
