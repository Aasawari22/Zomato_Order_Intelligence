
# Part B – Stage 1: Delivery-Time (ETA) Regression

## Task 1: Problem Framing and Baseline

### 1.1 Business Problem

The business objective is to show customers a delivery-time estimate they can trust. This is formulated as a supervised machine learning regression problem.

### 1.2 Problem Definition

- **Target variable:** `delivery_time_min`
- **Problem type:** Regression
- **Success metric:** Root Mean Squared Error (RMSE)
- **Metric unit:** Minutes

RMSE measures the typical magnitude of prediction errors, with larger errors receiving greater weight.

### 1.3 Dataset

The Part A stratified training and test datasets are used.

| Dataset | Number of rows |
|---|---:|
| Training | 9,568 |
| Test | 2,392 |

There are no missing values in the target variable in either dataset.

### 1.4 Baseline Model

A simple mean-prediction baseline is established. The model predicts the mean delivery time calculated from the training dataset for every test order.

Training-set mean delivery time: **53.9166 minutes**

Baseline test RMSE: **14.7496 minutes**

### 1.5 Success Criterion

The final ETA model must reduce test RMSE by at least 30% compared with the baseline.

Required final test RMSE:

14.7496 × 0.70 = **10.3247 minutes**

Therefore, the final model must achieve a test RMSE of **10.3247 minutes or lower**.

The test set is used only for final reporting and is not used for model selection or tuning.

## Task 2: Feature Engineering and Leakage Register

### 2.1 Feature Engineering

The `build_features(df, freq_counts)` function is implemented in `src/features.py`.

The function performs the following transformations:

1. Joins restaurant information using `restaurant_id`.
2. Extracts the order hour from `order_ts`.
3. Creates a peak-hour indicator for hours 19 to 21 inclusive.
4. Creates cyclical hour features using sine and cosine.
5. Frequency-encodes restaurant IDs using counts calculated from the training dataset.
6. Creates a distance-rain interaction feature.
7. Creates distance bands: short, medium and long.

Restaurant frequency counts are calculated once from the training dataset and do not use the target variable. Unseen restaurant IDs receive a frequency value of zero.

The feature-generation test passed successfully.

### 2.2 Leakage Register

| Original column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Unique identifier; not a serving feature |
| customer_id | Excluded | Customer identifier; avoid customer memorisation |
| restaurant_id | Included, encoded | Restaurant frequency and restaurant attributes |
| order_ts | Included, transformed | Extract hour and peak-hour patterns |
| city | Included | Geographic context |
| items | Included | Represents order size |
| order_value_inr | Included | Represents order characteristics |
| distance_km | Included | Important delivery-distance information |
| prep_time_min | Excluded | Actual order preparation time may not be available when ETA is displayed |
| rider_load | Excluded | Actual rider load may not be available when ETA is displayed |
| weather | Included | Assumed available at estimate time |
| payment_mode | Included | Assumed selected and available at estimate time |
| promo_used | Included | Promotion information available at order time |
| delivery_time_min | Excluded from features | Target variable |
| cancelled | Excluded | Future order outcome |
| refund_issued | Excluded | Post-order outcome |
| is_value_outlier | Excluded | Part A audit flag, not a serving-time feature |

### 2.3 Restaurant Attributes

The following restaurant-level attributes are added through the restaurant join:

- cuisine
- rating
- avg_prep_min
- price_tier

These are treated as serving-time features under the assumption that the restaurant information is available when the ETA is generated.

### 2.4 Serving-Time Feature Availability

The model excludes `prep_time_min` and `rider_load` because their actual order-specific values may not be available when the initial ETA is displayed. The final serving feature list must follow this decision.

### 2.5 Preprocessing Pipeline and Rank Verification

A scikit-learn preprocessing pipeline was implemented in `src/eta_preprocessing.py`.

The first pipeline step is a `FunctionTransformer` that calls `build_features` with restaurant frequency counts calculated once from the training dataset.

The preprocessing steps include:

- Median imputation and standard scaling for numerical features.
- Most-frequent imputation and one-hot encoding for categorical features.
- `OneHotEncoder(drop="first", handle_unknown="ignore")` for the linear-family models.

The original weather category is retained as a categorical feature. The `is_rain` indicator is used to construct the distance-rain interaction feature and is not separately included as a numeric predictor, avoiding redundant encoding.

The linear design matrix was fitted on the training dataset only and checked with an intercept column.

| Measurement | Result |
|---|---:|
| Training rows | 9,568 |
| Transformed feature columns | 29 |
| Columns including intercept | 30 |
| Matrix rank | 30 |

The matrix has full column rank. The assertion passed successfully.


## Task 3: Linear Regression and KNN

### 3.1 Experimental Setup

Linear Regression and K-Nearest Neighbours (KNN) regression models were evaluated using five-fold cross-validation on the training dataset.

The cross-validation configuration was:

- Number of folds: 5
- Shuffling: Enabled
- Random seed: 42
- Evaluation metric: RMSE in minutes

KNN numerical features were scaled using StandardScaler within the preprocessing pipeline.

### 3.2 Linear Regression Results

Mean five-fold cross-validation RMSE:

**5.9950 minutes**

### 3.3 KNN Results

Odd K values from 3 to 31 were evaluated.

| K | Mean CV RMSE |
|---:|---:|
| 3 | 8.4743 |
| 5 | 8.0262 |
| 7 | 7.8229 |
| 9 | 7.7545 |
| 11 | 7.6942 |
| 13 | 7.6740 |
| 15 | 7.6559 |
| 17 | 7.6762 |
| 19 | 7.6913 |
| 21 | 7.7193 |
| 23 | 7.7279 |
| 25 | 7.7405 |
| 27 | 7.7662 |
| 29 | 7.7762 |
| 31 | 7.7939 |

The best KNN configuration was **K = 15**, with mean cross-validation RMSE of **7.6559 minutes**.

### 3.4 Top Three Linear Regression Coefficients

| Feature | Coefficient |
|---|---:|
| categorical__weather_heavy_rain | +14.0039 |
| numeric__distance_km | +11.2469 |
| categorical__weather_rain | +5.9117 |

Interpretation:

1. Heavy rain is associated with approximately 14.00 additional predicted minutes relative to the baseline weather category, holding other features constant.
2. A one-standard-deviation increase in distance is associated with approximately 11.25 additional predicted minutes, holding other features constant.
3. Rain is associated with approximately 5.91 additional predicted minutes relative to the baseline weather category, holding other features constant.

The baseline category for the weather one-hot encoding is clear weather. Numeric features were standardised, so the distance coefficient represents a one-standard-deviation change rather than one kilometre.

### 3.5 Comparison

Linear Regression achieved a lower mean cross-validation RMSE (5.9950 minutes) than the best KNN model (7.6559 minutes).

These are training cross-validation results. Final model selection will consider the remaining experiments and the required validation protocol.

## Task 4: Regularisation Models

Ridge, Lasso and ElasticNet regression models were evaluated using five-fold cross-validation on the training dataset. The preprocessing steps were included within each model pipeline to prevent data leakage between folds.

Twelve alpha values were evaluated on a logarithmic scale, ranging from 0.0001 to 1000.

### Regularisation Results

| Model | Best alpha | Mean CV RMSE (minutes) |
|---|---:|---:|
| Ridge | 0.657933 | 5.9950 |
| Lasso | 0.008111 | 5.9916 |
| ElasticNet | 0.000433 | 5.9948 |

Lasso achieved the lowest mean cross-validation RMSE of 5.9916 minutes. However, its improvement over ordinary Linear Regression was small.

### Lasso Coefficient Analysis

The fitted Lasso model contained 29 features. Six coefficients were reduced to zero, while 23 coefficients remained non-zero.

The features with zero coefficients were:

1. numeric__hour_sin
2. numeric__hour_cos
3. categorical__city_Mumbai
4. categorical__payment_mode_cod
5. categorical__payment_mode_wallet
6. categorical__distance_band_medium

Lasso performs both regularisation and feature selection by shrinking some coefficients exactly to zero. Ridge generally shrinks coefficients towards zero without eliminating them completely. ElasticNet combines L1 and L2 regularisation.

### Conclusion

All three regularised models produced similar cross-validation performance. Lasso achieved the lowest CV RMSE among the three and eliminated six features. Further model comparison and validation will be performed in the subsequent tasks.

Result files:
- reports/partB_regularization_results.csv
- reports/partB_lasso_coefficients.csv


## Task 5: Tree Ensemble Models

A fixed 80/20 ETA validation split was created from the Part A training dataset using random_state=42. The split was reused for Random Forest and XGBoost. The resulting fitting subset contained 7,654 rows and the validation subset contained 1,914 rows.

### Random Forest Regressor

A Random Forest Regressor was fitted with 300 trees, maximum depth 20, minimum leaf size 5 and out-of-bag scoring enabled.

| Evaluation metric | Result |
|---|---:|
| Out-of-bag R-squared | 0.8120 |
| Validation R-squared | 0.8100 |
| Validation RMSE (minutes) | 6.2373 |

The OOB and validation R-squared values are close, suggesting that the two estimates of model performance are consistent.

### Random Forest Feature Importance

The five leading features according to impurity-based importance were:

| Feature | Impurity importance |
|---|---:|
| numeric__distance_km | 0.679720 |
| numeric__avg_prep_min | 0.133150 |
| numeric__distance_rain_interaction | 0.069342 |
| numeric__is_peak_hour | 0.025488 |
| categorical__weather_heavy_rain | 0.019506 |

Permutation importance was also calculated on the validation set using ten repeats and negative RMSE scoring.

| Feature | Mean permutation importance | Standard deviation |
|---|---:|---:|
| numeric__distance_km | 9.641230 | 0.138515 |
| numeric__avg_prep_min | 2.736946 | 0.113435 |
| numeric__distance_rain_interaction | 1.713755 | 0.084371 |
| numeric__is_peak_hour | 0.772908 | 0.054558 |
| categorical__weather_heavy_rain | 0.442019 | 0.025159 |

Both methods identified the same five leading features in the same order. They can disagree in general because impurity importance measures the contribution of features to tree splits, whereas permutation importance measures the deterioration in validation performance when a feature's information is disrupted.

### XGBoost Regressor

An XGBoost Regressor was trained with early stopping using the same ETA validation split. Early stopping was configured with 50 rounds.

| Evaluation metric | Result |
|---|---:|
| Best iteration | 263 |
| Validation R-squared | 0.8198 |
| Validation RMSE (minutes) | 6.0731 |

### Tree Model Comparison

XGBoost achieved a lower validation RMSE than Random Forest:

- Random Forest validation RMSE: 6.2373 minutes
- XGBoost validation RMSE: 6.0731 minutes

The difference was approximately 0.1642 minutes. XGBoost also achieved a slightly higher validation R-squared.

These results are based only on the ETA validation set. The test set has not been used for model selection.

Result files:
- reports/partB_tree_model_comparison.csv
- reports/partB_rf_impurity_importance.csv
- reports/partB_rf_permutation_importance.csv


## Task 6: Validation Protocol, Hyperparameter Tuning and Experiment Tracking

A three-way evaluation protocol was followed to prevent test-data leakage. The Part A training dataset was divided into an 80% ETA fitting subset and a 20% ETA validation subset using random_state=42. This same fixed validation split was reused for model comparison and validation.

The test dataset was kept separate and was used only for the final evaluation of the selected model.

### Exhaustive Grid Search: Ridge Regression

An exhaustive GridSearchCV was performed for Ridge Regression using eight alpha values on a logarithmic scale. Three-fold cross-validation was applied to the ETA fitting subset.

The best Ridge configuration was:

- Selected run: RIDGE_GRID_06
- Alpha: 10.0
- Mean CV RMSE: 6.010483 minutes
- CV RMSE standard deviation: 0.059057 minutes
- Validation RMSE: 6.014436 minutes

### Randomized Search: Random Forest

RandomizedSearchCV was performed for Random Forest using 20 sampled hyperparameter configurations. Three-fold cross-validation was used for evaluation.

The best Random Forest candidate achieved a validation RMSE of 6.1918 minutes.

### Experiment Tracking

A total of 28 candidate configurations were recorded:

| Model | Search method | Configurations |
|---|---|---:|
| Ridge | Exhaustive Grid Search | 8 |
| Random Forest | Randomized Search | 20 |
| Total | | 28 |

The SHA-256 hash of data/train.csv was calculated to identify the training-data version.

Data version:

6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411

The experiment log contains the required columns: run_id, model, data_version, params_json, cv_rmse_mean, cv_rmse_std, val_rmse, test_rmse, test_mae, test_r2 and notes.

### Final Model Selection and Test Evaluation

Ridge Regression with alpha = 10.0 was selected because it achieved the lowest validation RMSE among the 28 candidate configurations.

The selected configuration's validation RMSE was recorded before refitting the model on the complete Part A training dataset.

The final Ridge model was refitted on all 9,568 training rows and evaluated once on the 2,392-row test dataset.

| Metric | Final result |
|---|---:|
| Baseline test RMSE | 14.7496 minutes |
| Final test RMSE | 6.1163 minutes |
| Final test MAE | 4.6529 minutes |
| Final test R-squared | 0.8280 |
| RMSE reduction | 58.53% |

The final model achieved a 58.53% reduction in test RMSE relative to the baseline, exceeding the required 30% reduction.

The experiment log contains 29 rows: 28 candidate experiments and exactly one FINAL row. Test metrics are populated only in the FINAL row; all candidate rows retain empty test metric fields.

Experiment log: experiments/experiment_log.csv


## Task 7: Residual and Segment Analysis

The final Ridge regression model was evaluated on the test dataset containing 2,392 orders. Residuals were calculated as actual delivery time minus predicted delivery time.

### Overall Residual Analysis

| Metric | Result |
|---|---:|
| Residual mean | 0.0138 minutes |
| Residual standard deviation | 6.1175 minutes |
| Test RMSE | 6.1163 minutes |

The residual mean is close to zero, indicating that the model has little overall systematic prediction bias. The residual standard deviation indicates the spread of prediction errors.

### Test RMSE by City

| City | Number of orders | RMSE (minutes) |
|---|---:|---:|
| Pune | 473 | 6.6994 |
| Mumbai | 525 | 6.0966 |
| Delhi | 450 | 5.9828 |
| Hyderabad | 426 | 5.8925 |
| Bengaluru | 518 | 5.8686 |

Pune showed the highest RMSE of 6.6994 minutes, making it the least reliable city segment. Bengaluru showed the lowest RMSE of 5.8686 minutes.

### Test RMSE by Distance Band

Distance bands were defined using the following cut points:

- Short: greater than 0 km and up to 2 km.
- Medium: greater than 2 km and up to 5 km.
- Long: greater than 5 km.

| Distance band | Number of orders | RMSE (minutes) |
|---|---:|---:|
| Short | 540 | 5.0163 |
| Medium | 1,075 | 5.3759 |
| Long | 686 | 6.1868 |

The results show a widening pattern in prediction errors as distance increases. RMSE rises from 5.0163 minutes for short-distance orders to 6.1868 minutes for long-distance orders.

This suggests that longer-distance deliveries are more difficult to estimate accurately. Customer-facing estimates for longer trips should therefore be presented with appropriate uncertainty rather than implying an exact arrival time.

### Missing-Distance Analysis

There were 91 test orders with missing distance values. These orders were excluded from the three distance bands and analysed separately.

| Metric | Distance missing |
|---|---:|
| Number of orders | 91 |
| RMSE | 14.2848 minutes |
| Residual mean | 1.3405 minutes |
| Residual standard deviation | 14.3006 minutes |

Orders with missing distance had substantially higher prediction error than orders with known distance. This indicates that missing distance information is an important reliability concern and should be monitored in the ETA serving system.

### Business Interpretation

The final model achieved a test MAE of 4.6529 minutes and an RMSE of 6.1163 minutes. In practical terms, the average absolute prediction error was approximately 4.65 minutes on the test dataset.

The least reliable city segment was Pune, while the least reliable distance-related segment was the group with missing distance information. Among orders with known distance, long-distance deliveries had the highest RMSE.

The platform should communicate ETA estimates as estimates rather than exact arrival times, with particular care for long-distance orders and orders where distance information is unavailable.

Result files:
- reports/partB_eta_test_residuals.csv
- reports/partB_eta_rmse_by_city.csv
- reports/partB_eta_rmse_by_distance.csv
- reports/partB_eta_missing_distance.csv


## Task 8: Final Model Artefact

The selected Ridge regression model with alpha = 10.0 was refitted on the complete Part A training dataset containing 9,568 rows.

The complete pipeline, including feature engineering, restaurant frequency encoding, preprocessing and the trained Ridge estimator, was saved using joblib with compression level 3.

### Saved Model Details

| Property | Result |
|---|---|
| File path | models/eta_pipeline.joblib |
| Model | Ridge Regression |
| Alpha | 10.0 |
| File size | 3,420 bytes |
| File size in MB | 0.0033 MB |
| Maximum permitted size | 25 MB |
| First pipeline step | feature_engineering |

### SHA-256 Checksum

42ffce9afd7b9f195c25892e2852e83b3f7f80a9874d0552441811c0fd8be3b4

### Artefact Validation

The saved pipeline was loaded back successfully using joblib. Predictions were generated for five test orders, confirming that the complete pipeline accepts raw order features and produces delivery-time predictions.

The first pipeline step was verified as feature_engineering, and the final estimator was verified as Ridge with alpha = 10.0.

The model file is below the 25 MB size requirement.

**Security:** A joblib model file must never be loaded from an untrusted source because deserializing an untrusted file can execute arbitrary code.
