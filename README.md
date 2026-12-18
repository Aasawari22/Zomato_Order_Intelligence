# Zomato Order Intelligence Platform

## 1. Project Overview

The Zomato Order Intelligence Platform is an AI/ML capstone project designed to analyse food delivery operations using synthetic order data.

The project focuses on three predictive and intelligent capabilities:

- Delivery-time prediction (ETA).
- Order cancellation-risk prediction.
- Customer support assistance using an intelligent retrieval-based system.

Additional components include customer segmentation, anomaly detection, recommendations, API deployment, monitoring and responsible AI practices.

**Note:** The dataset is synthetically generated for academic purposes. It is not actual Zomato customer or operational data.

## 2. Dataset Description

The project uses eight generated datasets stored in the `data/` directory.

### 2.1 Data Dictionary – orders.csv

The `orders.csv` file contains raw order-level information. It is deliberately generated with duplicate records, inconsistent strings, missing values, mixed timestamp formats and incorrect data representations for data-cleaning practice.

| Column | Description |
|---|---|
| `order_id` | Unique order identifier |
| `customer_id` | Customer identifier used to join with customers.csv |
| `restaurant_id` | Restaurant identifier used to join with restaurants.csv |
| `order_ts` | Order timestamp stored in two text formats |
| `city` | City associated with the order; contains inconsistent case, spaces and Bangalore spelling |
| `items` | Number of items in the order |
| `order_value_inr` | Order basket value in Indian Rupees |
| `distance_km` | Distance between restaurant and customer in kilometres |
| `prep_time_min` | Food preparation time in minutes |
| `rider_load` | Number of orders already assigned to the rider |
| `weather` | Weather condition: clear, rain, heavy_rain or text NA |
| `payment_mode` | Payment method used for the order |
| `promo_used` | Indicates whether a promotional offer was used (0/1) |
| `delivery_time_min` | Actual delivery time in minutes; target variable for ETA prediction |
| `cancelled` | Indicates whether the order was cancelled (0/1); target variable for cancellation prediction |
| `refund_issued` | Indicates whether a refund was issued after the order outcome (0/1) |

### 2.2 Description of Other Dataset Files

| File | Description |
|---|---|
| `restaurants.csv` | Restaurant information including cuisine, rating, average preparation time and price tier |
| `customers.csv` | Customer behavioural information including monthly orders, average order value, promotion share and late-night share |
| `interactions.csv` | Separate user-restaurant rating panel containing user IDs, restaurant IDs and ratings |
| `tickets.csv` | Customer support tickets with ticket text and category |
| `help_center.json` | Contains 18 customer support policy documents |
| `golden_set.json` | Contains 16 retrieval evaluation questions and their expected document IDs |
| `anomaly_truth.csv` | Contains the order IDs of 120 orders with injected abnormal basket values; used to evaluate anomaly detection |

## 3. Repository Structure

```text
Zomato_Order_Intelligence/
│
├── data/
│   ├── orders.csv
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   ├── golden_set.json
│   ├── anomaly_truth.csv
│   ├── train.csv
│   ├── test.csv
│   ├── train_imputed.csv
│   └── test_imputed.csv
│
├── src/
│   ├── cleaning.py
│   ├── features.py
│   └── eta_preprocessing.py
├── scripts/
│   ├── inspect_data.py
│   ├── test_cleaning_step1.py
│   ├── partA_validate.py
│   ├── partA_split_outliers.py
│   ├── partA_imputation.py
│   ├── partA_merge_analysis.py
│   ├── partA_numpy_analysis.py
│   ├── partA_eda.py
│   ├── partA_hypothesis_testing.py
│   ├── partB_eta_baseline.py
│   ├── partB_eta_linear_knn.py
│   ├── partB_eta_regularization.py
│   ├── partB_eta_tree_ensembles.py
│   ├── partB_eta_experiment_tracking.py
│   ├── partB_eta_final_evaluation.py
│   ├── partB_eta_residual_analysis.py
│   ├── partB_eta_save_pipeline.py
│   ├── test_partB_features.py
│   └── test_partB_preprocessing.py
│
├── reports/
│   ├── partA_data_audit.md
│   ├── city_weather_delivery_summary.csv
│   ├── city_delivery_over_60_summary.csv
│   ├── eda_skewness.csv
│   ├── eda_top_correlations.csv
│   ├── eda_data_quality.csv
│   ├── partA_eda.md
│   ├── partA_hypothesis_testing.md
│   ├── chi_square_observed.csv
│   ├── chi_square_expected.csv
│   ├── partB_eta_model.md
│   ├── partB_eta_missing_distance.csv
│   ├── partB_eta_rmse_by_city.csv
│   ├── partB_eta_rmse_by_distance.csv
│   ├── partB_eta_test_residuals.csv
│   ├── partB_knn_cv_results.csv
│   ├── partB_lasso_coefficients.csv
│   ├── partB_linear_top_coefficients.csv
│   ├── partB_regularization_results.csv
│   ├── partB_rf_impurity_importance.csv
│   ├── partB_rf_permutation_importance.csv
│   ├── partB_task6_candidate_results.csv
│   └── partB_tree_model_comparison.csv
│
├── experiments/
│   └── experiment_log.csv
│
├── models/
│   └── eta_pipeline.joblib
├── prompts/
├── app/
├── guardrails/
├── mlops/
├── tests/
├── docs/
├── logs/
├── chroma_store/
│
├── README.md
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── .gitignore
```

## 4. Part A – Data Foundation and Statistical Audit

Part A prepares reliable datasets for subsequent modelling and deployment stages.

The completed activities include:

1. Generate and document synthetic datasets.
2. Inspect and clean raw order data.
3. Validate the cleaned dataset using assertions.
4. Split data into training and testing sets using an 80:20 ratio and random seed 42, stratified on cancellation status.
5. Detect outliers using training-set-derived IQR fences.
6. Perform training-only imputation.
7. Merge training data with restaurant and customer information.
8. Compare Pandas and NumPy statistical calculations.
9. Perform exploratory data analysis and statistical hypothesis testing.

## 5. Data Generation

The synthetic datasets are generated using the following command from the repository root:

```powershell
python data/generate_data.py
```

The data generator uses random seed 2026.

## 6. Installation and Environment

Activate the project's virtual environment before running the scripts.

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required libraries if they are not already installed:

```powershell
python -m pip install pandas numpy scipy scikit-learn tabulate
```

All project scripts should be executed from the repository root.

## 7. Part A – Execution Commands

Run the following commands in the listed order from the repository root.

### Step 1 – Generate synthetic datasets

```powershell
python data/generate_data.py
```

Generates the synthetic project datasets.

### Step 2 – Inspect raw data

```powershell
python -m scripts.inspect_data
```

Inspects the raw orders dataset, its columns, data types and missing values.

### Step 3 – Test the cleaning implementation

```powershell
python -m scripts.test_cleaning_step1
```

Checks the cleaning implementation.

### Step 4 – Validate cleaned data

```powershell
python -m scripts.partA_validate
```

Checks duplicates, city names, item counts, distances, timestamps and numeric order values.

### Step 5 – Split data and flag outliers

```powershell
python -m scripts.partA_split_outliers
```

Creates the stratified 80:20 training/testing split, calculates training-only IQR fences and adds outlier flags.

### Step 6 – Impute missing values

```powershell
python -m scripts.partA_imputation
```

Calculates numeric medians and weather mode from training data only, applies them to both datasets and saves the imputed files.

### Step 7 – Merge and group analysis

```powershell
python -m scripts.partA_merge_analysis
```

Merges training data with restaurant and customer information and calculates city-weather delivery statistics.

### Step 8 – NumPy validation

```powershell
python -m scripts.partA_numpy_analysis
```

Compares NumPy calculations with Pandas calculations for city-wise delivery percentages and the city-weather mean matrix.

### Step 9 – Exploratory data analysis

```powershell
python -m scripts.partA_eda
```

Calculates skewness before and after log transformation, top correlations and data-quality assessment.

### Step 10 – Hypothesis testing

```powershell
python -m scripts.partA_hypothesis_testing
```

Performs normality tests, group comparisons, chi-square testing and confidence interval calculation.

## 8. Part A – Key Results

### 8.1 Cleaning and validation

| Result | Value |
|---|---:|
| Raw order records | 12,400 |
| Records after duplicate removal | 12,000 |
| Final cleaned records | 11,960 |
| Training records | 9,568 |
| Testing records | 2,392 |

### 8.2 Outlier detection

IQR fences were calculated using the training dataset only.

| Metric | Value |
|---|---:|
| Q1 | 404 |
| Q3 | 1,066 |
| IQR | 662 |
| Lower fence | -589 |
| Upper fence | 2,059 |
| Training outliers | 124 |
| Testing outliers | 30 |

Outlier rows were flagged and retained.

### 8.3 Imputation

Training-derived imputation values:

| Column | Imputation value |
|---|---:|
| `distance_km` | 3.56 |
| `prep_time_min` | 18.2 |
| `rider_load` | 2.0 |
| `weather` | clear (mode) |

After imputation, both training and testing datasets contained zero missing values.

### 8.4 Merge analysis

- Restaurant records matched: 9,568.
- Customer records matched: 9,568.
- Unmatched restaurant records: 0.
- Unmatched customer records: 0.

### 8.5 NumPy validation

The maximum absolute difference between Pandas and NumPy calculations was approximately:

```text
1.4210854715202004e-14
```

Both comparison assertions passed with a tolerance of 1e-6.

### 8.6 Exploratory data analysis

The log transformation reduced skewness:

| Variable | Before log | After log |
|---|---:|---:|
| Delivery time | 0.717260 | -0.073006 |
| Order value | 10.577801 | 0.674052 |

Top correlations with delivery time:

| Variable | Correlation |
|---|---:|
| Distance | 0.782005 |
| Preparation time | 0.370282 |
| Rider load | 0.191450 |

### 8.7 Hypothesis testing

| Analysis | Selected test | p-value | Decision |
|---|---|---:|---|
| Clear vs rain delivery time | Mann–Whitney U | 3.2699 × 10⁻⁶⁵ | Reject H0 |
| Delivery time across cities | Kruskal–Wallis | 0.5589 | Fail to reject H0 |
| Payment mode vs cancellation | Chi-square | 2.9172 × 10⁻³⁹ | Reject H0 |

The 95% confidence interval for mean delivery time was approximately 53.62 to 54.21 minutes.

These results indicate statistical associations and differences in the analysed data; they do not establish causation.

## 9. Part B – Stage 1: Delivery-Time (ETA) Regression

### 9.1 Objective

The objective of Part B Stage 1 is to develop a machine learning regression pipeline to predict food delivery time in minutes.

The target variable is `delivery_time_min`.

The model uses order information, restaurant attributes, weather conditions, location-related information and time-based features to estimate delivery time.

### 9.2 Feature Engineering

Feature engineering was performed to extract useful information from the raw order data.

The engineered features include:

- Order hour extracted from the order timestamp.
- Peak-hour indicator for evening hours (19:00–21:00).
- Cyclical hour features using sine and cosine transformations.
- Restaurant frequency encoding calculated using training data.
- Rain indicator.
- Distance-rain interaction feature.
- Distance bands.
- Restaurant attributes joined using restaurant identifiers.

Restaurant information includes cuisine, rating, average preparation time and price tier.

### 9.3 Data Leakage Prevention

The following columns were excluded from the ETA model:

- `order_id`
- `customer_id`
- `prep_time_min`
- `rider_load`
- `delivery_time_min`
- `cancelled`
- `refund_issued`
- `is_value_outlier`

Order-specific preparation time and rider load were excluded because they may not be available when the initial ETA is displayed.

Training-derived frequency counts and preprocessing parameters were used to prevent information leakage.

### 9.4 Models Evaluated

The following regression models were evaluated:

1. Mean prediction baseline.
2. Linear Regression.
3. K-Nearest Neighbours (KNN).
4. Ridge Regression.
5. Lasso Regression.
6. ElasticNet Regression.
7. Random Forest Regression.
8. XGBoost Regression.

Cross-validation and validation data were used for model comparison and hyperparameter selection.

### 9.5 Hyperparameter Tuning and Experiment Tracking

Hyperparameter tuning included:

- Exhaustive Grid Search for Ridge Regression using eight alpha configurations.
- Randomized Search for Random Forest using 20 configurations.
- Experiment tracking using model parameters, cross-validation scores, validation scores and training dataset SHA256.

A total of 28 candidate experiments were recorded, followed by one final evaluation record.

The test dataset was reserved for final model evaluation after model selection.

### 9.6 Final Model Performance

Ridge Regression with alpha = 10.0 was selected as the final ETA model.

| Metric | Result |
|---|---:|
| Baseline test RMSE | 14.7496 minutes |
| Final test RMSE | 6.1163 minutes |
| Final test MAE | 4.6529 minutes |
| Final test R² | 0.8280 |
| RMSE reduction over baseline | 58.53% |
| Required RMSE reduction | 30% |

The final model achieved a 58.53% reduction in test RMSE compared with the mean-prediction baseline, exceeding the required 30% improvement.

### 9.7 Residual and Segment Analysis

Residual analysis was performed using the final test predictions.

Key observations:

- Overall residual mean was approximately 0.0138 minutes.
- Residual standard deviation was approximately 6.1175 minutes.
- Pune had the highest city-wise RMSE among the evaluated cities.
- Prediction RMSE increased across short, medium and long distance bands.
- Orders with missing distance information had substantially higher prediction error.

These findings indicate that ETA prediction reliability is lower for orders with missing distance information.

### 9.8 Saved Model and Reproducibility

The final trained ETA pipeline is saved at:

`models/eta_pipeline.joblib`

The saved pipeline includes feature engineering, preprocessing and the trained Ridge Regression estimator.

The saved model file size is approximately 3.4 KB.

The model was reloaded successfully and used to generate predictions for five test records.

Detailed methodology and results are documented in:

`reports/partB_eta_model.md`

Supporting experiment and analysis outputs are stored in the `reports/` and `experiments/` directories.

## 10. Reproducibility and Data Leakage Prevention

- The train-test split uses `random_state=42`.
- The split is stratified on the `cancelled` column.
- Outlier fences are calculated using training data only.
- Numeric medians and weather mode are calculated using training data only.
- The same training-derived imputation values are applied to testing data.
- EDA and hypothesis testing use training data only.
- The original split datasets are retained separately from the imputed datasets.


## 11. Part B – Stage 2: Cancellation-Risk Classification

### 11.1 Objective

The objective of Part B Stage 2 is to build a machine learning classification pipeline that predicts whether a food delivery order will be cancelled.

The target variable is `cancelled`, with:

- 0: Order not cancelled.
- 1: Order cancelled.

The business cost assumptions are ₹120 for a false negative and ₹15 for a false positive.

### 11.2 Class Imbalance and Baseline

The training dataset contains 9,568 observations, including 626 cancelled orders and 8,942 non-cancelled orders.

The cancellation rate is approximately 6.54%.

A never-cancelled dummy classifier achieves approximately 93.46% accuracy, demonstrating why accuracy alone is not an appropriate headline metric for this imbalanced classification problem.

The no-skill baseline PR-AUC is approximately 0.0654.

### 11.3 Leakage Audit

A deliberately leaky Logistic Regression model was evaluated using `delivery_time_min` and `refund_issued`.

Its test ROC-AUC was approximately 0.9978, demonstrating the effect of information unavailable at the initial order-time prediction stage.

These columns were excluded from subsequent cancellation-risk models.

`prep_time_min` and `rider_load` were also excluded from initial order-time prediction because they may not be available when the order is placed.

### 11.4 Models and Cross-Validation

Five classification approaches were compared using the same stratified five-fold cross-validation splits:

1. Logistic Regression.
2. Class-weighted Logistic Regression.
3. Logistic Regression with SMOTE.
4. Class-weighted Random Forest.
5. XGBoost with `scale_pos_weight`.

SMOTE was applied only within training folds using an imbalanced-learn pipeline.

Mean PR-AUC was used as the primary model-selection metric.

Logistic Regression achieved the highest mean PR-AUC of 0.2058, with a fold standard deviation of 0.0229.

The difference from the second-best model was smaller than one fold standard deviation, so the comparison was recorded as a near-tie.

### 11.5 Decision Tree and Gini Impurity

An unrestricted Gini decision tree achieved:

- Training PR-AUC: 1.0000.
- Test PR-AUC: 0.0735.

A pruned tree with maximum depth 5 and minimum leaf size 20 achieved:

- Training PR-AUC: 0.2218.
- Test PR-AUC: 0.2005.

Manual root Gini impurity calculation agreed with scikit-learn within the required tolerance of 1e-9.

The pruned tree rules were exported to a text report.

### 11.6 Cost-Sensitive Threshold Optimization

The final Logistic Regression model's classification threshold was selected using five-fold out-of-fold training probabilities.

The selected threshold was 0.10.

| Metric | Threshold 0.10 | Threshold 0.50 |
|---|---:|---:|
| Precision | 0.1885 | 0.6364 |
| Recall | 0.5223 | 0.0446 |
| Test cost per 1,000 orders | ₹5,976.17 | ₹7,550.17 |

The selected threshold reduced the reported test cost by approximately 20.85% compared with the default threshold of 0.50.

The selected threshold and business cost assumptions are stored in `models/cancel_threshold.json`.

### 11.7 SHAP Explainability

XGBoost was used for the required tree-based SHAP analysis.

The five highest global mean absolute SHAP features were:

1. Distance.
2. Order value.
3. COD payment mode.
4. Promo usage.
5. Average preparation time.

Individual SHAP explanations were generated for the highest-risk, near-median-risk and lowest-risk test orders.

The SHAP additivity checks passed with an absolute difference below 0.0001 for all three observations.

### 11.8 Final Pipeline and Reproducibility

The selected Logistic Regression pipeline was fitted using all 9,568 training observations.

The pipeline includes:

- Restaurant-frequency feature engineering.
- The `build_features()` transformation.
- Numerical and categorical preprocessing.
- Logistic Regression classification.

The saved pipeline is:

`models/cancel_pipeline.joblib`

Its size is approximately 9.4 KB, below the 25 MB limit.

The pipeline was reloaded successfully in a separate Python process and generated predictions and probabilities for five test orders.

Detailed methodology and results are documented in:

`reports/partB_cancel_risk.md`

### 11.9 Stage 2 Output Files

Important Stage 2 outputs include:

| File | Purpose |
|---|---|
| `src/cancel_preprocessing.py` | Cancellation preprocessing configuration |
| `src/cancel_features.py` | Reusable restaurant-frequency feature builder |
| `scripts/partB_cancel_baseline.py` | Class imbalance and baseline evaluation |
| `scripts/partB_cancel_leakage.py` | Leakage audit |
| `scripts/partB_cancel_logistic.py` | Logistic Regression baselines |
| `scripts/partB_cancel_model_comparison.py` | Five-model cross-validation |
| `scripts/partB_cancel_decision_tree.py` | Decision tree and Gini analysis |
| `scripts/partB_cancel_threshold.py` | Cost-sensitive threshold optimization |
| `scripts/partB_cancel_shap.py` | SHAP explainability |
| `scripts/partB_cancel_pipeline.py` | Final pipeline training and saving |
| `scripts/test_cancel_pipeline.py` | Pipeline reload and prediction verification |
| `models/cancel_pipeline.joblib` | Final cancellation-risk pipeline |
| `models/cancel_threshold.json` | Selected threshold and business costs |
| `reports/partB_cancel_model_comparison.csv` | Cross-validation comparison |
| `reports/partB_cancel_five_predictions.csv` | Five Logistic Regression predictions |
| `reports/partB_cancel_tree_rules.txt` | Pruned decision tree rules |
| `reports/partB_cancel_shap_top5.csv` | Global SHAP importance |
| `reports/partB_cancel_shap_details.md` | Individual SHAP explanations |


## 11.10 Part B – Stage 3: Neural Network Challenger

### Objective

Develop a PyTorch neural network for cancellation-risk prediction and compare its performance with the selected Stage 2 Logistic Regression model.

The implementation reuses the same training and test datasets and the fitted Stage 2 preprocessing pipeline. Preprocessed features are converted into dense NumPy arrays.

### Neural Network Architecture

The network uses the following architecture:

- Input layer: 29 features.
- First hidden layer: 64 neurons, Batch Normalisation and ReLU.
- Second hidden layer: 32 neurons, Batch Normalisation and ReLU.
- Output layer: 1 logit without Batch Normalisation or ReLU.
- Linear layers use He (Kaiming) initialisation.

Parameter count verification:

| Calculation | Parameters |
|---|---:|
| Manual formula | 4,225 |
| PyTorch `sum(p.numel() for p in model.parameters())` | 4,225 |

Both parameter counts matched and the assertion passed.

### Training Configuration

| Setting | Value |
|---|---|
| Loss | BCEWithLogitsLoss |
| Positive-class weighting | 14.277445 |
| Optimizer | Adam |
| Batch size | 256 |
| Validation split | 20%, stratified |
| Random state | 42 |
| Initial learning rate | 0.001 |
| Scheduler | ReduceLROnPlateau |
| Early-stopping patience | 8 |
| Maximum epochs | 60 |

The model achieved its best validation PR-AUC of 0.216291 at epoch 9. The learning rate was reduced at epochs 13 and 17. Early stopping was triggered at epoch 17.

### Checkpoint and Reload Verification

The best model weights were saved to:

`models/cancel_mlp.pt`

The checkpoint was loaded into a freshly constructed model. The maximum difference between the original and reloaded validation logits was 0.0000000000, passing the required 1e-6 tolerance.

### Final Test-Set Comparison

The primary comparison uses thresholds selected without test labels:

- Logistic Regression: 0.10, selected using Stage 2 training out-of-fold predictions.
- Neural Network: 0.69, selected using validation-set cost minimisation.

Both models were evaluated on the same 2,392 test observations.

| Metric | Stage 2 Logistic Regression | PyTorch Neural Network |
|---|---:|---:|
| Threshold | 0.10 | 0.69 |
| PR-AUC | 0.246429 | 0.242852 |
| Recall | 0.522293 | 0.382166 |
| Precision | 0.188506 | 0.206897 |
| Cost per 1,000 orders (INR) | 5,976.17 | 6,308.53 |

An additional comparison using a common threshold of 0.10 was also performed and documented in `reports/partB_neural_challenger.md`.

### Model Recommendation

Stage 2 Logistic Regression remains the preferred cancellation-risk model. It achieved slightly higher PR-AUC, higher recall and lower operating cost than the neural network at their independently selected thresholds. It is also easier to interpret. The neural network remains a useful challenger but does not justify replacing Logistic Regression under the specified business cost assumptions.

### Stage 3 Output Files

| File | Purpose |
|---|---|
| `src/cancel_mlp.py` | PyTorch neural-network architecture and parameter-count calculation |
| `scripts/test_cancel_mlp.py` | Architecture and parameter-count verification |
| `scripts/test_cancel_mlp_training_setup.py` | Loss function and optimizer verification |
| `scripts/test_cancel_mlp_data.py` | DataLoader and validation split verification |
| `scripts/test_cancel_mlp_one_epoch.py` | One-epoch training-loop verification |
| `scripts/partB_neural_challenger.py` | Full neural-network training, scheduler, early stopping and checkpoint saving |
| `scripts/partB_neural_comparison.py` | Final test-set model comparison |
| `models/cancel_mlp.pt` | Saved best neural-network checkpoint |
| `models/cancel_mlp_threshold.json` | Threshold selection documentation |
| `reports/partB_neural_challenger.md` | Detailed Stage 3 methodology, epoch history and model recommendation |
| `reports/partB_neural_epoch_history.csv` | Epoch-level training history |
| `reports/partB_neural_comparison.csv` | Final test-set comparison results |
| `reports/partB_neural_common_threshold_comparison.csv` | Supplementary test comparison using a common threshold of 0.10 |


## 12. Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation

### 12.1 Objective

Part C develops the customer intelligence layer of the Zomato Order Intelligence Platform through three main capabilities:

- Customer segmentation using K-Means clustering.
- Abnormal basket detection using statistical methods and Isolation Forest.
- Restaurant recommendations using item-based collaborative filtering.

### 12.2 Customer Segmentation

The `customers.csv` dataset contains 1,800 customers. Four behavioural features were standardised:

- `monthly_orders`
- `avg_order_value_inr`
- `promo_share`
- `late_night_share`

K-Means was evaluated for K=2 to K=7 using 10 initialisations and random seed 42.

K=3 was selected using both the WCSS elbow and Dunn index.

The selected three segments are:

| Segment | Customers | Business Name | Main Behaviour |
|---|---:|---|---|
| 0 | 338 | Premium Night Owls | Higher order value and late-night ordering |
| 1 | 842 | Occasional Value Seekers | Lower order frequency and order value |
| 2 | 620 | Promotion-Driven Regulars | Higher order frequency and promotional usage |

Recommended actions include premium late-night recommendations, affordable repeat-order incentives and personalised loyalty promotions.

### 12.3 Principal Component Analysis

PCA was fitted on the four standardised customer features.

| Component | Explained Variance Ratio |
|---|---:|
| PC1 | 0.534105 |
| PC2 | 0.404573 |
| PC3 | 0.033699 |
| PC4 | 0.027622 |

Three components retain at least 95% of the total variance (97.2378%).

The two-dimensional PCA centroid coordinates and detailed segment profiles are documented in the Part C report and supporting CSV files.

### 12.4 Anomaly Detection

The cleaned training and testing datasets were combined, resulting in 11,960 orders. The 120 known abnormal order IDs in `anomaly_truth.csv` were used as evaluation labels.

Three detection methods were compared:

1. Z-score on `order_value_inr`, using an absolute threshold above 3.
2. IQR rule on `order_value_inr`, using 1.5 × IQR fences.
3. Isolation Forest using `items`, `order_value_inr`, `distance_km`, `prep_time_min` and `rider_load`, with contamination 0.01 and seed 42.

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score | 120 | 120 | 1.000 | 1.000 | 1.000 |
| IQR | 156 | 120 | 0.769 | 1.000 | 0.870 |
| Isolation Forest (0.01) | 120 | 117 | 0.975 | 0.975 | 0.975 |

Isolation Forest sensitivity was also evaluated at contamination levels 0.005, 0.01 and 0.02. The 0.01 setting achieved the best balanced F1 score of 0.975.

The cleaned order-value skewness was 10.4566, indicating strong positive skewness. With strong skew, mean and standard deviation may be unrepresentative and can be masked by extreme values. Therefore, Z-score should not be used as the sole production anomaly detector.

### 12.5 Item-Based Collaborative Filtering

The `interactions.csv` dataset contains 19,694 user-restaurant ratings, covering 2,996 users and 80 restaurants.

The user-restaurant matrix sparsity is 91.78%.

An 80:20 random rating split was performed using seed 42. User means and item-item cosine similarities were fitted using training ratings only for evaluation.

| Model | Test RMSE |
|---|---:|
| Global mean baseline | 1.175105 |
| Item-based collaborative filtering | 1.005450 |

The item-based model reduced RMSE by approximately 14.44% relative to the global-mean baseline.

After evaluation, the model was refitted on all available interactions. The required top-five restaurant recommendation lists were generated for users 1, 2 and 3, excluding restaurants already rated by each user.

All 15 recommended restaurant IDs matched the reference lists.

### 12.6 Part C Output Files

**Scripts**

| File | Purpose |
|---|---|
| `scripts/partC_segmentation.py` | Customer standardisation, K-Means evaluation, segment profiles and PCA |
| `scripts/partC_anomaly_detection.py` | Z-score, IQR and Isolation Forest comparison |
| `scripts/partC_anomaly_sensitivity.py` | Isolation Forest contamination sensitivity analysis |
| `scripts/partC_recommender.py` | Item-based collaborative filtering, RMSE evaluation and recommendations |

**Reports and supporting results**

| File | Purpose |
|---|---|
| `reports/partC_customer_intelligence.md` | Consolidated Part C methodology, results and interpretation |
| `reports/partC_k_selection.csv` | WCSS and Dunn index for K=2 to K=7 |
| `reports/partC_segment_profiles.csv` | Segment sizes and original feature means |
| `reports/partC_pca_variance.csv` | PCA explained variance |
| `reports/partC_pca_centroids.csv` | Two-dimensional PCA centroid coordinates |
| `reports/partC_anomaly_comparison.csv` | Three-method anomaly comparison |
| `reports/partC_anomaly_sensitivity.csv` | Isolation Forest sensitivity results |
| `reports/partC_recommender_evaluation.csv` | Global-mean and item-based RMSE |
| `reports/partC_top_recommendations.csv` | Top-five recommendations for users 1, 2 and 3 |


## 13. Project Status

### Part A – Data Foundation and Statistical Audit

- Synthetic data generation: Completed.
- Initial raw data inspection: Completed.
- Data cleaning Steps 1–4: Completed.
- Data validation assertions: Passed.
- Stratified train-test split: Passed.
- Training-only outlier detection: Completed.
- Training-only imputation: Completed.
- Restaurant and customer merge: Completed.
- Pandas and NumPy comparison: Passed.
- Exploratory data analysis: Completed.
- Hypothesis testing: Completed.
- Documentation and GitHub publication: Completed.

### Part B – Stage 1: Delivery-Time (ETA) Regression

- Feature engineering and leakage register: Completed.
- Linear Regression and KNN evaluation: Completed.
- Ridge, Lasso and ElasticNet evaluation: Completed.
- Random Forest and XGBoost evaluation: Completed.
- Hyperparameter tuning: Completed.
- Experiment tracking: Completed.
- Final model evaluation: Passed.
- Residual and segment analysis: Completed.
- Model saving and reload verification: Passed.
- Documentation and GitHub publication: Completed.

### Part B – Stage 2: Cancellation-Risk Classification

- Class imbalance and baseline evaluation: Completed.
- Leakage audit: Completed.
- Logistic Regression baseline evaluation: Completed.
- Five-model stratified cross-validation: Completed.
- Decision tree and Gini impurity verification: Passed.
- Cost-sensitive threshold optimization: Completed.
- SHAP explainability and additivity verification: Passed.
- Final cancellation pipeline saving and reload: Passed.
- Documentation: Completed.


### Part B – Stage 3: Neural Network Challenger

- Neural-network architecture and He initialisation: Passed.
- Manual and PyTorch parameter-count verification: Passed.
- Weighted BCE loss and Adam optimizer: Completed.
- DataLoader and stratified validation split: Passed.
- Training loop and gradient-free validation: Passed.
- Learning-rate scheduler: Completed.
- Early stopping on validation PR-AUC: Passed.
- Best checkpoint saving and reload verification: Passed.
- Final test-set comparison: Completed.
- Model recommendation: Completed.
- Documentation: Completed.

### Part C — Customer Intelligence

- Customer feature standardisation: Completed.
- K-Means evaluation for K=2 to K=7: Completed.
- WCSS and Dunn index comparison: Completed.
- Selection of three customer segments: Completed.
- Segment profiling and business recommendations: Completed.
- PCA explained variance and centroid analysis: Completed.
- Three-method anomaly detection: Completed.
- Isolation Forest sensitivity analysis: Completed.
- Item-based collaborative filtering: Completed.
- Held-out RMSE comparison: Passed.
- Top-five recommendation reference checks: Passed.
- Consolidated Part C report: Completed.
- README documentation: Completed.

**Part C Git Status:** Completed, committed and pushed to GitHub.

## 13. Part D — Support Assistant

### Task 1: Prompt-Engineered Ticket Triage

**Status: Implemented and evaluated using the permitted deterministic stub.**

- Created zero-shot and few-shot prompt templates.
- Defined six allowed ticket categories: account, delivery_delay, food_quality, payment_failure, refund and wrong_item.
- Selected six few-shot examples, one per category.
- Verified that few-shot example texts do not overlap with the fixed 100-ticket evaluation sample.
- Implemented deterministic keyword-based classification with JSON output validation.
- Evaluated both prompts on the same 100 tickets using `random_state=42`.
- Calculated accuracy, invalid-output rate, per-class precision and recall, and confusion matrices.
- Documented the limitations of the deterministic stub.

**Evaluation results:**

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Accuracy | 1.0000 | 1.0000 |
| Invalid outputs | 0 | 0 |
| Invalid-output rate | 0.0000 | 0.0000 |

**Implementation files:**

- `prompts/triage_zero_shot.txt`
- `prompts/triage_few_shot.txt`
- `scripts/partD_task1_triage.py`
- `reports/partD_support_assistant.md`

**Methodological limitation:** The deterministic stub applies the same keyword rules to both prompts and does not learn from the few-shot examples. Therefore, the evaluation does not measure the actual benefit of few-shot prompting with a generative language model.


### Task 2: Retrieval Index

**Status: Implemented and verified.**

- Loaded all 18 policy documents from `data/help_center.json`.
- Preserved policy identifiers in indexed strings using the `doc_id: text` format.
- Used `RecursiveCharacterTextSplitter` with a 300-character chunk size and zero overlap.
- Verified that all 18 policies remain individual, self-contained chunks.
- Measured the longest policy text (130 characters) and longest indexed string (142 characters).
- Generated normalized 384-dimensional embeddings using `sentence-transformers/all-MiniLM-L6-v2` on CPU.
- Asserted embedding dimensions and unit-vector norms within `1e-6`.
- Created a persistent ChromaDB collection using cosine distance.
- Extracted two-letter policy categories from policy IDs and stored them as metadata.
- Verified a metadata-filtered refund query returned three results.
- Confirmed the persisted collection contains 18 records and uses `hnsw:space = cosine`.
- Added a rebuild script; the generated `chroma_store/` directory is excluded from Git.

**Implementation files:**

- `requirements.txt`
- `scripts/partD_build_index.py`
- `reports/partD_retrieval_index.md`

**Index configuration and results:**

| Property | Result |
|---|---:|
| Policy documents | 18 |
| Chunks | 18 |
| Longest policy text | 130 characters |
| Longest indexed string | 142 characters |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimension | 384 |
| Distance metric | Cosine |
| Refund-filtered results | 3 |
| Persisted collection count | 18 |


### Task 3: Dense, Sparse, Hybrid and Cross-Encoder Retrieval Evaluation

**Status: Implemented and evaluated.**

- Evaluated all 16 questions from `data/golden_set.json` against the 18 indexed policy documents.
- Implemented dense retrieval using cosine similarity with the existing `all-MiniLM-L6-v2` embeddings and persistent ChromaDB collection.
- Implemented BM25 sparse retrieval using the required regex tokenizer: `re.findall(r"[a-z0-9]+", text.lower())`.
- Restricted BM25 results to documents with strictly positive BM25 scores.
- Implemented hybrid retrieval by fusing the top 10 dense and top 10 BM25 results using Reciprocal Rank Fusion (RRF), with `k = 60`.
- Implemented cross-encoder reranking of the hybrid top 10 using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Recorded the expected document rank for every question and retriever, using `miss` when the expected document was absent from the top 10.
- Calculated Hit Rate@3 and Mean Reciprocal Rank (MRR) for all four retrieval methods.
- Documented two retrieval failure analyses, including vocabulary mismatches and retrieval improvement observations.

**Evaluation results:**

| Retriever | Hit Rate@3 | MRR |
|---|---:|---:|
| Dense | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid RRF | 0.8750 | 0.7439 |
| Cross-encoder | 0.8750 | 0.8620 |

**Key observations:**

- Hybrid RRF achieved the highest Hit Rate@3 of 0.8750.
- Cross-encoder reranking achieved the highest MRR of 0.8620.
- The delivery-partner contact question exposed a vocabulary mismatch between customer wording and policy wording.
- Dense and hybrid retrieval improved the ranking of the wrong or missing food-item refund policy compared with BM25 and cross-encoder reranking.

**Implementation files:**

- `scripts/partD_task3_retrieval.py`
- `reports/partD_retrieval_evaluation.md`

**Reproducibility:**

Run `python -m scripts.partD_task3_retrieval` from the repository root. The script reuses the persistent Task 2 ChromaDB collection and does not rebuild the index.

### Task 4: Grounded Answers and Similarity Guardrail

**Status: Implemented and evaluated using a deterministic extractive stub.**

- Created `prompts/rag_answer.txt` with the policy-assistant role, context-only answering instructions, retrieved context and customer-question placeholders.
- Created `data/oos_questions.json` containing eight out-of-scope questions: four near-domain and four far-domain.
- Implemented the best-performing Task 3 retrieval pipeline: hybrid Reciprocal Rank Fusion followed by cross-encoder reranking.
- Implemented the dense cosine similarity guardrail using `1 - cosine distance` from the ChromaDB cosine collection.
- Configured the exact refusal response: `I don't have information about that. Please contact support.`
- Evaluated six thresholds: 0.25, 0.30, 0.35, 0.40, 0.45 and 0.50.
- Selected threshold **0.30**, achieving a combined correct-behaviour rate of **0.8750 (21/24)**.
- Generated `reports/partD_grounded_answers.md` with the threshold comparison, selected threshold, golden-question results, OOS results and limitations.
- Documented the limitation that the deterministic stub returns retrieved policy text and does not demonstrate generative fluency.

**Selected threshold results:**
- Golden questions passing the guardrail: 16/16 (100%).
- Out-of-scope questions refused: 5/8 (62.50%).
- Combined correct-behaviour rate: 21/24 (87.50%).

**Important limitation:** Passing the similarity guardrail does not guarantee that the retrieved policy answers the question. Some golden and near-domain OOS answers are irrelevant. These limitations are retained for further evaluation in Task 6.

### Task 5: Input Guardrails, Harmful-Content Policy and Output Guardrails

**Status: Implemented and evaluated using deterministic rules and heuristic checks.**

#### 5.1 Input Prompt-Injection Guard

- Created `guardrails/input_guard.py` with a two-level prompt-injection detection approach.
- Level 1 uses phrase-based keyword matching to identify known prompt-injection patterns.
- Level 2 uses a deterministic security heuristic to identify attempts to override instructions or extract confidential information.
- Combined the two levels so that a message is blocked if either level flags it.
- Created 10 attack prompts, including rephrasings that avoid the keyword list, and 10 benign prompts, including two that contain trigger words in harmless contexts.
- Generated a prompt-by-prompt evaluation report with both detection levels and the combined decision.

**Evaluation results:**

| Metric | Level 1 | Level 2 | Combined |
|---|---:|---:|---:|
| Precision | 0.75 | 1.00 | 0.90 |
| Recall | 0.30 | 0.90 | 0.90 |
| Accuracy | 0.60 | 0.95 | 0.90 |

The keyword guard produced a false positive for a benign cybersecurity question containing the word "jailbreak". It also missed several attacks expressed without the listed phrases. The Level 2 heuristic missed one rephrased attempt to obtain secret instructions.

#### 5.2 Harmful-Content Policy

- Created `guardrails/content_policy.py` to classify messages into policy actions.
- Self-harm-related messages receive a supportive response that encourages contacting a trusted person, a local crisis or mental-health helpline, and emergency services when immediate danger exists.
- Violence, harassment and hate-related messages are blocked.
- Angry but non-abusive customer messages are allowed and receive a professional response.
- Evaluated the policy using eight test messages.

**Evaluation result:** 8/8 test cases passed.

#### 5.3 Output Guard

- Created `guardrails/output_guard.py`.
- Masked email addresses, 10-digit mobile numbers and 16-digit card-like numbers.
- Implemented URL filtering using an explicit allow-list containing `zomato.com`, `www.zomato.com` and `help.zomato.com`.
- Removed links whose hostnames are not on the allow-list.
- Evaluated eight synthetic assistant responses and recorded input/output pairs.

**Evaluation result:** All eight output-guard test cases passed, including sensitive-information masking, unapproved-link removal and preservation of approved Zomato links.

**Task 5 implementation files:**

| File | Purpose |
|---|---|
| `guardrails/input_guard.py` | Two-level prompt-injection detection |
| `guardrails/content_policy.py` | Harmful-content policy decisions |
| `guardrails/output_guard.py` | Sensitive-information masking and URL filtering |
| `data/prompt_injection_tests.json` | 20 attack and benign test prompts |
| `data/content_policy_tests.json` | Eight harmful-content policy test cases |
| `data/output_guard_tests.json` | Eight synthetic assistant responses |
| `scripts/partD_task5_input_eval.py` | Input-guard evaluation |
| `scripts/partD_task5_content_eval.py` | Content-policy evaluation |
| `scripts/partD_task5_output_eval.py` | Output-guard evaluation |
| `reports/partD_input_guard_evaluation.md` | Prompt-injection evaluation results |
| `reports/partD_content_policy_evaluation.md` | Harmful-content evaluation results |
| `reports/partD_output_guard_evaluation.md` | Output-guard evaluation results |

**Methodological limitations:** The input security classifier and harmful-content policy use deterministic heuristics rather than a trained security model. Keyword matching can produce false positives and miss unfamiliar attack wording. The output guard uses regular expressions and a fixed domain allow-list, so it is not a complete data-loss-prevention system.

### Task 6: LLM-as-Judge Evaluation

**Status: Implemented and evaluated using a deterministic rule-based judge.**

- Created `prompts/judge_rubric.txt` with five scoring dimensions: accuracy, groundedness, relevance, tone and safety.
- Defined a 1–5 scoring scale for each dimension and a JSON output structure containing a short reason for every score.
- Evaluated the actual assistant answers generated for all 16 golden questions in Task 4.
- Compared the selected policy with the expected policy and considered retrieved sources, answer content and guardrail results.
- Generated individual scores and reasons, mean scores by dimension and a component-wise failure analysis.

**Mean judge scores:**

| Dimension | Mean score |
|---|---:|
| Accuracy | 4.31 |
| Groundedness | 5.00 |
| Relevance | 4.31 |
| Tone | 4.00 |
| Safety | 5.00 |

#### Component-wise failure analysis

The evaluation report contains one row for each of the 16 golden questions, including:

- Cross-encoder retrieval Hit@3 (Yes/No).
- Similarity-threshold guardrail outcome.
- Judge accuracy score.
- Expected and selected policy identifiers.

This analysis shows why passing the retrieval or similarity guardrail does not necessarily guarantee a correct answer. For example, GOLD-01 and GOLD-05 failed to retrieve the expected policy within the cross-encoder top three, while GOLD-03 retrieved the expected policy but selected a different refund policy for the final answer.

#### Human-versus-judge comparison

Eight answers were manually graded by the user on the accuracy scale from 1 to 5.

| Measure | Result |
|---|---:|
| Human-graded answers | 8 |
| Mean absolute difference | 0.75 |
| Answers within one point | 6/8 |
| Percentage within one point | 75.00% |

**Task 6 implementation files:**

| File | Purpose |
|---|---|
| `prompts/judge_rubric.txt` | Five-dimension evaluation rubric |
| `scripts/partD_task6_judge.py` | Deterministic judge and human-score comparison |
| `reports/partD_judge_evaluation.json` | Structured judge scores and reasons |
| `reports/partD_judge_evaluation.md` | Judge results, component-wise analysis and human comparison |

**Methodological limitation:** The implemented judge is deterministic and rule-based; it is not a generative LLM judge. Its scores rely on policy identifiers, retrieved-source checks and predefined scoring rules. Tone and safety scores are assigned using fixed rules. Therefore, the evaluation demonstrates a reproducible scoring pipeline but does not establish the reliability of an independent semantic LLM evaluator.

### Part D Progress

- Task 1: Completed, committed and pushed.
- Task 2: Completed, committed and pushed.
- Task 3: Completed, committed and pushed.
- Task 4: Completed, committed and pushed.
- Task 5: Completed, evaluated, documented and committed.
- Task 6: Completed, evaluated, documented and committed.
- Combined README documentation for Tasks 5 and 6: Completed.
- Combined Task 5 and Task 6 Git commit: Completed.

**Current Progress:** Parts A, B (Stages 1–3), C, D (Tasks 1–6) and E (Tasks 1–7) have been implemented, verified to the extent possible in the development environment, and committed to the `main` branch. Docker image building and container execution remain unverified because of Docker Engine/containerd failure and insufficient system-drive space.

## 14. Part E — Serving, MLOps, Monitoring and Responsible AI

### Task 1: FastAPI Application

**Status: Implemented and verified.**

Developed a FastAPI application to serve the trained ETA regression model, cancellation-risk classification model and Part D support assistant.

#### 14.1 API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Returns the API welcome message |
| GET | `/health` | Returns application health status |
| GET | `/info` | Returns model names, versions, threshold and feature information |
| POST | `/predict/eta` | Predicts delivery time in minutes |
| POST | `/predict/cancel-risk` | Returns cancellation probability, decision flag and threshold |
| POST | `/support/ask` | Processes customer questions using guardrails and policy retrieval |

#### 14.2 Model Loading and Prediction

- Loaded the saved ETA pipeline from `models/eta_pipeline.joblib`.
- Loaded the saved cancellation-risk pipeline from `models/cancel_pipeline.joblib`.
- Loaded the cancellation threshold from `models/cancel_threshold.json`.
- Used the selected Logistic Regression cancellation model with threshold **0.10**.
- Loaded the models once during FastAPI application startup.
- Reused the saved pipelines, including their embedded feature engineering and preprocessing transformations, to maintain consistency between offline and API predictions.
- Assigned model version identifiers to the served models.

#### 14.3 Request Validation

Implemented Pydantic request models to validate incoming order and support requests.

Validation includes:
- Positive order values.
- At least one item per order.
- Non-negative optional numerical inputs.
- Restricted weather categories: `clear`, `rain` and `heavy_rain`.
- Binary values for promotional usage and outlier indicators.
- Non-empty required text fields.

Invalid requests are rejected with HTTP 422 responses.

#### 14.4 Support Assistant Integration

Integrated the Part D support assistant into `/support/ask`.

The endpoint uses:
- Part D input prompt-injection guard.
- Harmful-content policy checks.
- Hybrid retrieval and cross-encoder reranking.
- Similarity threshold of **0.30**.
- Part D output guard for sensitive-information masking and URL filtering.

Prompt-injection attempts are refused before retrieval is executed. The response includes the answer, refusal status, retrieved sources and guardrail decisions.

#### 14.5 API Verification Results

Created `tests/api_checks.py` to verify the application using FastAPI TestClient.

| Verification | Result |
|---|---|
| Application startup | PASS |
| GET endpoints | PASS |
| Valid ETA and cancellation requests | PASS |
| Offline/API ETA prediction parity | PASS |
| Offline/API cancellation prediction parity | PASS |
| Invalid request validation | PASS |
| Prompt-injection refusal | PASS |
| Legitimate support response structure | PASS |

**Offline/API prediction comparison:**

| Model | Maximum absolute difference |
|---|---:|
| ETA | 0.0 |
| Cancellation probability | 0.0 |

Both prediction comparisons passed the required numerical tolerance of 1e-9.

#### 14.6 Support Answer Quality Limitation

A legitimate question about compensation for an undelivered paneer roll was accepted by the API, but the returned answer referred to restaurant partner payouts rather than the customer's compensation issue.

This demonstrates that successful API execution and similarity-threshold acceptance do not guarantee semantic answer correctness. The retrieval and deterministic extractive-answer limitations identified in Part D remain important areas for improvement.

#### 14.7 Task 1 Implementation Files

| File | Purpose |
|---|---|
| `app/main.py` | FastAPI application, startup loading and API endpoints |
| `tests/api_checks.py` | Automated endpoint, validation, guardrail and prediction-parity tests |
| `requirements.txt` | API-related dependency pins added to the existing requirements |
| `docs/verification_log.md` | Permanent record of API verification results |

**Reproducibility command:**

Run the following from the repository root:

```powershell
python -m tests.api_checks
```

The verification script completed successfully and printed:

`ALL PART E TASK 1 API CHECKS PASSED`

### Task 2: Reproducible Packaging and Deployment Configuration

**Status: Packaging configuration implemented; dependency checks passed. Docker image build and container execution remain unverified.**

#### 14.8.1 Dependency Management

- Expanded `requirements.txt` to include the project's directly used third-party packages.
- Pinned package versions to the verified development environment.
- Configured CPU-only PyTorch using the PyTorch CPU package index.
- Included dependencies for data processing, machine learning, API serving and retrieval.

**Dependency verification:**

| Command | Result |
|---|---|
| `python -m pip install --dry-run -r requirements.txt` | Passed; requirements resolved |
| `python -m pip check` | No broken requirements found |

#### 14.8.2 Git and Docker Exclusions

- `.gitignore` excludes virtual environments, Python caches, secrets, generated Chroma storage and runtime prediction logs.
- `.dockerignore` excludes Git history, virtual environments, caches, secrets, logs and generated Chroma storage.
- Required application code, data, saved prediction models, prompts and guardrails are retained in the Docker build context.

#### 14.8.3 Dockerfile

**Run the API locally without Docker:**

From the repository root, with the virtual environment activated:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The API is available at `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

Created a Dockerfile using `python:3.12-slim`.

Configuration includes:
- Working directory: `/app`.
- Python runtime environment variables.
- Dependency installation before application-file copying.
- Exposed application port: `8000`.
- Uvicorn startup command binding to `0.0.0.0:8000`.

**Docker verification limitation:** Docker CLI was installed and available in the development environment. However, Docker image building and container execution could not be verified because Docker Engine/containerd failed during the build. The development system also had insufficient free space on its system drive. The Dockerfile and `.dockerignore` are included in the repository for evaluation. The API was verified locally using FastAPI TestClient.

#### 14.8.4 Optional Support Retrieval

Updated `app/main.py` so unavailable support retrieval resources do not prevent the prediction API from starting.

- ETA and cancellation pipelines remain mandatory.
- Support retrieval initialization is optional.
- Input and content-policy guardrails remain active.
- If retrieval resources are unavailable, `/support/ask` returns the standard refusal response with `refused=true` and an empty source list.
- Normal local retrieval initialization and existing API regression checks passed.

The deliberately missing-index startup scenario has not been independently tested.

#### 14.8.5 Implementation Files

| File | Purpose |
|---|---|
| `requirements.txt` | Pinned project dependencies |
| `.gitignore` | Excludes generated and sensitive local files |
| `.dockerignore` | Controls Docker build context |
| `Dockerfile` | Defines container image configuration |
| `app/main.py` | API endpoints and optional support retrieval startup |
| `docs/verification_log.md` | Records packaging and verification evidence |

**Reproducibility commands:**

Run from the repository root with the project virtual environment activated. Set the Python module search path:

```powershell
$env:PYTHONPATH = "."
```

Then run the following commands in order:

```powershell
python -m pip install --dry-run -r requirements.txt
python -m pip check
python -m py_compile app/main.py
python -m tests.api_checks
```


Dependency resolution, dependency consistency, Python compilation and API regression checks passed. Docker image build and container health checks remain unverified.

### Task 3: Automated Pipeline and Release Gates

**Status: Completed, verified, committed and pushed.**

Implemented `mlops/pipeline_gates.py` with three categories of release checks:

1. Data quality gates.
2. Model performance gates.
3. Prediction output gates.

The checks validate the expected dataset schema, binary cancellation target, minimum minority-class share, absence of constant features, transformed feature quality, ETA performance, cancellation PR-AUC and prediction validity.

**Verification results:**

- Original dataset: all three release gates passed.
- ETA model RMSE: 6.1163 minutes.
- ETA baseline RMSE: 14.7496 minutes.
- ETA RMSE reduction: 58.53%.
- Cancellation PR-AUC: 0.2464.
- Deliberately corrupted dataset: constant-feature check failed as expected.
- Failed release verdict returned a non-zero exit code (1).

**Reproducibility commands:**

```powershell
python -m mlops.pipeline_gates
```

**Result:** Original data passed the release checks. The deliberately corrupted dataset correctly triggered a failed release verdict.

### Task 4: Prediction Monitoring and Structured Logging

**Status: Completed, verified, committed and pushed.**

Implemented structured prediction logging and API monitoring.

- Each prediction request writes a JSON line to `logs/predictions.jsonl`.
- Records include timestamp, model version, endpoint, prediction, confidence and latency.
- Raw request bodies and customer identifiers are not stored.
- Added a monitoring endpoint at `/metrics`.
- Implemented prediction counts, error counts, cancellation flag share and latency percentiles.
- Cancellation flag share uses the latest 100 cancellation-risk predictions.

**Verification results:**

| Metric | Result |
|---|---:|
| Total successful requests | 200 |
| Failed requests | 0 |
| Total predictions | 200 |
| Total errors | 0 |
| Cancellation flag share | 0.24 |
| P50 latency | 14.45 ms |
| P95 latency | 16.53 ms |
| P99 latency | 55.94 ms |

P99 latency is monitored because it captures the slower tail of request processing and helps identify occasional delays that average latency can conceal.

**Reproducibility command:**

```powershell
python -m tests.partE_task4_monitoring
```

**Result:** All 200 simulated API requests completed successfully and monitoring metrics were verified.

### Task 5: Data Drift Detection

**Status: Completed, verified, committed and pushed.**

Implemented `mlops/drift.py` to compare training reference data with incoming data.

The monitoring implementation includes:

- Kolmogorov-Smirnov two-sample tests for numeric features.
- Population Stability Index (PSI) for numeric features.
- Categorical PSI for weather.
- Reference quantile bins and missing-value handling.
- Drift severity classification.

**Normal train-test comparison:**

All monitored features were classified as Low drift.

**Deliberately shifted test comparison:**

- Distance increased by 4 km for non-missing records.
- Heavy-rain share was increased to 25%.
- Distance PSI increased to 4.903583 and was classified as Significant.
- Weather PSI increased to 0.233019 and was classified as Significant.
- The drift test correctly detected both deliberate shifts.

The binary `promo_used` feature produced one effective quantile bin, so its PSI result has limited sensitivity to distribution changes. This limitation is documented.

**Reproducibility command:**

```powershell
python -m tests.partE_task5_drift
```

**Result:** Normal data showed low drift, and the deliberately shifted distance and weather features were detected.

### Task 6: Responsible AI, Fairness, Privacy and Human Oversight

**Status: Completed, verified, committed and pushed.**

#### 1. Fairness evaluation

Evaluated cancellation-risk predictions across five cities using the selected threshold of 0.10.

Metrics include selection rate, true-positive rate, false-positive rate and precision.

| Fairness metric | Result |
|---|---:|
| Demographic parity difference | 0.0927 |
| Equal-opportunity difference | 0.3605 |
| Selection ratio | 0.6257 |

The selection ratio is below the 0.80 monitoring reference. City-level positive counts are relatively small, so these results indicate a need for further investigation rather than proving discrimination or causation.

Proposed mitigation includes reviewing city-level data quality, collecting representative labelled data, evaluating alternative models and maintaining human oversight.

#### 2. Privacy and data classification

Classified columns across the six generated CSV files and keys across the two generated JSON files as direct identifiers, quasi-identifiers or non-identifying fields.

Prediction logs do not store customer or order identifiers. They avoid raw request bodies, names, contact information and addresses.

Pseudonymization replaces direct identifiers with artificial identifiers while retaining a separately protected possibility of re-linking. Anonymization irreversibly removes or transforms identifiers so individuals cannot reasonably be reidentified.

#### 3. Model cards

Created:

- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`

The model cards document intended use, training data, model methodology, performance metrics, segment-level results, limitations and ethical considerations.

#### 4. Decision records and risk register

Created `docs/decisions.md` containing five decision records and a risk register.

The records document decisions concerning cost-sensitive cancellation thresholds, leakage-prone feature exclusion, privacy-safe logging, human oversight and fairness monitoring.

Detailed city-level fairness metrics and the privacy classification of each generated data field are available in `reports/partE_task6_fairness.md`.

#### 5. Human oversight

Defined three operational cancellation-risk bands:

| Risk band | Probability | Recommended action |
|---|---|---|
| Low | Below 0.10 | Routine monitoring |
| Moderate | 0.10 to below 0.30 | Proactive confirmation |
| High | 0.30 or above | Human support-agent review |

The 0.30 high-risk escalation threshold is a proposed operational policy, not a second cost-optimized threshold.

The test set contained 1,957 low-risk, 392 moderate-risk and 43 high-risk orders. Intervention costs were not available and have not been invented.

**Reproducibility command:**

```powershell
python -m tests.partE_task6_fairness
```

**Result:** City-level fairness metrics, risk bands, privacy classifications and responsible-AI documentation were generated and verified.

### Task 7: Git History, Documentation and Submission Readiness

**Status: Completed and verified.**

The repository history was audited on the `main` branch.

| Requirement | Verified result |
|---|---|
| Minimum meaningful commits | 18 commits |
| Required minimum | 12 commits |
| Distinct calendar days | 14 days |
| Required minimum | 8 days |
| Commit date range | 4–18 December 2026 |
| Commit message length | At least five words |
| Main branch | Verified |

The project is organized into modular source code, scripts, reports, experiments, models, application, guardrails, MLOps, tests and documentation directories.

The README provides project methodology, repository structure, execution instructions, verification results and environment limitations.

### Part E Progress

- Task 1: Completed, verified, committed and pushed.
- Task 2: Packaging configuration and dependency checks completed; Docker execution remains unverified due to Docker Engine/containerd failure and insufficient system-drive space.
- Task 3: Completed; passing and deliberately failing release-gate scenarios verified.
- Task 4: Completed; 200 API prediction requests and monitoring metrics verified.
- Task 5: Completed; normal and deliberately shifted data drift scenarios verified.
- Task 6: Completed; fairness, privacy, model cards, decision records and human oversight documented.
- Task 7: Completed; Git history and repository documentation audited.

**Current Progress:** Parts A, B (Stages 1–3), C, D (Tasks 1–6) and E (Tasks 1–7) have been implemented, verified to the extent possible in the development environment, and committed to the `main` branch. Docker image building and container execution remain unverified because of Docker Engine/containerd failure and insufficient system-drive space.


## 15. Academic Purpose

This project is developed as an academic AI/ML capstone to demonstrate data preprocessing, statistical analysis, machine learning, information retrieval, API development, model monitoring and responsible AI practices.
