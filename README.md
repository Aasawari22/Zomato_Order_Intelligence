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
│   └── cleaning.py
│
├── scripts/
│   ├── inspect_data.py
│   ├── test_cleaning_step1.py
│   ├── partA_validate.py
│   ├── partA_split_outliers.py
│   ├── partA_imputation.py
│   ├── partA_merge_analysis.py
│   ├── partA_numpy_analysis.py
│   ├── partA_eda.py
│   └── partA_hypothesis_testing.py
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
│   └── chi_square_expected.csv
│
├── experiments/
├── models/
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

## 9. Reproducibility and Data Leakage Prevention

- The train-test split uses `random_state=42`.
- The split is stratified on the `cancelled` column.
- Outlier fences are calculated using training data only.
- Numeric medians and weather mode are calculated using training data only.
- The same training-derived imputation values are applied to testing data.
- EDA and hypothesis testing use training data only.
- The original split datasets are retained separately from the imputed datasets.

## 10. Project Status

### Part A – Data Foundation and Statistical Audit

- Synthetic data generation: Completed.
- Initial raw data inspection: Completed.
- Cleaning Steps 1–4: Executed.
- Data validation assertions: Passed.
- Stratified train-test split: Passed.
- Training-only outlier detection: Passed.
- Training-only imputation: Passed.
- Restaurant and customer merge: Passed.
- Pandas and NumPy comparison: Passed.
- Exploratory data analysis: Executed.
- Hypothesis testing: Executed.

**Part A implementation: All eight tasks have been executed. Final documentation and acceptance-criteria verification remain in progress.**

## 11. Academic Purpose

This project is developed as an academic AI/ML capstone to demonstrate data preprocessing, statistical analysis, machine learning, information retrieval, API development, model monitoring and responsible AI practices.
