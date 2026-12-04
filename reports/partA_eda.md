# Part A – Exploratory Data Analysis

All EDA calculations below use the imputed training dataset only.

## 1. Skewness before and after log transformation

| Variable          |   Skewness_before_log |   Skewness_after_log |
|:------------------|----------------------:|---------------------:|
| delivery_time_min |               0.71726 |           -0.0730065 |
| order_value_inr   |              10.5778  |            0.674052  |

## 2. Top three correlations with delivery time

| Variable      |   Correlation_with_delivery_time |
|:--------------|---------------------------------:|
| distance_km   |                         0.782005 |
| prep_time_min |                         0.370282 |
| rider_load    |                         0.19145  |

## 3. Data quality assessment

| Quality_dimension   | Defect                                                               |   Affected_rows | Cleaning_step                                    |
|:--------------------|:---------------------------------------------------------------------|----------------:|:-------------------------------------------------|
| Accuracy            | Rows with zero items or negative distance removed                |               40 | Cleaning Step 4 and validation                   |
| Completeness        | Rows with missing values in four specified columns before imputation |            1101 | Training-only median and weather-mode imputation |
| Consistency         | City values outside the five standard city names                     |               0 | Cleaning Step 2: Standardise strings             |
| Timeliness          | Invalid or out-of-range order timestamps                             |               0 | Cleaning Step 3: Parse timestamps and validation |