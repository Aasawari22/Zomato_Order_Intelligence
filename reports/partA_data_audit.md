# Part A – Data Audit

## Cleaning, outlier and imputation log

| Stage | Rows | Missing cells | Train outliers | Test outliers | Imputation status |
|---|---:|---:|---:|---:|---|
| Raw dataset | 12400 | 1245 | - | - | - |
| Cleaning Step 1: Remove exact duplicates | 12000 | 1200 | - | - | - |
| Cleaning Step 2: Standardise strings | 12000 | 1440 | - | - | - |
| Cleaning Step 3: Correct data types | 12000 | 1440 | - | - | - |
| Cleaning Step 4: Remove impossible values | 11960 | 1437 | - | - | - |
| Outlier detection | 9568 train / 2392 test | 1437 | 124 | 30 | - |
| Imputation | 9568 train / 2392 test | train: 0, test: 0 | - | - | Zero missing values; weather mode: clear |

## Imputation details

| Column | Training-derived imputation value |
|---|---:|
| distance_km | 3.56 |
| prep_time_min | 18.2 |
| rider_load | 2.0 |
| weather | clear (mode) |

Numeric medians and weather mode were calculated using training data only and then applied to both training and testing datasets.

All missing values were successfully imputed. No rows were removed during imputation.

