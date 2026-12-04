
import pandas as pd
import numpy as np

from scipy import stats

# ----------------------------------------
# 1. Load training data only
# ----------------------------------------

train = pd.read_csv("data/train_imputed.csv")

assert len(train) == 9568

print("Training rows:", len(train))

# Significance level
alpha = 0.05

# Random seed
np.random.seed(42)

# ----------------------------------------
# 2. Shapiro-Wilk normality tests
#    Random sample of 500 clear and 500 rain
# ----------------------------------------

clear_data = train.loc[
    train["weather"] == "clear",
    "delivery_time_min"
]

rain_data = train.loc[
    train["weather"] == "rain",
    "delivery_time_min"
]

clear_sample = clear_data.sample(
    n=500,
    random_state=42
)

rain_sample = rain_data.sample(
    n=500,
    random_state=42
)

clear_shapiro = stats.shapiro(clear_sample)
rain_shapiro = stats.shapiro(rain_sample)

print("\nSHAPIRO-WILK NORMALITY TEST")

print("\nClear weather:")
print("W statistic:", clear_shapiro.statistic)
print("p-value:", clear_shapiro.pvalue)

print("\nRain weather:")
print("W statistic:", rain_shapiro.statistic)
print("p-value:", rain_shapiro.pvalue)

clear_normal = clear_shapiro.pvalue > alpha
rain_normal = rain_shapiro.pvalue > alpha

print("\nNormality decisions:")
print("Clear sample approximately normal:", clear_normal)
print("Rain sample approximately normal:", rain_normal)

# ----------------------------------------
# 3. Independent comparison:
#    Clear weather vs rain weather
# ----------------------------------------

print("\nCLEAR VS RAIN HYPOTHESIS TEST")

print("H0: Delivery time distributions are equal.")
print("H1: Delivery time distributions differ.")

if clear_normal and rain_normal:

    comparison_test = stats.ttest_ind(
        clear_data,
        rain_data,
        equal_var=False
    )

    test_name = "Welch independent t-test"

else:

    comparison_test = stats.mannwhitneyu(
        clear_data,
        rain_data,
        alternative="two-sided"
    )

    test_name = "Mann-Whitney U test"

print("Selected test:", test_name)
print("Test statistic:", comparison_test.statistic)
print("p-value:", comparison_test.pvalue)

if comparison_test.pvalue < alpha:
    print("Decision: Reject H0.")
    print("Interpretation: A statistically significant difference exists.")
else:
    print("Decision: Fail to reject H0.")
    print("Interpretation: Insufficient evidence of a difference.")

# ----------------------------------------
# 4. One-way ANOVA or Kruskal-Wallis
#    across the five cities
# ----------------------------------------

print("\nCITY-WISE DELIVERY TIME TEST")

print("H0: Delivery time distributions are equal across cities.")
print("H1: At least one city differs.")

city_groups = []

for city in sorted(train["city"].unique()):

    city_data = train.loc[
        train["city"] == city,
        "delivery_time_min"
    ]

    city_groups.append(city_data)

# Test normality for a random sample of 500
# observations from each city
city_normality_results = []

for city in sorted(train["city"].unique()):

    city_data = train.loc[
        train["city"] == city,
        "delivery_time_min"
    ]

    city_sample = city_data.sample(
        n=500,
        random_state=42
    )

    shapiro_result = stats.shapiro(city_sample)

    city_normality_results.append(
        shapiro_result.pvalue > alpha
    )

    print(
        city,
        "Shapiro p-value:",
        shapiro_result.pvalue
    )

all_cities_normal = all(city_normality_results)

if all_cities_normal:

    city_test = stats.f_oneway(*city_groups)
    city_test_name = "One-way ANOVA"

else:

    city_test = stats.kruskal(*city_groups)
    city_test_name = "Kruskal-Wallis test"

print("\nSelected city test:", city_test_name)
print("Test statistic:", city_test.statistic)
print("p-value:", city_test.pvalue)

if city_test.pvalue < alpha:
    print("Decision: Reject H0.")
    print("Interpretation: At least one city differs.")
else:
    print("Decision: Fail to reject H0.")
    print("Interpretation: Insufficient evidence of a difference.")

# ----------------------------------------
# 5. Chi-square test:
#    Payment mode and cancellation
# ----------------------------------------

print("\nCHI-SQUARE TEST OF INDEPENDENCE")

print("H0: Payment mode and cancellation are independent.")
print("H1: Payment mode and cancellation are associated.")

observed_table = pd.crosstab(
    train["payment_mode"],
    train["cancelled"]
)

chi2_stat, chi2_p, degrees_freedom, expected_values = (
    stats.chi2_contingency(observed_table)
)

expected_table = pd.DataFrame(
    expected_values,
    index=observed_table.index,
    columns=observed_table.columns
)

print("\nOBSERVED FREQUENCIES:")
print(observed_table)

print("\nEXPECTED FREQUENCIES:")
print(expected_table.round(2))

print("\nChi-square statistic:", chi2_stat)
print("Degrees of freedom:", degrees_freedom)
print("p-value:", chi2_p)

if chi2_p < alpha:
    print("Decision: Reject H0.")
    print("Interpretation: Payment mode and cancellation are associated.")
else:
    print("Decision: Fail to reject H0.")
    print("Interpretation: Insufficient evidence of an association.")

print(
    "Caution: Association does not establish causation."
)

# ----------------------------------------
# 6. 95% confidence interval for mean
#    delivery time
# ----------------------------------------

print("\n95% CONFIDENCE INTERVAL")

delivery_times = train["delivery_time_min"]

sample_size = len(delivery_times)

mean_delivery_time = delivery_times.mean()

standard_deviation = delivery_times.std(ddof=1)

standard_error = (
    standard_deviation / np.sqrt(sample_size)
)

margin_of_error = 1.96 * standard_error

lower_ci = mean_delivery_time - margin_of_error
upper_ci = mean_delivery_time + margin_of_error

print("Sample size:", sample_size)
print("Mean delivery time:", mean_delivery_time)
print("Standard deviation:", standard_deviation)
print("Standard error:", standard_error)
print("Margin of error:", margin_of_error)

print(
    "95% confidence interval:",
    (lower_ci, upper_ci)
)

# ----------------------------------------
# 7. Type I and Type II errors
#    for the first hypothesis test
# ----------------------------------------

print("\nTYPE I AND TYPE II ERRORS")

print("First test: Clear weather vs rain weather")

print(
    "Type I Error: Rejecting the null hypothesis "
    "when it is actually true. This means concluding "
    "that clear and rain delivery times differ when "
    "there is no real difference."
)

print(
    "Type II Error: Failing to reject the null hypothesis "
    "when it is actually false. This means missing a real "
    "difference between clear and rain delivery times."
)

print(
    "Significance level (alpha):",
    alpha
)

# ----------------------------------------
# 8. Save hypothesis testing report
# ----------------------------------------

from pathlib import Path

Path("reports").mkdir(
    parents=True,
    exist_ok=True
)

report = f"""# Part A – Hypothesis Testing

All tests use the imputed training dataset only.

## 1. Shapiro-Wilk normality tests

| Weather | W statistic | p-value | Normality decision |
|---|---:|---:|---|
| Clear | {clear_shapiro.statistic:.6f} | {clear_shapiro.pvalue:.6g} | {"Approximately normal" if clear_normal else "Not normal"} |
| Rain | {rain_shapiro.statistic:.6f} | {rain_shapiro.pvalue:.6g} | {"Approximately normal" if rain_normal else "Not normal"} |

## 2. Clear weather versus rain

- Selected test: {test_name}
- Test statistic: {comparison_test.statistic:.6f}
- p-value: {comparison_test.pvalue:.6g}
- Decision: {"Reject H0" if comparison_test.pvalue < alpha else "Fail to reject H0"}

## 3. Delivery time across cities

- Selected test: {city_test_name}
- Test statistic: {city_test.statistic:.6f}
- p-value: {city_test.pvalue:.6g}
- Decision: {"Reject H0" if city_test.pvalue < alpha else "Fail to reject H0"}

## 4. Chi-square test: payment mode and cancellation

### Observed frequencies

{observed_table.to_markdown()}

### Expected frequencies

{expected_table.round(2).to_markdown()}

- Chi-square statistic: {chi2_stat:.6f}
- Degrees of freedom: {degrees_freedom}
- p-value: {chi2_p:.6g}
- Decision: {"Reject H0" if chi2_p < alpha else "Fail to reject H0"}

Association does not establish causation.

## 5. 95% confidence interval for mean delivery time

- Sample size: {sample_size}
- Mean: {mean_delivery_time:.4f} minutes
- Standard deviation: {standard_deviation:.4f}
- Standard error: {standard_error:.4f}
- 95% confidence interval: {lower_ci:.4f} to {upper_ci:.4f} minutes

Interpretation: We are 95% confident that the population mean delivery time lies within this interval, under the assumptions of the interval calculation.

## 6. Type I and Type II errors

- Type I error: Rejecting a true null hypothesis.
- Type II error: Failing to reject a false null hypothesis.

For the first test, these errors concern the comparison of delivery times under clear and rain weather.
"""

Path("reports/partA_hypothesis_testing.md").write_text(
    report,
    encoding="utf-8"
)

observed_table.to_csv(
    "reports/chi_square_observed.csv"
)

expected_table.to_csv(
    "reports/chi_square_expected.csv"
)

print("\nREPORTS SAVED")
print("reports/partA_hypothesis_testing.md")
print("reports/chi_square_observed.csv")
print("reports/chi_square_expected.csv")

print("\nPART A TASK 8 HYPOTHESIS TESTING COMPLETED")
