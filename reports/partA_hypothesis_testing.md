# Part A – Hypothesis Testing

All tests use the imputed training dataset only.

## 1. Shapiro-Wilk normality tests

| Weather | W statistic | p-value | Normality decision |
|---|---:|---:|---|
| Clear | 0.965823 | 2.17467e-09 | Not normal |
| Rain | 0.982344 | 9.23174e-06 | Not normal |

## 2. Clear weather versus rain

- Selected test: Mann-Whitney U test
- Test statistic: 5216525.000000
- p-value: 3.26992e-65
- Decision: Reject H0

## 3. Delivery time across cities

- Selected test: Kruskal-Wallis test
- Test statistic: 2.993592
- p-value: 0.558898
- Decision: Fail to reject H0

## 4. Chi-square test: payment mode and cancellation

### Observed frequencies

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected frequencies

| payment_mode   |       0 |      1 |
|:---------------|--------:|-------:|
| card           | 1810.27 | 126.73 |
| cod            | 1701.86 | 119.14 |
| upi            | 4577.54 | 320.46 |
| wallet         |  852.33 |  59.67 |

- Chi-square statistic: 182.224912
- Degrees of freedom: 3
- p-value: 2.91723e-39
- Decision: Reject H0

Association does not establish causation.

## 5. 95% confidence interval for mean delivery time

- Sample size: 9568
- Mean: 53.9166 minutes
- Standard deviation: 14.5575
- Standard error: 0.1488
- 95% confidence interval: 53.6249 to 54.2083 minutes

Interpretation: We are 95% confident that the population mean delivery time lies within this interval, under the assumptions of the interval calculation.

## 6. Type I and Type II errors

- Type I error: Rejecting a true null hypothesis.
- Type II error: Failing to reject a false null hypothesis.

For the first test, these errors concern the comparison of delivery times under clear and rain weather.
