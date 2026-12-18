# Part E Task 6 — Cancellation Model Fairness Audit

- Model: Logistic Regression
- Decision threshold: 0.10
- Evaluation data: held-out test set (`data/test.csv`)
- Total test orders: 2392
- Actual cancellations: 157
- Predicted cancellations: 435

## Metrics by city

| city      |   orders |   actual_cancellations |   predicted_cancellations |   TP |   FP |   TN |   FN |   selection_rate |    TPR |    FPR |   precision |
|:----------|---------:|-----------------------:|--------------------------:|-----:|-----:|-----:|-----:|-----------------:|-------:|-------:|------------:|
| Bengaluru |      518 |                     33 |                        89 |   12 |   77 |  408 |   21 |           0.1718 | 0.3636 | 0.1588 |      0.1348 |
| Delhi     |      450 |                     25 |                        70 |   15 |   55 |  370 |   10 |           0.1556 | 0.6000 | 0.1294 |      0.2143 |
| Hyderabad |      426 |                     29 |                        66 |   16 |   50 |  347 |   13 |           0.1549 | 0.5517 | 0.1259 |      0.2424 |
| Mumbai    |      525 |                     29 |                       130 |   21 |  109 |  387 |    8 |           0.2476 | 0.7241 | 0.2198 |      0.1615 |
| Pune      |      473 |                     41 |                        80 |   18 |   62 |  370 |   23 |           0.1691 | 0.4390 | 0.1435 |      0.2250 |

## Group fairness comparisons

- Demographic parity difference: 0.0927
- Equal-opportunity difference: 0.3605
- Selection ratio (minimum / maximum): 0.6257
- Selection ratio below 0.80: True

## Interpretation notes

- Selection rate is the share of orders predicted as cancellations.
- TPR is calculated among actual cancellations.
- FPR is calculated among orders that did not cancel.
- Precision is calculated among predicted cancellations.
- Demographic parity difference is the range of city selection rates.
- Equal-opportunity difference is the range of city TPR values.
- City-level metrics must be interpreted with their support counts.
- Small numbers of actual cancellations can make TPR estimates unstable.
- These are group-level comparisons, not proof of discrimination or causation.
- The 0.80 selection-ratio rule is a screening flag, not a definitive legal test.
### Fairness findings and proposed mitigation

The city-level fairness audit identified differences in cancellation-risk predictions at the selected threshold of 0.10. Mumbai had the highest selection rate (24.76%), while Delhi had the lowest (15.56%). The demographic parity difference was 0.0927, and the equal-opportunity difference was 0.3605. The selection ratio was 0.6257, below the 0.80 screening threshold.

The TPR estimates should be interpreted cautiously because the number of actual cancellations within each city is relatively small. For example, Delhi had only 25 actual cancellations. These results indicate a need for further investigation; they do not establish that city membership causes unfair outcomes or prove discrimination.

**Proposed mitigation:** Investigate city-level differences in data quality, cancellation patterns, feature distributions and model errors. Collect additional representative labelled data, evaluate alternative models and calibration approaches, and repeat the fairness audit on a separate validation dataset before deployment. Do not adjust city-specific decision thresholds solely to force fairness metrics to match, because this may introduce other fairness and operational trade-offs.

**Deployment safeguard:** Retain human oversight for consequential cancellation-related interventions and periodically monitor city-level selection rates, TPR, FPR and positive-case support.

## Human Oversight and Risk-Based Intervention

### Risk-band methodology

The selected cancellation-risk threshold of 0.10 was obtained through five-fold out-of-fold training probability optimization using the business cost function defined in Part B.

For responsible operational intervention, three probability bands are proposed:

- Low risk: probability below 0.10.
- Moderate risk: probability from 0.10 to below 0.30.
- High risk: probability of 0.30 or above.

The 0.30 boundary is a proposed operational escalation threshold, not a separately cost-optimized threshold.

### Test-set distribution and oversight actions

| Risk band | Probability range | Test orders | Orders per 1,000 | Actual cancellations | Cancellation rate | Proposed action |
|---|---|---:|---:|---:|---:|---|
| Low | Below 0.10 | 1,957 | 818.14 | 75 | 3.83% | No special action; routine monitoring |
| Moderate | 0.10 to below 0.30 | 392 | 163.88 | 62 | 15.82% | Proactive order confirmation |
| High | 0.30 or above | 43 | 17.98 | 20 | 46.51% | Human support-agent review |
| Total | All probabilities | 2,392 | 1,000.00 | 157 | 6.56% | — |

### Operational and cost implications

The high-risk group represents approximately 1.80% of test orders and has an observed cancellation rate of 46.51%. Prioritizing these orders for human review may concentrate support resources on orders with higher observed cancellation risk.

The moderate-risk group represents approximately 16.39% of test orders. Proactive confirmation provides a less intensive intervention than human-agent review.

The low-risk group represents approximately 81.81% of test orders and remains under routine monitoring.

Part B assigns a cost of ₹120 to a false negative and ₹15 to a false positive. These are model prediction-error costs. Actual confirmation and support-agent intervention costs were not measured and therefore are not estimated here.

The 0.10 boundary is cost-optimized using training-only out-of-fold probabilities. The 0.30 boundary is a proposed operational policy choice and requires validation using operational workload, intervention effectiveness and additional validation data.

Human agents should retain authority over consequential interventions. A model risk score must not automatically trigger order cancellation or denial of customer support.
## Privacy Audit and Data Classification

### Classification definitions

- **Direct identifier:** A field that directly identifies or links to a specific record, customer, restaurant or ticket.
- **Quasi-identifier:** A field that may identify a person or narrow down an individual when combined with other information.
- **Non-identifying:** An operational or descriptive field that does not directly identify a person on its own.

### Original generated CSV files

| File | Field | Classification |
|---|---|---|
| orders.csv | order_id | Direct identifier |
| orders.csv | customer_id | Direct identifier |
| orders.csv | restaurant_id | Direct identifier |
| orders.csv | order_ts | Quasi-identifier |
| orders.csv | city | Quasi-identifier |
| orders.csv | items | Non-identifying |
| orders.csv | order_value_inr | Quasi-identifier |
| orders.csv | distance_km | Quasi-identifier |
| orders.csv | prep_time_min | Non-identifying |
| orders.csv | rider_load | Non-identifying |
| orders.csv | weather | Non-identifying |
| orders.csv | payment_mode | Quasi-identifier |
| orders.csv | promo_used | Non-identifying |
| orders.csv | delivery_time_min | Non-identifying |
| orders.csv | cancelled | Non-identifying |
| orders.csv | refund_issued | Non-identifying |
| customers.csv | customer_id | Direct identifier |
| customers.csv | city | Quasi-identifier |
| customers.csv | monthly_orders | Quasi-identifier |
| customers.csv | avg_order_value_inr | Quasi-identifier |
| customers.csv | promo_share | Quasi-identifier |
| customers.csv | late_night_share | Quasi-identifier |
| restaurants.csv | restaurant_id | Direct identifier |
| restaurants.csv | cuisine | Non-identifying |
| restaurants.csv | rating | Non-identifying |
| restaurants.csv | avg_prep_min | Non-identifying |
| restaurants.csv | price_tier | Non-identifying |
| interactions.csv | user_id | Direct identifier |
| interactions.csv | restaurant_id | Direct identifier |
| interactions.csv | rating | Non-identifying |
| tickets.csv | ticket_id | Direct identifier |
| tickets.csv | text | Quasi-identifier / potentially identifying free text |
| tickets.csv | category | Non-identifying |
| anomaly_truth.csv | order_id | Direct identifier |

### Generated JSON files

| File | Key | Classification |
|---|---|---|
| help_center.json | doc_id | Direct record identifier |
| help_center.json | text | Non-identifying policy text, subject to content review |
| golden_set.json | question | Quasi-identifier / potentially identifying free text |
| golden_set.json | expected_doc_id | Direct record identifier |

These classifications apply to the generated synthetic datasets. Free-text content should be reviewed before production use because users may include personal information even when the dataset's current examples do not.

### Prediction-log privacy decision

Prediction logs use **no customer IDs, order IDs, names, phone numbers, addresses or raw request bodies**. The monitoring record contains operational information such as timestamp, model version, endpoint, prediction, confidence and latency.

This is preferable to pseudonymizing identifiers because the monitoring requirements can be met without linking prediction events back to individual customers or orders.

### Pseudonymization and anonymization

- **Pseudonymization:** Replaces direct identifiers with artificial identifiers while retaining the possibility of re-linking through separately protected information.
- **Anonymization:** Irreversibly removes or transforms identifying information so that individuals cannot reasonably be re-identified.

Removing direct identifiers does not automatically anonymize a dataset because combinations of quasi-identifiers and free-text content may still reveal identities.