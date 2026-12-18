
# Responsible AI — Decision Records and Risk Register

## 1. Decision Records

### DR-001: Cost-Sensitive Cancellation Threshold

**Context**

Cancellation is a minority-class prediction problem. The default probability threshold of 0.50 identifies very few cancelled orders. The business assigns a cost of ₹120 to a missed cancellation (false negative) and ₹15 to an unnecessary cancellation alert (false positive).

**Decision**

Select Logistic Regression using the highest mean five-fold cross-validation PR-AUC of 0.2058. Select a probability threshold of 0.10 using five-fold out-of-fold training probabilities and the specified business cost function.

**Evidence**

- Selected threshold: 0.10.
- Minimum out-of-fold cost: ₹6,189.38 per 1,000 orders.
- Test cost at threshold 0.10: ₹5,976.17 per 1,000 orders.
- Test cost at threshold 0.50: ₹7,550.17 per 1,000 orders.

**Consequences**

The lower threshold identifies more cancellation risks and improves recall, but increases false-positive alerts. The threshold must be monitored as business conditions and cancellation patterns change.

---

### DR-002: Exclusion of Leakage-Prone Features

**Context**

Some order fields are recorded after the initial prediction point or are not reliably available when an order is placed.

**Decision**

Exclude the following columns from cancellation prediction:

- `order_id`
- `customer_id`
- `cancelled` as an input feature
- `refund_issued`
- `delivery_time_min`
- `prep_time_min`
- `rider_load`
- `is_value_outlier`

Use only features intended to be available at the initial order-time prediction point.

**Evidence**

The Part B leakage audit showed that including post-outcome fields such as `refund_issued` and `delivery_time_min` produced an unrealistically high test ROC-AUC of 0.997783.

**Consequences**

The model is more representative of the intended order-time prediction scenario. Some potentially useful information is deliberately excluded to prevent leakage and unrealistic performance estimates.

---

### DR-003: Privacy-Safe Prediction Logging

**Context**

Prediction monitoring requires request-level operational metrics, including model version, endpoint, prediction, confidence and latency. Customer and order identifiers are not required for these metrics.

**Decision**

Do not include customer IDs, order IDs, names, phone numbers, addresses or raw request bodies in prediction logs.

Record only operational prediction information.

**Evidence**

`mlops/monitoring.py` records:

- Timestamp
- Model version
- Endpoint
- Prediction
- Confidence
- Latency in milliseconds

The monitoring implementation does not add customer or order identifiers to the JSONL record.

**Consequences**

The monitoring system can measure prediction activity without unnecessary linkage to individual customers or orders. Access control and log-retention policies are still required.

---

### DR-004: Human Oversight for Cancellation Interventions

**Context**

The fairness audit identified differences in city-level selection rates and true-positive rates. The selection ratio was 0.6257, below the 0.80 screening threshold.

**Decision**

Use risk scores to support prioritization, not automatic cancellation or denial of customer support. Adopt the following proposed operational bands:

- Below 0.10: routine monitoring.
- 0.10 to below 0.30: proactive confirmation.
- 0.30 or above: human support-agent review.

The 0.30 boundary is an operational proposal, not a cost-optimized threshold.

**Evidence**

The held-out test dataset contained:

- 1,957 low-risk orders.
- 392 moderate-risk orders.
- 43 high-risk orders.

The high-risk group had an observed cancellation rate of 46.51%.

**Consequences**

Human resources can be prioritized toward higher-risk orders while retaining human authority over consequential interventions. The proposed bands require further operational validation.

---

### DR-005: Fairness Monitoring and Mitigation

**Context**

The city-level fairness audit produced a demographic parity difference of 0.0927, an equal-opportunity difference of 0.3605 and a selection ratio of 0.6257.

**Decision**

Monitor city-level selection rate, TPR, FPR and precision. Investigate data quality, feature distributions and error patterns before considering changes to the model or decision policy.

Do not change city-specific thresholds solely to force fairness metrics to match.

**Evidence**

The audit used the held-out test dataset and the selected Logistic Regression model at threshold 0.10. City-level positive-case support ranged from 25 to 41 actual cancellations.

**Consequences**

The approach supports evidence-based fairness investigation while recognizing that small positive-case counts create uncertainty. Additional representative data and separate validation are needed before strong conclusions or policy changes.

---

## 2. Risk Register

| Risk ID | Risk | Likelihood | Impact | Mitigation | Monitoring |
|---|---|---|---|---|---|
| R-01 | Cancellation prediction errors | High | High | Cost-sensitive threshold and human oversight | Precision, recall, FP and FN |
| R-02 | City-level fairness differences | Medium | High | Investigate data quality and segment performance; validate mitigation | Selection rate, TPR, FPR and selection ratio |
| R-03 | Small positive-case samples by city | High | Medium | Collect additional representative labelled data | Actual cancellation support per city |
| R-04 | Data or concept drift | Medium | High | Run periodic drift checks and investigate significant changes | KS statistic and PSI |
| R-05 | Exposure of identifiers in logs | Low | High | Avoid direct identifiers and raw request bodies; restrict log access | Review JSONL schema and access |
| R-06 | Inaccurate ETA for missing-distance orders | Medium | High | Communicate uncertainty and monitor missing-distance performance | Missing-distance rate and RMSE |
| R-07 | Over-reliance on automated predictions | Medium | High | Retain human authority for consequential interventions | Review intervention policy |
| R-08 | Untrusted model artefact loading | Low | High | Load only trusted, verified Joblib artefacts | Artefact provenance and checksum |

## 3. Review Policy

Responsible-AI decisions and risks should be reviewed when:

- The model or decision threshold changes.
- Input data distributions show significant drift.
- City-level fairness metrics deteriorate.
- Prediction performance deteriorates.
- New data fields or external data sources are introduced.
- Monitoring or logging behaviour changes.

The decision records document the rationale and trade-offs of the current project implementation. They do not establish that the model is certified for production deployment.
