
# Model Card: Order Cancellation-Risk Prediction

## 1. Model Overview

| Property | Description |
|---|---|
| Model name | Zomato Order Intelligence — Cancellation-Risk Model |
| Model type | Logistic Regression |
| Target | `cancelled` |
| Positive class | 1 — Cancelled |
| Negative class | 0 — Not cancelled |
| Selected model | Logistic Regression |
| Mean cross-validation PR-AUC | 0.2058 |
| Decision threshold | 0.10 |
| Model artefact | `models/cancel_pipeline.joblib` |
| Threshold configuration | `models/cancel_threshold.json` |

## 2. Intended Use

### Appropriate uses

- Estimating cancellation risk at order time.
- Prioritizing proactive order confirmation.
- Identifying orders that may benefit from human support review.
- Supporting aggregate operational monitoring and planning.

### Inappropriate uses

- Automatically cancelling an order.
- Automatically denying a refund or customer support.
- Penalizing customers or delivery partners solely on the model score.
- Treating a risk probability as certainty that an order will be cancelled.
- Making consequential customer decisions without human review.

## 3. Training and Evaluation Data

| Property | Value |
|---|---:|
| Training observations | 9,568 |
| Test observations | 2,392 |
| Training cancellations | 626 |
| Test cancellations | 157 |
| Training cancellation rate | 6.5426% |
| Test cancellation rate | 6.5635% |

The test dataset was not used during model fitting, model selection or threshold optimization.

The final pipeline was fitted using all 9,568 training observations.

## 4. Model Selection and Threshold

Logistic Regression was selected using stratified five-fold cross-validation.

| Property | Result |
|---|---:|
| Mean cross-validation PR-AUC | 0.2058 |
| PR-AUC standard deviation | 0.0229 |
| Selected threshold | 0.10 |
| Threshold selection method | Five-fold out-of-fold training probabilities |
| False-negative cost | ₹120 |
| False-positive cost | ₹15 |
| Minimum OOF cost per 1,000 orders | ₹6,189.38 |

The selected threshold was obtained using training-only out-of-fold probabilities. The test dataset was reserved for final evaluation.

## 5. Overall Test Performance

At the selected threshold of 0.10:

| Metric | Result |
|---|---:|
| True negatives | 1,882 |
| False positives | 353 |
| False negatives | 75 |
| True positives | 82 |
| Precision | 0.1885 |
| Recall | 0.5223 |
| Test cost per 1,000 orders | ₹5,976.17 |

The default threshold of 0.50 achieved a test cost of ₹7,550.17 per 1,000 orders. The selected threshold reduced the specified test business cost by approximately 20.85%.

The selected threshold improves cancellation detection but produces more false-positive alerts. A predicted cancellation is a risk signal, not a confirmed cancellation.

## 6. Fairness Evaluation by City

The fairness audit used the held-out test dataset and the saved threshold of 0.10.

| City | Orders | Actual cancellations | Predicted cancellations | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 89 | 0.1718 | 0.3636 | 0.1588 | 0.1348 |
| Delhi | 450 | 25 | 70 | 0.1556 | 0.6000 | 0.1294 | 0.2143 |
| Hyderabad | 426 | 29 | 66 | 0.1549 | 0.5517 | 0.1259 | 0.2424 |
| Mumbai | 525 | 29 | 130 | 0.2476 | 0.7241 | 0.2198 | 0.1615 |
| Pune | 473 | 41 | 80 | 0.1691 | 0.4390 | 0.1435 | 0.2250 |

### Group Fairness Metrics

| Metric | Result |
|---|---:|
| Demographic parity difference | 0.0927 |
| Equal-opportunity difference | 0.3605 |
| Selection ratio | 0.6257 |
| Selection ratio below 0.80 | Yes |

The selection ratio triggers the 0.80 screening rule. Mumbai has the highest selection rate, while Hyderabad has the lowest.

The equal-opportunity difference indicates variation in true-positive rates across cities.

These metrics are diagnostic screening measures. They do not independently establish discrimination or causation.

### Support and Uncertainty

The number of actual cancellations in each city is relatively small. Delhi has 25 actual cancellations, while Hyderabad and Mumbai have 29 each.

Consequently, city-level TPR estimates may be unstable. Additional representative labelled data and further validation are needed before drawing strong conclusions.

## 7. Human Oversight Policy

Three proposed risk bands are used for operational intervention.

| Risk band | Probability | Orders | Orders per 1,000 | Actual cancellations | Proposed action |
|---|---|---:|---:|---:|---|
| Low | Below 0.10 | 1,957 | 818.14 | 75 | Routine monitoring |
| Moderate | 0.10 to below 0.30 | 392 | 163.88 | 62 | Proactive confirmation |
| High | 0.30 or above | 43 | 17.98 | 20 | Human support-agent review |

The 0.10 boundary is the cost-optimized threshold selected using training-only out-of-fold probabilities.

The 0.30 boundary is a proposed operational escalation policy, not a separately cost-optimized threshold. It requires further validation using operational workload and intervention-effectiveness data.

A human agent should retain authority over consequential customer interventions. A model prediction must not automatically trigger order cancellation or denial of support.

## 8. Limitations

- Cancellation is a minority class, representing approximately 6.56% of the test dataset.
- Precision is relatively low at the selected threshold, so many flagged orders do not ultimately cancel.
- City-level fairness metrics have limited positive-case support.
- The selection ratio is below 0.80 and requires investigation.
- The model is trained on synthetic project data and may not generalize to real operational data.
- Changes in restaurant behaviour, delivery conditions and customer patterns may reduce model reliability.
- The model estimates risk rather than determining the cause of a cancellation.
- Human intervention effectiveness and actual intervention costs have not been measured.

## 9. Ethical Considerations and Mitigation

- Do not automatically cancel orders based on model predictions.
- Do not deny refunds or support because of a risk score.
- Investigate differences in city-level false-positive and true-positive rates.
- Collect more representative labelled data.
- Re-evaluate fairness and predictive performance on future validation datasets.
- Monitor selection rates, TPR, FPR and positive-case support by city.
- Review any proposed model or threshold change for accuracy, fairness and operational impact.
- Maintain human oversight for consequential decisions.

## 10. Privacy and Logging

Prediction logs do not contain customer IDs, order IDs, names, phone numbers, addresses or raw request bodies.

The monitoring implementation records timestamp, model version, endpoint, prediction, confidence and latency.

The decision to omit customer and order identifiers reduces unnecessary record linkage. Operational logs should still have appropriate access controls and a defined retention period.

## 11. Monitoring and Maintenance

Monitor:

- Cancellation prediction volume.
- Prediction error counts.
- Cancellation-flag share.
- Prediction latency percentiles.
- Input feature drift.
- City-level selection rate, TPR, FPR and precision.
- Positive-case support in each city.

Investigate significant drift, sustained performance deterioration or fairness screening flags before changing the deployed model.

## 12. Model Artefact Security

The saved pipeline is stored at `models/cancel_pipeline.joblib`.

The threshold configuration is stored at `models/cancel_threshold.json`.

The saved pipeline was reloaded and verified using test observations. The full API prediction compatibility check returned 2,392 probabilities for 2,392 test observations.

Only trusted, verified Joblib artefacts should be loaded because deserializing an untrusted Joblib file can execute arbitrary code.
