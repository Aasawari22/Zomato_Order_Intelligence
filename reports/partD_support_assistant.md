# Part D — Support Assistant

## Task 1 — Prompt-engineered ticket triage

### Methodology

- Evaluation sample: 100 tickets.
- Sampling: `tickets.sample(100, random_state=42)`.
- Classifier: deterministic keyword-rule stub.
- Output contract: JSON with exactly one `category` key.
- Invalid predictions are counted as errors.
- The same evaluation sample is used for both prompts.

### Overall metrics

| Prompt | Accuracy | Invalid outputs | Invalid rate |
|---|---:|---:|---:|
| Zero-shot | 1.0000 | 0 | 0.0000 |
| Few-shot | 1.0000 | 0 | 0.0000 |

### Zero-shot — Per-class metrics

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
| account | 1.0000 | 1.0000 | 13 |
| delivery_delay | 1.0000 | 1.0000 | 18 |
| food_quality | 1.0000 | 1.0000 | 15 |
| payment_failure | 1.0000 | 1.0000 | 23 |
| refund | 1.0000 | 1.0000 | 13 |
| wrong_item | 1.0000 | 1.0000 | 18 |

### Zero-shot — Confusion matrix

| Actual \ Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---|---|---|---|---|---|
| account | 13 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 18 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 15 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 13 | 0 |
| wrong_item | 0 | 0 | 0 | 0 | 0 | 18 |

### Few-shot — Per-class metrics

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
| account | 1.0000 | 1.0000 | 13 |
| delivery_delay | 1.0000 | 1.0000 | 18 |
| food_quality | 1.0000 | 1.0000 | 15 |
| payment_failure | 1.0000 | 1.0000 | 23 |
| refund | 1.0000 | 1.0000 | 13 |
| wrong_item | 1.0000 | 1.0000 | 18 |

### Few-shot — Confusion matrix

| Actual \ Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---|---|---|---|---|---|
| account | 13 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 18 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 15 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 13 | 0 |
| wrong_item | 0 | 0 | 0 | 0 | 0 | 18 |

### Few-shot effect and limitations

The deterministic stub applies the same keyword rules for both prompt templates. It does not condition its predictions on the worked examples, so a difference between zero-shot and few-shot performance is not expected. The few-shot examples are included and checked for text-level separation from the evaluation sample, but their effect on a generative model has not been measured. This limitation must be considered when interpreting the results.
