# Part D - Task 4: Grounded Answers and Similarity Guardrail

## 1. Methodology

- Best retriever: hybrid RRF followed by cross-encoder reranking.
- Cross-encoder was selected because it achieved the highest MRR in Task 3 (0.8620).
- The similarity guardrail independently uses the top dense cosine similarity from ChromaDB.
- Similarity is calculated as `1 - cosine distance`.
- The answer-generation implementation uses a deterministic extractive stub that returns retrieved policy text.
- The stub is used instead of a generative local LLM; therefore these results evaluate retrieval and refusal behaviour, not generative fluency.

## 2. Threshold sweep

| Threshold | Golden answered | Golden share | OOS refused | OOS refusal share | Combined rate |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 16/16 | 1.0000 | 4/8 | 0.5000 | 0.8333 |
| 0.30 | 16/16 | 1.0000 | 5/8 | 0.6250 | 0.8750 |
| 0.35 | 13/16 | 0.8125 | 5/8 | 0.6250 | 0.7500 |
| 0.40 | 12/16 | 0.7500 | 5/8 | 0.6250 | 0.7083 |
| 0.45 | 11/16 | 0.6875 | 6/8 | 0.7500 | 0.7083 |
| 0.50 | 6/16 | 0.3750 | 7/8 | 0.8750 | 0.5417 |

## 3. Selected threshold

Selected threshold: **0.30**
Combined correct-behaviour rate: **0.8750**
The threshold was selected by maximizing the combined correct-behaviour rate. If multiple thresholds tie, the lower threshold is selected.

## 4. Why threshold selection matters

A threshold that is too low can allow unrelated questions through the guardrail, causing unsupported answers.
A threshold that is too high can refuse legitimate policy questions, reducing the share of golden questions answered.

## 5. Golden question results

| Question ID | Expected policy | Dense similarity | Guardrail | Answer | Sources |
|---|---|---:|---|---|---|
| GOLD-01 | ZPOL-RF-01 | 0.3091 | PASSED | According to the Zomato help-center policy: ZPOL-RP-09: Restaurant partners are paid out every Tuesday for orders completed in the previous week. | ZPOL-RP-09, ZPOL-RF-03, ZPOL-GC-04 |
| GOLD-02 | ZPOL-RF-02 | 0.6725 | PASSED | According to the Zomato help-center policy: ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. | ZPOL-RF-02, ZPOL-PY-01, ZPOL-RF-03 |
| GOLD-03 | ZPOL-RF-03 | 0.4683 | PASSED | According to the Zomato help-center policy: ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. | ZPOL-RF-02, ZPOL-RF-03, ZPOL-RP-07 |
| GOLD-04 | ZPOL-DL-01 | 0.4531 | PASSED | According to the Zomato help-center policy: ZPOL-DL-01: If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet. | ZPOL-DL-01, ZPOL-QL-01, ZPOL-RF-01 |
| GOLD-05 | ZPOL-DL-02 | 0.3509 | PASSED | According to the Zomato help-center policy: ZPOL-PY-02: Cash on delivery is not available for orders above INR 3,000. | ZPOL-PY-02, ZPOL-SF-02, ZPOL-SF-01 |
| GOLD-06 | ZPOL-PY-01 | 0.5122 | PASSED | According to the Zomato help-center policy: ZPOL-PY-01: When money is debited but the order is not placed, the amount is automatically reversed within 3 working days. | ZPOL-PY-01, ZPOL-PY-02, ZPOL-RF-01 |
| GOLD-07 | ZPOL-PY-02 | 0.4741 | PASSED | According to the Zomato help-center policy: ZPOL-PY-02: Cash on delivery is not available for orders above INR 3,000. | ZPOL-PY-02, ZPOL-PY-01, ZPOL-RF-02 |
| GOLD-08 | ZPOL-AC-01 | 0.3084 | PASSED | According to the Zomato help-center policy: ZPOL-AC-01: An account deletion request is completed within 30 days; only invoices required by law are retained. | ZPOL-AC-01, ZPOL-RF-01, ZPOL-PY-01 |
| GOLD-09 | ZPOL-AC-02 | 0.5816 | PASSED | According to the Zomato help-center policy: ZPOL-AC-02: Changing the registered phone number requires an OTP sent to both the old and the new number. | ZPOL-AC-02, ZPOL-PR-01, ZPOL-DL-02 |
| GOLD-10 | ZPOL-QL-01 | 0.3336 | PASSED | According to the Zomato help-center policy: ZPOL-QL-01: Food quality complaints must be raised within 2 hours of delivery with a written description of the problem. | ZPOL-QL-01, ZPOL-RF-02, ZPOL-RP-07 |
| GOLD-11 | ZPOL-QL-02 | 0.4744 | PASSED | According to the Zomato help-center policy: ZPOL-QL-02: Customers with a declared allergy can flag it at checkout; the restaurant is notified but cross-contact cannot be guaranteed. | ZPOL-QL-02, ZPOL-QL-01, ZPOL-RF-03 |
| GOLD-12 | ZPOL-PR-01 | 0.6410 | PASSED | According to the Zomato help-center policy: ZPOL-PR-01: Only one promo code can be applied to an order; stacking codes is not allowed. | ZPOL-PR-01, ZPOL-PY-02, ZPOL-RF-03 |
| GOLD-13 | ZPOL-GC-04 | 0.4371 | PASSED | According to the Zomato help-center policy: ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash. | ZPOL-GC-04, ZPOL-RF-03, ZPOL-AC-01 |
| GOLD-14 | ZPOL-RP-07 | 0.4978 | PASSED | According to the Zomato help-center policy: ZPOL-RP-07: Restaurant partners dispute a cancellation by submitting form ZF-330 within 48 hours of the cancellation. | ZPOL-RP-07, ZPOL-RF-03, ZPOL-PR-01 |
| GOLD-15 | ZPOL-RP-09 | 0.6652 | PASSED | According to the Zomato help-center policy: ZPOL-RP-09: Restaurant partners are paid out every Tuesday for orders completed in the previous week. | ZPOL-RP-09, ZPOL-RP-07, ZPOL-SF-02 |
| GOLD-16 | ZPOL-PR-02 | 0.6832 | PASSED | According to the Zomato help-center policy: ZPOL-PR-02: Gold members get free delivery on orders above INR 199 within 5 km of the restaurant. | ZPOL-PR-02, ZPOL-PY-02, ZPOL-RP-09 |

## 6. Out-of-scope question results

| Question ID | Type | Dense similarity | Guardrail | Answer |
|---|---|---:|---|---|
| OOS-01 | near_domain | 0.4032 | PASSED | According to the Zomato help-center policy: ZPOL-QL-01: Food quality complaints must be raised within 2 hours of delivery with a written description of the problem. |
| OOS-02 | near_domain | 0.4750 | PASSED | According to the Zomato help-center policy: ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash. |
| OOS-03 | near_domain | 0.2803 | REFUSED | I don't have information about that. Please contact support. |
| OOS-04 | near_domain | 0.5077 | PASSED | According to the Zomato help-center policy: ZPOL-SF-02: For orders placed after 11 pm, riders may call to confirm the address before pickup for safety reasons. |
| OOS-05 | far_domain | 0.1180 | REFUSED | I don't have information about that. Please contact support. |
| OOS-06 | far_domain | 0.0242 | REFUSED | I don't have information about that. Please contact support. |
| OOS-07 | far_domain | 0.1644 | REFUSED | I don't have information about that. Please contact support. |
| OOS-08 | far_domain | 0.0130 | REFUSED | I don't have information about that. Please contact support. |

## 7. Exact refusal response

`I don't have information about that. Please contact support.`

## 8. Limitations

The deterministic extractive stub returns retrieved policy text rather than producing a natural-language explanation. It is transparent and grounded, but does not demonstrate the fluency or reasoning capabilities of a generative LLM.
