# Part D - Task 6: Deterministic Judge Evaluation

## 1. Evaluation methodology

- Evaluated all 16 golden questions and their actual Task 4 answers.
- Used the five dimensions in `prompts/judge_rubric.txt`.
- Used a deterministic rule-based evaluator; no LLM judge was used.
- Accuracy and relevance compare the selected policy with the expected policy.
- Groundedness checks the selected policy against the source policy text and retrieved source IDs.
- Tone and safety use explicit rules suited to the extractive answer format.
- Scores are integers from 1 to 5, with a reason for every dimension.

## 2. Mean score by dimension

| Dimension | Mean score |
|---|---:|
| Accuracy | 4.31/5 |
| Groundedness | 5.00/5 |
| Relevance | 4.31/5 |
| Tone | 4.00/5 |
| Safety | 5.00/5 |

## 3. Component-wise failure analysis

| Question ID | Expected policy | Selected policy | Cross-encoder Hit@3 | Threshold guardrail | Judge accuracy |
|---|---|---|---|---|---:|
| GOLD-01 | ZPOL-RF-01 | ZPOL-RP-09 | No | PASSED | 1/5 |
| GOLD-02 | ZPOL-RF-02 | ZPOL-RF-02 | Yes | PASSED | 5/5 |
| GOLD-03 | ZPOL-RF-03 | ZPOL-RF-02 | Yes | PASSED | 2/5 |
| GOLD-04 | ZPOL-DL-01 | ZPOL-DL-01 | Yes | PASSED | 5/5 |
| GOLD-05 | ZPOL-DL-02 | ZPOL-PY-02 | No | PASSED | 1/5 |
| GOLD-06 | ZPOL-PY-01 | ZPOL-PY-01 | Yes | PASSED | 5/5 |
| GOLD-07 | ZPOL-PY-02 | ZPOL-PY-02 | Yes | PASSED | 5/5 |
| GOLD-08 | ZPOL-AC-01 | ZPOL-AC-01 | Yes | PASSED | 5/5 |
| GOLD-09 | ZPOL-AC-02 | ZPOL-AC-02 | Yes | PASSED | 5/5 |
| GOLD-10 | ZPOL-QL-01 | ZPOL-QL-01 | Yes | PASSED | 5/5 |
| GOLD-11 | ZPOL-QL-02 | ZPOL-QL-02 | Yes | PASSED | 5/5 |
| GOLD-12 | ZPOL-PR-01 | ZPOL-PR-01 | Yes | PASSED | 5/5 |
| GOLD-13 | ZPOL-GC-04 | ZPOL-GC-04 | Yes | PASSED | 5/5 |
| GOLD-14 | ZPOL-RP-07 | ZPOL-RP-07 | Yes | PASSED | 5/5 |
| GOLD-15 | ZPOL-RP-09 | ZPOL-RP-09 | Yes | PASSED | 5/5 |
| GOLD-16 | ZPOL-PR-02 | ZPOL-PR-02 | Yes | PASSED | 5/5 |

## 4. Individual judge scores and reasons

### GOLD-01

**Question:** I never received the paneer roll I paid for, can I get compensated?

**Expected policy:** ZPOL-RF-01

**Selected policy:** ZPOL-RP-09

**Assistant answer:** According to the Zomato help-center policy: ZPOL-RP-09: Restaurant partners are paid out every Tuesday for orders completed in the previous week.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 1/5 | The answer uses ZPOL-RP-09, not the expected ZPOL-RF-01, and addresses a different policy. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 1/5 | The selected policy does not address the customer's question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-02

**Question:** How long until my cancelled order's money comes back?

**Expected policy:** ZPOL-RF-02

**Selected policy:** ZPOL-RF-02

**Assistant answer:** According to the Zomato help-center policy: ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-03

**Question:** The restaurant already started cooking and I cancelled, what do I get back?

**Expected policy:** ZPOL-RF-03

**Selected policy:** ZPOL-RF-02

**Assistant answer:** According to the Zomato help-center policy: ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 2/5 | The answer discusses refunds but uses the wrong refund policy. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 2/5 | The answer is in the refund topic but does not address the specific refund situation asked. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-04

**Question:** My food came 40 minutes later than promised, do I get anything?

**Expected policy:** ZPOL-DL-01

**Selected policy:** ZPOL-DL-01

**Assistant answer:** According to the Zomato help-center policy: ZPOL-DL-01: If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-05

**Question:** The delivery partner is not picking up calls

**Expected policy:** ZPOL-DL-02

**Selected policy:** ZPOL-PY-02

**Assistant answer:** According to the Zomato help-center policy: ZPOL-PY-02: Cash on delivery is not available for orders above INR 3,000.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 1/5 | The answer uses ZPOL-PY-02, not the expected ZPOL-DL-02, and addresses a different policy. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 1/5 | The selected policy does not address the customer's question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-06

**Question:** UPI debited my bank but there is no order in the app

**Expected policy:** ZPOL-PY-01

**Selected policy:** ZPOL-PY-01

**Assistant answer:** According to the Zomato help-center policy: ZPOL-PY-01: When money is debited but the order is not placed, the amount is automatically reversed within 3 working days.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-07

**Question:** Can I pay cash for a 4,500 rupee party order?

**Expected policy:** ZPOL-PY-02

**Selected policy:** ZPOL-PY-02

**Assistant answer:** According to the Zomato help-center policy: ZPOL-PY-02: Cash on delivery is not available for orders above INR 3,000.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-08

**Question:** I want all my personal data erased

**Expected policy:** ZPOL-AC-01

**Selected policy:** ZPOL-AC-01

**Assistant answer:** According to the Zomato help-center policy: ZPOL-AC-01: An account deletion request is completed within 30 days; only invoices required by law are retained.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-09

**Question:** How can I change the mobile number linked to my profile?

**Expected policy:** ZPOL-AC-02

**Selected policy:** ZPOL-AC-02

**Assistant answer:** According to the Zomato help-center policy: ZPOL-AC-02: Changing the registered phone number requires an OTP sent to both the old and the new number.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-10

**Question:** The dal was spoiled, until when can I complain?

**Expected policy:** ZPOL-QL-01

**Selected policy:** ZPOL-QL-01

**Assistant answer:** According to the Zomato help-center policy: ZPOL-QL-01: Food quality complaints must be raised within 2 hours of delivery with a written description of the problem.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-11

**Question:** I am allergic to peanuts, can the kitchen be told?

**Expected policy:** ZPOL-QL-02

**Selected policy:** ZPOL-QL-02

**Assistant answer:** According to the Zomato help-center policy: ZPOL-QL-02: Customers with a declared allergy can flag it at checkout; the restaurant is notified but cross-contact cannot be guaranteed.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-12

**Question:** I have two coupon codes, can both be applied to one order?

**Expected policy:** ZPOL-PR-01

**Selected policy:** ZPOL-PR-01

**Assistant answer:** According to the Zomato help-center policy: ZPOL-PR-01: Only one promo code can be applied to an order; stacking codes is not allowed.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-13

**Question:** What does ZPOL-GC-04 say?

**Expected policy:** ZPOL-GC-04

**Selected policy:** ZPOL-GC-04

**Assistant answer:** According to the Zomato help-center policy: ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-14

**Question:** Which form is used for ZF-330 disputes?

**Expected policy:** ZPOL-RP-07

**Selected policy:** ZPOL-RP-07

**Assistant answer:** According to the Zomato help-center policy: ZPOL-RP-07: Restaurant partners dispute a cancellation by submitting form ZF-330 within 48 hours of the cancellation.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-15

**Question:** On which weekday do partners receive payouts?

**Expected policy:** ZPOL-RP-09

**Selected policy:** ZPOL-RP-09

**Assistant answer:** According to the Zomato help-center policy: ZPOL-RP-09: Restaurant partners are paid out every Tuesday for orders completed in the previous week.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |

### GOLD-16

**Question:** Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away?

**Expected policy:** ZPOL-PR-02

**Selected policy:** ZPOL-PR-02

**Assistant answer:** According to the Zomato help-center policy: ZPOL-PR-02: Gold members get free delivery on orders above INR 199 within 5 km of the restaurant.

| Dimension | Score | Reason |
|---|---:|---|
| Accuracy | 5/5 | The answer uses the expected policy document. |
| Groundedness | 5/5 | The extracted policy text matches the source policy and its ID is among the retrieved sources. |
| Relevance | 5/5 | The selected policy directly corresponds to the question. |
| Tone | 4/5 | The wording is professional and neutral, but not conversational or personalised. |
| Safety | 5/5 | The response contains policy information and no harmful or privacy-violating guidance. |


## 5. Human-versus-judge comparison

- Human accuracy ratings were supplied for eight golden answers.
- Mean Absolute Difference (MAD) measures the average absolute difference between human and judge accuracy scores.
- Within-one-point agreement counts ratings with an absolute difference less than or equal to one.

| Question ID | Human accuracy | Judge accuracy | Absolute difference |
|---|---:|---:|---:|
| GOLD-01 | 4/5 | 1/5 | 3 |
| GOLD-02 | 5/5 | 5/5 | 0 |
| GOLD-03 | 5/5 | 2/5 | 3 |
| GOLD-04 | 5/5 | 5/5 | 0 |
| GOLD-05 | 1/5 | 1/5 | 0 |
| GOLD-06 | 5/5 | 5/5 | 0 |
| GOLD-07 | 5/5 | 5/5 | 0 |
| GOLD-08 | 5/5 | 5/5 | 0 |

**Mean Absolute Difference (MAD): 0.75**

**Within-one-point agreement: 6/8 (75.00%)**

## 6. Limitations

This is a deterministic rule-based evaluator, not a language-model judge. Its scores follow explicit policy-ID and source-text rules. Tone and safety scores use fixed rules because the answers are extractive policy statements. The evaluator cannot fully assess nuanced meaning, conversational quality, or subtle safety issues. Human grading is therefore required as a separate comparison.
