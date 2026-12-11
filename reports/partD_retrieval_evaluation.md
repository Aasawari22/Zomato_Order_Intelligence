# Part D - Task 3: Retrieval Evaluation

## Evaluation configuration

- Golden questions: 16
- Policy documents: 18
- Dense embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- BM25 tokenizer: `re.findall(r"[a-z0-9]+", text.lower())`
- Candidate depth: top 10
- RRF constant: k = 60
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Cross-encoder reranks the hybrid RRF top 10.
- BM25 returns only documents with positive BM25 scores.

## Expected document rank for every golden question

A value of `miss` means the expected document was not retrieved within that method's top 10.

| # | Question | Expected ID | Dense | BM25 | Hybrid RRF | Cross-encoder |
|---:|---|---|---:|---:|---:|---:|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

## Retrieval metrics

Hit Rate@3 is the fraction of questions whose expected document appears within the top 3. MRR is the mean reciprocal rank; a miss contributes zero.

| Retriever | Hit Rate@3 | MRR |
|---|---:|---:|
| Dense | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid RRF | 0.8750 | 0.7439 |
| Cross-encoder | 0.8750 | 0.8620 |

## Failure analysis

### Case 1: ZPOL-DL-02

- Question: The delivery partner is not picking up calls
- Expected policy: ZPOL-DL-02
- Policy text: If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer.
- Expected-document ranks: Dense: 5; BM25: miss; Hybrid RRF: 9; Cross-encoder: 6
- Vocabulary analysis: No meaningful exact-token overlap exists after excluding generic words. This indicates a vocabulary mismatch between the customer wording and policy wording.
- Retrieval comparison: No retriever places the expected policy in the top 3. A query rewrite using policy vocabulary and relevant aliases should be tested.

### Case 2: ZPOL-RF-01

- Question: I never received the paneer roll I paid for, can I get compensated?
- Expected policy: ZPOL-RF-01
- Policy text: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.
- Expected-document ranks: Dense: 2; BM25: 8; Hybrid RRF: 3; Cross-encoder: 8
- Vocabulary analysis: No meaningful exact-token overlap exists after excluding generic words. This indicates a vocabulary mismatch between the customer wording and policy wording.
- Retrieval comparison: The expected policy reaches the top 3 with Dense, Hybrid RRF. These methods improve retrieval compared with the methods that rank it below the top 3.

## Reproducibility

Run `python -m scripts.partD_task3_retrieval` from the repository root. The script uses the persistent Task 2 Chroma collection and does not rebuild it.
