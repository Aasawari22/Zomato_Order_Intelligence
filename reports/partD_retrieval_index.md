# Part D - Task 2: Retrieval Index

## Index configuration

- Source file: `data/help_center.json`
- Policy documents: 18
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimension: 384
- Embedding normalization: L2 unit normalization
- Vector database: ChromaDB persistent collection
- Distance metric: cosine
- Chunk size: 300 characters
- Chunk overlap: 0

## Document length and chunking audit

- Longest original policy text: 130 characters
- Longest indexed string: 142 characters
- Number of resulting chunks: 18
- Each policy remains one self-contained chunk.

All indexed strings are shorter than the 300-character chunk size. Further splitting would unnecessarily separate short, self-contained policy statements.

## Embedding validation

- Embedding matrix shape: `(18, 384)`
- Minimum vector norm: 1.0000000000
- Maximum vector norm: 1.0000001192
- All vector norms are within 1e-6 of 1.0.

## Metadata-filtered refund query

- Query: How can I get a refund for a wrong food item?
- Metadata filter: `{"category": "RF"}`
- Returned result count: 3

| Policy ID | Retrieved policy text | Cosine distance | Cosine similarity |
|---|---|---:|---:|
| ZPOL-RF-03 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. | 0.444371 | 0.555629 |
| ZPOL-RF-01 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. | 0.509739 | 0.490261 |
| ZPOL-RF-02 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. | 0.527795 | 0.472205 |

## Rebuild instructions

Run `python -m scripts.partD_build_index` from the repository root to rebuild the persistent index.

The generated `chroma_store/` directory is excluded from Git and can be recreated using this script.
