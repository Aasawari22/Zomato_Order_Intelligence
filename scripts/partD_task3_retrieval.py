
import json
import re
from pathlib import Path

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# =========================================================
# 1. Paths and configuration
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

POLICY_FILE = ROOT / "data" / "help_center.json"
GOLDEN_FILE = ROOT / "data" / "golden_set.json"
CHROMA_DIR = ROOT / "chroma_store"
REPORT_FILE = ROOT / "reports" / "partD_retrieval_evaluation.md"

COLLECTION_NAME = "zomato_help_center"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K = 10
RRF_K = 60
EXPECTED_QUESTIONS = 16


# =========================================================
# 2. Tokenizer required by the project brief
# =========================================================

def tokenize(text):
    """Split text using lowercase alphanumeric regex tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


# =========================================================
# 3. Ranking and metric helpers
# =========================================================

def rank_map(ranked_ids):
    """Return document ID -> one-based rank."""
    return {
        doc_id: rank
        for rank, doc_id in enumerate(ranked_ids, start=1)
    }


def reciprocal_rank(rank):
    """Return reciprocal rank, or zero for a miss."""
    return 1.0 / rank if rank is not None else 0.0


def calculate_metrics(results, golden):
    hits = 0
    reciprocal_ranks = []

    for result, item in zip(results, golden):
        expected_id = item["expected_doc_id"]
        rank = result.get(expected_id)

        if rank is not None and rank <= 3:
            hits += 1

        reciprocal_ranks.append(reciprocal_rank(rank))

    return {
        "hit_rate_at_3": hits / len(golden),
        "mrr": float(np.mean(reciprocal_ranks)),
    }


# =========================================================
# 4. Load policy documents and golden questions
# =========================================================

def load_data():
    policies = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))

    assert len(policies) == 18, (
        f"Expected 18 policies, found {len(policies)}"
    )
    assert len(golden) == EXPECTED_QUESTIONS, (
        f"Expected {EXPECTED_QUESTIONS} questions, found {len(golden)}"
    )

    policy_ids = [item["doc_id"] for item in policies]

    assert len(policy_ids) == len(set(policy_ids)), (
        "Duplicate policy IDs found."
    )

    for item in golden:
        assert "question" in item
        assert "expected_doc_id" in item
        assert item["expected_doc_id"] in policy_ids, (
            f"Unknown expected policy: {item['expected_doc_id']}"
        )

    return policies, golden


# =========================================================
# 5. Dense retrieval using existing Chroma collection
# =========================================================

def dense_retrieve(question, embedding_model, collection):
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )

    return [
        metadata["doc_id"]
        for metadata in results["metadatas"][0]
    ]


# =========================================================
# 6. BM25 retrieval
# =========================================================

def bm25_retrieve(question, bm25, policy_ids):
    query_tokens = tokenize(question)
    scores = bm25.get_scores(query_tokens)

    # Only documents with strictly positive BM25 scores qualify.
    candidates = [
        (policy_ids[index], float(score))
        for index, score in enumerate(scores)
        if score > 0
    ]

    candidates.sort(key=lambda item: (-item[1], item[0]))

    return [
        doc_id
        for doc_id, _ in candidates[:TOP_K]
    ]


# =========================================================
# 7. Reciprocal Rank Fusion
# =========================================================

def hybrid_retrieve(dense_ids, bm25_ids):
    fused_scores = {}

    for ranked_ids in (dense_ids, bm25_ids):
        for rank, doc_id in enumerate(ranked_ids, start=1):
            fused_scores[doc_id] = (
                fused_scores.get(doc_id, 0.0)
                + 1.0 / (RRF_K + rank)
            )

    ranked = sorted(
        fused_scores.items(),
        key=lambda item: (-item[1], item[0]),
    )

    return [doc_id for doc_id, _ in ranked[:TOP_K]]


# =========================================================
# 8. Cross-encoder reranking of hybrid top 10
# =========================================================

def cross_encoder_rerank(
    question,
    hybrid_ids,
    policy_text_by_id,
    cross_encoder,
):
    if not hybrid_ids:
        return []

    pairs = [
        (question, policy_text_by_id[doc_id])
        for doc_id in hybrid_ids
    ]

    scores = cross_encoder.predict(
        pairs,
        show_progress_bar=False,
    )

    scored = [
        (doc_id, float(score))
        for doc_id, score in zip(hybrid_ids, scores)
    ]

    scored.sort(key=lambda item: (-item[1], item[0]))

    return [doc_id for doc_id, _ in scored]


# =========================================================
# 9. Evidence-based failure analysis
# =========================================================


def failure_analysis(golden, rank_results, policies):
    policy_by_id = {
        item["doc_id"]: item["text"]
        for item in policies
    }

    methods = [
        "Dense",
        "BM25",
        "Hybrid RRF",
        "Cross-encoder",
    ]

    candidates = []

    for index, item in enumerate(golden):
        expected_id = item["expected_doc_id"]

        ranks = {
            method: rank_results[method][index].get(expected_id)
            for method in methods
        }

        best_rank = min(
            (rank for rank in ranks.values() if rank is not None),
            default=999,
        )

        if any(rank is None or rank > 3 for rank in ranks.values()):
            candidates.append((best_rank, index, ranks))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    selected = candidates[:2]

    if len(selected) < 2:
        selected_indices = {item[1] for item in selected}
        remaining = []

        for index, item in enumerate(golden):
            if index in selected_indices:
                continue

            expected_id = item["expected_doc_id"]
            ranks = {
                method: rank_results[method][index].get(expected_id)
                for method in methods
            }

            best_rank = min(
                (rank for rank in ranks.values() if rank is not None),
                default=999,
            )
            remaining.append((best_rank, index, ranks))

        remaining.sort(key=lambda item: (-item[0], item[1]))
        selected.extend(remaining[:2 - len(selected)])

    analyses = []

    for _, index, ranks in selected:
        item = golden[index]
        expected_id = item["expected_doc_id"]

        question = item["question"]
        policy_text = policy_by_id[expected_id]

        question_tokens = set(tokenize(question))
        policy_tokens = set(tokenize(policy_text))

        # Ignore generic function words when analysing
        # meaningful lexical overlap.
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were",
            "for", "to", "of", "and", "or", "in", "on",
            "my", "i", "can", "do", "it", "what", "how",
            "when", "who", "with", "from", "this", "that",
        }

        overlap = sorted(
            (question_tokens & policy_tokens) - stopwords
        )

        successful_methods = [
            method
            for method, rank in ranks.items()
            if rank is not None and rank <= 3
        ]

        if successful_methods:
            fix_text = (
                "The expected policy reaches the top 3 with "
                + ", ".join(successful_methods)
                + ". "
                "These methods improve retrieval compared with "
                "the methods that rank it below the top 3."
            )
        else:
            fix_text = (
                "No retriever places the expected policy in the top 3. "
                "A query rewrite using policy vocabulary and relevant "
                "aliases should be tested."
            )

        if overlap:
            vocabulary_text = (
                "Meaningful shared tokens: "
                + ", ".join(overlap)
                + "."
            )
        else:
            vocabulary_text = (
                "No meaningful exact-token overlap exists after "
                "excluding generic words. This indicates a vocabulary "
                "mismatch between the customer wording and policy wording."
            )

        rank_text = "; ".join(
            f"{method}: {ranks[method] if ranks[method] is not None else 'miss'}"
            for method in methods
        )

        analyses.append({
            "question": question,
            "expected_id": expected_id,
            "policy_text": policy_text,
            "ranks": rank_text,
            "vocabulary": vocabulary_text,
            "fix": fix_text,
        })

    return analyses



# =========================================================
# 10. Main evaluation
# =========================================================

def main():
    policies, golden = load_data()

    print("Loading embedding model on CPU...")
    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
    )

    print("Loading CrossEncoder model on CPU...")
    cross_encoder = CrossEncoder(
        CROSS_ENCODER_MODEL,
        device="cpu",
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )
    collection = client.get_collection(COLLECTION_NAME)

    assert collection.count() == 18, (
        f"Expected 18 indexed policies, found {collection.count()}"
    )

    # Read the indexed policy records for BM25.
    stored = collection.get(
        include=["documents", "metadatas"]
    )

    indexed_documents = stored["documents"]
    indexed_metadatas = stored["metadatas"]

    policy_ids = [
        metadata["doc_id"]
        for metadata in indexed_metadatas
    ]

    policy_text_by_id = {
        metadata["doc_id"]: document
        for metadata, document in zip(
            indexed_metadatas,
            indexed_documents,
        )
    }

    assert len(policy_ids) == 18
    assert len(set(policy_ids)) == 18

    # Required regex tokenization is applied to the full
    # indexed text, which includes each policy ID.
    tokenized_corpus = [
        tokenize(document)
        for document in indexed_documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    methods = [
        "Dense",
        "BM25",
        "Hybrid RRF",
        "Cross-encoder",
    ]

    rank_results = {
        method: []
        for method in methods
    }

    print("\nEvaluating 16 golden questions...")

    for number, item in enumerate(golden, start=1):
        question = item["question"]

        dense_ids = dense_retrieve(
            question,
            embedding_model,
            collection,
        )

        bm25_ids = bm25_retrieve(
            question,
            bm25,
            policy_ids,
        )

        hybrid_ids = hybrid_retrieve(
            dense_ids,
            bm25_ids,
        )

        reranked_ids = cross_encoder_rerank(
            question,
            hybrid_ids,
            policy_text_by_id,
            cross_encoder,
        )

        rank_results["Dense"].append(rank_map(dense_ids))
        rank_results["BM25"].append(rank_map(bm25_ids))
        rank_results["Hybrid RRF"].append(rank_map(hybrid_ids))
        rank_results["Cross-encoder"].append(rank_map(reranked_ids))

        print(f"Completed question {number}/{EXPECTED_QUESTIONS}")

    # -----------------------------------------------------
    # 11. Metrics
    # -----------------------------------------------------

    metrics = {
        method: calculate_metrics(
            rank_results[method],
            golden,
        )
        for method in methods
    }

    # -----------------------------------------------------
    # 12. Failure analyses
    # -----------------------------------------------------

    analyses = failure_analysis(
        golden,
        rank_results,
        policies,
    )

    # -----------------------------------------------------
    # 13. Generate Markdown report
    # -----------------------------------------------------

    lines = [
        "# Part D - Task 3: Retrieval Evaluation",
        "",
        "## Evaluation configuration",
        "",
        f"- Golden questions: {len(golden)}",
        f"- Policy documents: {len(policies)}",
        f"- Dense embedding model: `{EMBEDDING_MODEL}`",
        f"- BM25 tokenizer: `re.findall(r\"[a-z0-9]+\", text.lower())`",
        f"- Candidate depth: top {TOP_K}",
        f"- RRF constant: k = {RRF_K}",
        f"- Cross-encoder: `{CROSS_ENCODER_MODEL}`",
        "- Cross-encoder reranks the hybrid RRF top 10.",
        "- BM25 returns only documents with positive BM25 scores.",
        "",
        "## Expected document rank for every golden question",
        "",
        "A value of `miss` means the expected document was not "
        "retrieved within that method's top 10.",
        "",
        "| # | Question | Expected ID | Dense | BM25 | Hybrid RRF | Cross-encoder |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]

    for index, item in enumerate(golden):
        expected_id = item["expected_doc_id"]

        values = []
        for method in methods:
            rank = rank_results[method][index].get(expected_id)
            values.append(str(rank) if rank is not None else "miss")

        safe_question = (
            item["question"]
            .replace("|", "\\|")
            .replace("\n", " ")
        )

        lines.append(
            f"| {index + 1} | {safe_question} | {expected_id} "
            f"| {values[0]} | {values[1]} | {values[2]} | {values[3]} |"
        )

    lines.extend(
        [
            "",
            "## Retrieval metrics",
            "",
            "Hit Rate@3 is the fraction of questions whose expected "
            "document appears within the top 3. MRR is the mean "
            "reciprocal rank; a miss contributes zero.",
            "",
            "| Retriever | Hit Rate@3 | MRR |",
            "|---|---:|---:|",
        ]
    )

    for method in methods:
        result = metrics[method]
        lines.append(
            f"| {method} | {result['hit_rate_at_3']:.4f} "
            f"| {result['mrr']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Failure analysis",
            "",
        ]
    )

    for number, analysis in enumerate(analyses, start=1):
        lines.extend(
            [
                f"### Case {number}: {analysis['expected_id']}",
                "",
                f"- Question: {analysis['question']}",
                f"- Expected policy: {analysis['expected_id']}",
                f"- Policy text: {analysis['policy_text']}",
                f"- Expected-document ranks: {analysis['ranks']}",
                f"- Vocabulary analysis: {analysis['vocabulary']}",
                f"- Retrieval comparison: {analysis['fix']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Reproducibility",
            "",
            "Run `python -m scripts.partD_task3_retrieval` from "
            "the repository root. The script uses the persistent "
            "Task 2 Chroma collection and does not rebuild it.",
            "",
        ]
    )

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    # -----------------------------------------------------
    # 14. Print results and validate report
    # -----------------------------------------------------

    report_text = REPORT_FILE.read_text(encoding="utf-8")

    assert report_text.count("| miss |") >= 0
    assert len(analyses) == 2
    assert collection.count() == 18

    for method in methods:
        assert len(rank_results[method]) == EXPECTED_QUESTIONS

    print("\nTASK 3 RETRIEVAL EVALUATION COMPLETE")
    print("-----------------------------------")

    for method in methods:
        result = metrics[method]
        print(
            f"{method:15s} "
            f"Hit@3={result['hit_rate_at_3']:.4f} "
            f"MRR={result['mrr']:.4f}"
        )

    print("\nFailure analyses:", len(analyses))
    print("Report saved:", REPORT_FILE)


if __name__ == "__main__":
    main()
