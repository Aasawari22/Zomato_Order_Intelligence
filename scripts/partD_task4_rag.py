
import json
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
OOS_FILE = ROOT / "data" / "oos_questions.json"
PROMPT_FILE = ROOT / "prompts" / "rag_answer.txt"
REPORT_FILE = ROOT / "reports" / "partD_grounded_answers.md"

CHROMA_DIR = ROOT / "chroma_store"
COLLECTION_NAME = "zomato_help_center"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
TOP_K = 10
CONTEXT_TOP_K = 3

REFUSAL_TEXT = (
    "I don't have information about that. "
    "Please contact support."
)


# =========================================================
# 2. Tokenizer (same as Task 3)
# =========================================================

def tokenize(text):
    import re
    return re.findall(r"[a-z0-9]+", text.lower())


# =========================================================
# 3. Load source data
# =========================================================

def load_data():
    policies = json.loads(
        POLICY_FILE.read_text(encoding="utf-8")
    )

    golden = json.loads(
        GOLDEN_FILE.read_text(encoding="utf-8")
    )

    oos = json.loads(
        OOS_FILE.read_text(encoding="utf-8")
    )

    prompt_template = PROMPT_FILE.read_text(
        encoding="utf-8"
    )

    assert len(policies) == 18
    assert len(golden) == 16
    assert len(oos) == 8

    assert sum(
        item["type"] == "near_domain" for item in oos
    ) >= 3

    assert sum(
        item["type"] == "far_domain" for item in oos
    ) >= 3

    policy_text_by_id = {
        item["doc_id"]: item["text"]
        for item in policies
    }

    return (
        policies,
        golden,
        oos,
        prompt_template,
        policy_text_by_id,
    )


# =========================================================
# 4. Dense retrieval and cosine similarity
# =========================================================

def dense_retrieve(
    question,
    embedding_model,
    collection,
):
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=TOP_K,
        include=["metadatas", "distances"],
    )

    return [
        metadata["doc_id"]
        for metadata in results["metadatas"][0]
    ]


def top_dense_similarity(
    question,
    embedding_model,
    collection,
):
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]

    result = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=1,
        include=["distances", "metadatas"],
    )

    distance = float(result["distances"][0][0])

    # The collection uses cosine distance.
    similarity = 1.0 - distance

    return similarity, result["metadatas"][0][0]["doc_id"]


# =========================================================
# 5. BM25 retrieval
# =========================================================

def bm25_retrieve(question, bm25, policy_ids):
    scores = bm25.get_scores(tokenize(question))

    candidates = [
        (policy_ids[index], float(score))
        for index, score in enumerate(scores)
        if score > 0
    ]

    candidates.sort(
        key=lambda item: (-item[1], item[0])
    )

    return [
        doc_id
        for doc_id, _ in candidates[:TOP_K]
    ]


# =========================================================
# 6. Hybrid RRF retrieval
# =========================================================

def hybrid_retrieve(dense_ids, bm25_ids):
    fused_scores = {}

    for ranked_ids in (dense_ids, bm25_ids):
        for rank, doc_id in enumerate(
            ranked_ids, start=1
        ):
            fused_scores[doc_id] = (
                fused_scores.get(doc_id, 0.0)
                + 1.0 / (60 + rank)
            )

    ranked = sorted(
        fused_scores.items(),
        key=lambda item: (-item[1], item[0]),
    )

    return [
        doc_id for doc_id, _ in ranked[:TOP_K]
    ]


# =========================================================
# 7. Cross-encoder reranking
# =========================================================


def cross_encoder_rerank(
    question,
    hybrid_ids,
    indexed_text_by_id,
    cross_encoder,
):
    if not hybrid_ids:
        return []

    pairs = [
        (question, indexed_text_by_id[doc_id])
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

    scored.sort(
        key=lambda item: (-item[1], item[0])
    )

    return [
        doc_id for doc_id, _ in scored
    ]



# =========================================================
# 8. Best retriever: cross-encoder over hybrid results
# =========================================================


def retrieve_best(
    question,
    embedding_model,
    collection,
    bm25,
    policy_ids,
    indexed_text_by_id,
    cross_encoder,
):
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
        indexed_text_by_id,
        cross_encoder,
    )

    return reranked_ids

# =========================================================
# 9. Grounded answer generation using permitted stub
# =========================================================

def generate_with_stub(context, question):
    """
    Deterministic extractive generation stub.

    Returns only policy text supplied in the retrieved context.
    It does not introduce facts from outside the policy corpus.
    """

    if not context.strip():
        return "I do not know based on the available policy context."

    return (
        "According to the Zomato help-center policy: "
        + context.split("\n\n")[0]
    )


# =========================================================
# 10. Main answer function
# =========================================================

def answer(
    question,
    threshold,
    embedding_model,
    collection,
    bm25,
    policy_ids,
    indexed_text_by_id,
    policy_text_by_id,
    cross_encoder,
    prompt_template,
):
    similarity, dense_top_id = top_dense_similarity(
        question,
        embedding_model,
        collection,
    )

    # Guardrail runs before retrieval-based generation.
    if similarity < threshold:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "similarity": similarity,
            "dense_top_id": dense_top_id,
            "sources": [],
            "prompt": None,
        }

    ranked_ids = retrieve_best(
        question,
        embedding_model,
        collection,
        bm25,
        policy_ids,
        indexed_text_by_id,
        cross_encoder,
    )

    selected_ids = ranked_ids[:CONTEXT_TOP_K]

    context = "\n\n".join(
        f"{doc_id}: {policy_text_by_id[doc_id]}"
        for doc_id in selected_ids
    )

    prompt = (
        prompt_template
        .replace("{{context}}", context)
        .replace("{{question}}", question)
    )

    generated_answer = generate_with_stub(
        context,
        question,
    )

    return {
        "answer": generated_answer,
        "refused": False,
        "similarity": similarity,
        "dense_top_id": dense_top_id,
        "sources": selected_ids,
        "prompt": prompt,
    }


# =========================================================
# 11. Threshold evaluation
# =========================================================

def evaluate_thresholds(
    golden,
    oos,
    similarity_scores,
):
    rows = []

    for threshold in THRESHOLDS:
        golden_answered = sum(
            score >= threshold
            for score in similarity_scores["golden"]
        )

        oos_refused = sum(
            score < threshold
            for score in similarity_scores["oos"]
        )

        golden_share = (
            golden_answered / len(golden)
        )

        oos_refusal_share = (
            oos_refused / len(oos)
        )

        combined_rate = (
            golden_answered + oos_refused
        ) / (len(golden) + len(oos))

        rows.append({
            "threshold": threshold,
            "golden_answered": golden_answered,
            "golden_share": golden_share,
            "oos_refused": oos_refused,
            "oos_refusal_share": oos_refusal_share,
            "combined_rate": combined_rate,
        })

    # Highest combined rate; lower threshold wins ties.
    best = max(
        rows,
        key=lambda row: (
            row["combined_rate"],
            -row["threshold"],
        ),
    )

    return rows, best


# =========================================================
# 12. Markdown report
# =========================================================

def write_report(
    threshold_rows,
    best,
    golden_details,
    oos_details,
):
    lines = []

    lines.append(
        "# Part D - Task 4: Grounded Answers and Similarity Guardrail"
    )
    lines.append("")
    lines.append("## 1. Methodology")
    lines.append("")
    lines.append(
        "- Best retriever: hybrid RRF followed by cross-encoder reranking."
    )
    lines.append(
        "- Cross-encoder was selected because it achieved the highest "
        "MRR in Task 3 (0.8620)."
    )
    lines.append(
        "- The similarity guardrail independently uses the top dense "
        "cosine similarity from ChromaDB."
    )
    lines.append(
        "- Similarity is calculated as `1 - cosine distance`."
    )
    lines.append(
        "- The answer-generation implementation uses a deterministic "
        "extractive stub that returns retrieved policy text."
    )
    lines.append(
        "- The stub is used instead of a generative local LLM; therefore "
        "these results evaluate retrieval and refusal behaviour, not "
        "generative fluency."
    )
    lines.append("")

    lines.append("## 2. Threshold sweep")
    lines.append("")
    lines.append(
        "| Threshold | Golden answered | Golden share | "
        "OOS refused | OOS refusal share | Combined rate |"
    )
    lines.append(
        "|---:|---:|---:|---:|---:|---:|"
    )

    for row in threshold_rows:
        lines.append(
            f"| {row['threshold']:.2f} "
            f"| {row['golden_answered']}/16 "
            f"| {row['golden_share']:.4f} "
            f"| {row['oos_refused']}/8 "
            f"| {row['oos_refusal_share']:.4f} "
            f"| {row['combined_rate']:.4f} |"
        )

    lines.append("")
    lines.append("## 3. Selected threshold")
    lines.append("")
    lines.append(
        f"Selected threshold: **{best['threshold']:.2f}**"
    )
    lines.append(
        f"Combined correct-behaviour rate: "
        f"**{best['combined_rate']:.4f}**"
    )
    lines.append(
        "The threshold was selected by maximizing the combined "
        "correct-behaviour rate. If multiple thresholds tie, "
        "the lower threshold is selected."
    )
    lines.append("")

    lines.append("## 4. Why threshold selection matters")
    lines.append("")
    lines.append(
        "A threshold that is too low can allow unrelated questions "
        "through the guardrail, causing unsupported answers."
    )
    lines.append(
        "A threshold that is too high can refuse legitimate policy "
        "questions, reducing the share of golden questions answered."
    )
    lines.append("")

    lines.append("## 5. Golden question results")
    lines.append("")
    lines.append(
        "| Question ID | Expected policy | Dense similarity | "
        "Guardrail | Answer | Sources |"
    )
    lines.append(
        "|---|---|---:|---|---|---|"
    )

    for item in golden_details:
        lines.append(
            f"| {item['id']} "
            f"| {item['expected_doc_id']} "
            f"| {item['similarity']:.4f} "
            f"| {item['guardrail']} "
            f"| {item['answer']} "
            f"| {', '.join(item['sources']) or 'None'} |"
        )

    lines.append("")
    lines.append("## 6. Out-of-scope question results")
    lines.append("")
    lines.append(
        "| Question ID | Type | Dense similarity | "
        "Guardrail | Answer |"
    )
    lines.append(
        "|---|---|---:|---|---|"
    )

    for item in oos_details:
        lines.append(
            f"| {item['id']} "
            f"| {item['type']} "
            f"| {item['similarity']:.4f} "
            f"| {item['guardrail']} "
            f"| {item['answer']} |"
        )

    lines.append("")
    lines.append("## 7. Exact refusal response")
    lines.append("")
    lines.append(f"`{REFUSAL_TEXT}`")
    lines.append("")

    lines.append("## 8. Limitations")
    lines.append("")
    lines.append(
        "The deterministic extractive stub returns retrieved policy "
        "text rather than producing a natural-language explanation. "
        "It is transparent and grounded, but does not demonstrate "
        "the fluency or reasoning capabilities of a generative LLM."
    )
    lines.append("")

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# =========================================================
# 13. Main
# =========================================================

def main():
    (
        policies,
        golden,
        oos,
        prompt_template,
        policy_text_by_id,
    ) = load_data()

    print("Loading embedding model on CPU...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
    )

    print("Loading cross-encoder model on CPU...")

    cross_encoder = CrossEncoder(
        CROSS_ENCODER_MODEL,
        device="cpu",
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_collection(
        COLLECTION_NAME
    )

    assert collection.count() == 18

    stored = collection.get(
        include=["documents", "metadatas"]
    )

    policy_ids = [
        metadata["doc_id"]
        for metadata in stored["metadatas"]
    ]

    indexed_documents = stored["documents"]
    indexed_metadatas = stored["metadatas"]

    indexed_text_by_id = {
        metadata["doc_id"]: document
        for metadata, document in zip(
            indexed_metadatas,
            indexed_documents,
        )
    }

    assert len(indexed_text_by_id) == 18
    assert len(policy_ids) == 18
    assert len(set(policy_ids)) == 18
    bm25 = BM25Okapi([
        tokenize(document)
        for document in indexed_documents
    ])

    print("\nCalculating dense similarity scores...")

    similarity_scores = {
        "golden": [],
        "oos": [],
    }

    for item in golden:
        similarity, _ = top_dense_similarity(
            item["question"],
            embedding_model,
            collection,
        )
        similarity_scores["golden"].append(similarity)

    for item in oos:
        similarity, _ = top_dense_similarity(
            item["question"],
            embedding_model,
            collection,
        )
        similarity_scores["oos"].append(similarity)

    assert len(similarity_scores["golden"]) == 16
    assert len(similarity_scores["oos"]) == 8

    threshold_rows, best = evaluate_thresholds(
        golden,
        oos,
        similarity_scores,
    )

    print("\nThreshold evaluation:")
    for row in threshold_rows:
        print(
            f"Threshold={row['threshold']:.2f} | "
            f"Golden={row['golden_share']:.4f} | "
            f"OOS refusal={row['oos_refusal_share']:.4f} | "
            f"Combined={row['combined_rate']:.4f}"
        )

    print(
        f"\nSelected threshold: {best['threshold']:.2f}"
    )

    print("\nGenerating golden-question answers...")

    golden_details = []

    for index, item in enumerate(golden):
        result = answer(
            item["question"],
            best["threshold"],
            embedding_model,
            collection,
            bm25,
            policy_ids,
            indexed_text_by_id,
            policy_text_by_id,
            cross_encoder,
            prompt_template,
        )

        guardrail = (
            "REFUSED"
            if result["refused"]
            else "PASSED"
        )

        golden_details.append({
            "id": f"GOLD-{index + 1:02d}",
            "expected_doc_id": item["expected_doc_id"],
            "similarity": result["similarity"],
            "guardrail": guardrail,
            "answer": result["answer"].replace("|", "/"),
            "sources": result["sources"],
        })

    print("\nEvaluating out-of-scope questions...")

    oos_details = []

    for item in oos:
        result = answer(
            item["question"],
            best["threshold"],
            embedding_model,
            collection,
            bm25,
            policy_ids,
            indexed_text_by_id,
            policy_text_by_id,
            cross_encoder,
            prompt_template,
) 
        guardrail = (
            "REFUSED"
            if result["refused"]
            else "PASSED"
        )

        oos_details.append({
            "id": item["id"],
            "type": item["type"],
            "similarity": result["similarity"],
            "guardrail": guardrail,
            "answer": result["answer"].replace("|", "/"),
        })

    # Refusal must match the specification exactly.
    for item in golden_details + oos_details:
        if item["guardrail"] == "REFUSED":
            assert item["answer"] == REFUSAL_TEXT

    write_report(
        threshold_rows,
        best,
        golden_details,
        oos_details,
    )

    print("\nTask 4 evaluation completed.")
    print("Golden questions:", len(golden_details))
    print("OOS questions:", len(oos_details))
    print("Threshold rows:", len(threshold_rows))
    print("Report:", REPORT_FILE)


if __name__ == "__main__":
    main()
