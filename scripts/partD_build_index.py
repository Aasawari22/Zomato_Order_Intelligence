
import json
import re
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------
# 1. Project paths and configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

POLICY_FILE = ROOT / "data" / "help_center.json"
CHROMA_DIR = ROOT / "chroma_store"
REPORT_FILE = ROOT / "reports" / "partD_retrieval_index.md"

COLLECTION_NAME = "zomato_help_center"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 0
EXPECTED_DIMENSION = 384


def main():
    # -----------------------------------------------------
    # 2. Load policy documents
    # -----------------------------------------------------

    with open(POLICY_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    assert len(documents) == 18, (
        f"Expected 18 policy documents, found {len(documents)}"
    )

    for document in documents:
        assert "doc_id" in document
        assert "text" in document
        assert document["doc_id"].startswith("ZPOL-")

    # Preserve policy identifiers in every indexed string.
    indexed_texts = [
        f"{document['doc_id']}: {document['text']}"
        for document in documents
    ]

    ids = [document["doc_id"] for document in documents]

    assert len(ids) == len(set(ids)), "Duplicate policy IDs found."

    # -----------------------------------------------------
    # 3. Measure source and indexed text lengths
    # -----------------------------------------------------

    longest_policy_text = max(
        len(document["text"]) for document in documents
    )

    longest_indexed_text = max(
        len(text) for text in indexed_texts
    )

    # -----------------------------------------------------
    # 4. Recursive character splitting
    # -----------------------------------------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )

    chunks = splitter.create_documents(
        indexed_texts,
        metadatas=[
            {
                "doc_id": document["doc_id"],
                "category": re.search(
                    r"^ZPOL-([A-Z]{2})-",
                    document["doc_id"],
                ).group(1),
            }
            for document in documents
        ],
    )

    # Every policy must remain a single self-contained chunk.
    assert len(chunks) == len(documents), (
        f"Expected 18 chunks, found {len(chunks)}"
    )

    assert all(len(chunk.page_content) <= CHUNK_SIZE for chunk in chunks)

    chunk_texts = [chunk.page_content for chunk in chunks]
    chunk_ids = [chunk.metadata["doc_id"] for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]

    # -----------------------------------------------------
    # 5. Generate normalized sentence embeddings
    # -----------------------------------------------------

    print("Loading embedding model on CPU...")

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
    )

    embeddings = model.encode(
        chunk_texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    # Required embedding assertions.
    assert embeddings.shape == (
        len(chunks),
        EXPECTED_DIMENSION,
    ), f"Unexpected embedding shape: {embeddings.shape}"

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(
        norms,
        1.0,
        atol=1e-6,
    ), "One or more embeddings are not unit-normalized."

    # -----------------------------------------------------
    # 6. Create persistent ChromaDB cosine collection
    # -----------------------------------------------------

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    # Rebuild collection so rerunning the script is deterministic.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=chunk_ids,
        documents=chunk_texts,
        metadatas=metadatas,
        embeddings=embeddings.tolist(),
    )

    assert collection.count() == 18

    # -----------------------------------------------------
    # 7. Demonstrate metadata-filtered refund retrieval
    # -----------------------------------------------------

    query = "How can I get a refund for a wrong food item?"

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]

    assert query_embedding.shape == (EXPECTED_DIMENSION,)

    assert np.isclose(
        np.linalg.norm(query_embedding),
        1.0,
        atol=1e-6,
    )

    filtered_results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=10,
        where={"category": "RF"},
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

   
    # -----------------------------------------------------
    # 8. Prepare retrieval index report
    # -----------------------------------------------------

    returned_ids = filtered_results["ids"][0]
    returned_documents = filtered_results["documents"][0]
    returned_distances = filtered_results["distances"][0]
    returned_metadatas = filtered_results["metadatas"][0]

    # Verify that every returned policy belongs to the RF category.
    assert len(returned_ids) == 3, (
        f"Expected 3 refund policies, found {len(returned_ids)}"
    )
    assert all(
        metadata["category"] == "RF"
        for metadata in returned_metadatas
    ), "Metadata filter returned a non-refund policy."

    report_lines = [
        "# Part D - Task 2: Retrieval Index",
        "",
        "## Index configuration",
        "",
        "- Source file: `data/help_center.json`",
        f"- Policy documents: {len(documents)}",
        f"- Embedding model: `{EMBEDDING_MODEL}`",
        f"- Embedding dimension: {EXPECTED_DIMENSION}",
        "- Embedding normalization: L2 unit normalization",
        "- Vector database: ChromaDB persistent collection",
        "- Distance metric: cosine",
        f"- Chunk size: {CHUNK_SIZE} characters",
        f"- Chunk overlap: {CHUNK_OVERLAP}",
        "",
        "## Document length and chunking audit",
        "",
        f"- Longest original policy text: {longest_policy_text} characters",
        f"- Longest indexed string: {longest_indexed_text} characters",
        f"- Number of resulting chunks: {len(chunks)}",
        "- Each policy remains one self-contained chunk.",
        "",
        "All indexed strings are shorter than the 300-character "
        "chunk size. Further splitting would unnecessarily separate "
        "short, self-contained policy statements.",
        "",
        "## Embedding validation",
        "",
        f"- Embedding matrix shape: `{embeddings.shape}`",
        f"- Minimum vector norm: {norms.min():.10f}",
        f"- Maximum vector norm: {norms.max():.10f}",
        "- All vector norms are within 1e-6 of 1.0.",
        "",
        "## Metadata-filtered refund query",
        "",
        f"- Query: {query}",
        '- Metadata filter: `{"category": "RF"}`',
        f"- Returned result count: {len(returned_ids)}",
        "",
        "| Policy ID | Retrieved policy text | Cosine distance | Cosine similarity |",
        "|---|---|---:|---:|",
    ]

    for policy_id, policy_text, distance in zip(
        returned_ids,
        returned_documents,
        returned_distances,
    ):
        similarity = 1.0 - distance

        # Escape table separators and line breaks for valid Markdown.
        safe_policy_text = (
            policy_text
            .replace("|", "\\|")
            .replace("\n", " ")
        )

        report_lines.append(
            f"| {policy_id} | {safe_policy_text} "
            f"| {distance:.6f} | {similarity:.6f} |"
        )

    report_lines.extend(
        [
            "",
            "## Rebuild instructions",
            "",
            "Run `python -m scripts.partD_build_index` from the "
            "repository root to rebuild the persistent index.",
            "",
            "The generated `chroma_store/` directory is excluded "
            "from Git and can be recreated using this script.",
            "",
        ]
    )

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    REPORT_FILE.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )


    # -----------------------------------------------------
    # 9. Print validation results
    # -----------------------------------------------------

    print("\nRETRIEVAL INDEX BUILD SUCCESSFUL")
    print("--------------------------------")
    print("Policy documents:", len(documents))
    print("Chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimension:", EXPECTED_DIMENSION)
    print("All vector norms valid:", np.allclose(norms, 1.0, atol=1e-6))
    print("ChromaDB collection count:", collection.count())
    print("Distance metric: cosine")
    print("Filtered refund results:", len(returned_ids))
    print("Database location:", CHROMA_DIR)
    print("Report saved:", REPORT_FILE)


if __name__ == "__main__":
    main()
