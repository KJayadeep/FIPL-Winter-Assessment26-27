import pickle
import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

BM25_INDEX_PATH = Path("storage/bm25/index.pkl")
CHROMA_PATH = "storage/chroma"

COLLECTION_NAME = "erp_support_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

RRF_K = 60


def tokenize(text: str) -> list[str]:
    return re.findall(
        r"[a-zA-Z0-9_]+(?:-[a-zA-Z0-9_]+)*",
        text.lower()
    )


@lru_cache(maxsize=1)
def load_bm25_index():
    """Load BM25 index once and reuse it across tickets."""

    if not BM25_INDEX_PATH.exists():
        raise FileNotFoundError(
            "BM25 index not found. Run the index command first."
        )

    with BM25_INDEX_PATH.open("rb") as file:
        index_data = pickle.load(file)

    print("BM25 index loaded into memory.")

    return index_data


@lru_cache(maxsize=1)
def load_embeddings():
    """Initialize the embedding model once per process."""

    print("Loading embedding model into memory...")

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )


@lru_cache(maxsize=1)
def load_vector_store():
    """Initialize Chroma once and reuse the connection."""

    print("Connecting to Chroma vector store...")

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PATH,
        embedding_function=load_embeddings()
    )


def clear_retrieval_cache():
    """Clear cached resources after rebuilding the indexes."""

    load_bm25_index.cache_clear()
    load_embeddings.cache_clear()
    load_vector_store.cache_clear()


def reciprocal_rank_fusion(
    bm25_results: list,
    vector_results: list,
    top_k: int = 5
) -> list[dict]:

    fused = {}

    result_groups = [
        bm25_results,
        vector_results
    ]

    for results in result_groups:
        for rank, document in enumerate(results, start=1):

            metadata = document.metadata
            source_id = metadata["source_id"]
            source_type = metadata["source_type"]

            key = f"{source_type}:{source_id}"

            if key not in fused:
                fused[key] = {
                    "source_id": source_id,
                    "source_type": source_type,
                    "module": metadata.get("module", "unknown"),
                    "resolved_by_role": metadata.get(
                        "resolved_by_role", "unknown"
                    ),
                    "content": document.page_content,
                    "rrf_score": 0.0
                }

            fused[key]["rrf_score"] += 1.0 / (RRF_K + rank)

    ranked = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return ranked[:top_k]


def hybrid_search(query: str, top_k: int = 5) -> list[dict]:
    """Perform cached BM25 + vector retrieval with RRF."""

    # Reuse cached BM25 index
    index_data = load_bm25_index()

    bm25 = index_data["bm25"]
    documents = index_data["documents"]

    # Keyword search
    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    bm25_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    bm25_results = [
        documents[i]
        for i in bm25_indices
        if scores[i] > 0
    ]

    # Reuse cached Chroma vector store and embedding model
    vector_store = load_vector_store()

    vector_results_with_scores = (
        vector_store.similarity_search_with_relevance_scores(
            query,
            k=top_k
        )
    )

    vector_results = [
        document
        for document, score in vector_results_with_scores
    ]

    # Combine rankings
    return reciprocal_rank_fusion(
        bm25_results,
        vector_results,
        top_k=top_k
    )
