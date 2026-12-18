import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from solution.retrieval.retriever import clear_retrieval_cache

from solution.retrieval.loader import (
    load_past_tickets,
    load_module_notes
)

from solution.retrieval.preprocessor import create_documents


# Project paths
BM25_PATH = Path("storage/bm25")
CHROMA_PATH = Path("storage/chroma")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "erp_support_knowledge"


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving error codes and identifiers."""

    return re.findall(
        r"[a-zA-Z0-9_]+(?:-[a-zA-Z0-9_]+)*",
        text.lower()
    )


def build_bm25_index(documents):
    """Build and persist the BM25 keyword index."""

    BM25_PATH.mkdir(parents=True, exist_ok=True)

    tokenized_corpus = [
        tokenize(doc.page_content)
        for doc in documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    index_data = {
        "bm25": bm25,
        "documents": documents,
        "tokenized_corpus": tokenized_corpus
    }

    index_file = BM25_PATH / "index.pkl"

    with index_file.open("wb") as file:
        pickle.dump(index_data, file)

    print(f"BM25 index saved: {index_file}")


def build_vector_index(documents):
    """Build and persist the Chroma vector index."""

    CHROMA_PATH.mkdir(parents=True, exist_ok=True)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    # Rebuild the collection to make indexing repeatable.
    # This prevents duplicate documents on repeated index runs.
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PATH),
        embedding_function=embeddings
    )

    vector_store.reset_collection()

    document_ids = [
        f"{doc.metadata['source_type']}:{doc.metadata['source_id']}"
        for doc in documents
    ]

    vector_store.add_documents(
        documents=documents,
        ids=document_ids
    )

    print(f"Vector index saved: {CHROMA_PATH}")


def build_indexes(
    tickets_path: str,
    modules_path: str
):
    """Run the complete offline indexing pipeline."""

    print("Loading historical tickets...")

    tickets = load_past_tickets(tickets_path)

    print("Loading module notes...")

    notes = load_module_notes(modules_path)

    print("Preparing LangChain documents...")

    documents = create_documents(tickets, notes)

    print(f"Prepared {len(documents)} documents")

    print("Building BM25 index...")

    build_bm25_index(documents)

    print("Building vector index...")

    build_vector_index(documents)

    print("Offline indexing completed successfully!")

    clear_retrieval_cache()
