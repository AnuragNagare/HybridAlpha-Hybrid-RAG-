"""
vector_store.py
Manages ChromaDB vector store — ingestion and semantic search of filing chunks.
Uses HuggingFace sentence-transformers for local, free embeddings.
"""

import chromadb
from chromadb.config import Settings
from pathlib import Path
from processing.chunker import FilingChunk

# ─── Config ───────────────────────────────────────────────────────────────────

CHROMA_DIR = str(Path("data/chroma_db").resolve())
COLLECTION_NAME = "financial_filings"

# Embedding model — free, local, no API key needed
# BAAI/bge-base-en-v1.5 is excellent for financial text
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"


# ─── Singleton client ─────────────────────────────────────────────────────────

_client = None
_collection = None
_embedding_fn = None


def _get_embedding_function():
    """Load HuggingFace embedding model (cached after first load)."""
    global _embedding_fn
    if _embedding_fn is None:
        print(f"[VECTOR] Loading embedding model: {EMBEDDING_MODEL}")
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
        _embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        print("[VECTOR] Embedding model loaded.")
    return _embedding_fn


def get_collection():
    """Get or create the ChromaDB collection (singleton)."""
    global _client, _collection

    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=_get_embedding_function(),
            metadata={"hnsw:space": "cosine"}  # Cosine similarity for text
        )
        print(f"[VECTOR] Collection '{COLLECTION_NAME}' ready. "
              f"Documents: {_collection.count()}")

    return _collection


def ingest_chunks(chunks: list[FilingChunk], batch_size: int = 50) -> int:
    """
    Add filing chunks to ChromaDB vector store.
    Skips chunks that are already indexed (by chunk_id).

    Args:
        chunks: List of FilingChunk objects from chunker
        batch_size: Number of chunks to embed and insert at once

    Returns:
        Number of new chunks inserted
    """
    collection = get_collection()

    # Get existing IDs to avoid duplicates
    existing = collection.get(include=[])
    existing_ids = set(existing["ids"])

    # Filter to only new chunks
    new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]

    if not new_chunks:
        print("[VECTOR] All chunks already indexed. Skipping.")
        return 0

    print(f"[VECTOR] Indexing {len(new_chunks)} new chunks "
          f"(skipping {len(chunks) - len(new_chunks)} existing)...")

    inserted = 0

    # Insert in batches to avoid memory issues
    for i in range(0, len(new_chunks), batch_size):
        batch = new_chunks[i: i + batch_size]

        ids = [c.chunk_id for c in batch]
        documents = [c.text for c in batch]
        metadatas = [c.to_metadata() for c in batch]

        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )

        inserted += len(batch)
        print(f"[VECTOR] Batch {i // batch_size + 1}: inserted {len(batch)} chunks "
              f"({inserted}/{len(new_chunks)} total)")

    print(f"[VECTOR] Ingestion complete. Total in store: {collection.count()}")
    return inserted


def search(
    query: str,
    ticker: str = None,
    section_filter: str = None,
    top_k: int = 5
) -> list[dict]:
    """
    Semantic search over the vector store.

    Args:
        query: Natural language question
        ticker: Optional — filter results to a specific company e.g. 'AAPL'
        section_filter: Optional — filter to a specific section e.g. 'MD&A'
        top_k: Number of results to return

    Returns:
        List of result dicts with text, metadata, and similarity distance
    """
    collection = get_collection()

    if collection.count() == 0:
        print("[VECTOR] Vector store is empty. Run ingestion first.")
        return []

    # Build optional metadata filters
    where_filter = {}
    if ticker and section_filter:
        where_filter = {
            "$and": [
                {"ticker": {"$eq": ticker.upper()}},
                {"section_name": {"$eq": section_filter}}
            ]
        }
    elif ticker:
        where_filter = {"ticker": {"$eq": ticker.upper()}}
    elif section_filter:
        where_filter = {"section_name": {"$eq": section_filter}}

    # Run the query
    query_params = {
        "query_texts": [query],
        "n_results": min(top_k, collection.count()),
        "include": ["documents", "metadatas", "distances"]
    }
    if where_filter:
        query_params["where"] = where_filter

    results = collection.query(**query_params)

    # Format results
    formatted = []
    for i in range(len(results["ids"][0])):
        formatted.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
            "citation": (
                f"{results['metadatas'][0][i]['ticker']} | "
                f"{results['metadatas'][0][i]['form_type']} | "
                f"{results['metadatas'][0][i]['filing_date']} | "
                f"{results['metadatas'][0][i]['section_name']}"
            )
        })

    return formatted


def get_store_stats() -> dict:
    """Return stats about the current vector store."""
    collection = get_collection()
    count = collection.count()

    stats = {"total_chunks": count}

    if count > 0:
        # Sample metadata to show what's indexed
        sample = collection.get(limit=count, include=["metadatas"])
        tickers = set(m["ticker"] for m in sample["metadatas"])
        sections = set(m["section_name"] for m in sample["metadatas"])
        stats["tickers"] = list(tickers)
        stats["sections"] = list(sections)

    return stats


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from ingestion.edgar_fetcher import fetch_company_filings
    from ingestion.pdf_parser import parse_all_filings
    from processing.chunker import chunk_all_sections

    # Load and chunk
    filings = fetch_company_filings("AAPL", ["10-K", "10-Q"], count_per_type=4)
    sections = parse_all_filings(filings)
    chunks = chunk_all_sections(sections)

    # Ingest into ChromaDB
    ingest_chunks(chunks)

    # Show stats
    print("\n── Vector Store Stats ──")
    stats = get_store_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # Test search
    print("\n── Test Search: 'gross margin trend' ──")
    results = search("gross margin trend", ticker="AAPL", top_k=3)
    for r in results:
        print(f"\n  Citation : {r['citation']}")
        print(f"  Distance : {r['distance']:.4f}")
        print(f"  Preview  : {r['text'][:200]}...")
