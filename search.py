#!/usr/bin/env python3
"""
Patent Hybrid Search - Vector + Keyword with RRF Fusion

Combines LanceDB vector search (semantic similarity) with DuckDB BM25
keyword search using Reciprocal Rank Fusion for optimal results.

Usage:
    python search.py "machine learning image classification"
    python search.py "battery technology" --mode keyword
    python search.py "neural network" --year-min 2020 --limit 50
    python search.py "semiconductor" -v  # verbose with scores

Modes:
    vector  - Pure semantic similarity (Gemini embeddings)
    keyword - Pure BM25 text matching
    hybrid  - RRF fusion of both (default)
"""

import sys
import time
import argparse
from dataclasses import dataclass
from typing import Optional, Literal
from pathlib import Path

import lancedb
import duckdb

# =============================================================================
# CONFIGURATION
# =============================================================================

LANCEDB_PATH = Path("/mnt/ssd/patent_hybrid/lancedb")
DUCKDB_PATH = Path("/mnt/ssd/patents_fts_indexed.duckdb")

# Vertex AI config (for query embedding)
PROJECT_ID = "evidentia-476706"
LOCATION = "us-central1"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768

# Search config
RRF_K = 60                    # RRF smoothing constant (standard value)
FETCH_MULTIPLIER = 2          # Fetch 2x results for better fusion coverage
NPROBES = 50                  # IVF partitions to search (higher = better recall)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class SearchResult:
    """A single search result with ranking metadata."""
    publication_number: str
    rrf_score: float
    vector_rank: Optional[int] = None
    vector_distance: Optional[float] = None
    keyword_rank: Optional[int] = None
    keyword_score: Optional[float] = None
    year: Optional[int] = None
    publication_date: Optional[int] = None


# =============================================================================
# EMBEDDING
# =============================================================================

_embedding_client = None


def get_embedding_client():
    """Get Vertex AI client (lazy initialization)."""
    global _embedding_client
    if _embedding_client is None:
        from google import genai
        _embedding_client = genai.Client(
            vertexai=True,
            project=PROJECT_ID,
            location=LOCATION,
        )
    return _embedding_client


def embed_query(query: str) -> list[float]:
    """
    Embed query text using Gemini embedding model.

    Uses task_type="RETRIEVAL_QUERY" for optimized query embeddings
    (different from document embeddings which use RETRIEVAL_DOCUMENT).
    """
    from google.genai.types import EmbedContentConfig

    client = get_embedding_client()
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[query],
        config=EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIM,
            task_type="RETRIEVAL_QUERY",
        ),
    )
    return list(response.embeddings[0].values)


# =============================================================================
# VECTOR SEARCH (LanceDB)
# =============================================================================

_lance_table = None


def get_lance_table():
    """Get LanceDB table (lazy initialization)."""
    global _lance_table
    if _lance_table is None:
        if not LANCEDB_PATH.exists():
            raise FileNotFoundError(
                f"LanceDB not found at {LANCEDB_PATH}. "
                "Run 'python build_lancedb.py' first."
            )
        db = lancedb.connect(str(LANCEDB_PATH))
        _lance_table = db.open_table("patents")
    return _lance_table


def vector_search(
    query_vector: list[float],
    limit: int = 100,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
) -> list[dict]:
    """
    Search LanceDB by vector similarity.

    Args:
        query_vector: 768-dim query embedding
        limit: Max results to return
        year_min: Minimum year (inclusive)
        year_max: Maximum year (inclusive)

    Returns:
        List of {publication_number, _distance, year, publication_date}
    """
    table = get_lance_table()

    search = (
        table.search(query_vector, vector_column_name="vector")
        .metric("cosine")
        .nprobes(NPROBES)
        .limit(limit)
    )

    # Apply year filter (pre-filter for efficiency)
    filters = []
    if year_min is not None:
        filters.append(f"year >= {year_min}")
    if year_max is not None:
        filters.append(f"year <= {year_max}")

    if filters:
        search = search.where(" AND ".join(filters), prefilter=True)

    return search.to_list()


# =============================================================================
# KEYWORD SEARCH (DuckDB BM25)
# =============================================================================

def keyword_search(
    query: str,
    limit: int = 100,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
) -> list[dict]:
    """
    Search DuckDB using BM25 full-text search.

    CRITICAL: Opens database in read_only mode to prevent corruption!

    Args:
        query: Search query text
        limit: Max results to return
        year_min: Minimum year (inclusive)
        year_max: Maximum year (inclusive)

    Returns:
        List of {publication_number, score, year, publication_date}
    """
    # Escape single quotes in query to prevent SQL injection
    safe_query = query.replace("'", "''")

    # Build year filter
    year_filter = ""
    if year_min is not None:
        year_filter += f" AND _year_idx >= {year_min}"
    if year_max is not None:
        year_filter += f" AND _year_idx <= {year_max}"

    sql = f"""
        SELECT
            publication_number,
            fts_main_patent_text.match_bm25(
                publication_number,
                '{safe_query}'
            ) as score,
            _year_idx as year,
            publication_date
        FROM patent_text
        WHERE score IS NOT NULL {year_filter}
        ORDER BY score DESC
        LIMIT {limit}
    """

    # CRITICAL: Always open read_only to prevent corruption of 1.2TB database
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)

    try:
        result = con.execute(sql).fetchall()
        columns = ["publication_number", "score", "year", "publication_date"]
        return [dict(zip(columns, row)) for row in result]
    finally:
        con.close()


# =============================================================================
# RRF FUSION
# =============================================================================

def rrf_fusion(
    vector_results: list[dict],
    keyword_results: list[dict],
    k: int = RRF_K,
) -> list[SearchResult]:
    """
    Merge results using Reciprocal Rank Fusion.

    RRF score = sum(1 / (k + rank)) for each list where doc appears

    This is a rank-based fusion method that doesn't require score normalization.
    k=60 is the standard constant from the original RRF paper.

    Args:
        vector_results: Results from vector search
        keyword_results: Results from keyword search
        k: RRF smoothing constant (default 60)

    Returns:
        List of SearchResult sorted by RRF score descending
    """
    scores: dict[str, float] = {}
    metadata: dict[str, SearchResult] = {}

    # Process vector results
    for rank, doc in enumerate(vector_results, 1):
        pub_num = doc["publication_number"]
        scores[pub_num] = 1 / (k + rank)
        metadata[pub_num] = SearchResult(
            publication_number=pub_num,
            rrf_score=0,  # Set below
            vector_rank=rank,
            vector_distance=doc.get("_distance"),
            year=doc.get("year"),
            publication_date=doc.get("publication_date"),
        )

    # Process keyword results
    for rank, doc in enumerate(keyword_results, 1):
        pub_num = doc["publication_number"]
        scores[pub_num] = scores.get(pub_num, 0) + 1 / (k + rank)

        if pub_num in metadata:
            # Document found in both sources
            metadata[pub_num].keyword_rank = rank
            metadata[pub_num].keyword_score = doc.get("score")
        else:
            # Document only in keyword results
            metadata[pub_num] = SearchResult(
                publication_number=pub_num,
                rrf_score=0,
                keyword_rank=rank,
                keyword_score=doc.get("score"),
                year=doc.get("year"),
                publication_date=doc.get("publication_date"),
            )

    # Set final RRF scores and sort
    for pub_num, score in scores.items():
        metadata[pub_num].rrf_score = score

    return sorted(metadata.values(), key=lambda x: x.rrf_score, reverse=True)


# =============================================================================
# HYBRID SEARCH API
# =============================================================================

def search(
    query: str,
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid",
    limit: int = 20,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
) -> list[SearchResult]:
    """
    Search patents using vector, keyword, or hybrid mode.

    Args:
        query: Search query text
        mode: "vector", "keyword", or "hybrid" (default)
        limit: Number of results to return
        year_min: Minimum publication year (inclusive)
        year_max: Maximum publication year (inclusive)

    Returns:
        List of SearchResult sorted by relevance
    """
    fetch_limit = limit * FETCH_MULTIPLIER

    if mode == "vector":
        # Pure vector search
        query_vector = embed_query(query)
        results = vector_search(query_vector, fetch_limit, year_min, year_max)
        return [
            SearchResult(
                publication_number=r["publication_number"],
                rrf_score=1 / (RRF_K + i + 1),
                vector_rank=i + 1,
                vector_distance=r.get("_distance"),
                year=r.get("year"),
                publication_date=r.get("publication_date"),
            )
            for i, r in enumerate(results)
        ][:limit]

    elif mode == "keyword":
        # Pure BM25 keyword search
        results = keyword_search(query, fetch_limit, year_min, year_max)
        return [
            SearchResult(
                publication_number=r["publication_number"],
                rrf_score=1 / (RRF_K + i + 1),
                keyword_rank=i + 1,
                keyword_score=r.get("score"),
                year=r.get("year"),
                publication_date=r.get("publication_date"),
            )
            for i, r in enumerate(results)
        ][:limit]

    else:
        # Hybrid: RRF fusion of vector + keyword
        query_vector = embed_query(query)

        vector_results = vector_search(query_vector, fetch_limit, year_min, year_max)
        keyword_results = keyword_search(query, fetch_limit, year_min, year_max)

        # Handle empty results gracefully
        if not vector_results and not keyword_results:
            return []

        if not vector_results:
            # Fall back to keyword-only
            return search(query, mode="keyword", limit=limit,
                         year_min=year_min, year_max=year_max)

        if not keyword_results:
            # Fall back to vector-only
            return search(query, mode="vector", limit=limit,
                         year_min=year_min, year_max=year_max)

        fused = rrf_fusion(vector_results, keyword_results)
        return fused[:limit]


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Patent Hybrid Search - Vector + Keyword with RRF Fusion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python search.py "machine learning image classification"
  python search.py "electric vehicle battery" --mode keyword
  python search.py "semiconductor" --year-min 2020 --year-max 2024
  python search.py "neural network" -v --limit 50
        """
    )
    parser.add_argument("query", help="Search query text")
    parser.add_argument("-m", "--mode", choices=["vector", "keyword", "hybrid"],
                        default="hybrid", help="Search mode (default: hybrid)")
    parser.add_argument("-l", "--limit", type=int, default=20,
                        help="Number of results (default: 20)")
    parser.add_argument("--year-min", type=int, help="Minimum publication year")
    parser.add_argument("--year-max", type=int, help="Maximum publication year")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Show detailed ranking scores")

    args = parser.parse_args()

    # Header
    print(f"\nQuery: \"{args.query}\"")
    print(f"Mode: {args.mode} | Limit: {args.limit}", end="")
    if args.year_min or args.year_max:
        year_range = f"{args.year_min or '...'}-{args.year_max or '...'}"
        print(f" | Years: {year_range}", end="")
    print("\n" + "=" * 70)

    # Execute search
    start = time.time()
    try:
        results = search(
            args.query,
            mode=args.mode,
            limit=args.limit,
            year_min=args.year_min,
            year_max=args.year_max,
        )
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        sys.exit(1)

    elapsed = (time.time() - start) * 1000

    print(f"Found {len(results)} results in {elapsed:.0f}ms\n")

    if not results:
        print("No results found.")
        return

    # Display results
    for i, r in enumerate(results, 1):
        year_str = str(r.year) if r.year else "N/A"
        print(f"{i:3}. {r.publication_number:<20} ({year_str})")

        if args.verbose:
            parts = []
            if r.vector_rank is not None:
                dist_str = f"{r.vector_distance:.4f}" if r.vector_distance else "N/A"
                parts.append(f"vec: rank={r.vector_rank}, dist={dist_str}")
            if r.keyword_rank is not None:
                score_str = f"{r.keyword_score:.2f}" if r.keyword_score else "N/A"
                parts.append(f"kw: rank={r.keyword_rank}, score={score_str}")
            parts.append(f"rrf={r.rrf_score:.4f}")
            print(f"     {' | '.join(parts)}")

    # Summary
    if args.verbose and args.mode == "hybrid":
        both = sum(1 for r in results if r.vector_rank and r.keyword_rank)
        vec_only = sum(1 for r in results if r.vector_rank and not r.keyword_rank)
        kw_only = sum(1 for r in results if r.keyword_rank and not r.vector_rank)
        print(f"\nFusion: {both} in both | {vec_only} vector-only | {kw_only} keyword-only")


if __name__ == "__main__":
    main()
