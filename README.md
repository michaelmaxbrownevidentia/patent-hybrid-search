# Patent Hybrid Search

A hybrid search system for 17.2M US patents combining semantic vector search (LanceDB) with BM25 keyword search (DuckDB) using Reciprocal Rank Fusion (RRF).

## Overview

This system enables powerful patent search by combining two complementary approaches:

- **Vector Search**: Finds semantically similar patents using Gemini embeddings (768-dim). Catches conceptual matches even without exact keyword overlap.
- **Keyword Search**: BM25 full-text search for precise term matching. Essential for specific technical terminology.
- **Hybrid Mode**: RRF fusion merges both result sets, boosting patents that appear in both while preserving unique finds from each method.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      User Query                              │
│              "machine learning image classification"         │
└─────────────────────┬───────────────────────────────────────┘
                      │
        ┌─────────────┴─────────────┐
        ▼                           ▼
┌───────────────────┐     ┌───────────────────┐
│   Gemini API      │     │   Query Text      │
│   Embed Query     │     │                   │
│   (768-dim)       │     │                   │
└────────┬──────────┘     └────────┬──────────┘
         │                         │
         ▼                         ▼
┌───────────────────┐     ┌───────────────────┐
│     LanceDB       │     │     DuckDB        │
│  Vector Search    │     │   BM25 FTS        │
│   (IVF_PQ)        │     │                   │
│   17.2M patents   │     │  17.2M patents    │
└────────┬──────────┘     └────────┬──────────┘
         │                         │
         └──────────┬──────────────┘
                    ▼
         ┌───────────────────┐
         │    RRF Fusion     │
         │  score = Σ 1/(k+r)│
         │     k = 60        │
         └────────┬──────────┘
                  ▼
         ┌───────────────────┐
         │  Ranked Results   │
         └───────────────────┘
```

## Installation

### Prerequisites

- Python 3.10+
- Google Cloud credentials configured for Vertex AI
- DuckDB database with FTS index (see Data Setup)

### Dependencies

```bash
pip install lancedb duckdb pyarrow google-genai
```

### Environment Setup

Ensure Google Cloud authentication is configured:

```bash
gcloud auth application-default login
```

## Usage

### Command Line

```bash
# Hybrid search (default - recommended)
python search.py "machine learning image classification"

# Vector-only search (semantic similarity)
python search.py "battery technology" --mode vector

# Keyword-only search (BM25 text matching)
python search.py "semiconductor" --mode keyword

# With year filtering
python search.py "neural network" --year-min 2020 --year-max 2024

# Verbose output with ranking details
python search.py "CRISPR gene editing" -v --limit 50
```

### Python API

```python
from search import search, SearchResult

# Basic hybrid search
results = search("quantum computing error correction")

# With options
results = search(
    query="electric vehicle battery",
    mode="hybrid",      # "vector", "keyword", or "hybrid"
    limit=50,
    year_min=2020,
    year_max=2024,
)

# Access result details
for r in results:
    print(f"{r.publication_number} ({r.year})")
    print(f"  RRF Score: {r.rrf_score:.4f}")
    print(f"  Vector Rank: {r.vector_rank}, Distance: {r.vector_distance}")
    print(f"  Keyword Rank: {r.keyword_rank}, BM25 Score: {r.keyword_score}")
```

## Output Format

### Standard Output

```
Query: "machine learning image classification"
Mode: hybrid | Limit: 20
======================================================================
Found 20 results in 15699ms

  1. US-2020286405-A1     (2020)
  2. US-12210969-B2       (2025)
  ...
```

### Verbose Output (-v)

```
  1. US-2020286405-A1     (2020)
     vec: rank=1, dist=0.5227 | rrf=0.0164
  2. US-12210969-B2       (2025)
     kw: rank=1, score=14.26 | rrf=0.0164
  ...

Fusion: 3 in both | 7 vector-only | 10 keyword-only
```

**Column meanings:**
- `vec: rank=N, dist=X` - Position in vector results, cosine distance (lower = more similar)
- `kw: rank=N, score=X` - Position in keyword results, BM25 score (higher = better)
- `rrf=X` - Final Reciprocal Rank Fusion score

## How RRF Fusion Works

Reciprocal Rank Fusion combines results without requiring score normalization:

```
RRF_score(doc) = Σ 1/(k + rank_i)
```

Where:
- `k = 60` (smoothing constant from original RRF paper)
- `rank_i` = document's rank in each result list

**Example:**
- Patent appears at rank 3 in vector search: `1/(60+3) = 0.0159`
- Same patent appears at rank 5 in keyword search: `1/(60+5) = 0.0154`
- Combined RRF score: `0.0159 + 0.0154 = 0.0313` (boosted to top)

Patents appearing in both lists get boosted; unique finds are preserved.

## Data Setup

### Building the LanceDB Index

The vector index must be built from the patent embeddings parquet:

```bash
python build_lancedb.py
```

This creates a ~52GB LanceDB database with:
- IVF_PQ vector index (2048 partitions, 96 sub-vectors)
- BTREE scalar index on year column
- 17.2M patent vectors (768 dimensions each)

Build time: ~2.5 hours

### DuckDB FTS Index

The keyword search uses an existing DuckDB database with BM25 full-text search:
- Path: `/mnt/ssd/patents_fts_indexed.duckdb`
- Table: `patent_text`
- FTS schema: `fts_main_patent_text`

**Important:** DuckDB is always opened in `read_only=True` mode to prevent corruption.

## Configuration

Edit constants in `search.py`:

```python
# Paths
LANCEDB_PATH = Path("/mnt/ssd/patent_hybrid/lancedb")
DUCKDB_PATH = Path("/mnt/ssd/patents_fts_indexed.duckdb")

# Vertex AI
PROJECT_ID = "evidentia-476706"
LOCATION = "us-central1"
EMBEDDING_MODEL = "gemini-embedding-001"

# Search tuning
RRF_K = 60              # RRF smoothing constant
FETCH_MULTIPLIER = 2    # Fetch 2x results for better fusion
NPROBES = 50            # IVF partitions to search
```

## Performance

Typical query times on local SSD:
- Vector search: ~4s (includes Gemini API embedding call)
- Keyword search: ~15-20s (cold), faster with caching
- Hybrid search: ~14s (parallel execution)

## Files

| File | Description |
|------|-------------|
| `search.py` | Main hybrid search module and CLI |
| `build_lancedb.py` | One-time script to build vector index |
| `pipeline.py` | Embedding generation pipeline (batch processing) |
| `extract_abstracts_for_vectordb.py` | Extract abstracts from raw patent data |
| `prepare_batches.py` | Prepare data batches for embedding |

## License

MIT
