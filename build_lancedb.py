#!/usr/bin/env python3
"""
Build LanceDB vector index from patent embeddings.

This script streams the 45.7GB parquet file in batches to avoid memory issues,
then creates IVF_PQ vector index and BTREE scalar index on year.

Usage:
    python build_lancedb.py

Expected time: ~30-45 minutes
"""

import time
from pathlib import Path
import pyarrow.parquet as pq
import lancedb

# =============================================================================
# CONFIGURATION
# =============================================================================

PARQUET_PATH = Path("/mnt/ssd/patent_hybrid/patent_vectors_final.parquet")
LANCEDB_PATH = Path("/mnt/ssd/patent_hybrid/lancedb")
BATCH_SIZE = 50_000  # ~150MB per batch, safe for memory


# =============================================================================
# BUILD
# =============================================================================

def build_index():
    print("=" * 60)
    print("Patent LanceDB Index Builder")
    print("=" * 60)

    # Verify source exists
    if not PARQUET_PATH.exists():
        print(f"ERROR: Source not found: {PARQUET_PATH}")
        return False

    # Get metadata without loading data
    pf = pq.ParquetFile(PARQUET_PATH)
    total_rows = pf.metadata.num_rows
    num_batches = (total_rows + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"\nSource:  {PARQUET_PATH}")
    print(f"Output:  {LANCEDB_PATH}")
    print(f"Rows:    {total_rows:,}")
    print(f"Batches: {num_batches} (@ {BATCH_SIZE:,} rows each)")

    # Create database directory
    LANCEDB_PATH.mkdir(parents=True, exist_ok=True)

    # Connect to LanceDB
    db = lancedb.connect(str(LANCEDB_PATH))

    # -------------------------------------------------------------------------
    # Step 1: Load data in batches
    # -------------------------------------------------------------------------
    print(f"\n{'─' * 60}")
    print("STEP 1: Loading data into LanceDB")
    print(f"{'─' * 60}")

    start = time.time()
    table = None
    rows_loaded = 0

    for i, batch in enumerate(pf.iter_batches(batch_size=BATCH_SIZE)):
        batch_data = batch.to_pylist()

        if table is None:
            # Create table with first batch
            table = db.create_table("patents", batch_data, mode="overwrite")
        else:
            # Add subsequent batches
            table.add(batch_data)

        rows_loaded += len(batch_data)
        elapsed = time.time() - start
        rate = rows_loaded / elapsed if elapsed > 0 else 0
        eta = (total_rows - rows_loaded) / rate if rate > 0 else 0

        print(f"  Batch {i+1:3}/{num_batches}: {rows_loaded:,}/{total_rows:,} "
              f"({100*rows_loaded/total_rows:5.1f}%) | "
              f"{rate:,.0f} rows/s | ETA: {eta/60:.1f}m", end='\r')

    elapsed = time.time() - start
    print(f"\n  Done in {elapsed/60:.1f} minutes ({total_rows/elapsed:,.0f} rows/s)")

    # -------------------------------------------------------------------------
    # Step 2: Create scalar index on year
    # -------------------------------------------------------------------------
    print(f"\n{'─' * 60}")
    print("STEP 2: Creating BTREE index on 'year' column")
    print(f"{'─' * 60}")

    start = time.time()
    table.create_scalar_index("year", index_type="BTREE")
    print(f"  Done in {time.time() - start:.1f}s")

    # -------------------------------------------------------------------------
    # Step 3: Create vector index
    # -------------------------------------------------------------------------
    print(f"\n{'─' * 60}")
    print("STEP 3: Creating IVF_PQ vector index")
    print(f"{'─' * 60}")
    print("  Parameters:")
    print("    - metric: cosine")
    print("    - num_partitions: 2048 (~8,400 vectors each)")
    print("    - num_sub_vectors: 96 (768 dims / 8)")
    print("    - index_type: IVF_PQ")
    print()

    start = time.time()
    table.create_index(
        metric="cosine",
        num_partitions=2048,
        num_sub_vectors=96,
        index_type="IVF_PQ",
        vector_column_name="vector",
        replace=True,
    )
    print(f"  Done in {(time.time() - start)/60:.1f} minutes")

    # -------------------------------------------------------------------------
    # Step 4: Verify
    # -------------------------------------------------------------------------
    print(f"\n{'─' * 60}")
    print("STEP 4: Verification")
    print(f"{'─' * 60}")

    # Check row count
    final_count = len(table)
    print(f"  Table rows: {final_count:,}")

    if final_count != total_rows:
        print(f"  WARNING: Expected {total_rows:,}, got {final_count:,}")
    else:
        print(f"  Row count matches source")

    # List indices
    print(f"  Indices: {table.list_indices()}")

    # Test search with random vector
    print("\n  Test search (random vector, year >= 2020)...")
    import random
    test_vector = [random.random() for _ in range(768)]

    results = (
        table.search(test_vector, vector_column_name="vector")
        .where("year >= 2020", prefilter=True)
        .limit(3)
        .to_list()
    )

    print(f"  Found {len(results)} results:")
    for r in results:
        print(f"    - {r['publication_number']} (year={r['year']}, dist={r['_distance']:.4f})")

    # -------------------------------------------------------------------------
    # Done
    # -------------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("BUILD COMPLETE!")
    print(f"{'=' * 60}")
    print(f"\nLanceDB created at: {LANCEDB_PATH}")

    # Calculate approximate size
    total_size = sum(f.stat().st_size for f in LANCEDB_PATH.rglob("*") if f.is_file())
    print(f"Total size: {total_size / (1024**3):.2f} GB")

    return True


if __name__ == "__main__":
    success = build_index()
    exit(0 if success else 1)
