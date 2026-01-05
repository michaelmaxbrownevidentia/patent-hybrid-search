#!/usr/bin/env python3
"""
Patent Embedding Pipeline - Vertex AI Version

Uses Vertex AI's embed_content API (separate quota pool from AI Studio).
Each input batch (100K patents) becomes one output parquet file.
Uses 2 concurrent API calls for ~2x speedup.

Usage:
    python pipeline.py status    # Show progress
    python pipeline.py run       # Process all batches
    python pipeline.py test      # Test with first batch only
    python pipeline.py merge     # Combine results into final parquet
"""

import sys
import json
import time
import duckdb
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# =============================================================================
# CONFIGURATION
# =============================================================================

BATCHES_DIR = Path('/mnt/ssd/patent_hybrid/batches_100k')
RESULTS_DIR = Path('/mnt/ssd/patent_hybrid/results')
SOURCE_PARQUET = Path('/mnt/ssd/patent_hybrid/patent_abstracts.parquet')
FINAL_OUTPUT = Path('/mnt/ssd/patent_hybrid/patent_vectors_final.parquet')

# Vertex AI config
PROJECT_ID = "evidentia-476706"
LOCATION = "us-central1"
MODEL = "gemini-embedding-001"

# Processing config
TEXTS_PER_CALL = 250     # Max texts per API call
CONCURRENT_CALLS = 2     # Number of parallel API calls
MAX_RETRIES = 10         # Max retries per API call


# =============================================================================
# CLIENT
# =============================================================================

def get_client():
    """Get Vertex AI client."""
    from google import genai
    return genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION
    )


# =============================================================================
# HELPERS
# =============================================================================

def get_all_batches():
    """Get sorted list of all batch files."""
    return sorted(BATCHES_DIR.glob("batch_*.jsonl"))


def get_done_batches():
    """Get set of batch indices that have results."""
    done = set()
    for f in RESULTS_DIR.glob("batch_*_vectors.parquet"):
        try:
            idx = int(f.stem.replace("batch_", "").replace("_vectors", ""))
            done.add(idx)
        except ValueError:
            pass
    return done


def load_batch_texts(batch_file: Path) -> list:
    """Load texts from batch JSONL file. Returns list of (key, text) tuples."""
    items = []
    with open(batch_file) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                key = rec.get("key")
                text = rec.get("request", {}).get("content", {}).get("parts", [{}])[0].get("text", "")
                if key and text:
                    items.append((key, text))
            except (json.JSONDecodeError, KeyError, IndexError):
                pass
    return items


def _save_checkpoint(checkpoint_file, results):
    """Save checkpoint as parquet (fast & compact vs JSON)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.table({
        "publication_number": [r["key"] for r in results],
        "vector": [r["vector"] for r in results]
    })
    pq.write_table(table, checkpoint_file, compression='zstd')


def embed_chunk_with_retry(client, chunk_texts, config):
    """
    Embed one chunk with exponential backoff retry.
    Returns list of vectors on success, raises Exception on failure.
    """
    retry_delay = 1

    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.embed_content(
                model=MODEL,
                contents=chunk_texts,
                config=config
            )
            return [list(emb.values) for emb in response.embeddings]

        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                raise  # Re-raise on last attempt

            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                wait_time = min(retry_delay * (2 ** attempt), 300)
                time.sleep(wait_time)
            else:
                time.sleep(retry_delay)

    raise Exception("Max retries exceeded")


# =============================================================================
# PROCESS ONE BATCH
# =============================================================================

def process_batch(batch_idx: int, batch_file: Path) -> bool:
    """Process one batch file (100K patents) into one output parquet."""
    from google.genai.types import EmbedContentConfig

    client = get_client()
    config = EmbedContentConfig(output_dimensionality=768)

    print(f"\n{'='*60}")
    print(f"BATCH {batch_idx}: {batch_file.name}")
    print(f"{'='*60}")

    # Check for partial progress (parquet checkpoint - fast & small)
    checkpoint_file = RESULTS_DIR / f"batch_{batch_idx:03d}_checkpoint.parquet"
    results = []
    start_idx = 0

    if checkpoint_file.exists():
        try:
            import pyarrow.parquet as pq
            table = pq.read_table(checkpoint_file)
            keys = table.column("publication_number").to_pylist()
            vectors = table.column("vector").to_pylist()
            results = [{"key": k, "vector": list(v)} for k, v in zip(keys, vectors)]
            start_idx = len(results)
            print(f"Resuming from checkpoint: {start_idx:,} embeddings done")
        except:
            pass

    # Load texts
    print(f"\nLoading texts...")
    items = load_batch_texts(batch_file)
    total = len(items)
    print(f"  {total:,} patents to process ({CONCURRENT_CALLS} concurrent calls)")

    if not items:
        print("  No texts found!")
        return False

    # Create all chunks from where we left off
    chunks = []
    for i in range(start_idx, total, TEXTS_PER_CALL):
        chunk_end = min(i + TEXTS_PER_CALL, total)
        chunk_items = items[i:chunk_end]
        chunks.append(chunk_items)

    if not chunks:
        print("  All chunks already processed!")
    else:
        print(f"  {len(chunks)} API calls needed")

    # Process chunks in waves of CONCURRENT_CALLS
    wave_count = 0
    last_checkpoint_results = len(results)

    with ThreadPoolExecutor(max_workers=CONCURRENT_CALLS) as executor:
        for wave_start in range(0, len(chunks), CONCURRENT_CALLS):
            wave = chunks[wave_start:wave_start + CONCURRENT_CALLS]

            # Submit all chunks in this wave
            futures = []
            for chunk_items in wave:
                chunk_texts = [text for _, text in chunk_items]
                future = executor.submit(
                    embed_chunk_with_retry, client, chunk_texts, config
                )
                futures.append((future, chunk_items))

            # Collect results in order (maintains correct ordering)
            for future, chunk_items in futures:
                try:
                    vectors = future.result(timeout=600)  # 10 min timeout per call
                    for j, (key, _) in enumerate(chunk_items):
                        results.append({"key": key, "vector": vectors[j]})
                except Exception as e:
                    print(f"\n  Error: {e}")
                    print(f"  Saving checkpoint at {len(results):,} results...")
                    _save_checkpoint(checkpoint_file, results)
                    return False

            wave_count += 1

            # Progress
            pct = len(results) / total * 100
            print(f"  {len(results):6,}/{total:,} ({pct:5.1f}%)", end='\r')

            # Checkpoint every ~10K results
            if len(results) - last_checkpoint_results >= 10000:
                _save_checkpoint(checkpoint_file, results)
                last_checkpoint_results = len(results)

    print(f"  {len(results):6,}/{total:,} (100.0%)")

    # Save to parquet (fast - metadata added during merge)
    print(f"\nSaving to parquet...")
    output_parquet = RESULTS_DIR / f"batch_{batch_idx:03d}_vectors.parquet"

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table({
            "publication_number": [r["key"] for r in results],
            "vector": [r["vector"] for r in results]
        })
        pq.write_table(table, output_parquet, compression='zstd')

        if checkpoint_file.exists():
            checkpoint_file.unlink()

        final_size = output_parquet.stat().st_size / (1024 * 1024)
        print(f"  Saved: {output_parquet.name} ({final_size:.1f} MB)")

        return True

    except Exception as e:
        print(f"  Save failed: {e}")
        return False


# =============================================================================
# COMMANDS
# =============================================================================

def cmd_status():
    """Show current progress."""
    batches = get_all_batches()
    done = get_done_batches()

    total = len(batches)
    completed = len(done)
    remaining = total - completed

    # Count patents per batch from first file
    if batches:
        patents_per_batch = len(load_batch_texts(batches[0]))
    else:
        patents_per_batch = 100000

    print(f"Input:     {BATCHES_DIR}")
    print(f"Output:    {RESULTS_DIR}")
    print()
    print(f"Total batches:  {total}")
    print(f"Completed:      {completed}")
    print(f"Remaining:      {remaining}")
    print(f"Progress:       {completed/total*100:.1f}%" if total > 0 else "N/A")

    if remaining > 0:
        # ~30 min per batch with 2 concurrent calls
        est_hours = remaining * 0.5
        est_cost = remaining * patents_per_batch * 240 / 1e6 * 0.15
        print(f"\nEstimate: ~{est_hours:.0f} hours, ~${est_cost:.0f}")


def cmd_run():
    """Process all remaining batches."""
    RESULTS_DIR.mkdir(exist_ok=True)

    batches = get_all_batches()
    total = len(batches)

    print(f"Using Vertex AI (project: {PROJECT_ID})")
    print(f"Concurrent API calls: {CONCURRENT_CALLS}")
    print(f"Press Ctrl+C to stop (can resume later)\n")

    while True:
        done = get_done_batches()

        # Find next batch to process
        next_batch = None
        next_idx = None
        for batch_file in batches:
            try:
                idx = int(batch_file.stem.replace("batch_", ""))
            except ValueError:
                continue
            if idx not in done:
                next_batch = batch_file
                next_idx = idx
                break

        if next_batch is None:
            break

        print(f"Progress: {len(done)}/{total} batches complete")

        success = process_batch(next_idx, next_batch)

        if success:
            print(f"\n>>> Batch {next_idx} completed! {len(done)+1}/{total}")
        else:
            print(f"\n>>> Batch {next_idx} failed. Will retry on next run.")
            print("    Waiting 60s before continuing...")
            time.sleep(60)

    print("\n" + "=" * 60)
    print("ALL BATCHES COMPLETE!")
    print("=" * 60)
    print("\nRun 'python pipeline.py merge' to combine results.")


def cmd_test():
    """Test with first incomplete batch."""
    RESULTS_DIR.mkdir(exist_ok=True)

    batches = get_all_batches()
    if not batches:
        print("No batch files found!")
        return

    done = get_done_batches()

    # Find first incomplete
    for batch_file in batches:
        try:
            idx = int(batch_file.stem.replace("batch_", ""))
        except ValueError:
            continue
        if idx not in done:
            print(f"TEST MODE: Using Vertex AI (project: {PROJECT_ID})")
            print(f"Concurrent API calls: {CONCURRENT_CALLS}\n")
            success = process_batch(idx, batch_file)
            if success:
                print("\n>>> TEST PASSED!")
            else:
                print("\n>>> TEST FAILED!")
            return

    print("All batches already complete!")


def cmd_merge():
    """Merge all result parquets into final output with metadata."""
    print("Merging all results...")

    result_files = list(RESULTS_DIR.glob("batch_*_vectors.parquet"))
    print(f"Batch files: {len(result_files)}")

    if not result_files:
        print("No result files to merge!")
        return

    con = duckdb.connect()
    con.execute("SET memory_limit='10GB'")
    con.execute("SET threads=4")
    con.execute("SET preserve_insertion_order=false")

    count = con.execute(f"""
        SELECT COUNT(*) FROM read_parquet('{RESULTS_DIR}/batch_*_vectors.parquet')
    """).fetchone()[0]
    print(f"Total vectors: {count:,}")

    print(f"Adding metadata from {SOURCE_PARQUET.name}...")
    print(f"Writing {FINAL_OUTPUT.name}...")

    # Join with source to add publication_date and year
    # Use subquery with DISTINCT to reduce memory pressure (avoids DISTINCT ON + ORDER BY)
    con.execute(f"""
        COPY (
            SELECT
                v.publication_number,
                m.publication_date,
                m.year,
                v.vector
            FROM (
                SELECT DISTINCT publication_number, vector
                FROM read_parquet('{RESULTS_DIR}/batch_*_vectors.parquet')
            ) v
            LEFT JOIN read_parquet('{SOURCE_PARQUET}') m
                ON v.publication_number = m.publication_number
        ) TO '{FINAL_OUTPUT}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    final_count = con.execute(f"""
        SELECT COUNT(*) FROM read_parquet('{FINAL_OUTPUT}')
    """).fetchone()[0]

    size_gb = FINAL_OUTPUT.stat().st_size / (1024**3)
    con.close()

    print(f"\nDONE!")
    print(f"  Output:  {FINAL_OUTPUT}")
    print(f"  Records: {final_count:,}")
    print(f"  Size:    {size_gb:.2f} GB")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nCommands: status, run, test, merge")
        sys.exit(0)

    cmd = sys.argv[1].lower()

    if cmd == "status":
        cmd_status()
    elif cmd == "run":
        cmd_run()
    elif cmd == "test":
        cmd_test()
    elif cmd == "merge":
        cmd_merge()
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
