#!/usr/bin/env python3
"""Stream patents from parquet to JSONL batch files."""

import json
import duckdb
from pathlib import Path

SOURCE = Path('/mnt/ssd/patent_hybrid/patent_abstracts.parquet')
OUTPUT_DIR = Path('/mnt/ssd/patent_hybrid/batches_100k')
BATCH_SIZE = 100_000


def fix_duplicate_abstract(text):
    """Fix abstracts where text is repeated (e.g., 'Foo bar. Foo bar.' -> 'Foo bar.')"""
    if not text or len(text) < 100:
        return text
    mid = len(text) // 2
    if text[:mid] == text[mid:]:
        return text[:mid].strip()
    for offset in range(-5, 6):
        adj_mid = mid + offset
        if 0 < adj_mid < len(text):
            if text[:adj_mid].strip() == text[adj_mid:].strip():
                return text[:adj_mid].strip()
    return text


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    con = duckdb.connect()

    # Count total
    total = con.execute(f"""
        SELECT COUNT(*) FROM read_parquet('{SOURCE}')
        WHERE abstract_en IS NOT NULL AND abstract_en != ''
    """).fetchone()[0]
    print(f"Total: {total:,} patents -> {(total-1)//BATCH_SIZE + 1} files")

    # Stream with cursor
    cursor = con.execute(f"""
        SELECT publication_number, abstract_en
        FROM read_parquet('{SOURCE}')
        WHERE abstract_en IS NOT NULL AND abstract_en != ''
        ORDER BY publication_number
    """)

    batch_num = 0
    count = 0
    f = None
    duplicates_fixed = 0

    while True:
        row = cursor.fetchone()
        if row is None:
            break

        # New file every BATCH_SIZE rows
        if count % BATCH_SIZE == 0:
            if f:
                f.close()
                print(f"  batch_{batch_num-1:03d}.jsonl done")
            f = open(OUTPUT_DIR / f"batch_{batch_num:03d}.jsonl", 'w')
            batch_num += 1

        pub_num, abstract = row
        clean = fix_duplicate_abstract(abstract)
        if clean != abstract:
            duplicates_fixed += 1

        record = {
            "key": pub_num,
            "request": {
                "output_dimensionality": 768,
                "content": {"parts": [{"text": clean}]}
            }
        }
        f.write(json.dumps(record) + '\n')
        count += 1

        if count % 1_000_000 == 0:
            print(f"  {count:,} / {total:,}")

    if f:
        f.close()
        print(f"  batch_{batch_num-1:03d}.jsonl done")

    con.close()
    print(f"\nDone! {batch_num} files, {duplicates_fixed:,} duplicates fixed")


if __name__ == "__main__":
    main()
