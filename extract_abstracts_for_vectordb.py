#!/usr/bin/env python3
"""
Safe extraction of patent abstracts for vector database creation.

SAFETY FEATURES:
- read_only=True (cannot corrupt source DB)
- Uses COPY TO (streams to disk, not memory)
- Year-by-year chunking for progress visibility
- Parquet output (compressed, efficient for embedding pipelines)

Output: /mnt/ssd/patent_abstracts/ directory with Parquet files
"""

import duckdb
import os
from pathlib import Path
from datetime import datetime

# Configuration
DB_PATH = '/mnt/ssd/patents_fts_indexed.duckdb'
OUTPUT_DIR = Path('/mnt/ssd/patent_abstracts')
OUTPUT_COMBINED = Path('/mnt/ssd/patent_abstracts.parquet')

def extract_by_year():
    """Extract abstracts year-by-year for progress visibility."""

    OUTPUT_DIR.mkdir(exist_ok=True)

    # CRITICAL: read_only=True - NON-NEGOTIABLE
    con = duckdb.connect(DB_PATH, read_only=True)

    print(f"[{datetime.now()}] Connected to database (read-only)")

    # Get year range
    years = con.sql("""
        SELECT DISTINCT _year_idx as year
        FROM patent_text
        WHERE abstract_en IS NOT NULL AND abstract_en != ''
        ORDER BY year
    """).fetchall()

    years = [y[0] for y in years if y[0] is not None]
    print(f"[{datetime.now()}] Found {len(years)} years to process: {min(years)} to {max(years)}")

    total_exported = 0

    for year in years:
        output_file = OUTPUT_DIR / f"abstracts_{year}.parquet"

        # Count for this year (safety check)
        count = con.sql(f"""
            SELECT COUNT(*) FROM patent_text
            WHERE _year_idx = {year}
            AND abstract_en IS NOT NULL AND abstract_en != ''
        """).fetchone()[0]

        if count == 0:
            print(f"[{datetime.now()}] Year {year}: 0 patents, skipping")
            continue

        # Stream to Parquet using COPY TO (does NOT load into memory)
        con.execute(f"""
            COPY (
                SELECT
                    publication_number,
                    publication_date,
                    abstract_en,
                    _year_idx as year
                FROM patent_text
                WHERE _year_idx = {year}
                AND abstract_en IS NOT NULL AND abstract_en != ''
            ) TO '{output_file}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)

        total_exported += count
        file_size_mb = output_file.stat().st_size / (1024 * 1024)
        print(f"[{datetime.now()}] Year {year}: {count:,} patents -> {output_file.name} ({file_size_mb:.1f} MB)")

    con.close()

    print(f"\n[{datetime.now()}] COMPLETE: Exported {total_exported:,} patents to {OUTPUT_DIR}")
    return total_exported


def combine_to_single_file():
    """Combine year files into single Parquet (optional, after extraction)."""

    # CRITICAL: read_only=True - NON-NEGOTIABLE
    con = duckdb.connect(DB_PATH, read_only=True)

    print(f"[{datetime.now()}] Creating combined Parquet file...")

    # Count first
    count = con.sql("""
        SELECT COUNT(*) FROM patent_text
        WHERE abstract_en IS NOT NULL AND abstract_en != ''
    """).fetchone()[0]

    print(f"[{datetime.now()}] Exporting {count:,} patents to single file...")

    # Stream to single Parquet
    con.execute(f"""
        COPY (
            SELECT
                publication_number,
                publication_date,
                abstract_en,
                _year_idx as year
            FROM patent_text
            WHERE abstract_en IS NOT NULL AND abstract_en != ''
            ORDER BY publication_date DESC
        ) TO '{OUTPUT_COMBINED}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    con.close()

    file_size_gb = OUTPUT_COMBINED.stat().st_size / (1024 * 1024 * 1024)
    print(f"[{datetime.now()}] COMPLETE: {OUTPUT_COMBINED} ({file_size_gb:.2f} GB)")


def verify_extraction():
    """Verify extracted data without touching source DB."""

    if OUTPUT_COMBINED.exists():
        target = str(OUTPUT_COMBINED)
    else:
        target = str(OUTPUT_DIR / "*.parquet")

    con = duckdb.connect(":memory:")

    print(f"\n=== VERIFICATION ===")
    print(f"Reading from: {target}")

    con.sql(f"""
        SELECT
            COUNT(*) as total_patents,
            MIN(year) as min_year,
            MAX(year) as max_year,
            AVG(LENGTH(abstract_en)) as avg_abstract_len
        FROM read_parquet('{target}')
    """).show()

    print("\nSample records:")
    con.sql(f"""
        SELECT publication_number, year, LEFT(abstract_en, 100) as abstract_preview
        FROM read_parquet('{target}')
        LIMIT 5
    """).show()

    con.close()


if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("PATENT ABSTRACT EXTRACTION FOR VECTOR DATABASE")
    print("=" * 60)
    print(f"Source: {DB_PATH}")
    print(f"Output: {OUTPUT_DIR} (year files) or {OUTPUT_COMBINED} (single file)")
    print()

    if len(sys.argv) > 1:
        if sys.argv[1] == "combined":
            combine_to_single_file()
        elif sys.argv[1] == "verify":
            verify_extraction()
        else:
            print("Usage: python extract_abstracts_for_vectordb.py [combined|verify]")
            print("  (no args) = extract by year")
            print("  combined  = single combined file")
            print("  verify    = check extracted data")
    else:
        extract_by_year()
