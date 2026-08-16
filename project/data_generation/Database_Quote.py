from pathlib import Path
import gc
import json
import shutil
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ============================================================
# 1. Paths and settings
# ============================================================

INPUT_CSV = Path(r"E:\Data_HFT\Quote_1\quote_5stocks.csv")
OUTPUT_DIR = Path(r"E:\Data_HFT\Input\Quote_1_parquet_metrics")

# Lower this value if RAM usage is high.
CHUNK_ROWS = 100_000

# Stop safely before drive E: becomes full.
MIN_FREE_GB = 20

# False saves space because timestamp, date, and symbol are created.
# DATE, TIME_M, and SYM_ROOT will not be stored again in output files.
KEEP_RAW_DATE_TIME_COLUMNS = False

# This sorts only within each chunk.
# It does NOT globally sort the full dataset.
SORT_EACH_CHUNK = False


# ============================================================
# 2. Helper functions
# ============================================================

def get_free_space_gb(path: Path) -> float:
    """Return free disk space on the drive containing path, in GB."""
    disk_root = Path(path.drive + "\\")
    return shutil.disk_usage(disk_root).free / (1024 ** 3)


def parse_date(date_series: pd.Series) -> pd.Series:
    """
    Parse DATE values such as:
    - 20260302
    - 2026-03-02
    """
    raw = (
        date_series.astype("string")
        .str.strip()
        .str.replace(r"\.0+$", "", regex=True)
    )

    parsed = pd.to_datetime(
        raw,
        format="%Y%m%d",
        errors="coerce",
    )

    missing_mask = parsed.isna()

    if missing_mask.any():
        parsed.loc[missing_mask] = pd.to_datetime(
            raw.loc[missing_mask],
            errors="coerce",
        )

    return parsed


def parse_time_m(time_series: pd.Series) -> pd.Series:
    """
    Parse TIME_M values such as:
    - 3:59:00.086729943
    - 09:30:15.123456789
    """
    return (
        time_series.astype("string")
        .str.strip()
        .replace({"": pd.NA, "<NA>": pd.NA})
    )


def make_timestamp(parsed_date: pd.Series, time_m: pd.Series) -> pd.Series:
    """
    Combine DATE and TIME_M into a nanosecond-level timestamp.

    Example:
    DATE   = 2026-03-02
    TIME_M = 4:00:00.004775643
    """
    timestamp_string = (
        parsed_date.dt.strftime("%Y-%m-%d")
        + " "
        + time_m
    )

    return pd.to_datetime(
        timestamp_string,
        errors="coerce",
    )


def add_quote_metrics(chunk: pd.DataFrame) -> pd.DataFrame:
    """
    Add quote-only microstructure metrics.

    Generated columns:
    - quoted_spread
    - relative_spread
    - midquote
    - microprice
    - order_book_imbalance
    - is_valid_quote
    """

    for col in ["BID", "ASK", "BIDSIZ", "ASKSIZ"]:
        chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

    bid = chunk["BID"]
    ask = chunk["ASK"]
    bid_size = chunk["BIDSIZ"]
    ask_size = chunk["ASKSIZ"]

    total_depth = bid_size + ask_size

    valid_quote = (
        bid.notna()
        & ask.notna()
        & bid_size.notna()
        & ask_size.notna()
        & (bid > 0)
        & (ask > 0)
        & (bid_size >= 0)
        & (ask_size >= 0)
        & (ask >= bid)
        & (total_depth > 0)
    )

    chunk["is_valid_quote"] = valid_quote

    # Quoted spread = ask - bid.
    chunk["quoted_spread"] = ask - bid

    # Midquote = average of best bid and ask.
    chunk["midquote"] = (ask + bid) / 2

    # Relative spread = quoted spread / midquote.
    chunk["relative_spread"] = (
        chunk["quoted_spread"] / chunk["midquote"]
    )

    # Microprice weights each price by opposite-side depth.
    chunk["microprice"] = (
        ask * bid_size + bid * ask_size
    ) / total_depth

    # Positive means more bid-side displayed depth.
    chunk["order_book_imbalance"] = (
        bid_size - ask_size
    ) / total_depth

    metric_columns = [
        "quoted_spread",
        "relative_spread",
        "midquote",
        "microprice",
        "order_book_imbalance",
    ]

    # Invalid quotes receive missing metric values.
    chunk.loc[~valid_quote, metric_columns] = np.nan

    return chunk


# ============================================================
# 3. Input and output checks
# ============================================================

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Input CSV file not found:\n{INPUT_CSV}"
    )

if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise RuntimeError(
        f"Output directory is not empty:\n{OUTPUT_DIR}\n\n"
        "Delete the existing output files or change OUTPUT_DIR."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 72)
print("Starting quote CSV to Parquet conversion with quote metrics")
print(f"Input file: {INPUT_CSV}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Rows per chunk: {CHUNK_ROWS:,}")
print("=" * 72)

header = pd.read_csv(
    INPUT_CSV,
    nrows=0,
)

columns = header.columns.tolist()

print("\nDetected columns:")
print(columns)


# ============================================================
# 4. Schema validation
# ============================================================

# Full standard quote schema.
expected_columns = [
    "DATE",
    "TIME_M",
    "EX",
    "SYM_ROOT",
    "SYM_SUFFIX",
    "BID",
    "BIDSIZ",
    "ASK",
    "ASKSIZ",
    "QU_COND",
    "BIDEX",
    "ASKEX",
    "QU_SEQNUM",
    "NATBBO_IND",
    "NASDBBO_IND",
    "QU_CANCEL",
    "QU_SOURCE",
]

# Fields required for timestamp creation and quote metrics.
required_columns = [
    "DATE",
    "TIME_M",
    "SYM_ROOT",
    "BID",
    "BIDSIZ",
    "ASK",
    "ASKSIZ",
]

missing_expected_columns = [
    col for col in expected_columns
    if col not in columns
]

if missing_expected_columns:
    print("\nWarning: standard quote-schema columns not found:")
    print(missing_expected_columns)
    print(
        "The script will continue because these fields are not required "
        "for the selected quote metrics."
    )

missing_required_columns = [
    col for col in required_columns
    if col not in columns
]

if missing_required_columns:
    raise ValueError(
        "\nMissing columns required for conversion and quote metrics:\n"
        f"{missing_required_columns}\n\n"
        f"Available columns:\n{columns}"
    )


# ============================================================
# 5. Read CSV in chunks and write Parquet
# ============================================================

progress_file = OUTPUT_DIR / "_conversion_progress.json"

total_rows = 0
total_chunks = 0
start_time = time.time()

csv_reader = pd.read_csv(
    INPUT_CSV,
    chunksize=CHUNK_ROWS,
    low_memory=False,
    dtype={
        "DATE": "string",
        "TIME_M": "string",
        "SYM_ROOT": "string",
        "SYM_SUFFIX": "string",
    },
)

for chunk_id, chunk in enumerate(csv_reader, start=1):

    free_gb = get_free_space_gb(OUTPUT_DIR)

    if free_gb < MIN_FREE_GB:
        raise RuntimeError(
            f"\nOnly {free_gb:.2f} GB free space remains on drive E:.\n"
            "Conversion stopped safely.\n"
            f"Please keep at least {MIN_FREE_GB} GB available."
        )

    # Create normalized ticker symbol.
    chunk["symbol"] = (
        chunk["SYM_ROOT"]
        .astype("string")
        .str.strip()
        .fillna("UNKNOWN")
    )

    # Create partition date and full timestamp.
    parsed_date = parse_date(chunk["DATE"])
    time_m = parse_time_m(chunk["TIME_M"])

    chunk["date"] = parsed_date.dt.strftime("%Y-%m-%d")
    chunk["timestamp"] = make_timestamp(parsed_date, time_m)

    invalid_date_count = chunk["date"].isna().sum()
    invalid_timestamp_count = chunk["timestamp"].isna().sum()

    if invalid_date_count > 0 or invalid_timestamp_count > 0:
        examples = chunk.loc[
            chunk["date"].isna() | chunk["timestamp"].isna(),
            ["DATE", "TIME_M", "SYM_ROOT"],
        ].head(10)

        raise ValueError(
            "\nFound DATE or TIME_M values that could not be parsed.\n"
            f"Invalid dates in this chunk: {invalid_date_count:,}\n"
            f"Invalid timestamps in this chunk: {invalid_timestamp_count:,}\n"
            f"Examples:\n{examples.to_string(index=False)}"
        )

    chunk["date"] = chunk["date"].astype("string")

    # Add quote-only metrics.
    chunk = add_quote_metrics(chunk)

    # Remove redundant source columns if desired.
    if not KEEP_RAW_DATE_TIME_COLUMNS:
        columns_to_drop = [
            col for col in ["DATE", "TIME_M", "SYM_ROOT"]
            if col in chunk.columns
        ]
        chunk = chunk.drop(columns=columns_to_drop)

    # Optional sort within each chunk only.
    if SORT_EACH_CHUNK:
        sort_columns = ["timestamp"]

        if "QU_SEQNUM" in chunk.columns:
            sort_columns.append("QU_SEQNUM")

        chunk = chunk.sort_values(
            by=sort_columns,
            kind="stable",
        )

    # Write partitioned Parquet files.
    # Example:
    # symbol=AAPL/date=2026-03-02/part-00000001-0.parquet
    arrow_table = pa.Table.from_pandas(
        chunk,
        preserve_index=False,
    )

    pq.write_to_dataset(
        table=arrow_table,
        root_path=str(OUTPUT_DIR),
        partition_cols=["symbol", "date"],
        compression="zstd",
        basename_template=f"part-{chunk_id:08d}-{{i}}.parquet",
    )

    # ========================================================
    # Create and verify one sample after the first chunk only.
    # ========================================================

    if chunk_id == 1:
        sample_columns = [
            "symbol",
            "date",
            "timestamp",
            "BID",
            "ASK",
            "BIDSIZ",
            "ASKSIZ",
            "quoted_spread",
            "relative_spread",
            "midquote",
            "microprice",
            "order_book_imbalance",
            "is_valid_quote",
        ]

        sample_columns = [
            col for col in sample_columns
            if col in chunk.columns
        ]

        sample_df = chunk[sample_columns].head(10).copy()

        print("\n" + "=" * 72)
        print("Sample from the first processed chunk:")
        print(sample_df.to_string(index=False))
        print("=" * 72)

        # Save a single CSV sample.
        sample_csv_path = OUTPUT_DIR / "sample_first_chunk.csv"
        sample_df.to_csv(sample_csv_path, index=False)

        print(f"Sample CSV saved to: {sample_csv_path}")

        # Read back one real Parquet file only.
        generated_parquet_files = sorted(
            OUTPUT_DIR.rglob("*.parquet")
        )

        if not generated_parquet_files:
            raise FileNotFoundError(
                "No Parquet file was found after writing the first chunk."
            )

        first_parquet_file = generated_parquet_files[0]

        # Partition columns are stored in directory names, not file columns.
        parquet_columns = [
            col for col in sample_columns
            if col not in ["symbol", "date"]
        ]

        parquet_sample = pd.read_parquet(
            first_parquet_file,
            columns=parquet_columns,
        ).head(10)

        # Recover partition values from folder names.
        symbol_value = None
        date_value = None

        for parent in first_parquet_file.parents:
            if parent.name.startswith("symbol="):
                symbol_value = parent.name.split("=", 1)[1]

            if parent.name.startswith("date="):
                date_value = parent.name.split("=", 1)[1]

        parquet_sample.insert(0, "symbol", symbol_value)
        parquet_sample.insert(1, "date", date_value)

        print("\nSample read back from the first generated Parquet file:")
        print(f"Parquet file: {first_parquet_file}")
        print(parquet_sample.to_string(index=False))
        print("=" * 72)

        del sample_df
        del parquet_sample

    total_rows += len(chunk)
    total_chunks += 1

    elapsed_minutes = (time.time() - start_time) / 60
    free_gb_after = get_free_space_gb(OUTPUT_DIR)

    progress = {
        "last_completed_chunk": chunk_id,
        "total_rows_written": total_rows,
        "elapsed_minutes": round(elapsed_minutes, 2),
        "free_space_gb": round(free_gb_after, 2),
        "input_csv": str(INPUT_CSV),
        "output_dir": str(OUTPUT_DIR),
    }

    progress_file.write_text(
        json.dumps(progress, indent=2),
        encoding="utf-8",
    )

    print(
        f"Chunk {chunk_id:,} completed | "
        f"Rows: {len(chunk):,} | "
        f"Total rows: {total_rows:,} | "
        f"Free space: {free_gb_after:.1f} GB | "
        f"Elapsed: {elapsed_minutes:.1f} min"
    )

    del chunk
    del arrow_table
    gc.collect()


# ============================================================
# 6. Final summary
# ============================================================

elapsed_minutes = (time.time() - start_time) / 60

print("\n" + "=" * 72)
print("Conversion completed successfully.")
print(f"Total chunks: {total_chunks:,}")
print(f"Total rows: {total_rows:,}")
print(f"Elapsed time: {elapsed_minutes:.1f} minutes")
print(f"Output directory:\n{OUTPUT_DIR}")
print("=" * 72)