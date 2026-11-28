"""Inspection script for official CIC-IDS2017 CSV files in data/raw/.
Performs streaming inspection of:
- Encodings
- Headers and feature columns
- Row counts
- Full label distributions (streaming chunks)
- Timestamps format and range
- Missing and infinite values
- Exact duplicates
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import time
import json
import numpy as np
import pandas as pd
from collections import Counter

from src.data.schema import (
    OFFICIAL_CICIDS2017_CSV_FILES,
    REQUIRED_BENCHMARK_FILES,
    BENCHMARK_CLASSES,
    clean_column_name,
    normalize_label,
)

RAW_DIR = Path("data/raw")


def test_file_encoding(file_path: Path):
    """Determines working encodings and checks for non-ascii characters."""
    encodings_to_try = ["utf-8", "cp1252", "latin1", "iso-8859-1"]
    working_encoding = None

    for enc in encodings_to_try:
        try:
            with open(file_path, "r", encoding=enc) as f:
                # Read first 50 lines to check
                for _ in range(50):
                    f.readline()
            working_encoding = enc
            break
        except Exception:
            continue

    # Now verify if whole file can be decoded with utf-8 or if fallback is needed
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for _ in range(1000):
                line = f.readline()
                if not line:
                    break
        full_utf8_compat = True
    except UnicodeDecodeError:
        full_utf8_compat = False

    return working_encoding, full_utf8_compat


def inspect_single_csv(file_path: Path):
    print(f"\n=======================================================")
    print(f"Inspecting: {file_path.name}")
    print(f"File size: {file_path.stat().st_size / (1024*1024):.2f} MB")
    print(f"=======================================================")

    working_enc, utf8_compat = test_file_encoding(file_path)
    encoding_used = "utf-8" if utf8_compat else working_enc
    print(f"Encoding detected: working={working_enc}, full_utf8_compatible={utf8_compat} (using {encoding_used})")

    # Read header and first few lines
    header_df = pd.read_csv(file_path, nrows=5, encoding=encoding_used, low_memory=False)
    raw_columns = list(header_df.columns)
    cleaned_columns = [clean_column_name(c) for c in raw_columns]

    print(f"Total raw columns: {len(raw_columns)}")
    # Find label column and timestamp column
    label_col_raw = None
    timestamp_col_raw = None
    dest_port_col_raw = None

    for orig, cleaned in zip(raw_columns, cleaned_columns):
        if cleaned.lower() == "label":
            label_col_raw = orig
        elif cleaned.lower() == "timestamp":
            timestamp_col_raw = orig
        elif cleaned.lower() in ("destination port", "dst port"):
            dest_port_col_raw = orig

    print(f"Raw Label column name: '{label_col_raw}' (cleaned: '{clean_column_name(label_col_raw) if label_col_raw else None}')")
    print(f"Raw Timestamp column name: '{timestamp_col_raw}' (cleaned: '{clean_column_name(timestamp_col_raw) if timestamp_col_raw else None}')")
    print(f"Raw Destination Port column name: '{dest_port_col_raw}' (cleaned: '{clean_column_name(dest_port_col_raw) if dest_port_col_raw else None}')")

    # Streaming pass to compute:
    # 1. Total row count
    # 2. Label distribution across the ENTIRE file
    # 3. Missing values in Label & Timestamp
    # 4. Timestamp samples and min/max
    # 5. Nan / Inf counts in numerical columns
    # 6. Duplicates sample
    chunk_size = 100000
    total_rows = 0
    raw_label_counts = Counter()
    normalized_label_counts = Counter()
    timestamp_samples = []
    min_timestamp = None
    max_timestamp = None
    total_nans = 0
    total_infs = 0
    sample_duplicate_count = 0

    t0 = time.time()
    # Read in chunks
    for chunk_idx, chunk in enumerate(pd.read_csv(file_path, chunksize=chunk_size, encoding=encoding_used, low_memory=False)):
        chunk_len = len(chunk)
        total_rows += chunk_len

        # Label counting
        if label_col_raw in chunk.columns:
            lbl_series = chunk[label_col_raw].astype(str)
            for val, cnt in lbl_series.value_counts().items():
                raw_label_counts[val] += cnt
                norm_lbl = normalize_label(val)
                normalized_label_counts[norm_lbl] += cnt

        # Timestamp analysis
        if timestamp_col_raw in chunk.columns:
            ts_series = chunk[timestamp_col_raw].dropna().astype(str)
            if len(ts_series) > 0:
                if len(timestamp_samples) < 5:
                    timestamp_samples.extend(ts_series.iloc[:5].tolist())
                # Try parsing sample
                try:
                    ts_dt = pd.to_datetime(ts_series, errors="coerce")
                    valid_dt = ts_dt.dropna()
                    if len(valid_dt) > 0:
                        chunk_min = valid_dt.min()
                        chunk_max = valid_dt.max()
                        if min_timestamp is None or chunk_min < min_timestamp:
                            min_timestamp = chunk_min
                        if max_timestamp is None or chunk_max > max_timestamp:
                            max_timestamp = chunk_max
                except Exception:
                    pass

        # Check NaNs and Infs in numeric features
        # Clean columns for numeric check
        clean_chunk = chunk.copy()
        clean_chunk.columns = [clean_column_name(c) for c in clean_chunk.columns]
        num_cols = [c for c in clean_chunk.columns if c != "Label" and not c.startswith("__") and c.lower() != "timestamp"]
        for c in num_cols:
            s = pd.to_numeric(clean_chunk[c], errors="coerce")
            nan_cnt = s.isna().sum()
            inf_cnt = np.isinf(s).sum()
            total_nans += nan_cnt
            total_infs += inf_cnt

        # Check duplicate rows inside chunk as representative indicator
        sample_duplicate_count += chunk.duplicated().sum()

    elapsed = time.time() - t0
    print(f"Total rows: {total_rows:,} (processed in {elapsed:.2f}s)")
    print(f"Duplicate rows detected (within chunks): {sample_duplicate_count:,}")
    print(f"Total NaNs across numeric features: {total_nans:,}")
    print(f"Total Infs across numeric features: {total_infs:,}")
    print(f"Timestamp samples: {timestamp_samples[:3]}")
    print(f"Timestamp range: min={min_timestamp}, max={max_timestamp}")

    print("\nActual Raw Label Distributions:")
    for lbl, cnt in raw_label_counts.most_common():
        norm = normalize_label(lbl)
        print(f"  - '{lbl}' -> normalized: '{norm}': {cnt:,} rows ({cnt/total_rows*100:.2f}%)")

    return {
        "filename": file_path.name,
        "size_mb": round(file_path.stat().st_size / (1024*1024), 2),
        "total_rows": total_rows,
        "working_encoding": working_encoding if 'working_encoding' in locals() else working_enc,
        "encoding_used": encoding_used,
        "raw_column_count": len(raw_columns),
        "raw_columns": raw_columns,
        "cleaned_columns": cleaned_columns,
        "raw_label_column": label_col_raw,
        "raw_timestamp_column": timestamp_col_raw,
        "raw_dest_port_column": dest_port_col_raw,
        "raw_labels": dict(raw_label_counts),
        "normalized_labels": dict(normalized_label_counts),
        "timestamp_samples": timestamp_samples[:3],
        "timestamp_min": str(min_timestamp) if min_timestamp is not None else None,
        "timestamp_max": str(max_timestamp) if max_timestamp is not None else None,
        "total_nans": int(total_nans),
        "total_infs": int(total_infs),
        "chunk_duplicate_rows": int(sample_duplicate_count),
    }


def main():
    csv_files = sorted(list(RAW_DIR.glob("*.csv")))
    print(f"Found {len(csv_files)} CSV files in {RAW_DIR}:")
    for f in csv_files:
        is_req = f.name in REQUIRED_BENCHMARK_FILES
        print(f"  - {f.name} ({f.stat().st_size / (1024*1024):.2f} MB) [{'REQUIRED' if is_req else 'OPTIONAL'}]")

    results = {}
    for f in csv_files:
        info = inspect_single_csv(f)
        results[f.name] = info

    # Overall target class verification
    all_normalized_labels = set()
    for f_info in results.values():
        all_normalized_labels.update(f_info["normalized_labels"].keys())

    print("\n" + "=" * 80)
    print("TARGET CLASS COVERAGE VERIFICATION ACROSS DATASET:")
    print("=" * 80)
    for target_class in BENCHMARK_CLASSES:
        present = target_class in all_normalized_labels
        # Find which files contain it
        found_in = [
            fname for fname, info in results.items()
            if target_class in info["normalized_labels"]
        ]
        total_samples = sum(info["normalized_labels"].get(target_class, 0) for info in results.values())
        print(f"  [{'PRESENT' if present else 'MISSING'}] Class: '{target_class}' | Total Rows: {total_samples:,} | Files: {found_in}")

    # Check 4 required files specifically
    print("\n" + "=" * 80)
    print("REQUIRED 4 BENCHMARK FILES VERIFICATION:")
    print("=" * 80)
    all_req_present = True
    for req_file in sorted(list(REQUIRED_BENCHMARK_FILES)):
        if req_file in results:
            print(f"  [OK] {req_file} (Rows: {results[req_file]['total_rows']:,})")
        else:
            print(f"  [MISSING] {req_file}")
            all_req_present = False

    # Save output to experiments/reports/raw_dataset_audit.json
    out_dir = Path("experiments/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "raw_dataset_audit.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nDetailed raw dataset inspection saved to: {out_file}")


if __name__ == "__main__":
    main()
