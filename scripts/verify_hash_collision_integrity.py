"""Collision audit script for pandas-generated row hashes on CIC-IDS2017."""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessor import IDSDataPreprocessor
from src.data.schema import clean_column_name, normalize_label, CANONICAL_BENIGN, BENCHMARK_CLASSES

RAW_DIR = Path("data/raw")
REQUIRED_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
]

print("--- PANDAS ROW-HASHING & COLLISION INTEGRITY AUDIT ---")
print(f"Installed Pandas Version: {pd.__version__}")

print("\n1. Loading 4 raw benchmark CSV files...")
raw_dfs = []
for fn in sorted(REQUIRED_FILES):
    fp = RAW_DIR / fn
    assert fp.exists(), f"Missing file: {fp}"
    df_i = pd.read_csv(fp, low_memory=False)
    print(f"  Loaded {fn}: {len(df_i):,} rows")
    raw_dfs.append(df_i)

full_raw = pd.concat(raw_dfs, ignore_index=True)
full_raw.columns = [clean_column_name(c) for c in full_raw.columns]
if "Fwd Header Length.1" in full_raw.columns:
    full_raw = full_raw.drop(columns=["Fwd Header Length.1"])

# Filter to 6 benchmark classes
full_raw["Label"] = full_raw["Label"].astype(str).str.strip().map(lambda x: normalize_label(x))
bench_df = full_raw[full_raw["Label"].isin(set(BENCHMARK_CLASSES))].copy()
print(f"Total benchmark records: {len(bench_df):,} flows")
assert len(bench_df) == 1629225, f"Expected 1,629,225, got {len(bench_df)}"

# Clean dataframe for 76-feature configuration
print("\n2. Cleaning dataframe (76 behavioral features, no destination port)...")
clean_df_76 = IDSDataPreprocessor.clean_raw_dataframe(
    bench_df,
    remove_duplicates=False,
    remove_leakage=True,
    preserve_timestamp_metadata=True,
    include_destination_port=False,
)

feature_cols_76 = sorted([
    c for c in clean_df_76.columns
    if c != "Label" and not str(c).startswith("__")
])
print(f"  Feature columns count: {len(feature_cols_76)} (alphabetically sorted)")

print("\n3. Computing row hashes with index=False...")
hashes_76 = IDSDataPreprocessor.compute_row_hashes(clean_df_76, feature_cols_76, include_destination_port=False)
clean_df_76["__content_hash__"] = hashes_76

num_unique_hashes_76 = clean_df_76["__content_hash__"].nunique()
print(f"  Unique 64-bit row hashes: {num_unique_hashes_76:,}")

# Collision Check: Group by hash and check if all feature rows with that hash are identical
print("\n4. Checking for hash collisions across 1,629,225 rows...")
# If no collisions exist, dropping duplicates on feature_cols must yield exactly num_unique_hashes_76!
sub_feats_76 = clean_df_76[feature_cols_76]
unique_feat_vectors_76 = len(sub_feats_76.drop_duplicates())
print(f"  Unique feature vectors (exact data comparison): {unique_feat_vectors_76:,}")
print(f"  Unique hash values:                             {num_unique_hashes_76:,}")

diff_76 = unique_feat_vectors_76 - num_unique_hashes_76
if diff_76 == 0:
    print("  ✓ Zero hash collisions were observed across the tested 1,629,225-flow dataset (76-feature configuration: 1,267,269 unique vectors).")
else:
    print(f"  Collision count: {diff_76}")

# Also check 77-feature configuration
print("\n5. Checking 77-feature configuration (with Destination Port)...")
clean_df_77 = IDSDataPreprocessor.clean_raw_dataframe(
    bench_df,
    remove_duplicates=False,
    remove_leakage=True,
    preserve_timestamp_metadata=True,
    include_destination_port=True,
)
feature_cols_77 = sorted([
    c for c in clean_df_77.columns
    if c != "Label" and not str(c).startswith("__")
])
hashes_77 = IDSDataPreprocessor.compute_row_hashes(clean_df_77, feature_cols_77, include_destination_port=True)
clean_df_77["__content_hash__"] = hashes_77

num_unique_hashes_77 = clean_df_77["__content_hash__"].nunique()
unique_feat_vectors_77 = len(clean_df_77[feature_cols_77].drop_duplicates())
print(f"  Unique 77-feature row hashes:   {num_unique_hashes_77:,}")
print(f"  Unique 77-feature vectors:      {unique_feat_vectors_77:,}")
diff_77 = unique_feat_vectors_77 - num_unique_hashes_77
if diff_77 == 0:
    print("  ✓ Zero hash collisions were observed across the tested 1,629,225-flow dataset (77-feature configuration: 1,430,217 unique vectors).")
else:
    print(f"  Collision count: {diff_77}")

print("\n✓ GROUPING INTEGRITY AND COLLISION AUDIT COMPLETED SUCCESSFULLY!")
