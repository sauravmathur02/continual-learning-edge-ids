"""Writes data/demo/demo_test_flows.csv: real CIC-IDS2017 flows from the held-out
test partition (never used in training), in raw CICFlowMeter format with a Label
column, for uploading on the dashboard's Attack Detection page.

Usage: .venv\\Scripts\\python.exe scripts/export_demo_test_csv.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.preprocessor import IDSDataPreprocessor  # noqa: E402
from src.data.schema import BENCHMARK_CLASSES, is_leakage_column  # noqa: E402
from src.data.task_manager import ContinualTaskManager  # noqa: E402
from scripts.export_edge_impulse_csv import load_benchmark_pool  # noqa: E402

PER_CLASS = 100

bench = load_benchmark_pool(ROOT / "data" / "raw")
tm = ContinualTaskManager(test_size=0.15, val_size=0.15, random_seed=42)
tm.build_global_partitions_and_tasks(bench, include_destination_port=False, remove_duplicates=False)

# Same cleaning and hashing as the task manager, but keep Destination Port for display.
clean = IDSDataPreprocessor.clean_raw_dataframe(
    bench, remove_duplicates=False, remove_leakage=True,
    preserve_timestamp_metadata=False, include_destination_port=True)
clean = clean[clean["Label"].isin(set(BENCHMARK_CLASSES))]
feat76 = sorted(c for c in clean.columns
                if c != "Label" and not str(c).startswith("__") and not is_leakage_column(c, False))
clean["__h"] = IDSDataPreprocessor.compute_row_hashes(clean, feat76, include_destination_port=False)
test = clean[clean["__h"].isin(tm.test_hashes)]

rng = np.random.RandomState(7)
parts = []
for label in BENCHMARK_CLASSES:
    rows = test[test["Label"] == label]
    parts.append(rows.iloc[rng.choice(len(rows), size=min(PER_CLASS, len(rows)), replace=False)])
demo = pd.concat(parts).sample(frac=1.0, random_state=7).drop(columns="__h")

out = ROOT / "data" / "demo" / "demo_test_flows.csv"
out.parent.mkdir(parents=True, exist_ok=True)
demo.to_csv(out, index=False)
print(f"Wrote {out}: {len(demo)} rows, {demo['Label'].value_counts().to_dict()}")
