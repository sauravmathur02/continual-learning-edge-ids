"""Export CIC-IDS2017 flows as tabular CSV files for Edge Impulse Studio (Path A).

Reuses the project's leakage-free 70/15/15 partition (seed 42, 76 features, no
Destination Port) and the Task-1-fitted, frozen RobustScaler + median imputer.
Rows are already imputed and scaled, so Edge Impulse receives exactly the
features the PyTorch models see.

Outputs (default: data/edge_impulse/):
    train/task_1_train.csv   BENIGN + DoS Hulk
    train/task_2_train.csv   BENIGN + PortScan + DDoS
    train/task_3_train.csv   BENIGN + FTP-Patator + SSH-Patator
    test/global_test.csv     all 6 classes, from the held-out test partition
    standalone/features_<class>.txt  one comma-separated row per class for
                                     example-standalone-inferencing-linux
    standalone/expected_labels.json
    preprocessing_params.json  feature order, medians, scaler center/scale
                               (needed on-device to scale raw flow features)
    export_summary.json        per-file class counts

Usage:
    .venv\\Scripts\\python.exe scripts/export_edge_impulse_csv.py
    .venv\\Scripts\\python.exe scripts/export_edge_impulse_csv.py --attack-cap 3000 --benign-cap 1500
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.schema import (  # noqa: E402
    REQUIRED_BENCHMARK_FILES,
    BENCHMARK_CLASSES,
    GLOBAL_IDX_TO_CLASS,
    clean_column_name,
    normalize_label,
)
from src.data.task_manager import ContinualTaskManager  # noqa: E402
from src.utils.logger import setup_logger  # noqa: E402

logger = setup_logger("CL-IDS.EdgeImpulseExport")

# Edge Impulse label strings: lowercase, no spaces, so they are safe in filenames and C++ code.
EI_LABELS = {
    "BENIGN": "benign",
    "DoS Hulk": "dos_hulk",
    "PortScan": "portscan",
    "DDoS": "ddos",
    "FTP-Patator": "ftp_patator",
    "SSH-Patator": "ssh_patator",
}


def sanitize_column(name: str) -> str:
    """Turns 'Flow Bytes/s' into 'flow_bytes_s' so CSV Wizard columns are unambiguous."""
    s = re.sub(r"[^0-9a-zA-Z]+", "_", name.strip()).strip("_").lower()
    return s or "col"


def load_benchmark_pool(raw_dir: Path) -> pd.DataFrame:
    """Loads the 4 benchmark CSVs exactly as scripts/run_phase3_experiments.py does."""
    raw_dfs = []
    for fn in sorted(REQUIRED_BENCHMARK_FILES):
        path = raw_dir / fn
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}")
        logger.info(f"Reading {fn} ...")
        raw_dfs.append(pd.read_csv(path, low_memory=False))
    full_raw = pd.concat(raw_dfs, ignore_index=True)
    full_raw.columns = [clean_column_name(c) for c in full_raw.columns]
    if "Fwd Header Length.1" in full_raw.columns:
        full_raw = full_raw.drop(columns=["Fwd Header Length.1"])
    lbl_col = [c for c in full_raw.columns if c.lower() == "label"][0]
    full_raw["Label"] = full_raw[lbl_col].apply(lambda x: normalize_label(str(x)))
    return full_raw[full_raw["Label"].isin(set(BENCHMARK_CLASSES))].copy()


def sample_per_class(X: np.ndarray, y: np.ndarray, caps: dict, rng: np.random.RandomState):
    """Random sample without replacement, capped per class index."""
    keep = []
    for cls_idx in sorted(np.unique(y)):
        idx = np.where(y == cls_idx)[0]
        cap = caps.get(GLOBAL_IDX_TO_CLASS[int(cls_idx)], len(idx))
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    return X[keep], y[keep]


def to_frame(X: np.ndarray, y: np.ndarray, columns: list) -> pd.DataFrame:
    df = pd.DataFrame(X, columns=columns)
    df["label"] = [EI_LABELS[GLOBAL_IDX_TO_CLASS[int(i)]] for i in y]
    return df


def write_csv(df: pd.DataFrame, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6g")
    counts = df["label"].value_counts().sort_index().to_dict()
    logger.info(f"Wrote {path} ({len(df)} rows): {counts}")
    return {"rows": len(df), "class_counts": {k: int(v) for k, v in counts.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/edge_impulse")
    parser.add_argument("--attack-cap", type=int, default=4000, help="Max training rows per attack class")
    parser.add_argument("--benign-cap", type=int, default=2000, help="Max BENIGN training rows per task file")
    parser.add_argument("--test-attack-cap", type=int, default=800, help="Max test rows per attack class")
    parser.add_argument("--test-benign-cap", type=int, default=1500, help="Max BENIGN test rows")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = PROJECT_ROOT / args.raw_dir
    out_dir = PROJECT_ROOT / args.out_dir
    rng = np.random.RandomState(args.seed)

    bench_df = load_benchmark_pool(raw_dir)
    logger.info(f"Benchmark pool: {len(bench_df):,} flows")

    # Same partition settings as the primary 76-feature experiment.
    tm = ContinualTaskManager(test_size=0.15, val_size=0.15, random_seed=42)
    tasks = tm.build_global_partitions_and_tasks(
        bench_df, include_destination_port=False, remove_duplicates=False
    )
    pre = tm.preprocessor
    feature_cols = list(pre.feature_columns)
    ei_cols = [sanitize_column(c) for c in feature_cols]
    if len(set(ei_cols)) != len(ei_cols):
        raise RuntimeError("Column sanitization produced duplicate names.")
    logger.info(f"Feature count: {len(feature_cols)}")

    summary = {"seed": args.seed, "num_features": len(feature_cols), "files": {}}

    # Training files, one per continual-learning task.
    train_caps = {c: args.attack_cap for c in BENCHMARK_CLASSES}
    train_caps["BENIGN"] = args.benign_cap
    for task_id in (1, 2, 3):
        split = tasks[task_id]
        Xs, ys = sample_per_class(split.X_train, split.y_train, train_caps, rng)
        path = out_dir / "train" / f"task_{task_id}_train.csv"
        summary["files"][str(path.relative_to(PROJECT_ROOT))] = write_csv(to_frame(Xs, ys, ei_cols), path)

    # Test file from the global held-out partition (never seen in training).
    X_test, y_test = tm.fixed_test_sets["global"]
    test_caps = {c: args.test_attack_cap for c in BENCHMARK_CLASSES}
    test_caps["BENIGN"] = args.test_benign_cap
    Xt, yt = sample_per_class(X_test, y_test, test_caps, rng)
    test_path = out_dir / "test" / "global_test.csv"
    summary["files"][str(test_path.relative_to(PROJECT_ROOT))] = write_csv(to_frame(Xt, yt, ei_cols), test_path)

    # One raw-feature row per class for the C++ standalone inferencing test.
    standalone_dir = out_dir / "standalone"
    standalone_dir.mkdir(parents=True, exist_ok=True)
    expected = {}
    for cls_idx in sorted(np.unique(yt)):
        label = EI_LABELS[GLOBAL_IDX_TO_CLASS[int(cls_idx)]]
        row = Xt[np.where(yt == cls_idx)[0][0]]
        fname = f"features_{label}.txt"
        (standalone_dir / fname).write_text(",".join(f"{v:.6g}" for v in row) + "\n", encoding="utf-8")
        expected[fname] = label
    (standalone_dir / "expected_labels.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")

    # Preprocessing parameters: required on-device before calling run_classifier().
    params = {
        "description": (
            "On-device preprocessing for raw CIC-IDS2017 flow features: replace NaN/inf with median, "
            "then x_scaled = (x - center) / scale. Feature order must match 'features'."
        ),
        "scaler": type(pre.scaler).__name__,
        "features": [
            {
                "index": i,
                "name": feature_cols[i],
                "ei_column": ei_cols[i],
                "median": float(pre.median_impute_values[feature_cols[i]]),
                "center": float(pre.scaler.center_[i]),
                "scale": float(pre.scaler.scale_[i]),
            }
            for i in range(len(feature_cols))
        ],
        "labels_alphabetical": sorted(EI_LABELS.values()),
    }
    (out_dir / "preprocessing_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (out_dir / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Done. Files are in {out_dir}")


if __name__ == "__main__":
    main()
