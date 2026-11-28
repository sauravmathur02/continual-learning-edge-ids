"""Sample dataset generator for CIC-IDS2017 continual learning benchmarking.

Generates statistically grounded synthetic benchmark CSVs matching the schema,
realistic attack dynamics, and dirty data artifacts (NaN, Inf, duplicates)
for Task 1, Task 2, and Task 3.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.data.schema import (
    FEATURE_NAMES,
    CANONICAL_BENIGN,
    CANONICAL_DOS_HULK,
    CANONICAL_PORTSCAN,
    CANONICAL_DDOS,
    CANONICAL_FTP_PATATOR,
    CANONICAL_SSH_PATATOR,
    TASK_DEFINITIONS,
)


def generate_synthetic_ids_data(
    num_samples_per_class: int = 500,
    task_id: int = 1,
    dirty_fraction: float = 0.05,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generates synthetic network flow records according to CIC-IDS2017 structure.

    Args:
        num_samples_per_class: Number of flow samples for each class in the task.
        task_id: Task index (1, 2, or 3).
        dirty_fraction: Fraction of rows to inject NaN, Inf, and duplicate values.
        random_seed: Random seed for reproducibility.

    Returns:
        pd.DataFrame with realistic flow features and dirty data edge-cases.
    """
    rng = np.random.RandomState(random_seed)
    task_info = TASK_DEFINITIONS.get(task_id)
    if not task_info:
        raise ValueError(f"Invalid task_id {task_id}. Must be 1, 2, or 3.")

    classes = task_info["classes"]
    records = []

    for cls in classes:
        n = num_samples_per_class
        base_features = {}

        # Synthesize realistic attack behavioral profiles
        if cls == CANONICAL_BENIGN:
            dest_port = rng.choice([80, 443, 53, 8080, rng.randint(1024, 65535)], size=n)
            flow_duration = rng.exponential(scale=50000, size=n)
            fwd_pkts = rng.poisson(lam=10, size=n) + 1
            bwd_pkts = rng.poisson(lam=12, size=n) + 1
            syn_flags = rng.binomial(n=1, p=0.05, size=n)
            fwd_iat_mean = rng.uniform(10, 5000, size=n)
            bwd_iat_mean = rng.uniform(10, 5000, size=n)
            flow_bytes_sec = (fwd_pkts * 120 + bwd_pkts * 600) / (flow_duration + 1.0) * 1e6

        elif cls == CANONICAL_DOS_HULK:
            # High frequency flood to port 80/443, massive forward packets
            dest_port = rng.choice([80, 443], size=n)
            flow_duration = rng.uniform(500, 10000, size=n)
            fwd_pkts = rng.poisson(lam=150, size=n) + 50
            bwd_pkts = rng.poisson(lam=5, size=n)
            syn_flags = rng.binomial(n=1, p=0.4, size=n)
            fwd_iat_mean = rng.uniform(0.1, 10, size=n)
            bwd_iat_mean = rng.uniform(50, 500, size=n)
            flow_bytes_sec = (fwd_pkts * 400) / (flow_duration + 1.0) * 1e6

        elif cls == CANONICAL_PORTSCAN:
            # Rapid scans across high ports, minimal packets, zero bwd packets, high SYN
            dest_port = rng.randint(1, 65535, size=n)
            flow_duration = rng.uniform(1, 500, size=n)
            fwd_pkts = rng.choice([1, 2], size=n)
            bwd_pkts = np.zeros(n, dtype=int)
            syn_flags = np.ones(n, dtype=int)
            fwd_iat_mean = rng.uniform(0.01, 1.0, size=n)
            bwd_iat_mean = np.zeros(n)
            flow_bytes_sec = (fwd_pkts * 40) / (flow_duration + 1.0) * 1e6

        elif cls == CANONICAL_DDOS:
            # Distributed volumetric flood, varied ports, large packet bursts
            dest_port = rng.choice([80, 53, 443], size=n)
            flow_duration = rng.uniform(100, 20000, size=n)
            fwd_pkts = rng.poisson(lam=200, size=n) + 80
            bwd_pkts = rng.poisson(lam=2, size=n)
            syn_flags = rng.binomial(n=1, p=0.8, size=n)
            fwd_iat_mean = rng.uniform(0.05, 5, size=n)
            bwd_iat_mean = rng.uniform(100, 1000, size=n)
            flow_bytes_sec = (fwd_pkts * 500) / (flow_duration + 1.0) * 1e6

        elif cls == CANONICAL_FTP_PATATOR:
            # Brute force login attempts on FTP (port 21)
            dest_port = np.full(n, 21)
            flow_duration = rng.uniform(2000, 15000, size=n)
            fwd_pkts = rng.poisson(lam=18, size=n) + 6
            bwd_pkts = rng.poisson(lam=15, size=n) + 5
            syn_flags = rng.binomial(n=1, p=0.1, size=n)
            fwd_iat_mean = rng.uniform(20, 200, size=n)
            bwd_iat_mean = rng.uniform(20, 200, size=n)
            flow_bytes_sec = (fwd_pkts * 80 + bwd_pkts * 90) / (flow_duration + 1.0) * 1e6

        elif cls == CANONICAL_SSH_PATATOR:
            # Brute force login attempts on SSH (port 22)
            dest_port = np.full(n, 22)
            flow_duration = rng.uniform(3000, 25000, size=n)
            fwd_pkts = rng.poisson(lam=25, size=n) + 10
            bwd_pkts = rng.poisson(lam=22, size=n) + 8
            syn_flags = rng.binomial(n=1, p=0.1, size=n)
            fwd_iat_mean = rng.uniform(30, 300, size=n)
            bwd_iat_mean = rng.uniform(30, 300, size=n)
            flow_bytes_sec = (fwd_pkts * 110 + bwd_pkts * 120) / (flow_duration + 1.0) * 1e6
        else:
            dest_port = np.full(n, 80)
            flow_duration = rng.uniform(100, 1000, size=n)
            fwd_pkts = np.ones(n)
            bwd_pkts = np.ones(n)
            syn_flags = np.zeros(n)
            fwd_iat_mean = np.ones(n)
            bwd_iat_mean = np.ones(n)
            flow_bytes_sec = np.ones(n)

        # Assemble full 78 features with realistic correlations
        data_cls = {}
        for feat in FEATURE_NAMES:
            if feat == "Destination Port":
                data_cls[feat] = dest_port.astype(float)
            elif feat == "Flow Duration":
                data_cls[feat] = flow_duration
            elif feat == "Total Fwd Packets":
                data_cls[feat] = fwd_pkts.astype(float)
            elif feat == "Total Backward Packets":
                data_cls[feat] = bwd_pkts.astype(float)
            elif feat == "SYN Flag Count":
                data_cls[feat] = syn_flags.astype(float)
            elif feat == "Fwd IAT Mean":
                data_cls[feat] = fwd_iat_mean
            elif feat == "Bwd IAT Mean":
                data_cls[feat] = bwd_iat_mean
            elif feat == "Flow Bytes/s":
                data_cls[feat] = flow_bytes_sec
            elif feat == "Flow Packets/s":
                data_cls[feat] = (fwd_pkts + bwd_pkts) / (flow_duration + 1e-5) * 1e6
            else:
                # Generate realistic non-negative continuous values
                mean_val = max(1.0, rng.uniform(5.0, 500.0))
                std_val = max(0.5, mean_val * 0.4)
                data_cls[feat] = np.maximum(0.0, rng.normal(mean_val, std_val, size=n))

        # Add target label (sometimes with surrounding whitespace as in raw CSVs)
        label_variants = [cls, f" {cls} ", cls.lower()]
        data_cls["Label"] = rng.choice(label_variants, size=n)

        # Add typical raw identifier columns (which our cleaner must drop)
        data_cls["Flow ID"] = [f"192.168.10.{i}-192.168.10.1-{cls}" for i in range(n)]
        data_cls["Source IP"] = [f"192.168.10.{rng.randint(2, 250)}" for _ in range(n)]
        data_cls["Destination IP"] = [f"172.16.0.{rng.randint(1, 10)}" for _ in range(n)]
        data_cls["Timestamp"] = [f"07/07/2017 {rng.randint(8, 17)}:{rng.randint(0, 59)}:00" for _ in range(n)]

        df_cls = pd.DataFrame(data_cls)
        records.append(df_cls)

    df_full = pd.concat(records, ignore_index=True)

    # Inject dirty data: NaNs, Infinities, and Duplicate rows
    num_dirty = int(len(df_full) * dirty_fraction)
    if num_dirty > 0:
        # Inject NaNs
        nan_indices = rng.choice(df_full.index, size=num_dirty // 3, replace=False)
        nan_feat = rng.choice(FEATURE_NAMES)
        df_full.loc[nan_indices, nan_feat] = np.nan

        # Inject +inf and -inf (as frequently seen in Flow Bytes/s)
        inf_indices = rng.choice(df_full.index, size=num_dirty // 3, replace=False)
        df_full.loc[inf_indices, "Flow Bytes/s"] = np.inf

        # Inject duplicate rows
        dup_indices = rng.choice(df_full.index, size=num_dirty // 3, replace=False)
        duplicates = df_full.loc[dup_indices].copy()
        df_full = pd.concat([df_full, duplicates], ignore_index=True)

    # Shuffle the dataset
    df_full = df_full.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    return df_full


def create_all_benchmark_samples(
    samples_dir: str = "data/samples",
    samples_per_class: int = 400,
    random_seed: int = 42,
) -> Dict[str, str]:
    """Generates and writes sample benchmark CSVs for Tasks 1, 2, and 3.

    Returns:
        Dict mapping task key to created CSV path.
    """
    out_dir = Path(samples_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    created_paths = {}

    for task_id in [1, 2, 3]:
        df = generate_synthetic_ids_data(
            num_samples_per_class=samples_per_class,
            task_id=task_id,
            dirty_fraction=0.03,
            random_seed=random_seed + task_id,
        )
        file_path = out_dir / f"cicids2017_task{task_id}_sample.csv"
        df.to_csv(str(file_path), index=False)
        created_paths[f"task_{task_id}"] = str(file_path)

    return created_paths


def generate_full_benchmark_pool(
    samples_per_class: int = 300,
    dirty_fraction: float = 0.02,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generates a combined pool of all 6 benchmark classes for global partitioning tests.

    NOTE: Exclusively for unit tests and pipeline integrity verification.
    """
    dfs = []
    # Generate Task 1, 2, and 3 components
    for t_id in [1, 2, 3]:
        df = generate_synthetic_ids_data(
            num_samples_per_class=samples_per_class,
            task_id=t_id,
            dirty_fraction=dirty_fraction,
            random_seed=random_seed + t_id * 10,
        )
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    return combined.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)


