"""Schema definition, label normalization, task definitions, and dataset provenance for CIC-IDS2017."""

import re
from typing import Dict, List, Set, Optional, Tuple

# ==============================================================================
# DATASET PROVENANCE & RESEARCH INTEGRITY CONSTANTS
# ==============================================================================
PROVENANCE_SYNTHETIC_BENCHMARK = "SYNTHETIC_BENCHMARK_TEST_ONLY"
PROVENANCE_REAL_CICIDS2017 = "REAL_CICIDS2017_VERIFIED"
PROVENANCE_UNKNOWN = "UNKNOWN"

REAL_DATASET_READY = "VERIFIED_READY"
REAL_DATASET_MISSING = "AWAITING_MANUAL_DOWNLOAD"
REAL_DATASET_PARTIAL = "PARTIAL_FILES_PRESENT"

# Official 8 CSV filenames from the University of New Brunswick (UNB) CIC-IDS2017 dataset
OFFICIAL_CICIDS2017_CSV_FILES: Dict[str, str] = {
    "Monday-WorkingHours.pcap_ISCX.csv": "Benign only",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "BWeb / Patator (FTP-Patator, SSH-Patator)",
    "Wednesday-workingHours.pcap_ISCX.csv": "DoS / Heartbleed (DoS Hulk, GoldenEye, slowloris, Slowhttptest)",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "Web Attacks (Brute Force, XSS, Sql Injection)",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "Infiltration",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "Botnet (ARES)",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "PortScan",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "DDoS (LOIC)",
}

# The subset of official files strictly required for our 3-task continual benchmark
REQUIRED_BENCHMARK_FILES: Set[str] = {
    "Wednesday-workingHours.pcap_ISCX.csv",              # Task 1 (DoS Hulk, BENIGN)
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",  # Task 2 (PortScan, BENIGN)
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",      # Task 2 (DDoS, BENIGN)
    "Tuesday-WorkingHours.pcap_ISCX.csv",               # Task 3 (FTP-Patator, SSH-Patator, BENIGN)
}

# ==============================================================================
# LEAKAGE AND IDENTIFIER ELIMINATION
# ==============================================================================
# Columns to strictly remove to prevent identifier leakage and spurious correlations
LEAKAGE_COLUMNS: Set[str] = {
    "flow id",
    "source ip",
    "src ip",
    "source port",
    "src port",
    "destination ip",
    "dst ip",
    "external ip",
    "unnamed: 0",
}

# Metadata columns preserved for chronological ordering/grouping but excluded from model features
METADATA_COLUMNS: Set[str] = {
    "timestamp",
    "__timestamp__",
    "__content_hash__",
    "__group_id__",
}

PORT_FEATURE_CANDIDATES: Set[str] = {
    "destination port",
    "dst port",
    "dest port",
}

# Target column candidate names
TARGET_COLUMN_CANDIDATES: List[str] = ["label", "label_class", "class", "target"]

# Duplicate column names and aliases created during CSV export/parsing
DUPLICATE_COLUMN_PAIRS: List[Tuple[str, str]] = [
    ("Fwd Header Length", "Fwd Header Length.1"),
]

# ==============================================================================
# CANONICAL BENCHMARK LABELS & FIXED GLOBAL MAPPING
# ==============================================================================
CANONICAL_BENIGN = "BENIGN"
CANONICAL_DOS_HULK = "DoS Hulk"
CANONICAL_PORTSCAN = "PortScan"
CANONICAL_DDOS = "DDoS"
CANONICAL_FTP_PATATOR = "FTP-Patator"
CANONICAL_SSH_PATATOR = "SSH-Patator"

# Fixed, immutable global 6-class order for all sequential continual learning tasks.
# Output dimension of the neural network is strictly 6.
BENCHMARK_CLASSES: List[str] = [
    CANONICAL_BENIGN,        # Class Index 0
    CANONICAL_DOS_HULK,      # Class Index 1
    CANONICAL_PORTSCAN,      # Class Index 2
    CANONICAL_DDOS,          # Class Index 3
    CANONICAL_FTP_PATATOR,   # Class Index 4
    CANONICAL_SSH_PATATOR,   # Class Index 5
]

GLOBAL_CLASS_TO_IDX: Dict[str, int] = {cls: idx for idx, cls in enumerate(BENCHMARK_CLASSES)}
GLOBAL_IDX_TO_CLASS: Dict[int, str] = {idx: cls for idx, cls in enumerate(BENCHMARK_CLASSES)}

# Task definitions as mandated by research requirements.
# NOTE: The task sequence (Task 1: Wednesday, Task 2: Friday, Task 3: Tuesday) is
# strictly class-incremental rather than chronological. MachineLearningCSV contains
# no raw timestamps, and the experimental evaluation proceeds across the defined
# 3-stage curriculum of network intrusion categories.
TASK_DEFINITIONS: Dict[int, Dict[str, any]] = {
    1: {
        "id": 1,
        "name": "Task 1: DoS Hulk",
        "description": "Baseline Benign vs High-volume Application-layer DoS (Hulk)",
        "classes": [CANONICAL_BENIGN, CANONICAL_DOS_HULK],
        "active_indices": [0, 1],
    },
    2: {
        "id": 2,
        "name": "Task 2: PortScan & DDoS",
        "description": "Reconnaissance (PortScan) and Distributed Denial of Service (DDoS)",
        "classes": [CANONICAL_BENIGN, CANONICAL_PORTSCAN, CANONICAL_DDOS],
        "active_indices": [0, 2, 3],
    },
    3: {
        "id": 3,
        "name": "Task 3: Patator Brute Force",
        "description": "Credential Brute-Force on Network Services (FTP-Patator, SSH-Patator)",
        "classes": [CANONICAL_BENIGN, CANONICAL_FTP_PATATOR, CANONICAL_SSH_PATATOR],
        "active_indices": [0, 4, 5],
    },
}

# Flexible normalization mapping for raw CIC-IDS2017 labels
LABEL_NORMALIZATION_MAP: Dict[str, str] = {
    # Benign
    "benign": CANONICAL_BENIGN,
    "normal": CANONICAL_BENIGN,
    "benign traffic": CANONICAL_BENIGN,

    # Task 1
    "dos hulk": CANONICAL_DOS_HULK,
    "hulk": CANONICAL_DOS_HULK,
    "dos_hulk": CANONICAL_DOS_HULK,

    # Task 2
    "portscan": CANONICAL_PORTSCAN,
    "port scan": CANONICAL_PORTSCAN,
    "port_scan": CANONICAL_PORTSCAN,
    "ddos": CANONICAL_DDOS,
    "d-dos": CANONICAL_DDOS,

    # Task 3
    "ftp-patator": CANONICAL_FTP_PATATOR,
    "ftp_patator": CANONICAL_FTP_PATATOR,
    "ftp patator": CANONICAL_FTP_PATATOR,
    "ssh-patator": CANONICAL_SSH_PATATOR,
    "ssh_patator": CANONICAL_SSH_PATATOR,
    "ssh patator": CANONICAL_SSH_PATATOR,
}


class FrozenPreprocessorError(RuntimeError):
    """Raised when an attempt is made to refit or mutate a frozen preprocessor."""
    pass


class DatasetProvenanceError(ValueError):
    """Raised when synthetic samples are erroneously presented as real scientific evidence."""
    pass


def clean_column_name(col: str) -> str:
    """Strips whitespace, replaces non-breaking spaces, and cleans column header."""
    col = str(col).strip()
    col = col.replace("\xa0", " ")
    return col


def normalize_label(raw_label: str) -> Optional[str]:
    """Normalizes raw label string into canonical class name.

    Returns canonical label or None if unrecognizable/unsupported.
    """
    if raw_label is None:
        return None
    cleaned = str(raw_label).strip().replace("\xa0", " ")
    cleaned_lower = cleaned.lower()

    if cleaned_lower in LABEL_NORMALIZATION_MAP:
        return LABEL_NORMALIZATION_MAP[cleaned_lower]

    # Regex heuristic matching
    if re.search(r"\b(benign|normal)\b", cleaned_lower):
        return CANONICAL_BENIGN
    if re.search(r"\bhulk\b", cleaned_lower):
        return CANONICAL_DOS_HULK
    if re.search(r"\bport\s*scan\b", cleaned_lower):
        return CANONICAL_PORTSCAN
    if re.search(r"\bddos\b", cleaned_lower):
        return CANONICAL_DDOS
    if re.search(r"\bftp[-_\s]*patator\b", cleaned_lower):
        return CANONICAL_FTP_PATATOR
    if re.search(r"\bssh[-_\s]*patator\b", cleaned_lower):
        return CANONICAL_SSH_PATATOR

    return cleaned


def is_leakage_column(col_name: str, include_destination_port: bool = False) -> bool:
    """Checks if a column name matches known leakage or identifier attributes.

    Args:
        col_name: Column name to evaluate.
        include_destination_port: If True, Destination Port is treated as a candidate feature
                                  (for ablation experiments). Default False.
    """
    cleaned = clean_column_name(col_name).lower()
    if cleaned in PORT_FEATURE_CANDIDATES:
        return not include_destination_port
    if cleaned in METADATA_COLUMNS:
        return True
    return cleaned in LEAKAGE_COLUMNS or any(
        leak in cleaned for leak in ["flow id", "source ip", "destination ip", "external ip"]
    )


# Standard numeric feature names in CIC-IDS2017 (without leakage columns)
FEATURE_NAMES: List[str] = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean",
    "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean",
    "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags",
    "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s", "Min Packet Length", "Max Packet Length",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance", "FIN Flag Count",
    "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio",
    "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size",
    "Fwd Header Length.1", "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate", "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes", "Init_Win_bytes_forward",
    "Init_Win_bytes_backward", "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min", "Idle Mean",
    "Idle Std", "Idle Max", "Idle Min"
]


def get_unique_feature_names(include_destination_port: bool = False) -> List[str]:
    """Returns canonical unique feature names with duplicate columns eliminated.

    Dimensions:
    - include_destination_port=False: 76 unique features.
    - include_destination_port=True: 77 unique features.
    """
    feats = [
        f for f in FEATURE_NAMES
        if f != "Fwd Header Length.1" and not is_leakage_column(f, include_destination_port=include_destination_port)
    ]
    return sorted(feats)
