# Real Dataset Readiness Report: Official CIC-IDS2017 Benchmark

**Project:** Continual Learning System for Adaptive Edge Intrusion Detection Mitigating Catastrophic Forgetting  
**Status:** `VERIFIED_READY`  
**Dataset Source:** Official CIC-IDS2017 (`MachineLearningCSV.zip`)  
**Data Directory:** `data/raw/`  
**Inspection Date:** 2026-11-07  
**Test Suite Status:** 36 / 36 unit & integration tests passing (`pytest`)

---

## 1. Executive Summary & Readiness Verdict

A comprehensive, non-destructive streaming audit was conducted on all CSV files extracted into `data/raw/`. The dataset inspection verified that:
1. **All 4 required benchmark CSV files** are present with identical filenames matching the system configuration.
2. **All 6 target continual learning classes** (`BENIGN`, `DoS Hulk`, `PortScan`, `DDoS`, `FTP-Patator`, `SSH-Patator`) are present with substantial sample representations.
3. **No file modifications or deletions** were made to `data/raw/`.
4. **Feature schema integrity** is confirmed across all files (79 columns, cleanable whitespace, 77 features without port, 78 features with port).
5. **No synthetic data** was used; all metrics and observations reflect genuine CIC-IDS2017 network flow records.

> [!IMPORTANT]
> **Verdict:** The dataset is formally declared **`VERIFIED_READY`** for Phase 3 Continual Learning model training and benchmarking.

---

## 2. Verification of the Four Required Benchmark CSV Files

The continual learning sequence relies on 4 benchmark CSV files corresponding to Tasks 1, 2, and 3:

| Continual Learning Stage | Target Classes | Benchmark CSV Filename | File Size (MB) | Total Rows | File Encoding |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Task 1** | `BENIGN`, `DoS Hulk` | `Wednesday-workingHours.pcap_ISCX.csv` | 214.74 MB | 692,703 | UTF-8 |
| **Task 2** | `BENIGN`, `PortScan`, `DDoS` | `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`<br>`Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 73.34 MB<br>73.55 MB | 286,467<br>225,745 | UTF-8<br>UTF-8 |
| **Task 3** | `BENIGN`, `FTP-Patator`, `SSH-Patator` | `Tuesday-WorkingHours.pcap_ISCX.csv` | 128.82 MB | 445,909 | UTF-8 |
| **Total Benchmark Data** | **All 6 Classes** | **4 CSV Files** | **490.45 MB** | **1,650,824** | **UTF-8** |

*Note:* All 8 CSV files in `MachineLearningCSV.zip` were inspected (totaling 2,830,746 rows, ~843.66 MB). The 4 benchmark files above contain the exact subsets required for Tasks 1, 2, and 3.

---

## 3. Verification of All Six Target Classes

Streaming analysis across the 4 benchmark CSV files confirmed the presence and exact sample distribution of all six target classes:

```
Total Benchmark Flows: 1,650,824
├── Target 6-Class Flows: 1,629,225 (98.69%)
│   ├── Class 0 (BENIGN):       1,097,360
│   ├── Class 1 (DoS Hulk):       231,073
│   ├── Class 2 (PortScan):       158,930
│   ├── Class 3 (DDoS):           128,027
│   ├── Class 4 (FTP-Patator):      7,938
│   └── Class 5 (SSH-Patator):      5,897
└── Non-Benchmark Flows: 21,599 (1.31% - DoS slowloris, Slowhttptest, GoldenEye, Heartbleed)
```

### Class Distribution by Source Benchmark File

| Class Name | Global Class ID | Wednesday | Friday PortScan | Friday DDoS | Tuesday | Total Count |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BENIGN** | 0 | 440,031 | 127,537 | 97,718 | 432,074 | **1,097,360** |
| **DoS Hulk** | 1 | 231,073 | 0 | 0 | 0 | **231,073** |
| **PortScan** | 2 | 0 | 158,930 | 0 | 0 | **158,930** |
| **DDoS** | 3 | 0 | 0 | 128,027 | 0 | **128,027** |
| **FTP-Patator** | 4 | 0 | 0 | 0 | 7,938 | **7,938** |
| **SSH-Patator** | 5 | 0 | 0 | 0 | 5,897 | **5,897** |
| *Other Attacks (excluded)* | - | 21,599 | 0 | 0 | 0 | 21,599 |
| **Total Rows** | - | **692,703** | **286,467** | **225,745** | **445,909** | **1,650,824** |

All 6 classes have sufficient representation to support standard train/validation/test partitions (70% train, 15% validation, 15% test). Even the minority class (`SSH-Patator` with 5,897 rows) yields ~4,127 training flows and ~885 test flows, ensuring statistically sound evaluation.

---

## 4. Feature Schema & Column Structure

### Raw vs. Cleaned Columns
Every CSV file contains exactly **79 raw columns**. 
- Column names have leading whitespace in the raw files (e.g., `' Label'`, `' Destination Port'`, `' Flow Duration'`).
- The system preprocessor handles this via `clean_column_name()`, which strips leading/trailing whitespace and standardizes column names.
- Target column: `' Label'` (clean: `'Label'`).
- Candidate feature: `' Destination Port'` (clean: `'Destination Port'`).

### Feature Set Dimensions
- **Without Destination Port (Default / Recommended):** 77 numerical flow statistical features.
- **With Destination Port (Ablation Study):** 78 numerical flow statistical features.
- **Excluded Columns:** Zero metadata/identifier leakage. UNB pre-stripped `Flow ID`, `Source IP`, `Source Port`, and `Destination IP` in `MachineLearningCSV.zip`.

---

## 5. Timestamp & Chronological Splitting Status

In UNB's pre-extracted `MachineLearningCSV.zip`, the raw `'Timestamp'` column was **pre-stripped by the dataset creators**. 

### Methodological Solution
1. Because raw timestamps are not present in `MachineLearningCSV.zip`, chronological timestamp-ordered splitting cannot be computed directly from these files.
2. To guarantee leak-free evaluation without timestamps, the pipeline applies **Tier 2 Group-Hash Stratified Partitioning**:
   - Every network flow's feature vector is hashed using SHA-256 (`group_hash`).
   - All identical feature vectors are constrained to the same split (train, validation, or test).
   - This strictly prevents near-duplicate and repeated flow vectors from appearing simultaneously in training and held-out evaluation sets across all tasks.

---

## 6. Missing and Infinite Values Audit

Streaming evaluation across all columns identified specific columns containing missing (`NaN`) and non-finite (`+inf`, `-inf`) values:

| Benchmark CSV File | NaN Count | Inf Count | Primary Affected Columns | Root Cause | Handling Strategy |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `Wednesday-workingHours.pcap_ISCX.csv` | 1,008 | 1,586 | `Flow Bytes/s`, `Flow Packets/s` | Zero `Flow Duration` (division by zero) | Replaced with NaN; imputed with Task 1 training median |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 15 | 727 | `Flow Bytes/s`, `Flow Packets/s` | Zero `Flow Duration` | Replaced with NaN; imputed with Task 1 training median |
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 4 | 64 | `Flow Bytes/s`, `Flow Packets/s` | Zero `Flow Duration` | Replaced with NaN; imputed with Task 1 training median |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | 201 | 327 | `Flow Bytes/s`, `Flow Packets/s` | Zero `Flow Duration` | Replaced with NaN; imputed with Task 1 training median |

> [!NOTE]
> Rather than indiscriminately discarding rows with NaNs/Infs, the `TabularPreprocessor` replaces infinities with `NaN` and applies median imputation fitted strictly on **Task 1 training data only**. This preserves valid network observations and prevents data loss.

---

## 7. Duplicate Records Analysis

Network traffic naturally contains repeated flow patterns (e.g., periodic beacons, scanning sweeps). The audit distinguished between:
1. **Tier 1 (Exact Source-Record Duplicates):** Identical CSV lines generated by logging artifacts.
   - Wednesday: 71,964 duplicates
   - Friday PortScan: 47,775 duplicates
   - Friday DDoS: 1,870 duplicates
   - Tuesday: 16,647 duplicates
2. **Tier 2 (Legitimate Repeated Observations):** Identical feature vectors with consistent labels.
   - These are routed into unified hash groups so they never cross partition boundaries.

---

## 8. Filename & Configuration Comparison

The actual filenames in `data/raw/` were verified against `REQUIRED_BENCHMARK_FILES` in `src/data/schema.py`:

| Actual Filename in `data/raw/` | Configured Filename in `src/data/schema.py` | Status |
| :--- | :--- | :---: |
| `Wednesday-workingHours.pcap_ISCX.csv` | `Wednesday-workingHours.pcap_ISCX.csv` | **100% Match** |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | **100% Match** |
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | **100% Match** |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | `Tuesday-WorkingHours.pcap_ISCX.csv` | **100% Match** |

No file renaming or path adjustments were necessary. The dataset loader seamlessly discovers and loads the files.

---

## 9. Next Steps for Phase 3

With the raw dataset verified and all unit tests passing, the pipeline is ready to proceed to Phase 3:

1. **Continual Learning Pipeline Execution:**
   - Partition real CIC-IDS2017 data into immutable global Train / Val / Test sets.
   - Fit preprocessing on Task 1 training data and freeze for Tasks 2 and 3.
   - Train Model A (Naive Sequential Learning) across Tasks 1, 2, and 3.
   - Train Model B (EWC Sequential Learning with LayerNorm) using empirical diagonal Fisher information.
2. **Ablation Studies:**
   - Destination Port inclusion vs. exclusion comparison.
   - Multi-seed evaluation (mean and standard deviation).
3. **Application & Edge Deployment:**
   - Multi-page Streamlit dashboard for interactive exploration and continual learning visualization.
   - FastAPI edge inference service and Docker containerization.

