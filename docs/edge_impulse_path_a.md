# Edge Impulse deployment (Path A): step by step

This guide builds a native Edge Impulse impulse from the CIC-IDS2017 data, following the
"Edge Impulse Industrial Productivity Solutions Guide" (Ivan Turasov). Each step lists the
guide section it covers and what to save for the report.

## Step 0. Export the data (already done)

Run from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\export_edge_impulse_csv.py
```

The script reuses the project's leakage-free 70/15/15 partition (seed 42, 76 features) and
the frozen Task 1 RobustScaler, so Edge Impulse gets the same features as the PyTorch models.

Output in `data/edge_impulse/`:

| File | Rows | Classes |
|---|---|---|
| `train/task_1_train.csv` | 6,000 | benign 2,000, dos_hulk 4,000 |
| `train/task_2_train.csv` | 10,000 | benign 2,000, portscan 4,000, ddos 4,000 |
| `train/task_3_train.csv` | 10,000 | benign 2,000, ftp_patator 4,000, ssh_patator 4,000 |
| `test/global_test.csv` | 5,500 | benign 1,500, 800 for each attack class |
| `standalone/features_<class>.txt` | 1 each | one test row per class for the C++ test |
| `preprocessing_params.json` | | feature order, medians, scaler center/scale |

Test rows come from the held-out test partition, so no row appears in both train and test.
Use `--attack-cap` and `--benign-cap` to change sample sizes.

## Step 1. Create the project (guide §1)

1. Sign in at <https://studio.edgeimpulse.com> (the free Developer plan is enough).
2. **Create new project** → name it `cl-ids-cicids2017`.
3. In **Dashboard → Project info**, add a description and link to this repository (guide §7, README and collaboration).

## Step 2. Configure the CSV Wizard (guide §2, project-level ingestion)

1. **Data acquisition → CSV Wizard**.
2. Upload `data/edge_impulse/train/task_1_train.csv` as the reference file.
3. *Process the file:* delimiter comma, header row present → **Looks good, next**.
4. *About your data:* choose **No, this is not time-series data**. Each row is one flow, so
   each row becomes one sample.
5. *About your values:* label column = `label`. Feature columns = all 76 other columns.
6. Finish the wizard. Screenshot the final page.

## Step 3. Upload the data

1. **Data acquisition → Add data → Upload data**.
2. Select the three `train/task_*_train.csv` files. Category: **Training**. Keep the labels from
   the file (the CSV Wizard reads the `label` column). Do not type a manual label.
3. Upload again with `test/global_test.csv`. Category: **Testing**.
4. Check the totals: about 26,000 training samples and 5,500 test samples across 6 labels.
   Screenshot the data acquisition page.

## Step 4. Create the impulse (guide §1 and §4 step 1)

1. **Impulse design → Create impulse**.
2. Input block: tabular, 76 features.
3. Processing block: **Raw Data**.
   Report note: the guide's Spectral Analysis and Flatten blocks are for time-series windows. CIC-IDS2017 flows
   are already 76 engineered statistics per flow (CICFlowMeter), so Raw Data is the correct block.
4. Learning block: add **Classification** (Keras neural network).
   Report note: the guide's LGBM Random Forest block is part of Edge Impulse's classical ML
   support (LightGBM, XGBoost, scikit-learn), which is only available on the Enterprise plan. The free
   Developer plan lists only Classification, Regression and the Anomaly Detection blocks, so this project
   uses the Keras classifier.
5. Optional second learning block: **Anomaly Detection (K-means)** or **(GMM)**, trained on the same
   Raw Data features. It gives an anomaly score that can flag attack types the classifier has never seen.
6. **Save Impulse**. Screenshot it.

## Step 5. Generate features (guide §4 steps 2–3)

1. **Raw data** page → set *Scale axes* to `1` (the data is already scaled) → **Save parameters**.
2. **Generate features**.
3. Screenshot the **Feature explorer** (UMAP 3D view). Expect clear clusters for DoS Hulk,
   PortScan and DDoS. FTP-Patator, SSH-Patator and BENIGN will likely overlap more.

## Step 6. Choose the target device (guide §1, on-device estimation)

1. Top-right of the Dashboard → **Target** → choose a device. Use **Nordic nRF5340 DK** to match the
   guide, or **Arduino Nano 33 BLE Sense** (Cortex-M4F) as a cheap microcontroller.
2. All training pages now show latency, RAM and flash for that device.

## Step 7. Train the models (guide §4 step 3)

**Classification (Keras):**

- Training cycles: `50`, learning rate: `0.001`, validation set: `20%`.
- Turn on **Auto-balance dataset** if it is shown (BENIGN has more samples).
- Architecture: to match the project's IDSNet, use Dense 128 → Dropout 0.2 → Dense 64 → Dropout 0.2 →
  Dense 32 → output. You can do this in the visual editor, or in Expert mode (guide §7).
- **Start training**. Record validation accuracy, F1 score, the confusion matrix, and the
  on-device estimates for both **int8** and **float32**.

**Anomaly Detection (optional):**

- K-means: keep the default cluster count, select all axes (or the axes Studio suggests) → **Start training**.
- In Model testing, check that attack samples get higher anomaly scores than benign ones.

## Step 8. Test on hold-out data (guide §4 step 4)

1. **Model testing → Classify all**.
2. Record test accuracy and the confusion matrix for each learning block.
3. **Live classification**: classify one test sample of each class and take a screenshot.

## Step 9. Deploy as a C++ library with EON (guide §5)

1. **Deployment** → search **C++ library**.
2. Model optimizations: enable the **EON Compiler**. The standard EON Compiler works on the free plan.
   Only "EON Compiler (RAM optimized)" needs Enterprise. Compare *Quantized (int8)* with
   *Unoptimized (float32)* in the RAM, flash, latency and accuracy table. Screenshot the table.
3. Choose **Unoptimized (float32)** → **Build**. A `.zip` downloads.
   Result in this project: int8 reached only 30.5% validation accuracy (it predicted BENIGN for every
   sample), against 94.0% for float32. The RobustScaler output is unbounded (max 7.4×10⁷), so int8 rounds
   99.9% of input values to 0. Float32 still fits the nRF5340 easily (1 ms, 2.2 KB RAM, 90.3 KB flash).

## Step 10. Run the library locally (guide §5, local testing)

The Linux example needs `make` and `g++`. On Windows, use WSL:

```powershell
wsl --install -d Ubuntu      # once; reboot if asked
```

Then inside Ubuntu:

```bash
sudo apt update && sudo apt install -y build-essential git unzip
git clone https://github.com/edgeimpulse/example-standalone-inferencing-linux
cd example-standalone-inferencing-linux
git submodule update --init --recursive

# Copy the C++ library from Windows into the repo root (adjust the zip name)
unzip -o "/mnt/c/Users/saura/Downloads/cl-ids-cicids2017-v1.zip" -d .
# now edge-impulse-sdk/, model-parameters/ and tflite-model/ are in the root

APP_CUSTOM=1 make -j $(nproc)

P="/mnt/d/Projects/Continual Learning System for Adaptive Edge Intrusion Detection Without Catastrophic Forgetting/data/edge_impulse/standalone"
for f in "$P"/features_*.txt; do echo "== $f"; ./build/custom "$f"; done
```

Shortcut: `scripts/edge_impulse_linux_test.sh` does all of the above and saves the output to
`experiments/reports/edge_impulse_linux_inference.txt`. Note that `build/custom` only reads a file when its
path has no spaces, so the script copies the samples into the example repo first.

Result in this project (x86_64 WSL2, float32, EON): inference took 26–80 µs per flow. 4 of the 6 samples were
classified correctly with confidence of at least 0.98. The FTP-Patator sample was uncertain (top score 0.33, below the 0.6
threshold), and the PortScan sample was misclassified as DoS Hulk (0.91).

Each run prints a probability for each of the 6 labels and the timing. Compare the top label against
`standalone/expected_labels.json`. Save the terminal output for the report.

If the build fails on x86 with a non-EON library, use
`APP_CUSTOM=1 TARGET_LINUX_X86=1 USE_FULL_TFLITE=1 make -j $(nproc)`.

**On-device preprocessing:** the feature files are already scaled. On a real device you get raw
CICFlowMeter values, so apply this to every feature before calling `run_classifier()`, using
`preprocessing_params.json`: replace NaN/inf with `median`, then compute `(x - center) / scale`.

## Step 11 (recommended). Show continual updates with versioning (guide §6)

This step connects Edge Impulse to the project's continual-learning theme. Use a second project
(the Developer plan allows 3) named `cl-ids-incremental`:

1. Reuse the same CSV Wizard config: download the JSON from project 1 and upload it in step 1 of the wizard.
2. Upload **only** `task_1_train.csv` plus `global_test.csv`. Build the same impulse, train, run Model testing.
   **Dashboard → Versioning → Store a new version** called `v1-task1`.
3. Add `task_2_train.csv` → retrain → test → store `v2-task2`.
4. Add `task_3_train.csv` → retrain → test → store `v3-task3`.
5. Make a table of global test accuracy and per-class recall for v1, v2 and v3.

Explain this in the report: Edge Impulse retrains on **all accumulated data**, which is joint training
(a replay upper bound), so it does not forget. The project's EWC models learn from each task's
data only. The Edge Impulse versions therefore give the upper bound that the EWC results can be compared against.
An Edge Impulse retrain pipeline (guide §6, Pipeline 2) can automate steps 3–4 when new attack data arrives.

## What to put in the submission

- Screenshots: CSV Wizard, data acquisition, impulse, feature explorer, training results with on-device
  estimates, model testing, deployment optimization table, WSL inference output.
- Table: Keras classifier accuracy, macro F1, latency, RAM and flash on the chosen target (int8 and float32).
- Public project link (Dashboard → make project public), if your professor allows it.
