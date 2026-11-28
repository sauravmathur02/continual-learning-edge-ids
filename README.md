# Continual Learning for Edge Intrusion Detection, Mitigating Catastrophic Forgetting

A class-incremental network intrusion detection system trained on the CIC-IDS2017 dataset. The model learns new attack types in sequence and uses **Elastic Weight Consolidation (EWC)** to reduce how much it forgets the earlier ones. The trained model is served through a FastAPI service with a React dashboard, and a version of it was deployed to a microcontroller target with **Edge Impulse**.

Project for *Edge AI Analytics (MMDM25B305)*, SITAICS, Rashtriya Raksha University, 2026–27.
Team: Saurav Kumar, Dheeraj Akhil D, Shristi Sahu.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![React](https://img.shields.io/badge/React-19-61dafb)
![Edge Impulse](https://img.shields.io/badge/Edge%20Impulse-deployed-5a4fcf)

---

## The problem

An IDS on an edge device has to learn new attacks after it is deployed. If a neural network is fine-tuned only on the new attack data, it overwrites what it learned before, and earlier attacks stop being detected. This is **catastrophic forgetting**. Retraining on all past traffic is usually not possible on an edge device, because there is no room to store it.

This project measures how much of that forgetting EWC can prevent, without storing any past traffic.

## Setup

| Task | Classes in the task | Training flows |
|---|---|---|
| Task 1 | BENIGN, DoS Hulk | 463,024 |
| Task 2 | BENIGN, PortScan, DDoS | 433,419 |
| Task 3 | BENIGN, FTP-Patator, SSH-Patator | 235,149 |

- **Data:** 1,629,225 real flows from 4 CIC-IDS2017 files.
- **Class-incremental:** the model always predicts among all 6 classes, and it is never told which task a flow belongs to.
- **Leakage control:** identifier columns (IPs, source port, timestamp) are removed. Identical flows are kept in the same split by hashing their features, and the 70/15/15 split is done by group. The scaler is fitted on Task 1 training data only.
- **Model:** a multilayer perceptron with layers 128 → 64 → 32 → 6, using LayerNorm and dropout of 0.2. It has 20,838 parameters.
- **Compared:** Model A (naive sequential fine-tuning) and Model B (EWC, λ = 5000, chosen on validation data). Each was run with 3 seeds, with and without the Destination Port feature.

## Results

All results are measured after Task 3, on the same 248,421 held-out test flows. Values are the mean ± standard deviation over 3 seeds.

| Features | Model | Forgetting ↓ | Global accuracy ↑ | Macro-F1 ↑ |
|---|---|---|---|---|
| 76 (no port) | A: Naive | 24.04 ± 0.96% | 62.64 ± 0.57% | 0.199 |
| 76 (no port) | B: EWC | 23.76 ± 2.21% | 63.43 ± 1.60% | 0.239 |
| 77 (with port) | A: Naive | 19.92 ± 0.57% | 66.41 ± 0.39% | 0.248 |
| 77 (with port) | B: EWC | **17.94 ± 0.59%** | **68.98 ± 0.52%** | **0.294** |

**Per-class recall of the earlier attacks after Task 3:**

| Class | Naive (76) | EWC (76) | Naive (77) | EWC (77) |
|---|---|---|---|---|
| DoS Hulk | 0.0% | 0.0% | 0.0% | 0.0% |
| PortScan | 0.0% | 0.1% | 0.0% | 15.3% |
| DDoS | 0.0% | 28.4% | 0.0% | 21.1% |

**Findings:**
- With the port feature, EWC improved global accuracy by 2.57 points (paired t-test p = 0.019) and lowered forgetting in all 3 seeds.
- Without the port feature, the differences were small and not statistically significant.
- Naive training loses every earlier attack. EWC keeps part of DDoS and PortScan, but neither model keeps DoS Hulk.
- **EWC mitigates forgetting but does not remove it.**

## Edge deployment (Edge Impulse)

The impulse uses the 76 flow features, a Raw Data processing block and a Keras classifier. It was trained on all 6 classes together, as a joint-training reference.

| Metric | Value |
|---|---|
| Test accuracy / weighted F1 | 87.74% / 0.94 |
| Target | Nordic nRF5340 DK (Cortex-M33, 128 MHz) |
| Latency / RAM / Flash (float32) | 1 ms / 2.2 KB / 90.3 KB |
| EON-compiled C++ library on Linux x86-64 | 26–80 µs per flow |

The int8 quantized model failed, reaching only 30.5% accuracy. The scaled features are unbounded (up to 7.4×10⁷), so with 8 bits almost all inputs round to zero. The float32 model was deployed instead.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
cd frontend; npm install; npm run build; cd ..
powershell -ExecutionPolicy Bypass -File .\start_demo.ps1
```

| URL | What it shows |
|---|---|
| http://127.0.0.1:8000/ui | Dashboard |
| http://127.0.0.1:8000/docs | API docs (Swagger) |

**Try it:** open **Attack Detection** → **Batch CSV Prediction** and upload `data/demo/demo_test_flows.csv`. It holds 600 held-out test flows, 100 per class, with true labels. Then switch the model between Model A and Model B and upload the file again to compare them.

**With Docker:**

```bash
docker compose up --build
```

**Run the tests (73 tests):**

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Reproduce the experiments

1. Download the CIC-IDS2017 `MachineLearningCSV` files into `data/raw/`.
2. Run the experiments:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase3_experiments.py      # λ search + 76-feature runs
.\.venv\Scripts\python.exe scripts\run_shared_port_ablation.py    # 77-feature runs
.\.venv\Scripts\python.exe scripts\export_edge_impulse_csv.py     # CSVs for Edge Impulse
```

The Edge Impulse steps are in [`docs/edge_impulse_path_a.md`](docs/edge_impulse_path_a.md). `scripts/edge_impulse_linux_test.sh` builds and runs the exported C++ library under WSL or Linux.

## Project structure

```
src/data/         schema, preprocessing, leakage-safe task construction
src/models/       IDSNet MLP
src/continual/    trainer, EWC (Fisher + penalty), metrics
src/edge/         inference engine and FastAPI service
frontend/         React + TypeScript dashboard
scripts/          experiments, Edge Impulse export, report and demo tools
experiments/      reports, confusion matrices, figures
docs/             project report and Edge Impulse guide
tests/            pytest suite
```

## Limitations

- Results come from recorded CIC-IDS2017 traffic. The system classifies flow records and does not capture live packets.
- Learning happens offline. The deployed checkpoints are fixed and do not update on the device.
- 3 seeds give limited statistical power.

## Future work

- Add a small replay buffer alongside EWC.
- Make the model int8-friendly by applying a log transform before scaling.
- Feed live traffic from CICFlowMeter into the API.
- Use Edge Impulse retraining pipelines to update the deployed model on-device.

## References

1. J. Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks," *PNAS*, 2017.
2. I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward generating a new intrusion detection dataset and intrusion traffic characterization," *ICISSP*, 2018.
3. G. M. van de Ven, T. Tuytelaars, A. S. Tolias, "Three types of incremental learning," *Nature Machine Intelligence*, 2022.
