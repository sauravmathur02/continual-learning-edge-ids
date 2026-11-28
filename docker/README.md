# Continual Learning Edge IDS — Docker Deployment Guide

This directory and guide document the containerized local edge deployment for the **Continual Learning System for Adaptive Edge Intrusion Detection Mitigating Catastrophic Forgetting**.

---

## 1. Edge Deployment Architecture Overview

The production deployment packages the complete application as a **single, secure, containerized edge gateway node**:

```
+--------------------------------------------------------------------------+
|                       Docker Host (Simulated Edge Node)                  |
|                                                                          |
|  +--------------------------------------------------------------------+  |
|  | Container: cl-ids-edge-gateway                                      |  |
|  | Base: Python 3.11-slim (Multi-stage build from node:20-alpine)     |  |
|  | User: appuser (UID 10001, non-root)                                |  |
|  |                                                                    |  |
|  |   [FastAPI REST Service (Uvicorn, Port 8000, 0.0.0.0)]             |  |
|  |     |-- /health, /metrics, /model/info, /checkpoints               |  |
|  |     |-- /predict, /predict/batch (PyTorch CPU IDSNet Inference)    |  |
|  |     |-- /ui (Production React SPA: Overview, Dataset, Results,     |  |
|  |              Model Comparison, Ablation, Attack Detection, etc.)   |  |
|  |                                                                    |  |
|  |   [Mounted / Packaged Artifacts]                                    |  |
|  |     |-- models/checkpoints/real_experiments/ (12 IDSNet ckpts, RO) |  |
|  |     |-- models/scalers/ (2 frozen preprocessors, RO)                |  |
|  |     |-- logs/ (Read-Write container volume -> ./logs)              |  |
|  +--------------------------------------------------------------------+  |
|               | Port Forward 8000:8000                                    |
|               v                                                           |
|       Host / Local Gateway: http://localhost:8000                         |
+--------------------------------------------------------------------------+
```

### Important Research Scope & Disclaimers

1. **Simulated Edge Gateway**: This deployment runs inside Docker container virtualization on a host system. It represents an **edge gateway / perimeter inspection node simulation**, not a physical bare-metal micro-controller or embedded ASIC.
2. **Read-Only Artifacts**: All 12 IDSNet checkpoints and both frozen Scikit-learn preprocessors are strictly mounted or packaged with read-only permissions (`555`). No model retraining, weight updates, or checkpoint overwriting can occur inside the container.
3. **Catastrophic Forgetting Amnesia**: Model A (Naive fine-tuning) exhibits complete Task 1 amnesia (0.0% accuracy on DoS Hulk and PortScan after Task 3). When evaluating DoS Hulk flows against Model A, it will misclassify them as `BENIGN` with ~99.08% confidence. This is expected research behavior demonstrating catastrophic forgetting in continuous edge streams.
4. **Uncalibrated Probabilities**: Softmax output values represent raw normalized logits and should not be interpreted as calibrated Bayesian probabilities.

---

## 2. Prerequisites

- **Docker Desktop** (version 24.x or higher) with Docker Compose v2.
- At least **2 GB free RAM** allocated to Docker.
- Port **8000** available on `localhost`.

---

## 3. Quick Start Commands

### Validate Docker Compose Configuration
```bash
docker compose config
```

### Build Image
```bash
docker compose build
```

### Start Edge Gateway Container
```bash
docker compose up -d
```

### View Container Status & Health
```bash
docker compose ps
```

### Inspect Container Logs
```bash
docker compose logs -f edge-ids-service
```

### Stop Edge Gateway Container
```bash
docker compose down
```

---

## 4. Operational Endpoints

Once running, access the service at `http://localhost:8000`:

| Path | Method | Description |
| :--- | :---: | :--- |
| `/ui` | GET | Production React Research Dashboard (SPA) |
| `/ui/dataset` | GET | Dataset statistics & provenance |
| `/ui/research-results` | GET | Phase 3 benchmark metrics (3-seed summary) |
| `/ui/model-comparison` | GET | Model A vs Model B continual learning comparison |
| `/ui/ablation-study` | GET | Destination Port feature ablation results |
| `/ui/attack-detection` | GET | Live single-flow & batch intrusion prediction |
| `/ui/model-information` | GET | Checkpoint registry metadata & parameter counts |
| `/ui/experiment-reports` | GET | Research report documents viewer |
| `/health` | GET | Edge gateway health, runtime device, active checkpoint |
| `/metrics` | GET | Process-local operational latency & throughput telemetry |
| `/checkpoints` | GET | Registry of all 12 certified IDSNet checkpoints |
| `/model/info` | GET | Parameter count, architecture, EWC lambda of active model |
| `/predict` | POST | Single network-flow inference (76 or 77 features) |
| `/predict/batch` | POST | Batch inference on uploaded network CSV |
| `/docs` | GET | OpenAPI / Swagger interactive documentation |

---

## 5. Container Verification Examples

### Health Check
```bash
curl -s http://localhost:8000/health | jq .
```
Expected output:
```json
{
  "status": "healthy",
  "ready": true,
  "device": "cpu",
  "active_checkpoint_id": "no_port_model_b_seed_42",
  "input_dimension": 76,
  "feature_configuration": "no_port"
}
```

### Single Flow Prediction (DoS Hulk sample)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "checkpoint_id": "no_port_model_b_seed_42",
    "features": { ... }
  }'
```

### Batch CSV Prediction
```bash
curl -X POST http://localhost:8000/predict/batch \
  -F "file=@data/samples/cicids2017_task1_sample.csv" \
  -F "checkpoint_id=no_port_model_b_seed_42"
```

### In-Container Checkpoint SHA-256 Audit
```bash
docker exec cl-ids-edge-gateway python -c "
import hashlib, json
with open('experiments/reports/checkpoint_registry.json') as f:
    reg = json.load(f)
for m in reg:
    h = hashlib.sha256(open(m['rel_path'], 'rb').read()).hexdigest()
    assert h == m['sha256'], f'Mismatch on {m[\"model_name\"]}'
    print(f'VERIFIED {m[\"config\"]}/{m[\"model_key\"]}/seed_{m[\"seed\"]}: {h[:16]}...')
print('All 12 container checkpoints verified.')
"
```

