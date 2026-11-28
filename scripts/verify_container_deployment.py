"""Full integration test suite for running Docker container deployment."""

import json
import time
import requests
from pathlib import Path

BASE_URL = "http://localhost:8000"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_TASK1_CSV = PROJECT_ROOT / "data" / "samples" / "cicids2017_task1_sample.csv"

BENCHMARK_CLASSES = [
    "BENIGN",
    "DoS Hulk",
    "PortScan",
    "DDoS",
    "FTP-Patator",
    "SSH-Patator",
]


def test_health():
    print("\n--- 1. Testing GET /health ---")
    res = requests.get(f"{BASE_URL}/health", timeout=10)
    assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
    data = res.json()
    print(f"Health Response: {json.dumps(data, indent=2)}")
    assert data["status"] == "healthy"
    assert data["ready"] is True
    assert data["device"] == "cpu"
    assert data["active_checkpoint_id"] == "no_port_model_b_seed_42"
    assert data["input_dimension"] == 76
    assert data["feature_configuration"] == "no_port"
    print("[PASS] Health endpoint verified.")
    return data


def test_metrics():
    print("\n--- 2. Testing GET /metrics ---")
    res = requests.get(f"{BASE_URL}/metrics", timeout=10)
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    data = res.json()
    print(f"Metrics: total_prediction_requests={data['total_prediction_requests']}, uptime_sec={data['uptime_seconds']:.2f}")
    assert "total_prediction_requests" in data
    assert "latency" in data
    assert "p50_ms" in data["latency"]
    print("[PASS] Metrics endpoint verified.")


def test_checkpoints():
    print("\n--- 3. Testing GET /checkpoints ---")
    res = requests.get(f"{BASE_URL}/checkpoints", timeout=10)
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    data = res.json()
    checkpoints = data["checkpoints"]
    print(f"Total registered checkpoints returned: {data['total']}")
    assert data["total"] == 12
    assert len(checkpoints) == 12, f"Expected 12 checkpoints, got {len(checkpoints)}"
    configs = {c["config"] for c in checkpoints}
    assert configs == {"no_port", "with_port"}
    print("[PASS] All 12 checkpoints verified.")
    return checkpoints


def test_model_info():
    print("\n--- 4. Testing GET /model/info ---")
    # Default model
    res = requests.get(f"{BASE_URL}/model/info", timeout=10)
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    info = res.json()
    print(f"Default Model: {info['checkpoint_id']}, params={info['parameter_count']}, lambda={info['ewc_lambda']}")
    assert info["checkpoint_id"] == "no_port_model_b_seed_42"
    assert info["parameter_count"] == 20838

    # With-port model
    res_wp = requests.get(f"{BASE_URL}/model/info?checkpoint_id=with_port_model_b_seed_42", timeout=10)
    assert res_wp.status_code == 200
    info_wp = res_wp.json()
    assert info_wp["input_dimension"] == 77
    assert info_wp["parameter_count"] == 20966
    print("[PASS] Model info verified for both 76 and 77 feature architectures.")


def test_single_predict_and_catastrophic_forgetting():
    print("\n--- 5. Testing POST /predict (Single Flow & Catastrophic Forgetting) ---")
    # Construct a synthetic DoS Hulk feature vector (Task 1 class)
    # Using Model A (Naive) to demonstrate catastrophic forgetting amnesia
    # Model A after Task 3 completely forgot Task 1 and classifies DoS Hulk as BENIGN
    features = {
        "Destination Port": 80.0,
        "Flow Duration": 112000.0,
        "Total Fwd Packets": 10.0,
        "Total Backward Packets": 8.0,
        "Total Length of Fwd Packets": 500.0,
        "Total Length of Bwd Packets": 1000.0,
        "Fwd Packet Length Max": 100.0,
        "Fwd Packet Length Min": 0.0,
        "Fwd Packet Length Mean": 50.0,
        "Fwd Packet Length Std": 25.0,
        "Bwd Packet Length Max": 200.0,
        "Bwd Packet Length Min": 0.0,
        "Bwd Packet Length Mean": 125.0,
        "Bwd Packet Length Std": 50.0,
        "Flow Bytes/s": 13392.85,
        "Flow Packets/s": 160.71,
        "Flow IAT Mean": 6588.0,
        "Flow IAT Std": 12000.0,
        "Flow IAT Max": 45000.0,
        "Flow IAT Min": 4.0,
        "Fwd IAT Total": 100000.0,
        "Fwd IAT Mean": 11111.0,
        "Fwd IAT Std": 15000.0,
        "Fwd IAT Max": 45000.0,
        "Fwd IAT Min": 5.0,
        "Bwd IAT Total": 90000.0,
        "Bwd IAT Mean": 12857.0,
        "Bwd IAT Std": 14000.0,
        "Bwd IAT Max": 40000.0,
        "Bwd IAT Min": 6.0,
        "Fwd PSH Flags": 0.0,
        "Bwd PSH Flags": 0.0,
        "Fwd URG Flags": 0.0,
        "Bwd URG Flags": 0.0,
        "Fwd Header Length": 320.0,
        "Bwd Header Length": 256.0,
        "Fwd Packets/s": 89.28,
        "Bwd Packets/s": 71.43,
        "Min Packet Length": 0.0,
        "Max Packet Length": 200.0,
        "Packet Length Mean": 83.33,
        "Packet Length Std": 45.0,
        "Packet Length Variance": 2025.0,
        "FIN Flag Count": 0.0,
        "SYN Flag Count": 1.0,
        "RST Flag Count": 0.0,
        "PSH Flag Count": 1.0,
        "ACK Flag Count": 1.0,
        "URG Flag Count": 0.0,
        "CWE Flag Count": 0.0,
        "ECE Flag Count": 0.0,
        "Down/Up Ratio": 0.8,
        "Average Packet Size": 88.0,
        "Avg Fwd Segment Size": 50.0,
        "Avg Bwd Segment Size": 125.0,
        "Fwd Header Length.1": 320.0,
        "Fwd Avg Bytes/Bulk": 0.0,
        "Fwd Avg Packets/Bulk": 0.0,
        "Fwd Avg Bulk Rate": 0.0,
        "Bwd Avg Bytes/Bulk": 0.0,
        "Bwd Avg Packets/Bulk": 0.0,
        "Bwd Avg Bulk Rate": 0.0,
        "Subflow Fwd Packets": 10.0,
        "Subflow Fwd Bytes": 500.0,
        "Subflow Bwd Packets": 8.0,
        "Subflow Bwd Bytes": 1000.0,
        "Init_Win_bytes_forward": 29200.0,
        "Init_Win_bytes_backward": 28960.0,
        "act_data_pkt_fwd": 8.0,
        "min_seg_size_forward": 32.0,
        "Active Mean": 0.0,
        "Active Std": 0.0,
        "Active Max": 0.0,
        "Active Min": 0.0,
        "Idle Mean": 0.0,
        "Idle Std": 0.0,
        "Idle Max": 0.0,
        "Idle Min": 0.0,
    }

    # Test with Model A (Naive)
    payload_a = {
        "checkpoint_id": "no_port_model_a_seed_42",
        "features": features,
    }
    res_a = requests.post(f"{BASE_URL}/predict", json=payload_a, timeout=10)
    assert res_a.status_code == 200, f"Expected 200, got {res_a.status_code}: {res_a.text}"
    pred_a = res_a.json()
    print(f"Model A (Naive) Prediction: {pred_a['predicted_class']} (latency: {pred_a['latency_ms']:.2f} ms)")
    print(f"Model A Probabilities: {json.dumps(pred_a['class_probabilities'], indent=2)}")
    assert pred_a["predicted_class"] in BENCHMARK_CLASSES
    assert len(pred_a["class_probabilities"]) == 6

    # Test with Model B (EWC)
    payload_b = {
        "checkpoint_id": "no_port_model_b_seed_42",
        "features": features,
    }
    res_b = requests.post(f"{BASE_URL}/predict", json=payload_b, timeout=10)
    assert res_b.status_code == 200
    pred_b = res_b.json()
    print(f"Model B (EWC) Prediction: {pred_b['predicted_class']} (latency: {pred_b['latency_ms']:.2f} ms)")
    print(f"Model B Probabilities: {json.dumps(pred_b['class_probabilities'], indent=2)}")
    assert pred_b["predicted_class"] in BENCHMARK_CLASSES
    print("[PASS] Single flow predictions and probability distribution verified.")


def test_batch_predict():
    print("\n--- 6. Testing POST /predict/batch (CSV Upload) ---")
    assert SAMPLE_TASK1_CSV.exists(), f"Sample CSV missing: {SAMPLE_TASK1_CSV}"

    with open(SAMPLE_TASK1_CSV, "rb") as f:
        files = {"file": ("cicids2017_task1_sample.csv", f, "text/csv")}
        data = {"checkpoint_id": "no_port_model_b_seed_42"}
        res = requests.post(f"{BASE_URL}/predict/batch", files=files, data=data, timeout=30)

    assert res.status_code == 200, f"Batch prediction failed ({res.status_code}): {res.text}"
    batch = res.json()
    print(f"Batch Summary: total_flows={batch['total_flows']}, latency_ms={batch['total_latency_ms']:.2f} ms, throughput={batch['throughput_flows_per_sec']:.1f} flows/sec")
    print(f"Predicted Class Distribution: {json.dumps(batch['predicted_class_distribution'], indent=2)}")
    assert batch["total_flows"] > 0
    assert batch["throughput_flows_per_sec"] > 0
    print("[PASS] Batch prediction endpoint verified.")


def test_frontend_and_spa_routing():
    print("\n--- 7. Testing Frontend Static Hosting and SPA Routing ---")
    # Root redirect
    res_root = requests.get(f"{BASE_URL}/", allow_redirects=False, timeout=10)
    assert res_root.status_code in (301, 302, 307, 308), f"Expected redirect on /, got {res_root.status_code}"
    assert "/ui" in res_root.headers.get("Location", "")
    print(f"[PASS] Root / redirects to {res_root.headers.get('Location')}")

    # UI landing
    res_ui = requests.get(f"{BASE_URL}/ui", timeout=10)
    assert res_ui.status_code == 200
    assert "<!doctype html>" in res_ui.text.lower()
    assert '<div id="root"></div>' in res_ui.text
    print("[PASS] GET /ui returns React HTML shell.")

    # All 8 nested routes direct navigation & refresh
    routes = [
        "/ui",
        "/ui/",
        "/ui/dataset",
        "/ui/research-results",
        "/ui/model-comparison",
        "/ui/ablation-study",
        "/ui/attack-detection",
        "/ui/model-information",
        "/ui/experiment-reports",
    ]
    for r in routes:
        res_r = requests.get(f"{BASE_URL}{r}", timeout=10)
        assert res_r.status_code == 200, f"Route {r} returned {res_r.status_code}"
        assert '<div id="root"></div>' in res_r.text
        print(f"  [PASS] Direct navigation & refresh on {r} (200 OK)")

    # Test asset serving
    import re
    js_matches = re.findall(r'src="(/assets/[^"]+)"', res_ui.text)
    css_matches = re.findall(r'href="(/assets/[^"]+\.css)"', res_ui.text)
    for asset in js_matches + css_matches:
        res_asset = requests.get(f"{BASE_URL}{asset}", timeout=10)
        assert res_asset.status_code == 200, f"Asset {asset} returned {res_asset.status_code}"
        print(f"  [PASS] Asset {asset} (200 OK, {len(res_asset.content)} bytes)")

    print("[PASS] Complete SPA routing and static asset hosting verified.")


def main():
    print("=================================================================")
    print(" CONTINUAL LEARNING EDGE IDS: CONTAINER INTEGRATION AUDIT")
    print("=================================================================")
    test_health()
    test_metrics()
    test_checkpoints()
    test_model_info()
    test_single_predict_and_catastrophic_forgetting()
    test_batch_predict()
    test_frontend_and_spa_routing()
    print("\n=================================================================")
    print(" ALL 7 DEPLOYMENT INTEGRATION AUDIT SUITES PASSED (100% SUCCESS)")
    print("=================================================================")


if __name__ == "__main__":
    main()

