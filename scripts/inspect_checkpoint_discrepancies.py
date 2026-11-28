import json
import hashlib
import re
from pathlib import Path

# Paths
registry_path = Path("experiments/reports/checkpoint_registry.json")
p3_closure_path = Path("experiments/reports/phase3_final_closure_report.md")
p3_closure_artifact = Path(r"C:\Users\saura\.gemini\antigravity\brain\75194459-93d4-4805-8a7a-f4b936f4149f\phase3_final_closure_report.md")
p4_audit_artifact = Path(r"C:\Users\saura\.gemini\antigravity\brain\75194459-93d4-4805-8a7a-f4b936f4149f\phase4_stage4_final_integrity_audit.md")
p4_recon_artifact = Path(r"C:\Users\saura\.gemini\antigravity\brain\75194459-93d4-4805-8a7a-f4b936f4149f\phase4_final_cross_report_reconciliation.md")
frontend_cp = Path("frontend/src/data/checkpoints.json")

print("--- MULTI-SOURCE CHECKPOINT FINGERPRINT AUDIT ---")

# 1. Load registry
with open(registry_path, "r", encoding="utf-8") as f:
    registry = json.load(f)

# 2. Extract hashes from phase4_stage4_final_integrity_audit.md
p4_audit_hashes = {}
if p4_audit_artifact.exists():
    text = p4_audit_artifact.read_text(encoding="utf-8")
    # Look for table rows or patterns with checkpoint_id and 64-char sha
    for line in text.splitlines():
        m = re.findall(r"([0-9a-f]{64})", line)
        for cp in registry:
            cid = f"{cp['config']}_{cp['model_key']}_seed_{cp['seed']}"
            if cid in line and m:
                p4_audit_hashes[cid] = m[0]

# 3. Extract hashes from phase4_final_cross_report_reconciliation.md
p4_recon_hashes = {}
if p4_recon_artifact.exists():
    text = p4_recon_artifact.read_text(encoding="utf-8")
    for line in text.splitlines():
        m = re.findall(r"([0-9a-f]{64})", line)
        for cp in registry:
            cid = f"{cp['config']}_{cp['model_key']}_seed_{cp['seed']}"
            if cid in line and m:
                p4_recon_hashes[cid] = m[0]

# 4. Extract hashes from phase3_final_closure_report.md
p3_hashes = {}
p3_path_to_use = p3_closure_path if p3_closure_path.exists() else p3_closure_artifact
if p3_path_to_use.exists():
    text = p3_path_to_use.read_text(encoding="utf-8")
    for line in text.splitlines():
        m = re.findall(r"([0-9a-f]{64})", line)
        for cp in registry:
            cid = f"{cp['config']}_{cp['model_key']}_seed_{cp['seed']}"
            # Also check alternative names e.g. model_b_seed_123 or filename
            if (cid in line or cp['filename'] in line) and m:
                p3_hashes[cid] = m[0]

# 5. Extract hashes from frontend checkpoints.json
fe_hashes = {}
if frontend_cp.exists():
    with open(frontend_cp, "r", encoding="utf-8") as f:
        fe_data = json.load(f)
        for item in fe_data:
            cid = f"{item['config']}_{item['model_key']}_seed_{item['seed']}"
            fe_hashes[cid] = item.get("sha256", "")

print(f"{'Checkpoint ID':<30} | {'Disk SHA-256 (Actual)':<20} | {'Registry':<20} | {'P4 Audit':<20} | {'P4 Recon':<20} | {'P3 Closure':<20}")
print("-" * 140)

for cp in registry:
    cid = f"{cp['config']}_{cp['model_key']}_seed_{cp['seed']}"
    fp = Path(cp['rel_path'])
    disk_sha = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.exists() else "MISSING"
    reg_sha = cp['sha256']
    p4_aud = p4_audit_hashes.get(cid, "N/A")
    p4_rec = p4_recon_hashes.get(cid, "N/A")
    p3_h = p3_hashes.get(cid, "N/A")
    
    print(f"{cid:<30} | {disk_sha[:16]}... | {reg_sha[:16]}... | {p4_aud[:16]}... | {p4_rec[:16]}... | {p3_h[:16]}...")
    if disk_sha != reg_sha:
        print(f"  [!] DISK != REGISTRY: disk={disk_sha} vs reg={reg_sha}")
    if p4_aud != p4_rec and p4_aud != "N/A":
        print(f"  [!] AUDIT != RECON: audit={p4_aud} vs recon={p4_rec}")

