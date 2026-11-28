import torch
import json
import hashlib
from pathlib import Path
from datetime import datetime

with open("experiments/reports/checkpoint_registry.json", "r", encoding="utf-8") as f:
    registry = json.load(f)

print("=== DEEP STATE_DICT & FILE AUDIT FOR ALL 12 CHECKPOINTS ===")
print(f"{'Checkpoint ID':<28} | {'Size':<8} | {'Timestamp':<19} | {'Params':<6} | {'Tensors':<7} | {'Tensor Weights SHA':<18} | {'File SHA-256':<18}")
print("-" * 125)

results = []
for cp in registry:
    cid = f"{cp['config']}_{cp['model_key']}_seed_{cp['seed']}"
    fp = Path(cp['rel_path'])
    assert fp.exists(), f"File missing: {fp}"
    
    st = fp.stat()
    mtime_dt = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    file_bytes = fp.read_bytes()
    file_sha = hashlib.sha256(file_bytes).hexdigest()
    
    state = torch.load(fp, map_location="cpu", weights_only=False)
    
    # Extract actual weights state_dict if wrapped
    if isinstance(state, dict) and "model_state_dict" in state:
        weights_dict = state["model_state_dict"]
        metadata_dict = {k: v for k, v in state.items() if k != "model_state_dict"}
    elif isinstance(state, dict) and any(isinstance(v, torch.Tensor) for v in state.values()):
        # Filter tensor entries from non-tensor metadata
        weights_dict = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}
        metadata_dict = {k: v for k, v in state.items() if not isinstance(v, torch.Tensor)}
    else:
        raise ValueError(f"Unrecognized checkpoint format in {fp}")
    
    keys = list(weights_dict.keys())
    total_params = sum(p.numel() for p in weights_dict.values())
    
    # Hash tensor contents directly (weights-only fingerprint independent of zip/metadata)
    tensor_hasher = hashlib.sha256()
    for k in sorted(keys):
        t = weights_dict[k]
        tensor_hasher.update(k.encode("utf-8"))
        tensor_hasher.update(str(t.shape).encode("utf-8"))
        tensor_hasher.update(t.numpy().tobytes())
    t_hash = tensor_hasher.hexdigest()
    
    reg_sha = cp["sha256"]
    reg_match = (file_sha == reg_sha)
    
    print(f"{cid:<28} | {st.st_size:<8} | {mtime_dt} | {total_params:<6} | {len(keys):<7} | {t_hash[:16]}... | {file_sha[:16]}... ({'MATCH' if reg_match else 'FAIL'})")
    
    results.append({
        "cid": cid,
        "rel_path": cp['rel_path'],
        "size": st.st_size,
        "mtime": mtime_dt,
        "params": total_params,
        "tensor_count": len(keys),
        "tensor_weights_sha": t_hash,
        "file_sha": file_sha,
        "reg_sha": reg_sha,
        "reg_match": reg_match,
        "input_dim": cp["input_dim"],
        "metadata_keys": list(metadata_dict.keys()),
        "tensor_shapes": {k: list(weights_dict[k].shape) for k in keys}
    })

# Save JSON audit for detailed inspection
with open("experiments/reports/deep_checkpoint_audit.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\nAudit saved to experiments/reports/deep_checkpoint_audit.json")
