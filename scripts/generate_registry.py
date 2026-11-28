import os
import hashlib
import json
import torch

ckpt_dir = 'models/checkpoints/real_experiments'
results = []
for cfg in ['no_port', 'with_port']:
    for seed in ['42', '123', '999']:
        for model, fname in [('model_a', 'model_naive_task_3.pt'), ('model_b', 'model_ewc_task_3.pt')]:
            p = os.path.join(ckpt_dir, cfg, f'seed_{seed}', model, fname)
            with open(p, 'rb') as f:
                content = f.read()
                h = hashlib.sha256(content).hexdigest()
            sz = len(content)
            ckpt = torch.load(p, map_location='cpu')
            fc1_w = ckpt['model_state_dict']['feature_extractor.0.weight'].shape
            out_w = ckpt['model_state_dict']['classifier.weight'].shape
            results.append({
                'config': cfg,
                'seed': int(seed),
                'model_name': 'Model A (Naive)' if model == 'model_a' else 'Model B (EWC)',
                'model_key': model,
                'filename': fname,
                'rel_path': p.replace('\\', '/'),
                'byte_size': sz,
                'sha256': h,
                'task_id': ckpt.get('task_id', 3),
                'strategy': ckpt.get('strategy', 'unknown'),
                'lambda_reg': ckpt.get('lambda_reg', 0.0),
                'input_dim': fc1_w[1],
                'hidden_dim': fc1_w[0],
                'output_dim': out_w[0],
                'num_parameters': sum(p.numel() for p in ckpt['model_state_dict'].values())
            })

for r in results:
    print(f"{r['config']:10} | seed {r['seed']:3} | {r['model_name']:15} | in={r['input_dim']} out={r['output_dim']} | lambda={r['lambda_reg']} | bytes={r['byte_size']} | sha256={r['sha256']}")

with open('experiments/reports/checkpoint_registry.json', 'w') as f:
    json.dump(results, f, indent=2)
print('\nWrote experiments/reports/checkpoint_registry.json')
