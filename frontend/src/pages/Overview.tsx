import React from 'react';
import { Card } from '../components/common/Card';
import { StatCard } from '../components/common/StatCard';
import { Badge } from '../components/common/Badge';
import { Alert } from '../components/common/Alert';
import {
  ShieldAlert,
  Brain,
  Database,
  TrendingDown,
  Lock,
  Cpu,
  CheckCircle2,
} from 'lucide-react';

export const Overview: React.FC = () => {
  const classes = [
    {
      name: 'BENIGN',
      protocol: 'TCP / UDP',
      desc: 'Normal background traffic across enterprise workstations and servers.',
      color: 'emerald',
      count: '1,097,360 flows (67.4%)',
      task: 'Task 1, 2, 3 (Disjoint Training)',
    },
    {
      name: 'DoS Hulk',
      protocol: 'HTTP (Port 80/443)',
      desc: 'High-rate obfuscated HTTP GET requests targeting resource exhaustion.',
      color: 'danger',
      count: '231,073 flows (14.2%)',
      task: 'Task 1 (Initial Attack)',
    },
    {
      name: 'PortScan',
      protocol: 'SYN Probing',
      desc: 'Rapid reconnaissance scanning to detect active hosts and open listening ports.',
      color: 'warning',
      count: '158,930 flows (9.8%)',
      task: 'Task 2 (Recon & Volumetric)',
    },
    {
      name: 'DDoS',
      protocol: 'TCP Flood',
      desc: 'Volumetric distributed denial of service saturating gateway bandwidth.',
      color: 'warning',
      count: '128,027 flows (7.9%)',
      task: 'Task 2 (Recon & Volumetric)',
    },
    {
      name: 'FTP-Patator',
      protocol: 'FTP (Port 21)',
      desc: 'Multi-threaded dictionary brute-force password cracking on FTP daemon.',
      color: 'purple',
      count: '7,938 flows (0.5%)',
      task: 'Task 3 (Credential Brute-Force)',
    },
    {
      name: 'SSH-Patator',
      protocol: 'SSH (Port 22)',
      desc: 'Targeted dictionary brute-force authentication attempts against SSH.',
      color: 'cyan',
      count: '5,897 flows (0.4%)',
      task: 'Task 3 (Credential Brute-Force)',
    },
  ];

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      {/* Hero Banner */}
      <div className="relative overflow-hidden rounded-2xl bg-gradient-to-r from-cyan-950/40 via-cyber-surface to-cyber-surface border border-cyan-500/20 p-8 shadow-xl">
        <div className="relative z-10 space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="cyan">EDGE IDS PROTOTYPE</Badge>
            <Badge variant="emerald">EWC REGULARIZATION λ=5000</Badge>
            <Badge variant="purple">CIC-IDS2017 BENCHMARK</Badge>
          </div>
          <h1 className="text-3xl lg:text-4xl font-extrabold text-white tracking-tight">
            Continual Learning System for Adaptive Edge Intrusion Detection Mitigating Catastrophic Forgetting
          </h1>
          <p className="text-sm lg:text-base text-gray-300 max-w-3xl leading-relaxed">
            An edge intrusion detection model that learns new attack types in sequence (Task 1 → 2 → 3)
            and uses Elastic Weight Consolidation (EWC) to reduce forgetting of earlier attacks, without
            storing raw historical traffic. Results are measured offline on recorded CIC-IDS2017 flows.
          </p>
        </div>
        <div className="absolute -right-10 -bottom-10 opacity-10 text-cyan-400 pointer-events-none">
          <ShieldAlert className="w-96 h-96" />
        </div>
      </div>

      {/* High-Level Metric KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Benchmark Dataset Size"
          value="1,629,225"
          subtitle="Real CIC-IDS2017 Flows"
          icon={<Database className="w-4 h-4" />}
          badge="100% AUDITED"
          badgeColor="cyan"
        />
        <StatCard
          title="Average Task Accuracy (A3)"
          value="79.29%"
          subtitle="Model B (EWC Sequential)"
          icon={<Brain className="w-4 h-4" />}
          badge="± 2.06%"
          badgeColor="emerald"
        />
        <StatCard
          title="Catastrophic Forgetting (F)"
          value="23.76%"
          subtitle="EWC vs Naive 24.04%"
          icon={<TrendingDown className="w-4 h-4" />}
          badge="-0.28% REDUCTION"
          badgeColor="emerald"
        />
        <StatCard
          title="Model Footprint (Edge)"
          value="20,838"
          subtitle="Trainable Parameters (81 KB)"
          icon={<Cpu className="w-4 h-4" />}
          badge="< 10ms INFERENCE"
          badgeColor="cyan"
        />
      </div>

      {/* The Core Challenge & EWC Solution */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="The Catastrophic Forgetting Dilemma at the Edge">
          <div className="space-y-4 text-xs text-gray-300 leading-relaxed">
            <p>
              In production network security, attack vectors arrive chronologically in distinct phases.
              Standard supervised fine-tuning suffers from <strong>catastrophic amnesia</strong>: learning
              new attacks like SSH/FTP brute-force overwrites the neural representations previously acquired
              for DoS Hulk or DDoS.
            </p>
            <div className="p-4 bg-rose-950/20 border border-rose-800/40 rounded-xl space-y-2">
              <span className="font-semibold text-rose-300 flex items-center gap-1.5 text-xs">
                <ShieldAlert className="w-4 h-4 text-rose-400" /> Naive Sequential Degradation (Model A)
              </span>
              <p className="text-[11px] text-rose-200/80">
                Without regularized constraints, sequential training results in catastrophic amnesia on Task 1
                attacks (DoS Hulk recall drops significantly as weights are reassigned to accommodate Task 2 and 3).
              </p>
            </div>
            <p>
              Edge appliances cannot retain historical traffic batches due to <strong>storage constraints</strong>,
              <strong> privacy regulations (GDPR/HIPAA)</strong>, and memory bandwidth limits. An exemplar-free
              continual learning strategy is strictly mandatory.
            </p>
          </div>
        </Card>

        <Card title="Elastic Weight Consolidation (EWC) Formulation">
          <div className="space-y-4 text-xs text-gray-300 leading-relaxed">
            <p>
              Elastic Weight Consolidation slows down learning on weights critical to previous tasks by
              approximating the posterior distribution of weights via a diagonal Laplace approximation:
            </p>
            <div className="p-4 bg-cyber-bg/90 border border-cyan-500/30 rounded-xl font-mono text-center text-xs text-cyan-300 shadow-inner">
              <span className="block text-sm font-bold text-white mb-1">
                ℒ(θ) = ℒ_current(θ) + ∑_i (λ / 2) · F_i · (θ_i - θ*_A,i)²
              </span>
              <span className="text-[11px] text-cyber-muted">
                where F_i is the empirical Fisher Information diagonal and λ = 5000.0
              </span>
            </div>
            <div className="space-y-2 text-[11px]">
              <div className="flex items-start gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400 flex-shrink-0 mt-0.5" />
                <span>
                  <strong>Fisher Sample Matrix (N=5000):</strong> Computed at the end of each task to measure
                  parameter sensitivity with respect to old task log-likelihood.
                </span>
              </div>
              <div className="flex items-start gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400 flex-shrink-0 mt-0.5" />
                <span>
                  <strong>LayerNorm Architecture:</strong> Parameters are protected natively by EWC without the
                  drift issues inherent to BatchNorm running statistics buffers.
                </span>
              </div>
            </div>
          </div>
        </Card>
      </div>

      {/* Six Benchmark Classes */}
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-bold text-white tracking-wide flex items-center gap-2">
            <Lock className="w-5 h-5 text-cyan-400" />
            Six Target Intrusion Benchmark Classes
          </h2>
          <span className="text-xs text-cyber-muted font-mono">CIC-IDS2017 Real Pool: 1,629,225 flows</span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {classes.map((c) => (
            <Card key={c.name} className="hover:border-cyan-500/30 transition-all">
              <div className="flex items-start justify-between mb-2">
                <div>
                  <h4 className="font-bold text-white text-sm">{c.name}</h4>
                  <span className="text-[10px] font-mono text-cyan-400">{c.protocol}</span>
                </div>
                <Badge variant={c.color as any} size="sm">
                  {c.task}
                </Badge>
              </div>
              <p className="text-xs text-cyber-muted mb-3 leading-relaxed">{c.desc}</p>
              <div className="pt-2 border-t border-cyber-border/60 flex items-center justify-between text-[11px] font-mono">
                <span className="text-gray-400">Total Support:</span>
                <span className="text-white font-semibold">{c.count}</span>
              </div>
            </Card>
          ))}
        </div>
      </div>

      {/* IDSNet Neural Network Architecture */}
      <Card title="IDSNet Edge Neural Architecture (PyTorch MLP with LayerNorm)">
        <div className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 text-center">
            <div className="p-3 bg-cyber-bg border border-cyber-border rounded-xl">
              <span className="text-[10px] font-mono text-cyber-muted uppercase">Input Layer</span>
              <p className="text-base font-bold text-cyan-400 mt-1">76 / 77 Features</p>
              <span className="text-[10px] text-gray-400">RobustScaler (IQR)</span>
            </div>
            <div className="p-3 bg-cyber-bg border border-cyber-border rounded-xl">
              <span className="text-[10px] font-mono text-cyber-muted uppercase">Hidden Block 1</span>
              <p className="text-base font-bold text-white mt-1">Linear (128)</p>
              <span className="text-[10px] text-emerald-400">LayerNorm + ReLU + Drop 0.2</span>
            </div>
            <div className="p-3 bg-cyber-bg border border-cyber-border rounded-xl">
              <span className="text-[10px] font-mono text-cyber-muted uppercase">Hidden Block 2</span>
              <p className="text-base font-bold text-white mt-1">Linear (64)</p>
              <span className="text-[10px] text-emerald-400">LayerNorm + ReLU + Drop 0.2</span>
            </div>
            <div className="p-3 bg-cyber-bg border border-cyber-border rounded-xl">
              <span className="text-[10px] font-mono text-cyber-muted uppercase">Hidden Block 3</span>
              <p className="text-base font-bold text-white mt-1">Linear (32)</p>
              <span className="text-[10px] text-emerald-400">LayerNorm + ReLU</span>
            </div>
            <div className="p-3 bg-cyber-bg border border-cyan-500/40 rounded-xl">
              <span className="text-[10px] font-mono text-cyan-400 uppercase">Output Head</span>
              <p className="text-base font-bold text-cyan-400 mt-1">Linear (6)</p>
              <span className="text-[10px] text-gray-300">Softmax Logits</span>
            </div>
          </div>

          <Alert type="info" title="Scientific Architecture Verification">
            In Phase 2, we replaced standard BatchNorm with <strong>Layer Normalization</strong>. Because EWC protects
            named model parameters (weights & biases) through its quadratic Fisher penalty, it cannot protect untracked
            running mean and running variance buffers of BatchNorm. LayerNorm evaluates statistics over feature dimensions
            per sample at inference time, providing mathematical consistency and deterministic continual regularization.
          </Alert>
        </div>
      </Card>
    </div>
  );
};

