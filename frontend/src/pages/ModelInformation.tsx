import React, { useState } from 'react';
import { Card } from '../components/common/Card';
import { StatCard } from '../components/common/StatCard';
import { Badge } from '../components/common/Badge';
import {
  Cpu,
  ShieldCheck,
  Database,
  Lock,
  Copy,
  Check,
} from 'lucide-react';
import checkpointsData from '../data/checkpoints.json';

export const ModelInformation: React.FC = () => {
  const [copiedHash, setCopiedHash] = useState<string | null>(null);
  const [filterConfig, setFilterConfig] = useState<'all' | 'no_port' | 'with_port'>('all');

  const filteredCheckpoints = checkpointsData.filter((cp) => {
    if (filterConfig === 'all') return true;
    return cp.config === filterConfig;
  });

  const handleCopy = (text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedHash(text);
    setTimeout(() => setCopiedHash(null), 2000);
  };

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-cyber-border pb-5">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2">
            <Cpu className="w-6 h-6 text-cyan-400" />
            Model Registry & Checkpoint Provenance
          </h1>
          <p className="text-xs text-cyber-muted mt-1">
            Complete inventory of the 12 certified continual learning neural models and frozen preprocessing objects.
          </p>
        </div>

        <div className="flex items-center gap-2 bg-cyber-card p-1 rounded-lg border border-cyber-border">
          <button
            onClick={() => setFilterConfig('all')}
            className={`px-3 py-1.5 rounded-md text-xs font-mono transition-all ${
              filterConfig === 'all'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 font-semibold'
                : 'text-cyber-muted hover:text-white'
            }`}
          >
            All Checkpoints (12)
          </button>
          <button
            onClick={() => setFilterConfig('no_port')}
            className={`px-3 py-1.5 rounded-md text-xs font-mono transition-all ${
              filterConfig === 'no_port'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 font-semibold'
                : 'text-cyber-muted hover:text-white'
            }`}
          >
            76 Features (6)
          </button>
          <button
            onClick={() => setFilterConfig('with_port')}
            className={`px-3 py-1.5 rounded-md text-xs font-mono transition-all ${
              filterConfig === 'with_port'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 font-semibold'
                : 'text-cyber-muted hover:text-white'
            }`}
          >
            77 Features (6)
          </button>
        </div>
      </div>

      {/* KPI Stats */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Certified Checkpoints"
          value="12 Models"
          subtitle="All Hash-Verified"
          icon={<ShieldCheck className="w-4 h-4" />}
          badge="100% AUDITED"
          badgeColor="cyan"
        />
        <StatCard
          title="LayerNorm Parameters"
          value="20,838"
          subtitle="76-Feature Topology"
          icon={<Cpu className="w-4 h-4" />}
          badge="81 KB WEIGHTS"
          badgeColor="emerald"
        />
        <StatCard
          title="Preprocessing Pipeline"
          value="RobustScaler"
          subtitle="Fitted on T1 Train Only"
          icon={<Database className="w-4 h-4" />}
          badge="PERMANENTLY FROZEN"
          badgeColor="amber"
        />
        <StatCard
          title="Regularization Bound"
          value="λ = 5,000"
          subtitle="Model B EWC Penalty"
          icon={<Lock className="w-4 h-4" />}
          badge="N=5000 FISHER"
          badgeColor="purple"
        />
      </div>

      {/* Preprocessor Architecture Card */}
      <Card title="Certified Frozen Preprocessor Objects">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="p-4 bg-cyber-bg border border-cyber-border rounded-xl space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-white font-mono">preprocessor_76_features.joblib</span>
              <Badge variant="cyan" size="sm">76 FEATURES</Badge>
            </div>
            <p className="text-[11px] text-cyber-muted">
              Excludes Destination Port & duplicate Fwd Header Length.1. RobustScaler (IQR 25-75) with SimpleImputer(strategy='median').
            </p>
            <div className="pt-2 border-t border-cyber-border flex items-center justify-between font-mono text-[10px]">
              <span className="text-gray-400">SHA-256 Digest:</span>
              <span className="text-cyan-300 truncate max-w-[200px]" title="54f5068e5927ad9299d2110c4923e067645d94723bbcfc79ad0dddbdd676a6ce">
                54f5068e5927ad...
              </span>
            </div>
          </div>

          <div className="p-4 bg-cyber-bg border border-cyber-border rounded-xl space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-white font-mono">preprocessor_77_features.joblib</span>
              <Badge variant="purple" size="sm">77 FEATURES</Badge>
            </div>
            <p className="text-[11px] text-cyber-muted">
              Includes Destination Port for ablation evaluation. Scaled and normalized under strictly identical conditions.
            </p>
            <div className="pt-2 border-t border-cyber-border flex items-center justify-between font-mono text-[10px]">
              <span className="text-gray-400">SHA-256 Digest:</span>
              <span className="text-cyan-300 truncate max-w-[200px]" title="eae4c502682e0bd9a1f0a1097d59204a8d33481d35b7537e3df5465d64c838ff">
                eae4c502682e...
              </span>
            </div>
          </div>
        </div>
      </Card>

      {/* Checkpoint Table */}
      <Card title="Registry of 12 Registered Continual Learning Checkpoints">
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-cyber-bg/80 text-cyber-muted font-mono uppercase text-[10px] border-b border-cyber-border">
              <tr>
                <th className="py-2.5 px-3">Config</th>
                <th className="py-2.5 px-3">Model Architecture</th>
                <th className="py-2.5 px-3 text-center">Seed</th>
                <th className="py-2.5 px-3 text-center">Inputs</th>
                <th className="py-2.5 px-3 text-center">Parameters</th>
                <th className="py-2.5 px-3 text-center">EWC λ</th>
                <th className="py-2.5 px-3">Cryptographic SHA-256 Digest</th>
                <th className="py-2.5 px-3 text-right">Integrity</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-cyber-border/40 font-mono">
              {filteredCheckpoints.map((cp, idx) => {
                const isEWC = cp.strategy === 'ewc';
                return (
                  <tr key={idx} className="hover:bg-cyber-card/40 transition-colors">
                    <td className="py-2 px-3">
                      <span className="text-cyan-400 font-semibold">{cp.config}</span>
                    </td>
                    <td className="py-2 px-3 font-semibold text-white flex items-center gap-2">
                      <span className={`w-2 h-2 rounded-full ${isEWC ? 'bg-cyan-400' : 'bg-rose-400'}`} />
                      {cp.model_name}
                    </td>
                    <td className="py-2 px-3 text-center text-gray-300">{cp.seed}</td>
                    <td className="py-2 px-3 text-center text-gray-300">{cp.input_dim}</td>
                    <td className="py-2 px-3 text-center text-gray-300">{cp.num_parameters.toLocaleString()}</td>
                    <td className="py-2 px-3 text-center text-amber-300">
                      {isEWC ? cp.lambda_reg.toFixed(0) : '-'}
                    </td>
                    <td className="py-2 px-3">
                      <div className="flex items-center gap-1.5">
                        <span className="text-[10px] text-cyber-muted truncate max-w-[180px]" title={cp.sha256}>
                          {cp.sha256.slice(0, 16)}...{cp.sha256.slice(-8)}
                        </span>
                        <button
                          onClick={() => handleCopy(cp.sha256)}
                          title="Copy full SHA-256"
                          className="p-1 hover:text-white text-gray-500 rounded"
                        >
                          {copiedHash === cp.sha256 ? (
                            <Check className="w-3 h-3 text-emerald-400" />
                          ) : (
                            <Copy className="w-3 h-3" />
                          )}
                        </button>
                      </div>
                    </td>
                    <td className="py-2 px-3 text-right">
                      <Badge variant="emerald" size="sm">VERIFIED</Badge>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
};

