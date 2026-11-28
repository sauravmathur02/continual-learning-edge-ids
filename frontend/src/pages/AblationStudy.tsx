import React from 'react';
import { Card } from '../components/common/Card';
import { StatCard } from '../components/common/StatCard';
import { Badge } from '../components/common/Badge';
import { Alert } from '../components/common/Alert';
import {
  Sliders,
  Layers,
  TrendingUp,
  Shield,
  Zap,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';

export const AblationStudy: React.FC = () => {
  const comparisonData = [
    {
      metric: 'Average Task Accuracy (A3)',
      '76 Feats (Naive)': 80.23,
      '77 Feats (Naive)': 85.10,
      '76 Feats (EWC)': 79.29,
      '77 Feats (EWC)': 85.87,
    },
    {
      metric: 'Catastrophic Forgetting (F)',
      '76 Feats (Naive)': 24.04,
      '77 Feats (Naive)': 19.92,
      '76 Feats (EWC)': 23.76,
      '77 Feats (EWC)': 17.94,
    },
    {
      metric: 'Global Accuracy (%)',
      '76 Feats (Naive)': 62.64,
      '77 Feats (Naive)': 66.41,
      '76 Feats (EWC)': 63.43,
      '77 Feats (EWC)': 68.98,
    },
    {
      metric: 'Global Macro-F1 (x100)',
      '76 Feats (Naive)': 19.87,
      '77 Feats (Naive)': 24.79,
      '76 Feats (EWC)': 23.89,
      '77 Feats (EWC)': 29.42,
    },
  ];

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      {/* Header */}
      <div className="border-b border-cyber-border pb-5">
        <div className="flex flex-wrap items-center gap-2 mb-2">
          <Badge variant="cyan">PHASE 3 METHODOLOGICAL ABLATION</Badge>
          <Badge variant="purple">SHARED 248,421 TEST PARTITION</Badge>
          <Badge variant="emerald">SHORTCUT LEARNING AUDIT</Badge>
        </div>
        <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2">
          <Sliders className="w-6 h-6 text-cyan-400" />
          Destination Port Feature Ablation Study
        </h1>
        <p className="text-xs text-cyber-muted mt-1">
          Evaluating 76 pure behavioral flow features versus 77 features (including Destination Port) on an identical shared test partition.
        </p>
      </div>

      {/* KPI Stats */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Accuracy With Port"
          value="85.87%"
          subtitle="Model B (77 Feats)"
          icon={<TrendingUp className="w-4 h-4" />}
          badge="+6.58% SHIFT"
          badgeColor="cyan"
        />
        <StatCard
          title="Forgetting With Port"
          value="17.94%"
          subtitle="Model B (77 Feats)"
          icon={<Zap className="w-4 h-4" />}
          badge="-5.82% DROP"
          badgeColor="emerald"
        />
        <StatCard
          title="Shared Evaluation Pool"
          value="248,421"
          subtitle="Zero-Leakage Test Flows"
          icon={<Layers className="w-4 h-4" />}
          badge="STRICTLY IDENTICAL"
          badgeColor="purple"
        />
        <StatCard
          title="Production Baseline"
          value="76 Features"
          subtitle="Behavioral Gold Standard"
          icon={<Shield className="w-4 h-4" />}
          badge="PORT-AGNOSTIC"
          badgeColor="amber"
        />
      </div>

      {/* Deep Dive Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Shared Partition Protocol (Why Test Sets Must Be Identical)">
          <div className="space-y-3 text-xs text-gray-300 leading-relaxed">
            <p>
              In initial experimental runs, feature-group hashing including Destination Port produced
              a test partition of 240,119 records, whereas the 76-feature configuration produced 248,421 records.
            </p>
            <div className="p-3 bg-cyber-bg border border-cyan-500/20 rounded-lg space-y-2 font-mono text-[11px]">
              <span className="text-cyan-400 font-bold block">The Harmonized Protocol:</span>
              <p className="text-gray-300">
                1. Establish global Train (1,131,592), Val (249,212), and Test (248,421) assignments strictly using the 76 behavioral feature group hash.
              </p>
              <p className="text-gray-300">
                2. Apply the Destination Port ablation purely by appending column 77 without changing row memberships.
              </p>
              <p className="text-emerald-400 font-semibold">
                ✓ Guaranteed mathematical comparability on exactly the same 248,421 test flows.
              </p>
            </div>
            <p>
              This rigorous protocol eliminated any confounding variable caused by partition drift.
            </p>
          </div>
        </Card>

        <Card title="The 'Shortcut Learning' Phenomenon in Network Security">
          <div className="space-y-3 text-xs text-gray-300 leading-relaxed">
            <p>
              Why does adding Destination Port inflate accuracy and reduce catastrophic forgetting?
            </p>
            <div className="space-y-2 text-[11px] font-mono">
              <div className="p-2 bg-cyber-bg rounded border border-cyber-border flex justify-between">
                <span className="text-gray-400">FTP-Patator:</span>
                <span className="text-cyan-300">Almost exclusively attacks Port 21</span>
              </div>
              <div className="p-2 bg-cyber-bg rounded border border-cyber-border flex justify-between">
                <span className="text-gray-400">SSH-Patator:</span>
                <span className="text-cyan-300">Almost exclusively attacks Port 22</span>
              </div>
              <div className="p-2 bg-cyber-bg rounded border border-cyber-border flex justify-between">
                <span className="text-gray-400">DoS Hulk:</span>
                <span className="text-cyan-300">Concentrated on Ports 80 & 443</span>
              </div>
            </div>
            <Alert type="warning" title="Vulnerability to Port Redirection">
              When Destination Port is present, the neural network learns a <em>trivial lookup table</em> rather
              than deep packet dynamics (inter-arrival times, packet lengths, TCP flag sequences). In real-world attacks,
              adversaries routinely utilize non-standard ports (e.g. SSH on port 2222, reverse HTTP shells on high ports).
              The 76-feature behavioral model provides true zero-day robustness.
            </Alert>
          </div>
        </Card>
      </div>

      {/* Comparative Bar Chart */}
      <Card title="Direct Metric Comparison: 76 Features vs 77 Features (Shared Test Partition)">
        <div className="space-y-4">
          <div className="h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData} margin={{ top: 20, right: 30, left: 10, bottom: 20 }}>
                <XAxis dataKey="metric" stroke="#9ca3af" fontSize={11} />
                <YAxis stroke="#9ca3af" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#111827', borderColor: '#374151', borderRadius: '8px', fontSize: '12px' }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />
                <Bar dataKey="76 Feats (Naive)" fill="#f87171" name="76 Feats — Model A (Naive)" radius={[3, 3, 0, 0]} />
                <Bar dataKey="76 Feats (EWC)" fill="#38bdf8" name="76 Feats — Model B (EWC)" radius={[3, 3, 0, 0]} />
                <Bar dataKey="77 Feats (Naive)" fill="#f43f5e" name="77 Feats — Model A (Naive)" radius={[3, 3, 0, 0]} />
                <Bar dataKey="77 Feats (EWC)" fill="#10b981" name="77 Feats — Model B (EWC)" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="p-3 bg-cyber-bg rounded-lg border border-cyber-border text-xs text-cyber-muted">
            <strong className="text-white">Conclusion:</strong> While 77 features provide a higher raw statistical score on
            static benchmarks, the <strong>76 behavioral flow features</strong> represent the robust, production-ready
            solution for adaptive edge cyber-defense.
          </div>
        </div>
      </Card>
    </div>
  );
};

