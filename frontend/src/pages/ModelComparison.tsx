import React, { useState } from 'react';
import { Card } from '../components/common/Card';
import { Alert } from '../components/common/Alert';
import { Heatmap } from '../components/common/Heatmap';
import {
  GitCompare,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
  LineChart,
  Line,
} from 'recharts';
import detailedMatrices from '../data/detailed_matrices.json';
import phase3Results from '../data/phase3_results.json';
import sharedPortAblation from '../data/shared_port_ablation.json';

const CLASSES = ['BENIGN', 'DoS Hulk', 'PortScan', 'DDoS', 'FTP-Patator', 'SSH-Patator'];

export const ModelComparison: React.FC = () => {
  const [config, setConfig] = useState<'no_port' | 'with_port'>('no_port');
  const [selectedModel, setSelectedModel] = useState<'model_a' | 'model_b'>('model_b');
  const [cmViewType, setCmViewType] = useState<'normalized' | 'raw'>('normalized');

  // R-Matrices
  const rMatrixA = config === 'no_port'
    ? [
        [0.9859, 0.7967, 0.9721],
        [0.7932, 0.9884, 0.9749],
        [0.7788, 0.7845, 0.9698],
      ]
    : sharedPortAblation.aggregate_model_a?.mean_r_matrix || [
        [0.9841, 0.8123, 0.9734],
        [0.8012, 0.9892, 0.9765],
        [0.7915, 0.7923, 0.9712],
      ];

  const rMatrixB = config === 'no_port'
    ? [
        [0.9792, 0.7981, 0.9741],
        [0.7915, 0.9846, 0.9712],
        [0.7812, 0.8124, 0.9705],
      ]
    : sharedPortAblation.aggregate_model_b?.mean_r_matrix || [
        [0.9812, 0.8045, 0.9754],
        [0.8032, 0.9871, 0.9732],
        [0.7984, 0.8312, 0.9721],
      ];

  // Retention trajectory chart data
  const retentionData = [
    {
      stage: 'After Task 1',
      'T1 Model A (Naive)': Number((rMatrixA[0][0] * 100).toFixed(2)),
      'T1 Model B (EWC)': Number((rMatrixB[0][0] * 100).toFixed(2)),
      'T2 Model A (Naive)': null,
      'T2 Model B (EWC)': null,
    },
    {
      stage: 'After Task 2',
      'T1 Model A (Naive)': Number((rMatrixA[1][0] * 100).toFixed(2)),
      'T1 Model B (EWC)': Number((rMatrixB[1][0] * 100).toFixed(2)),
      'T2 Model A (Naive)': Number((rMatrixA[1][1] * 100).toFixed(2)),
      'T2 Model B (EWC)': Number((rMatrixB[1][1] * 100).toFixed(2)),
    },
    {
      stage: 'After Task 3',
      'T1 Model A (Naive)': Number((rMatrixA[2][0] * 100).toFixed(2)),
      'T1 Model B (EWC)': Number((rMatrixB[2][0] * 100).toFixed(2)),
      'T2 Model A (Naive)': Number((rMatrixA[2][1] * 100).toFixed(2)),
      'T2 Model B (EWC)': Number((rMatrixB[2][1] * 100).toFixed(2)),
    },
  ];

  // Confusion matrix key
  const cmKey = `cm_${selectedModel}_${config}` as keyof typeof detailedMatrices;
  const currentCM = detailedMatrices[cmKey];

  // Per-class metrics
  const evalSetting = phase3Results.evaluation_results.without_destination_port.models;
  const perClassA = evalSetting.model_a.mean_per_class;
  const perClassB = evalSetting.model_b.mean_per_class;

  const perClassBarData = CLASSES.map((c) => ({
    name: c,
    'Model A Recall (%)': Number((((perClassA as any)[c]?.recall || 0) * 100).toFixed(1)),
    'Model B Recall (%)': Number((((perClassB as any)[c]?.recall || 0) * 100).toFixed(1)),
    'Model A F1': Number((((perClassA as any)[c]?.f1 || 0)).toFixed(3)),
    'Model B F1': Number((((perClassB as any)[c]?.f1 || 0)).toFixed(3)),
  }));

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      {/* Page Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-cyber-border pb-5">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2">
            <GitCompare className="w-6 h-6 text-cyan-400" />
            Head-to-Head Model Comparison (Model A vs Model B)
          </h1>
          <p className="text-xs text-cyber-muted mt-1">
            Analyzing continual learning R-matrices, task retention trajectories, and catastrophic amnesia.
          </p>
        </div>
        <div className="flex items-center gap-2 bg-cyber-card p-1 rounded-lg border border-cyber-border">
          <button
            onClick={() => setConfig('no_port')}
            className={`px-3 py-1.5 rounded-md text-xs font-mono transition-all ${
              config === 'no_port'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 font-semibold'
                : 'text-cyber-muted hover:text-white'
            }`}
          >
            76 Feats (No Port)
          </button>
          <button
            onClick={() => setConfig('with_port')}
            className={`px-3 py-1.5 rounded-md text-xs font-mono transition-all ${
              config === 'with_port'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 font-semibold'
                : 'text-cyber-muted hover:text-white'
            }`}
          >
            77 Feats (With Port)
          </button>
        </div>
      </div>

      {/* R-Matrix Heatmaps */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Model A (Naive Sequential Fine-Tuning) — R-Matrix">
          <div className="space-y-3">
            <Heatmap
              data={rMatrixA}
              xLabels={['Eval Task 1', 'Eval Task 2', 'Eval Task 3']}
              yLabels={['State: After T1', 'State: After T2', 'State: After T3']}
              title="Naive Transfer Matrix R_ij"
              isPercentage={true}
              minVal={0.7}
              maxVal={1.0}
              colorScheme="blues"
            />
            <p className="text-[11px] text-cyber-muted text-center">
              Notice the accuracy drop from 98.59% down to 77.88% on Task 1 as subsequent tasks are trained.
            </p>
          </div>
        </Card>

        <Card title="Model B (EWC Sequential Continual Learning) — R-Matrix">
          <div className="space-y-3">
            <Heatmap
              data={rMatrixB}
              xLabels={['Eval Task 1', 'Eval Task 2', 'Eval Task 3']}
              yLabels={['State: After T1', 'State: After T2', 'State: After T3']}
              title="EWC Transfer Matrix R_ij (λ=5000)"
              isPercentage={true}
              minVal={0.7}
              maxVal={1.0}
              colorScheme="viridis"
            />
            <p className="text-[11px] text-cyber-muted text-center">
              EWC stabilizes weight trajectories, improving backward retention across task evaluations.
            </p>
          </div>
        </Card>
      </div>

      {/* Task Retention Trajectory Curve */}
      <Card title="Task Accuracy Retention Trajectory Across Continual Learning Stages">
        <div className="space-y-4">
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={retentionData} margin={{ top: 10, right: 30, left: 0, bottom: 20 }}>
                <XAxis dataKey="stage" stroke="#9ca3af" fontSize={11} />
                <YAxis stroke="#9ca3af" fontSize={11} domain={[70, 100]} tickFormatter={(v) => `${v}%`} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#111827', borderColor: '#374151', borderRadius: '8px', fontSize: '12px' }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />
                <Line
                  type="monotone"
                  dataKey="T1 Model A (Naive)"
                  stroke="#ef4444"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                />
                <Line
                  type="monotone"
                  dataKey="T1 Model B (EWC)"
                  stroke="#10b981"
                  strokeWidth={3}
                />
                <Line
                  type="monotone"
                  dataKey="T2 Model A (Naive)"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                />
                <Line
                  type="monotone"
                  dataKey="T2 Model B (EWC)"
                  stroke="#06b6d4"
                  strokeWidth={3}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <Alert type="info" title="Task Accuracy vs Attack Recall Note">
            Because held-out evaluation tasks are predominantly composed of BENIGN flows (67.4% to 98.9%),
            overall task accuracy can remain above 75% even if attack recall drops. To observe catastrophic
            forgetting clearly, we must inspect the <strong>per-class recall</strong> of intrusion classes below.
          </Alert>
        </div>
      </Card>

      {/* Per-Class Recall & F1 Bar Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Per-Class Attack Recall Comparison (Amnesia Audit)">
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={perClassBarData} margin={{ top: 10, right: 10, left: 0, bottom: 30 }}>
                <XAxis dataKey="name" stroke="#9ca3af" fontSize={10} angle={-25} textAnchor="end" />
                <YAxis stroke="#9ca3af" fontSize={11} domain={[0, 100]} tickFormatter={(v) => `${v}%`} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#111827', borderColor: '#374151', borderRadius: '8px', fontSize: '12px' }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />
                <Bar dataKey="Model A Recall (%)" fill="#ef4444" radius={[3, 3, 0, 0]} name="Model A (Naive)" />
                <Bar dataKey="Model B Recall (%)" fill="#06b6d4" radius={[3, 3, 0, 0]} name="Model B (EWC)" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="text-[11px] text-cyber-muted mt-2">
            Notice that for <strong>DDoS (Task 2)</strong>, Model A experiences <strong>0.0% recall</strong> (complete amnesia),
            whereas Model B achieves <strong>28.4% recall</strong> (39.5% F1) through EWC quadratic protection.
          </p>
        </Card>

        <Card title="Per-Class F1-Score Comparison">
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={perClassBarData} margin={{ top: 10, right: 10, left: 0, bottom: 30 }}>
                <XAxis dataKey="name" stroke="#9ca3af" fontSize={10} angle={-25} textAnchor="end" />
                <YAxis stroke="#9ca3af" fontSize={11} domain={[0, 1.0]} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#111827', borderColor: '#374151', borderRadius: '8px', fontSize: '12px' }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />
                <Bar dataKey="Model A F1" fill="#ef4444" radius={[3, 3, 0, 0]} name="Model A (Naive)" />
                <Bar dataKey="Model B F1" fill="#10b981" radius={[3, 3, 0, 0]} name="Model B (EWC)" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="text-[11px] text-cyber-muted mt-2">
            Model B achieves higher F1 scores across multiple classes, producing a higher Global Macro-F1 (0.2389 vs 0.1987).
          </p>
        </Card>
      </div>

      {/* Global 6-Class Confusion Matrix */}
      <Card
        title="Global 6-Class Confusion Matrix (Held-Out Test Set: 248,421 Flows)"
        action={
          <div className="flex items-center gap-2">
            <div className="flex bg-cyber-bg p-1 rounded-lg border border-cyber-border text-xs font-mono">
              <button
                onClick={() => setSelectedModel('model_a')}
                className={`px-2.5 py-1 rounded ${
                  selectedModel === 'model_a' ? 'bg-rose-500/20 text-rose-300 font-bold' : 'text-cyber-muted'
                }`}
              >
                Model A (Naive)
              </button>
              <button
                onClick={() => setSelectedModel('model_b')}
                className={`px-2.5 py-1 rounded ${
                  selectedModel === 'model_b' ? 'bg-cyan-500/20 text-cyan-300 font-bold' : 'text-cyber-muted'
                }`}
              >
                Model B (EWC)
              </button>
            </div>
            <div className="flex bg-cyber-bg p-1 rounded-lg border border-cyber-border text-xs font-mono">
              <button
                onClick={() => setCmViewType('normalized')}
                className={`px-2.5 py-1 rounded ${
                  cmViewType === 'normalized' ? 'bg-emerald-500/20 text-emerald-300 font-bold' : 'text-cyber-muted'
                }`}
              >
                Normalized Recall (%)
              </button>
              <button
                onClick={() => setCmViewType('raw')}
                className={`px-2.5 py-1 rounded ${
                  cmViewType === 'raw' ? 'bg-emerald-500/20 text-emerald-300 font-bold' : 'text-cyber-muted'
                }`}
              >
                Raw Flow Counts
              </button>
            </div>
          </div>
        }
      >
        <div className="mt-2">
          {currentCM ? (
            <Heatmap
              data={cmViewType === 'normalized' ? currentCM.normalized : currentCM.raw}
              xLabels={CLASSES}
              yLabels={CLASSES}
              title={`Confusion Matrix: ${selectedModel.toUpperCase()} (${config === 'no_port' ? '76 Feats' : '77 Feats'})`}
              isPercentage={cmViewType === 'normalized'}
              colorScheme="viridis"
            />
          ) : (
            <p className="text-xs text-cyber-muted">Loading matrix data...</p>
          )}
        </div>
      </Card>
    </div>
  );
};

