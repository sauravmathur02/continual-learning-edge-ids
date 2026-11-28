import React, { useState, useEffect } from 'react';
import { Card } from '../components/common/Card';
import { StatCard } from '../components/common/StatCard';
import { Alert } from '../components/common/Alert';
import {
  Crosshair,
  Upload,
  Zap,
  Clock,
  Cpu,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Activity,
  AlertTriangle,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
} from 'recharts';
import { api } from '../services/api';
import type { SinglePredictResult, BatchPredictResult, Checkpoint } from '../types';
import sampleFlowsData from '../data/sample_flows.json';
import checkpointsData from '../data/checkpoints.json';

const CLASS_COLORS: Record<string, string> = {
  BENIGN: '#10b981',
  'DoS Hulk': '#ef4444',
  PortScan: '#f59e0b',
  DDoS: '#f97316',
  'FTP-Patator': '#a855f7',
  'SSH-Patator': '#06b6d4',
};

export const AttackDetection: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'single' | 'batch'>('single');
  const [selectedCheckpoint, setSelectedCheckpoint] = useState<string>('no_port_model_b_seed_42');
  const [checkpointsList, setCheckpointsList] = useState<Checkpoint[]>([]);

  // Single Flow State
  const [presetClass, setPresetClass] = useState<string>('BENIGN');
  const [flowFeatures, setFlowFeatures] = useState<Record<string, number>>(
    sampleFlowsData.samples['BENIGN'] as Record<string, number>
  );
  const [singleLoading, setSingleLoading] = useState<boolean>(false);
  const [singleResult, setSingleResult] = useState<SinglePredictResult | null>(null);
  const [singleError, setSingleError] = useState<string | null>(null);

  // Batch State
  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [batchLoading, setBatchLoading] = useState<boolean>(false);
  const [batchResult, setBatchResult] = useState<BatchPredictResult | null>(null);
  const [batchError, setBatchError] = useState<string | null>(null);

  useEffect(() => {
    // Attempt to load live checkpoints list from API, fallback to bundled JSON
    api.listCheckpoints()
      .then((data) => {
        if (data.checkpoints && data.checkpoints.length > 0) {
          setCheckpointsList(data.checkpoints);
        } else {
          setCheckpointsList(checkpointsData as unknown as Checkpoint[]);
        }
      })
      .catch(() => {
        setCheckpointsList(checkpointsData as unknown as Checkpoint[]);
      });
  }, []);

  const handleSelectPreset = (clsName: string) => {
    setPresetClass(clsName);
    if ((sampleFlowsData.samples as any)[clsName]) {
      setFlowFeatures({ ...(sampleFlowsData.samples as any)[clsName] });
      setSingleResult(null);
      setSingleError(null);
    }
  };

  const handleFeatureChange = (colName: string, val: string) => {
    const num = parseFloat(val);
    setFlowFeatures((prev) => ({
      ...prev,
      [colName]: isNaN(num) ? 0 : num,
    }));
  };

  const handleSinglePredict = async () => {
    setSingleLoading(true);
    setSingleError(null);
    try {
      const res = await api.predictSingle(flowFeatures, selectedCheckpoint);
      setSingleResult(res);
    } catch (err: any) {
      setSingleError(err.response?.data?.detail || err.message || 'Inference failed');
    } finally {
      setSingleLoading(false);
    }
  };

  const handleBatchPredict = async () => {
    if (!batchFile) return;
    setBatchLoading(true);
    setBatchError(null);
    try {
      const res = await api.predictBatch(batchFile, selectedCheckpoint);
      setBatchResult(res);
    } catch (err: any) {
      setBatchError(err.response?.data?.detail || err.message || 'Batch classification failed');
    } finally {
      setBatchLoading(false);
    }
  };

  // Convert probability map to array for chart
  const probChartData = singleResult
    ? Object.entries(singleResult.class_probabilities).map(([cls, prob]) => ({
        name: cls,
        Probability: Number((prob * 100).toFixed(2)),
      }))
    : [];

  // Batch class pie data
  const batchPieData = batchResult
    ? Object.entries(batchResult.predicted_class_distribution).map(([cls, cnt]) => ({
        name: cls,
        value: cnt,
      }))
    : [];

  // Download predictions as CSV
  const handleDownloadPredictions = () => {
    if (!batchResult || !batchResult.predictions) return;
    const classes = ['BENIGN', 'DoS Hulk', 'PortScan', 'DDoS', 'FTP-Patator', 'SSH-Patator'];
    let csvContent = 'data:text/csv;charset=utf-8,Row_Index,Ground_Truth,Predicted_Class,' + classes.map(c => `Prob_${c.replace(/[\s-]/g, '_')}`).join(',') + '\n';
    
    batchResult.predictions.forEach((p) => {
      const gt = p.ground_truth_label ? `"${p.ground_truth_label}"` : 'N/A';
      const probCols = classes.map(c => (p.class_probabilities[c] !== undefined ? p.class_probabilities[c].toFixed(4) : '0.0000')).join(',');
      csvContent += `${p.row_index},${gt},"${p.predicted_class}",${probCols}\n`;
    });
    
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `cl_ids_predictions_${selectedCheckpoint}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-cyber-border pb-5">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2">
            <Crosshair className="w-6 h-6 text-cyan-400" />
            Live Edge Network Attack Detection Console
          </h1>
          <p className="text-xs text-cyber-muted mt-1">
            Real-time PyTorch inference engine connected to FastAPI with single-flow analysis and batch CSV classification.
          </p>
        </div>

        {/* Checkpoint selector */}
        <div className="flex items-center gap-2 bg-cyber-card p-2 rounded-xl border border-cyber-border">
          <Cpu className="w-4 h-4 text-cyan-400" />
          <span className="text-xs text-cyber-muted font-mono">Model:</span>
          <select
            value={selectedCheckpoint}
            onChange={(e) => setSelectedCheckpoint(e.target.value)}
            className="bg-cyber-bg border border-cyber-border text-white text-xs font-mono rounded-lg px-2.5 py-1.5 focus:outline-none focus:border-cyan-500"
          >
            {checkpointsList.map((cp) => {
              const id = cp.checkpoint_id || `${cp.config}_${cp.model_key}_seed_${cp.seed}`;
              return (
                <option key={id} value={id}>
                  {cp.model_name} (Seed {cp.seed}, {cp.input_dim}f)
                </option>
              );
            })}
          </select>
        </div>
      </div>

      {/* Tabs */}
      <div className="flex items-center gap-2 border-b border-cyber-border/80">
        <button
          onClick={() => setActiveTab('single')}
          className={`px-4 py-2 text-xs font-mono font-medium transition-all border-b-2 ${
            activeTab === 'single'
              ? 'border-cyan-400 text-cyan-300 font-bold'
              : 'border-transparent text-cyber-muted hover:text-white'
          }`}
        >
          Single Flow Classification
        </button>
        <button
          onClick={() => setActiveTab('batch')}
          className={`px-4 py-2 text-xs font-mono font-medium transition-all border-b-2 ${
            activeTab === 'batch'
              ? 'border-cyan-400 text-cyan-300 font-bold'
              : 'border-transparent text-cyber-muted hover:text-white'
          }`}
        >
          High-Throughput Batch CSV Prediction
        </button>
      </div>

      {activeTab === 'single' ? (
        <div className="space-y-6">
          {/* Research Disclaimer Banner */}
          <div className="p-3.5 bg-amber-500/10 border border-amber-500/30 rounded-xl flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <div className="text-xs space-y-1">
              <span className="font-semibold text-amber-300">Research Rigor Notice: Continual Learning Amnesia & Softmax Calibration</span>
              <p className="text-gray-300 text-[11px] leading-relaxed">
                This console evaluates continual learning dynamics and catastrophic forgetting. Without rehearsal or architectural expansion,
                sequential training induces severe amnesia on early tasks (e.g. authentic Task 1 DoS Hulk flows are classified as BENIGN with high uncalibrated softmax probability).
                This empirical limitation is preserved transparently; these models are research benchmarks and not production-ready intrusion systems.
              </p>
            </div>
          </div>

          {/* Preset Buttons */}
          <Card title="Quick Load Authentic CIC-IDS2017 Flow Vectors">
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                {['BENIGN', 'DoS Hulk', 'PortScan', 'DDoS', 'FTP-Patator', 'SSH-Patator'].map((cls) => (
                  <button
                    key={cls}
                    onClick={() => handleSelectPreset(cls)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-mono transition-all border flex items-center gap-1.5 ${
                      presetClass === cls
                        ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500 font-bold shadow-md shadow-cyan-500/20'
                        : 'bg-cyber-card text-gray-300 border-cyber-border hover:text-white hover:border-gray-600'
                    }`}
                  >
                    <span className="w-2 h-2 rounded-full" style={{ backgroundColor: CLASS_COLORS[cls] }} />
                    {cls}
                  </button>
                ))}
              </div>
              {presetClass && (
                <div className="text-[11px] font-mono text-cyber-muted flex items-center gap-2 pt-1">
                  <span>Selected Ground Truth Source:</span>
                  <span className="px-2 py-0.5 rounded bg-cyan-950/80 border border-cyan-800 text-cyan-300 font-semibold">
                    {presetClass}
                  </span>
                </div>
              )}
            </div>
          </Card>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Feature Inputs Form */}
            <Card title="Network Flow Feature Vector (76 Behavioral Flow Features)" className="lg:col-span-2">
              <div className="space-y-4">
                <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3 max-h-[460px] overflow-y-auto pr-2">
                  {sampleFlowsData.feature_columns.map((col: string) => (
                    <div key={col} className="space-y-1">
                      <label className="text-[10px] font-mono text-cyber-muted block truncate" title={col}>
                        {col}
                      </label>
                      <input
                        type="number"
                        value={flowFeatures[col] !== undefined ? flowFeatures[col] : 0}
                        onChange={(e) => handleFeatureChange(col, e.target.value)}
                        className="w-full bg-cyber-bg border border-cyber-border/80 rounded-lg px-2.5 py-1 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
                      />
                    </div>
                  ))}
                </div>

                <div className="pt-3 border-t border-cyber-border/60 flex items-center justify-between">
                  <span className="text-[11px] text-cyber-muted font-mono">
                    Normalized via frozen RobustScaler (IQR 25-75)
                  </span>
                  <button
                    onClick={handleSinglePredict}
                    disabled={singleLoading}
                    className="px-5 py-2 rounded-xl text-xs font-mono font-bold bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-black shadow-lg shadow-cyan-500/30 flex items-center gap-2 transition-all disabled:opacity-50"
                  >
                    {singleLoading ? (
                      <>
                        <Zap className="w-4 h-4 animate-spin" />
                        <span>Classifying...</span>
                      </>
                    ) : (
                      <>
                        <Crosshair className="w-4 h-4" />
                        <span>Execute Prediction</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            </Card>

            {/* Inference Result Display */}
            <div className="space-y-4">
              <Card title="Live Inference Outcome">
                {singleError && (
                  <Alert type="error" title="Inference Error">
                    {singleError}
                  </Alert>
                )}

                {singleResult ? (
                  <div className="space-y-5">
                    {/* Ground Truth vs Prediction Comparison */}
                    {presetClass && (
                      <div className="p-3 bg-cyber-bg rounded-lg border border-cyber-border space-y-2 text-xs font-mono">
                        <div className="flex justify-between items-center pb-2 border-b border-cyber-border/60">
                          <span className="text-cyber-muted">Ground Truth Source:</span>
                          <span className="font-bold text-white px-2 py-0.5 rounded bg-slate-800 border border-slate-700">
                            {presetClass}
                          </span>
                        </div>
                        <div className="flex justify-between items-center">
                          <span className="text-cyber-muted">Classification Match:</span>
                          {presetClass === singleResult.predicted_class ? (
                            <span className="text-emerald-400 font-bold flex items-center gap-1">
                              <CheckCircle2 className="w-3.5 h-3.5" /> Correct Detection
                            </span>
                          ) : (
                            <span className="text-red-400 font-bold flex items-center gap-1">
                              <AlertTriangle className="w-3.5 h-3.5" /> Misclassified (Task Amnesia)
                            </span>
                          )}
                        </div>
                      </div>
                    )}

                    {/* Catastrophic Forgetting Alert if Misclassified */}
                    {presetClass && presetClass !== singleResult.predicted_class && (
                      <div className="p-3 bg-red-950/40 border border-red-500/50 rounded-lg text-xs space-y-1">
                        <div className="flex items-center gap-1.5 text-red-400 font-bold">
                          <AlertTriangle className="w-4 h-4 shrink-0" />
                          <span>Empirical Catastrophic Forgetting Detected</span>
                        </div>
                        <p className="text-[11px] text-gray-300 leading-relaxed">
                          This authentic <strong>{presetClass}</strong> sample was classified as <strong>{singleResult.predicted_class}</strong>.
                          In sequential continual learning without rehearsal buffers or consolidation, neural representations of early tasks suffer catastrophic forgetting.
                          The <strong>{(singleResult.class_probabilities[singleResult.predicted_class] * 100).toFixed(2)}%</strong> output is an uncalibrated softmax value reflecting network overconfidence, not true certainty.
                        </p>
                      </div>
                    )}

                    {/* Outcome Badge Card */}
                    <div
                      className="p-5 rounded-xl border text-center space-y-2 shadow-lg"
                      style={{
                        backgroundColor: `${CLASS_COLORS[singleResult.predicted_class]}15`,
                        borderColor: `${CLASS_COLORS[singleResult.predicted_class]}60`,
                      }}
                    >
                      <span className="text-[10px] font-mono uppercase tracking-wider text-cyber-muted">
                        Classification Verdict
                      </span>
                      <h3
                        className="text-2xl font-black font-mono tracking-wide"
                        style={{ color: CLASS_COLORS[singleResult.predicted_class] }}
                      >
                        {singleResult.predicted_class}
                      </h3>
                      <div className="flex items-center justify-center gap-2 text-xs font-mono text-cyber-muted">
                        <span>Class Index: {singleResult.predicted_class_index}</span>
                        <span>•</span>
                        <span>
                          Top Softmax P_max: {(singleResult.class_probabilities[singleResult.predicted_class] * 100).toFixed(2)}%
                        </span>
                      </div>
                    </div>

                    {/* Latency & Device KPI */}
                    <div className="grid grid-cols-2 gap-2 text-center text-xs font-mono">
                      <div className="p-3 bg-cyber-bg rounded-lg border border-cyber-border">
                        <span className="text-cyber-muted block text-[10px]">Inference Latency</span>
                        <span className="text-cyan-400 font-bold text-sm">
                          {singleResult.latency_ms.toFixed(2)} ms
                        </span>
                      </div>
                      <div className="p-3 bg-cyber-bg rounded-lg border border-cyber-border">
                        <span className="text-cyber-muted block text-[10px]">Execution Device</span>
                        <span className="text-emerald-400 font-bold text-sm uppercase">
                          {singleResult.device}
                        </span>
                      </div>
                    </div>

                    {/* Probability Breakdown Bar Chart */}
                    <div className="space-y-2">
                      <span className="text-xs font-semibold text-white block">
                        Softmax Probability Distribution (All 6 Classes)
                      </span>
                      <div className="h-44 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart
                            layout="vertical"
                            data={probChartData}
                            margin={{ top: 0, right: 30, left: 35, bottom: 0 }}
                          >
                            <XAxis type="number" domain={[0, 100]} stroke="#9ca3af" fontSize={10} tickFormatter={(v) => `${v}%`} />
                            <YAxis type="category" dataKey="name" stroke="#9ca3af" fontSize={10} />
                            <Tooltip
                              contentStyle={{ backgroundColor: '#111827', borderColor: '#374151', borderRadius: '8px', fontSize: '11px' }}
                              formatter={(v: any) => [`${v}%`, 'Probability']}
                            />
                            <Bar dataKey="Probability" fill="#06b6d4" radius={[0, 4, 4, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    {/* Explicit Table of all 6 Probabilities */}
                    <div className="p-2.5 bg-cyber-bg rounded-lg border border-cyber-border text-[11px] font-mono space-y-1">
                      <div className="text-[10px] text-cyber-muted uppercase tracking-wide border-b border-cyber-border/60 pb-1">
                        Exact Unconstrained Softmax Outputs:
                      </div>
                      <div className="grid grid-cols-2 gap-x-3 gap-y-1 pt-1">
                        {Object.entries(singleResult.class_probabilities).map(([cls, prob]) => (
                          <div key={cls} className="flex justify-between items-center">
                            <span className="text-gray-300 truncate">{cls}:</span>
                            <span className={cls === singleResult.predicted_class ? 'text-cyan-400 font-bold' : 'text-gray-400'}>
                              {(prob * 100).toFixed(2)}%
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div className="text-[10px] text-cyber-muted font-mono leading-tight bg-cyber-bg/50 p-2 rounded border border-cyber-border/40">
                      ℹ Softmax values represent uncalibrated relative neural activations, not formal Bayesian confidence.
                    </div>
                  </div>
                ) : (
                  <div className="py-12 text-center space-y-3 text-cyber-muted">
                    <Activity className="w-10 h-10 mx-auto text-gray-600 animate-pulse" />
                    <p className="text-xs">Select a sample preset or enter flow values and click Execute Prediction.</p>
                  </div>
                )}
              </Card>
            </div>
          </div>
        </div>
      ) : (
        /* Batch CSV Mode */
        <div className="space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <Card title="Upload Network Traffic CSV" className="lg:col-span-1">
              <div className="space-y-4">
                <div className="border-2 border-dashed border-cyber-border hover:border-cyan-500/60 rounded-xl p-6 text-center space-y-3 bg-cyber-bg/50 transition-all">
                  <FileSpreadsheet className="w-10 h-10 text-cyan-400 mx-auto" />
                  <div>
                    <label className="cursor-pointer text-xs font-mono font-semibold text-cyan-300 hover:text-cyan-200 underline">
                      <span>Select CSV file from disk</span>
                      <input
                        type="file"
                        accept=".csv"
                        className="hidden"
                        onChange={(e) => setBatchFile(e.target.files?.[0] || null)}
                      />
                    </label>
                    <p className="text-[10px] text-cyber-muted mt-1">
                      {batchFile ? `Selected: ${batchFile.name} (${(batchFile.size / 1024).toFixed(1)} KB)` : 'Supports CIC-IDS2017 flow format'}
                    </p>
                  </div>
                </div>

                <button
                  onClick={handleBatchPredict}
                  disabled={!batchFile || batchLoading}
                  className="w-full py-2.5 rounded-xl text-xs font-mono font-bold bg-gradient-to-r from-emerald-500 to-cyan-500 hover:from-emerald-400 hover:to-cyan-400 text-black shadow-lg shadow-emerald-500/20 flex items-center justify-center gap-2 transition-all disabled:opacity-50"
                >
                  {batchLoading ? (
                    <>
                      <Zap className="w-4 h-4 animate-spin" />
                      <span>Classifying Batch...</span>
                    </>
                  ) : (
                    <>
                      <Upload className="w-4 h-4" />
                      <span>Process CSV Batch</span>
                    </>
                  )}
                </button>

                <Alert type="info" title="Preprocessor Notice">
                  Uploaded CSVs undergo vector validation, stripping of non-feature metadata (IPs, timestamps),
                  median imputation, and frozen RobustScaler normalization in microsecond batches.
                </Alert>
              </div>
            </Card>

            <div className="lg:col-span-2 space-y-6">
              {batchError && (
                <Alert type="error" title="Batch Error">
                  {batchError}
                </Alert>
              )}

              {batchResult ? (
                <div className="space-y-6">
                  {/* KPI Row */}
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <StatCard
                      title="Total Flows Processed"
                      value={batchResult.total_flows.toLocaleString()}
                      subtitle="Batch Completed"
                      icon={<CheckCircle2 className="w-4 h-4" />}
                      badge="VERIFIED"
                      badgeColor="emerald"
                    />
                    <StatCard
                      title="Batch Latency"
                      value={`${batchResult.total_latency_ms.toFixed(1)} ms`}
                      subtitle={`Avg: ${batchResult.average_latency_per_flow_ms.toFixed(3)} ms/flow`}
                      icon={<Clock className="w-4 h-4" />}
                      badge="SUB-SECOND"
                      badgeColor="cyan"
                    />
                    <StatCard
                      title="Throughput"
                      value={`${Math.round(batchResult.throughput_flows_per_sec).toLocaleString()}`}
                      subtitle="Flows / Second"
                      icon={<Zap className="w-4 h-4" />}
                      badge="EDGE OPTIMIZED"
                      badgeColor="purple"
                    />
                  </div>

                  {/* Classification Distribution */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <Card title="Predicted Class Distribution">
                      <div className="h-56 w-full flex items-center justify-center">
                        <ResponsiveContainer width="100%" height="100%">
                          <PieChart>
                            <Pie
                              data={batchPieData}
                              dataKey="value"
                              nameKey="name"
                              cx="50%"
                              cy="50%"
                              innerRadius={45}
                              outerRadius={75}
                              paddingAngle={2}
                            >
                              {batchPieData.map((entry) => (
                                <Cell
                                  key={entry.name}
                                  fill={CLASS_COLORS[entry.name] || '#06b6d4'}
                                />
                              ))}
                            </Pie>
                            <Tooltip
                              contentStyle={{ backgroundColor: '#111827', borderColor: '#374151', borderRadius: '8px', fontSize: '11px' }}
                            />
                          </PieChart>
                        </ResponsiveContainer>
                      </div>
                    </Card>

                    <Card title="Flow Breakdown Counts">
                      <div className="space-y-2 text-xs font-mono">
                        {Object.entries(batchResult.predicted_class_distribution).map(([c, count]) => (
                          <div key={c} className="flex items-center justify-between p-2 bg-cyber-bg rounded border border-cyber-border">
                            <span className="flex items-center gap-2 text-white">
                              <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: CLASS_COLORS[c] }} />
                              {c}
                            </span>
                            <span className="font-bold text-cyan-400">{count.toLocaleString()}</span>
                          </div>
                        ))}
                      </div>
                    </Card>
                  </div>

                  {/* Predictions Sample Preview & Download */}
                  <Card
                    title="Sample Flow Predictions (First 10 Records)"
                    action={
                      <button
                        onClick={handleDownloadPredictions}
                        className="px-3 py-1.5 rounded-lg text-xs font-mono text-cyan-300 bg-cyan-950/80 hover:bg-cyan-950 border border-cyan-800 flex items-center gap-1.5 transition-all"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>Export Predictions CSV (All 6 Probs)</span>
                      </button>
                    }
                  >
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs text-left font-mono">
                        <thead className="bg-cyber-bg/80 text-cyber-muted text-[10px] uppercase border-b border-cyber-border">
                          <tr>
                            <th className="py-2 px-3">Row #</th>
                            <th className="py-2 px-3">Ground Truth</th>
                            <th className="py-2 px-3">Predicted Class</th>
                            <th className="py-2 px-3 text-right">Top Softmax P_max</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-cyber-border/40">
                          {batchResult.predictions.slice(0, 10).map((p) => {
                            const topProb = p.class_probabilities[p.predicted_class] || 0;
                            return (
                              <tr key={p.row_index} className="hover:bg-cyber-card/40">
                                <td className="py-2 px-3 text-gray-400">#{p.row_index}</td>
                                <td className="py-2 px-3">
                                  {p.ground_truth_label ? (
                                    <span className="px-2 py-0.5 rounded bg-slate-800 text-gray-300 text-[10px] border border-slate-700">
                                      {p.ground_truth_label}
                                    </span>
                                  ) : (
                                    <span className="text-gray-500">-</span>
                                  )}
                                </td>
                                <td className="py-2 px-3 font-semibold" style={{ color: CLASS_COLORS[p.predicted_class] }}>
                                  {p.predicted_class}
                                </td>
                                <td className="py-2 px-3 text-right text-white">{(topProb * 100).toFixed(2)}%</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </Card>
                </div>
              ) : (
                <Card>
                  <div className="py-16 text-center space-y-3 text-cyber-muted">
                    <Upload className="w-12 h-12 mx-auto text-gray-600" />
                    <p className="text-xs">Upload a CIC-IDS2017 network traffic CSV and click Process CSV Batch.</p>
                  </div>
                </Card>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

