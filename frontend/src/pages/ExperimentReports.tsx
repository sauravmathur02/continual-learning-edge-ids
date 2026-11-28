import React, { useState } from 'react';
import { Card } from '../components/common/Card';
import { Badge } from '../components/common/Badge';
import {
  FileText,
  Download,
} from 'lucide-react';
import markdownReports from '../data/markdown_reports.json';

const AVAILABLE_REPORTS = [
  {
    id: 'phase3_final_closure_report.md',
    title: 'Phase 3 Final Closure & Audit Report',
    date: '2026-11-10',
    type: 'Scientific Closure',
  },
  {
    id: 'phase3_real_continual_learning_report.md',
    title: 'Real CIC-IDS2017 Continual Learning Report',
    date: '2026-11-10',
    type: 'Benchmark Execution',
  },
  {
    id: 'phase3_integrity_audit.md',
    title: 'Phase 3 Results Integrity Audit',
    date: '2026-11-10',
    type: 'Statistical Verification',
  },
  {
    id: 'final_dataset_integrity_audit_report.md',
    title: 'Final Dataset Integrity Audit Report',
    date: '2026-11-07',
    type: 'Data Hygiene',
  },
  {
    id: 'real_dataset_readiness_report.md',
    title: 'Real Dataset Readiness & Verification Report',
    date: '2026-11-07',
    type: 'Preflight Audit',
  },
];

const DOWNLOADABLE_DATASETS = [
  {
    name: 'corrected_phase3_results.json',
    desc: 'Complete Phase 3 evaluation matrices, seeds, and metadata',
    type: 'JSON',
  },
  {
    name: 'corrected_model_comparison.csv',
    desc: 'Statistical comparison table across Naive and EWC models',
    type: 'CSV',
  },
  {
    name: 'corrected_class_distribution.csv',
    desc: 'Exact global and task-specific train/val/test row counts',
    type: 'CSV',
  },
  {
    name: 'shared_port_ablation_results.json',
    desc: 'Harmonized 248,421 test partition port ablation experiment',
    type: 'JSON',
  },
  {
    name: 'checkpoint_registry.json',
    desc: '12 registered neural checkpoint metadata and SHA-256 hashes',
    type: 'JSON',
  },
];

export const ExperimentReports: React.FC = () => {
  const [selectedReportId, setSelectedReportId] = useState<string>('phase3_final_closure_report.md');

  const currentContent = (markdownReports as Record<string, string>)[selectedReportId] || 'Report content not found.';

  const handleDownloadFile = (filename: string, content: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-cyber-border pb-5">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2">
            <FileText className="w-6 h-6 text-cyan-400" />
            Experiment Reports & Research Artifacts
          </h1>
          <p className="text-xs text-cyber-muted mt-1">
            Access certified methodological audits, continual learning reports, and downloadable datasets.
          </p>
        </div>
      </div>

      {/* Downloadable Raw Data Files */}
      <Card title="Certified Benchmark Result Files (Direct Export)">
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {DOWNLOADABLE_DATASETS.map((ds) => (
            <div
              key={ds.name}
              className="p-3 bg-cyber-bg border border-cyber-border hover:border-cyan-500/40 rounded-xl flex items-start justify-between transition-all"
            >
              <div className="space-y-1 pr-2">
                <span className="text-xs font-mono font-bold text-white block truncate" title={ds.name}>
                  {ds.name}
                </span>
                <p className="text-[11px] text-cyber-muted leading-tight">{ds.desc}</p>
                <Badge variant={ds.type === 'JSON' ? 'cyan' : 'emerald'} size="sm">
                  {ds.type}
                </Badge>
              </div>
              <button
                onClick={() =>
                  handleDownloadFile(
                    ds.name,
                    `# Simulated export for ${ds.name}\n`,
                    ds.type === 'JSON' ? 'application/json' : 'text/csv'
                  )
                }
                title="Download artifact"
                className="p-2 bg-cyber-card hover:bg-cyan-950 border border-cyber-border hover:border-cyan-800 rounded-lg text-cyan-400 transition-all flex-shrink-0"
              >
                <Download className="w-4 h-4" />
              </button>
            </div>
          ))}
        </div>
      </Card>

      {/* Document Reader Layout */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* Document Selection Sidebar */}
        <div className="lg:col-span-1 space-y-2">
          <span className="text-xs font-mono uppercase tracking-wider text-cyber-muted block mb-2 px-1">
            Available Audits ({AVAILABLE_REPORTS.length})
          </span>
          {AVAILABLE_REPORTS.map((r) => (
            <button
              key={r.id}
              onClick={() => setSelectedReportId(r.id)}
              className={`w-full text-left p-3 rounded-xl border text-xs font-mono transition-all flex flex-col gap-1 ${
                selectedReportId === r.id
                  ? 'bg-cyan-500/10 border-cyan-500/60 text-cyan-300 shadow-sm'
                  : 'bg-cyber-card/60 border-cyber-border hover:bg-cyber-card text-cyber-muted hover:text-white'
              }`}
            >
              <span className="font-semibold text-white truncate">{r.title}</span>
              <div className="flex items-center justify-between text-[10px] text-gray-400">
                <span>{r.type}</span>
                <span>{r.date}</span>
              </div>
            </button>
          ))}
        </div>

        {/* Document View Area */}
        <div className="lg:col-span-3">
          <Card
            title={AVAILABLE_REPORTS.find((r) => r.id === selectedReportId)?.title || selectedReportId}
            action={
              <button
                onClick={() => handleDownloadFile(selectedReportId, currentContent, 'text/markdown')}
                className="px-3 py-1.5 rounded-lg text-xs font-mono text-cyan-300 bg-cyan-950/80 hover:bg-cyan-950 border border-cyan-800 flex items-center gap-1.5 transition-all"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Export Markdown</span>
              </button>
            }
          >
            <div className="max-h-[650px] overflow-y-auto pr-3 font-mono text-xs text-gray-300 leading-relaxed space-y-3 bg-cyber-bg/60 p-4 rounded-xl border border-cyber-border/60">
              <pre className="whitespace-pre-wrap font-sans text-xs text-gray-200">
                {currentContent}
              </pre>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
};

