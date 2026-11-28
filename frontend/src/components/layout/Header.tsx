import React from 'react';
import { Terminal, Cpu, Clock, RefreshCw } from 'lucide-react';
import type { HealthStatus, OperationalMetrics } from '../../types';

interface HeaderProps {
  health: HealthStatus | null;
  metrics: OperationalMetrics | null;
  onRefresh: () => void;
  isRefreshing: boolean;
}

export const Header: React.FC<HeaderProps> = ({
  health,
  metrics,
  onRefresh,
  isRefreshing,
}) => {
  return (
    <header className="h-16 bg-cyber-surface/80 backdrop-blur border-b border-cyber-border/80 px-6 flex items-center justify-between sticky top-0 z-20">
      <div className="flex items-center gap-3">
        <span className="text-xs font-mono text-cyan-400 bg-cyan-950/70 border border-cyan-800/80 px-2.5 py-1 rounded-md flex items-center gap-1.5">
          <Terminal className="w-3.5 h-3.5" /> CIC-IDS2017 Edge Benchmark
        </span>
        <span className="text-xs text-cyber-muted font-mono hidden md:inline">
          Model B (EWC Sequential) vs Model A (Naive Sequential)
        </span>
      </div>

      <div className="flex items-center gap-4">
        {/* Telemetry pill */}
        {metrics && (
          <div className="hidden lg:flex items-center gap-3 bg-cyber-card border border-cyber-border/80 px-3 py-1.5 rounded-lg text-xs font-mono text-cyber-muted">
            <span className="flex items-center gap-1">
              <Cpu className="w-3.5 h-3.5 text-cyan-400" />
              <span>Flows:</span>
              <span className="text-white font-bold">{metrics.total_flows_processed.toLocaleString()}</span>
            </span>
            <span className="text-cyber-border">|</span>
            <span className="flex items-center gap-1">
              <Clock className="w-3.5 h-3.5 text-emerald-400" />
              <span>Mean Latency:</span>
              <span className="text-white font-bold">{metrics.latency.mean_ms.toFixed(2)} ms</span>
            </span>
          </div>
        )}

        {/* Active Model Indicator */}
        {health && (
          <div className="flex items-center gap-2 bg-cyber-bg border border-cyber-border/80 px-3 py-1.5 rounded-lg text-xs font-mono">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            <span className="text-cyber-muted">Model:</span>
            <span className="text-white font-semibold">{health.active_checkpoint_id}</span>
          </div>
        )}

        {/* Refresh button */}
        <button
          onClick={onRefresh}
          disabled={isRefreshing}
          title="Refresh backend status and metrics"
          className="p-2 text-cyber-muted hover:text-white bg-cyber-card hover:bg-cyber-card/80 border border-cyber-border rounded-lg transition-all"
        >
          <RefreshCw className={`w-4 h-4 ${isRefreshing ? 'animate-spin text-cyan-400' : ''}`} />
        </button>

        {/* API Docs Link */}
        <a
          href="http://127.0.0.1:8000/docs"
          target="_blank"
          rel="noopener noreferrer"
          className="text-xs font-mono font-medium text-cyan-400 hover:text-cyan-300 bg-cyan-950/60 hover:bg-cyan-950 border border-cyan-800/80 px-3 py-1.5 rounded-lg transition-all flex items-center gap-1.5"
        >
          <span>Swagger API</span>
          <span className="text-[10px]">↗</span>
        </a>
      </div>
    </header>
  );
};

