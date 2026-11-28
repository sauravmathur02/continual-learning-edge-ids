import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  ShieldAlert,
  Database,
  BarChart3,
  GitCompare,
  Sliders,
  Crosshair,
  Cpu,
  FileText,
  Activity,
  CheckCircle2,
  AlertCircle,
} from 'lucide-react';
import type { HealthStatus } from '../../types';

interface SidebarProps {
  health: HealthStatus | null;
  isBackendConnected: boolean;
}

export const Sidebar: React.FC<SidebarProps> = ({ health, isBackendConnected }) => {
  const navItems = [
    { name: 'Overview', path: '/', icon: ShieldAlert },
    { name: 'Dataset Management', path: '/dataset', icon: Database },
    { name: 'Research Results', path: '/research-results', icon: BarChart3 },
    { name: 'Model Comparison', path: '/model-comparison', icon: GitCompare },
    { name: 'Ablation Study', path: '/ablation-study', icon: Sliders },
    { name: 'Attack Detection', path: '/attack-detection', icon: Crosshair },
    { name: 'Model Information', path: '/model-information', icon: Cpu },
    { name: 'Experiment Reports', path: '/experiment-reports', icon: FileText },
  ];

  return (
    <aside className="w-64 bg-cyber-surface/95 border-r border-cyber-border/80 flex flex-col h-screen sticky top-0 flex-shrink-0 z-30 select-none">
      {/* Brand Header */}
      <div className="p-5 border-b border-cyber-border/80 flex items-center gap-3">
        <div className="p-2 bg-cyan-950/80 border border-cyan-500/40 rounded-xl text-cyan-400 shadow-md shadow-cyan-500/20">
          <Activity className="w-6 h-6 animate-pulse" />
        </div>
        <div>
          <h1 className="font-bold text-white text-base tracking-wider flex items-center gap-1.5 font-mono">
            CL-IDS <span className="text-[10px] text-cyan-400 bg-cyan-950 border border-cyan-800 px-1 rounded">EDGE</span>
          </h1>
          <p className="text-[11px] text-cyber-muted tracking-tight">Adaptive Intrusion Detection</p>
        </div>
      </div>

      {/* Navigation Links */}
      <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
        <div className="px-3 pb-2 text-[10px] font-mono font-semibold uppercase tracking-wider text-cyber-muted">
          Research Console
        </div>
        {navItems.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.path}
              to={item.path}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3 py-2.5 rounded-lg text-xs font-medium transition-all ${
                  isActive
                    ? 'bg-cyan-500/10 text-cyan-300 border border-cyan-500/30 shadow-sm shadow-cyan-500/10'
                    : 'text-cyber-muted hover:text-white hover:bg-cyber-card/60 border border-transparent'
                }`
              }
            >
              <Icon className="w-4 h-4 flex-shrink-0" />
              <span>{item.name}</span>
            </NavLink>
          );
        })}
      </nav>

      {/* Edge System Status Footer */}
      <div className="p-4 border-t border-cyber-border/80 bg-cyber-bg/50">
        <div className="flex items-center justify-between mb-2">
          <span className="text-[11px] font-mono text-cyber-muted">FastAPI Service</span>
          {isBackendConnected ? (
            <span className="flex items-center gap-1 text-[10px] font-mono text-emerald-400 bg-emerald-950/80 border border-emerald-800/80 px-2 py-0.5 rounded-full">
              <CheckCircle2 className="w-3 h-3" /> ONLINE
            </span>
          ) : (
            <span className="flex items-center gap-1 text-[10px] font-mono text-rose-400 bg-rose-950/80 border border-rose-800/80 px-2 py-0.5 rounded-full">
              <AlertCircle className="w-3 h-3" /> OFFLINE
            </span>
          )}
        </div>

        {health && (
          <div className="space-y-1 text-[11px] font-mono text-cyber-muted bg-cyber-surface/90 p-2.5 rounded-lg border border-cyber-border/60">
            <div className="flex justify-between">
              <span>Device:</span>
              <span className="text-white font-semibold uppercase">{health.device}</span>
            </div>
            <div className="flex justify-between">
              <span>Features:</span>
              <span className="text-cyan-400">{health.input_dimension} dims</span>
            </div>
            <div className="flex justify-between truncate" title={health.active_checkpoint_id}>
              <span>Active:</span>
              <span className="text-gray-300 truncate max-w-[100px]">{health.active_checkpoint_id}</span>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};

