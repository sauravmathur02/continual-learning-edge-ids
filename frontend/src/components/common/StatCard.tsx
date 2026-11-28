import React from 'react';
import { Card } from './Card';
import { clsx } from 'clsx';

interface StatCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  icon?: React.ReactNode;
  badge?: string;
  badgeColor?: 'cyan' | 'emerald' | 'amber' | 'rose' | 'purple';
  trend?: string;
  trendPositive?: boolean;
}

export const StatCard: React.FC<StatCardProps> = ({
  title,
  value,
  subtitle,
  icon,
  badge,
  badgeColor = 'cyan',
  trend,
  trendPositive,
}) => {
  const badgeColors = {
    cyan: 'bg-cyan-950/80 text-cyan-400 border-cyan-800/60',
    emerald: 'bg-emerald-950/80 text-emerald-400 border-emerald-800/60',
    amber: 'bg-amber-950/80 text-amber-400 border-amber-800/60',
    rose: 'bg-rose-950/80 text-rose-400 border-rose-800/60',
    purple: 'bg-purple-950/80 text-purple-400 border-purple-800/60',
  }[badgeColor];

  return (
    <Card className="hover:border-cyan-500/40 hover:-translate-y-0.5 transition-all">
      <div className="flex items-start justify-between">
        <span className="text-xs font-medium uppercase tracking-wider text-cyber-muted">{title}</span>
        {icon && <div className="text-cyan-400 p-1.5 bg-cyber-card rounded-lg border border-cyber-border/80">{icon}</div>}
      </div>
      <div className="mt-3 flex items-baseline gap-2">
        <span className="text-2xl font-bold tracking-tight text-white font-mono">{value}</span>
        {badge && (
          <span className={clsx('text-[10px] font-mono px-2 py-0.5 rounded-full border', badgeColors)}>
            {badge}
          </span>
        )}
      </div>
      {(subtitle || trend) && (
        <div className="mt-2 text-xs flex items-center justify-between text-cyber-muted">
          {subtitle && <span>{subtitle}</span>}
          {trend && (
            <span className={trendPositive ? 'text-emerald-400' : 'text-rose-400'}>
              {trend}
            </span>
          )}
        </div>
      )}
    </Card>
  );
};

