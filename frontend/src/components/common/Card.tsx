import React from 'react';
import { twMerge } from 'tailwind-merge';

interface CardProps extends React.HTMLAttributes<HTMLDivElement> {
  title?: string;
  subtitle?: string;
  action?: React.ReactNode;
  glow?: 'cyan' | 'emerald' | 'danger' | 'none';
}

export const Card: React.FC<CardProps> = ({
  title,
  subtitle,
  action,
  glow = 'none',
  className,
  children,
  ...props
}) => {
  const glowClass = {
    cyan: 'cyber-glow-cyan border-cyan-500/30',
    emerald: 'cyber-glow-emerald border-emerald-500/30',
    danger: 'cyber-glow-danger border-rose-500/30',
    none: 'border-cyber-border',
  }[glow];

  return (
    <div
      className={twMerge(
        'bg-cyber-surface/90 backdrop-blur border rounded-xl p-5 shadow-lg shadow-black/40 transition-all duration-200',
        glowClass,
        className
      )}
      {...props}
    >
      {(title || action) && (
        <div className="flex items-start justify-between mb-4 border-b border-cyber-border/60 pb-3">
          <div>
            {title && <h3 className="text-base font-semibold text-white tracking-wide">{title}</h3>}
            {subtitle && <p className="text-xs text-cyber-muted mt-0.5">{subtitle}</p>}
          </div>
          {action && <div className="ml-3 flex-shrink-0">{action}</div>}
        </div>
      )}
      {children}
    </div>
  );
};

