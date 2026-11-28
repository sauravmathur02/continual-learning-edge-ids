import React from 'react';
import { clsx } from 'clsx';

interface BadgeProps {
  children: React.ReactNode;
  variant?: 'cyan' | 'emerald' | 'danger' | 'warning' | 'purple' | 'gray';
  size?: 'sm' | 'md';
  className?: string;
}

export const Badge: React.FC<BadgeProps> = ({
  children,
  variant = 'cyan',
  size = 'md',
  className,
}) => {
  const variantStyles = {
    cyan: 'bg-cyan-950/60 text-cyan-400 border-cyan-800/80',
    emerald: 'bg-emerald-950/60 text-emerald-400 border-emerald-800/80',
    danger: 'bg-rose-950/60 text-rose-400 border-rose-800/80',
    warning: 'bg-amber-950/60 text-amber-400 border-amber-800/80',
    purple: 'bg-purple-950/60 text-purple-400 border-purple-800/80',
    gray: 'bg-slate-800/60 text-slate-300 border-slate-700/80',
  }[variant];

  const sizeStyles = {
    sm: 'text-[10px] px-1.5 py-0.5',
    md: 'text-xs px-2.5 py-1',
  }[size];

  return (
    <span
      className={clsx(
        'inline-flex items-center font-mono font-medium rounded-md border',
        variantStyles,
        sizeStyles,
        className
      )}
    >
      {children}
    </span>
  );
};

