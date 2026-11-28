import React from 'react';
import { AlertCircle, AlertTriangle, CheckCircle2, Info } from 'lucide-react';
import { clsx } from 'clsx';

interface AlertProps {
  title?: string;
  type?: 'info' | 'warning' | 'error' | 'success';
  children: React.ReactNode;
  className?: string;
}

export const Alert: React.FC<AlertProps> = ({
  title,
  type = 'info',
  children,
  className,
}) => {
  const styles = {
    info: {
      container: 'bg-cyan-950/30 border-cyan-800/60 text-cyan-200',
      icon: <Info className="w-5 h-5 text-cyan-400 flex-shrink-0" />,
      titleColor: 'text-cyan-300',
    },
    warning: {
      container: 'bg-amber-950/30 border-amber-800/60 text-amber-200',
      icon: <AlertTriangle className="w-5 h-5 text-amber-400 flex-shrink-0" />,
      titleColor: 'text-amber-300',
    },
    error: {
      container: 'bg-rose-950/30 border-rose-800/60 text-rose-200',
      icon: <AlertCircle className="w-5 h-5 text-rose-400 flex-shrink-0" />,
      titleColor: 'text-rose-300',
    },
    success: {
      container: 'bg-emerald-950/30 border-emerald-800/60 text-emerald-200',
      icon: <CheckCircle2 className="w-5 h-5 text-emerald-400 flex-shrink-0" />,
      titleColor: 'text-emerald-300',
    },
  }[type];

  return (
    <div className={clsx('border rounded-xl p-4 flex gap-3 text-xs leading-relaxed', styles.container, className)}>
      <div className="mt-0.5">{styles.icon}</div>
      <div className="flex-1">
        {title && <h4 className={clsx('font-semibold text-sm mb-1', styles.titleColor)}>{title}</h4>}
        <div className="space-y-1">{children}</div>
      </div>
    </div>
  );
};

