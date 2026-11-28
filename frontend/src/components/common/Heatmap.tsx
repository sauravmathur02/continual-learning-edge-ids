import React, { useState } from 'react';

interface HeatmapProps {
  data: number[][];
  xLabels: string[];
  yLabels: string[];
  title?: string;
  isPercentage?: boolean;
  minVal?: number;
  maxVal?: number;
  colorScheme?: 'blues' | 'viridis';
}

export const Heatmap: React.FC<HeatmapProps> = ({
  data,
  xLabels,
  yLabels,
  title,
  isPercentage = true,
  minVal,
  maxVal,
  colorScheme = 'blues',
}) => {
  const [hoveredCell, setHoveredCell] = useState<{ r: number; c: number; val: number } | null>(null);

  // Compute min/max
  const flat = data.flat();
  const actualMin = minVal !== undefined ? minVal : Math.min(...flat);
  const actualMax = maxVal !== undefined ? maxVal : Math.max(...flat);
  const range = actualMax - actualMin || 1;

  const getColor = (val: number) => {
    const norm = Math.max(0, Math.min(1, (val - actualMin) / range));
    if (colorScheme === 'blues') {
      // Dark slate to vibrant cyan/blue
      const r = Math.round(15 + norm * (14 - 15));
      const g = Math.round(30 + norm * (165 - 30));
      const b = Math.round(60 + norm * (233 - 60));
      return `rgba(${r}, ${g}, ${b}, ${0.2 + norm * 0.8})`;
    } else {
      // Viridis-like: deep violet -> teal -> bright emerald
      const r = Math.round(20 + norm * 40);
      const g = Math.round(40 + norm * 180);
      const b = Math.round(80 + norm * 140);
      return `rgba(${r}, ${g}, ${b}, ${0.25 + norm * 0.75})`;
    }
  };

  return (
    <div className="w-full flex flex-col items-center">
      {title && <h4 className="text-sm font-semibold text-white mb-3 text-center tracking-wide">{title}</h4>}
      <div className="overflow-x-auto w-full max-w-full">
        <div className="inline-block min-w-full align-middle">
          <div className="flex flex-col border border-cyber-border rounded-xl p-3 bg-cyber-bg/80">
            {/* Header row with xLabels */}
            <div className="flex items-center mb-1">
              <div className="w-28 flex-shrink-0 text-[11px] font-mono text-cyber-muted text-right pr-2">
                State \ Eval
              </div>
              <div className="flex-1 grid" style={{ gridTemplateColumns: `repeat(${xLabels.length}, minmax(0, 1fr))` }}>
                {xLabels.map((xl, i) => (
                  <div key={i} className="text-[11px] font-mono text-cyber-muted text-center px-1 truncate" title={xl}>
                    {xl}
                  </div>
                ))}
              </div>
            </div>

            {/* Matrix rows */}
            {data.map((row, rIdx) => (
              <div key={rIdx} className="flex items-center my-0.5">
                <div
                  className="w-28 flex-shrink-0 text-[11px] font-mono text-cyber-muted text-right pr-2 truncate"
                  title={yLabels[rIdx]}
                >
                  {yLabels[rIdx]}
                </div>
                <div className="flex-1 grid gap-1" style={{ gridTemplateColumns: `repeat(${row.length}, minmax(0, 1fr))` }}>
                  {row.map((val, cIdx) => {
                    const formatted = isPercentage
                      ? `${(val * (val <= 1 ? 100 : 1)).toFixed(1)}%`
                      : val.toLocaleString();
                    const isHovered = hoveredCell?.r === rIdx && hoveredCell?.c === cIdx;

                    return (
                      <div
                        key={cIdx}
                        onMouseEnter={() => setHoveredCell({ r: rIdx, c: cIdx, val })}
                        onMouseLeave={() => setHoveredCell(null)}
                        className={`h-11 flex flex-col items-center justify-center rounded-lg border text-xs font-mono font-medium transition-all cursor-default ${
                          isHovered
                            ? 'border-cyan-400 scale-105 z-10 shadow-lg shadow-cyan-500/20 text-white'
                            : 'border-cyber-border/40 text-gray-200'
                        }`}
                        style={{ backgroundColor: getColor(val) }}
                        title={`${yLabels[rIdx]} -> ${xLabels[cIdx]}: ${formatted}`}
                      >
                        <span className="font-semibold">{formatted}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}

            {/* Tooltip summary bar */}
            <div className="mt-2 pt-2 border-t border-cyber-border/60 flex items-center justify-between text-[11px] text-cyber-muted">
              <div>
                {hoveredCell ? (
                  <span>
                    <strong className="text-white">{yLabels[hoveredCell.r]}</strong> predicted as{' '}
                    <strong className="text-cyan-400">{xLabels[hoveredCell.c]}</strong>:{' '}
                    <span className="text-white font-mono font-bold">
                      {isPercentage
                        ? `${(hoveredCell.val * (hoveredCell.val <= 1 ? 100 : 1)).toFixed(2)}%`
                        : hoveredCell.val.toLocaleString()}
                    </span>
                  </span>
                ) : (
                  <span>Hover over any matrix cell to inspect exact value</span>
                )}
              </div>
              <div className="flex items-center gap-2">
                <span>Intensity:</span>
                <span className="inline-block w-3 h-3 rounded" style={{ backgroundColor: getColor(actualMin) }} />
                <span>Low</span>
                <span className="inline-block w-3 h-3 rounded" style={{ backgroundColor: getColor(actualMax) }} />
                <span>High</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

