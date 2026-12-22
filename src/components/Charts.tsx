import React, { useMemo, useState } from 'react';
import type {
  AssetMeta,
  CostSensitivityPoint,
  RebalanceDecision,
  RegimeObservation,
  StrategyMetrics,
  StrategySeries,
} from '../types/finance';

export const STRATEGY_COLORS: Record<string, string> = {
  verifolio: '#059669',
  equal_weight: '#0284C7',
  classic_60_40: '#D97706',
  static_markowitz: '#7C3AED',
  buy_hold_spy: '#64748B',
  leaky_oracle: '#DC2626',
};

function downsampleIndices(total: number, maxPoints = 320): number[] {
  if (total <= maxPoints) return Array.from({ length: total }, (_, i) => i);
  const step = (total - 1) / (maxPoints - 1);
  const out: number[] = [];
  for (let i = 0; i < maxPoints; i++) out.push(Math.round(i * step));
  return out;
}

/* -------------------------------------------------------------------------- */
/* 1. Multi-Strategy Equity Curve Chart with Regime Shading & Hover Crosshair */
/* -------------------------------------------------------------------------- */
export const EquityCurveChart: React.FC<{
  dates: string[];
  strategies: Record<string, StrategySeries>;
  regimeTimeline: RegimeObservation[];
  visibleKeys: string[];
  useLogScale: boolean;
  showGrossVerifolio: boolean;
  height?: number;
}> = ({
  dates,
  strategies,
  regimeTimeline,
  visibleKeys,
  useLogScale,
  showGrossVerifolio,
  height = 330,
}) => {
  const [hoverPos, setHoverPos] = useState<number | null>(null);
  const W = 860;
  const H = height;
  const pad = { top: 20, right: 20, bottom: 34, left: 60 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sampleIdx = useMemo(() => downsampleIndices(dates.length, 300), [dates.length]);

  const { minY, maxY, yTicks } = useMemo(() => {
    let mn = Infinity;
    let mx = -Infinity;
    for (const k of visibleKeys) {
      const s = strategies[k];
      if (!s) continue;
      for (const idx of sampleIdx) {
        const v = s.equityNet[idx + 1] ?? s.equityNet[idx];
        const yv = useLogScale ? Math.log(Math.max(v, 0.1)) : v;
        if (yv < mn) mn = yv;
        if (yv > mx) mx = yv;
      }
    }
    if (showGrossVerifolio && strategies.verifolio) {
      for (const idx of sampleIdx) {
        const v = strategies.verifolio.equityGross[idx + 1] ?? 1;
        const yv = useLogScale ? Math.log(Math.max(v, 0.1)) : v;
        if (yv > mx) mx = yv;
      }
    }
    if (!Number.isFinite(mn)) {
      mn = 0.8;
      mx = 2.0;
    }
    const span = Math.max(mx - mn, 0.1);
    const lo = mn - span * 0.06;
    const hi = mx + span * 0.08;
    const ticks = Array.from({ length: 5 }, (_, i) => lo + ((hi - lo) * i) / 4);
    return { minY: lo, maxY: hi, yTicks: ticks };
  }, [strategies, visibleKeys, sampleIdx, useLogScale, showGrossVerifolio]);

  const xOf = (sampleOrder: number) =>
    pad.left + (sampleOrder / Math.max(1, sampleIdx.length - 1)) * plotW;
  const yOf = (val: number) => {
    const v = useLogScale ? Math.log(Math.max(val, 0.1)) : val;
    return pad.top + ((maxY - v) / Math.max(maxY - minY, 1e-6)) * plotH;
  };

  // Regime stress bands (Crisis = subtle rose, Inflation = subtle amber)
  const regimeBands = useMemo(() => {
    const bands: { x1: number; x2: number; kind: 'crisis' | 'inflation' }[] = [];
    let curKind: 'crisis' | 'inflation' | null = null;
    let startI = 0;
    for (let i = 0; i < sampleIdx.length; i++) {
      const obs = regimeTimeline[sampleIdx[i]];
      const kind: 'crisis' | 'inflation' | null =
        obs?.dominantRegime === 2
          ? 'crisis'
          : obs?.dominantRegime === 1 && obs.stockBondCorr63 > 0.15
            ? 'inflation'
            : null;
      if (kind !== curKind) {
        if (curKind !== null) {
          bands.push({ x1: xOf(startI), x2: xOf(i), kind: curKind });
        }
        curKind = kind;
        startI = i;
      }
    }
    if (curKind !== null) {
      bands.push({ x1: xOf(startI), x2: xOf(sampleIdx.length - 1), kind: curKind });
    }
    return bands;
  }, [sampleIdx, regimeTimeline]);

  const xTickOrders = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * (sampleIdx.length - 1)));
  const hoverDay = hoverPos !== null ? sampleIdx[hoverPos] : null;

  return (
    <div style={{ position: 'relative', width: '100%' }}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        style={{ width: '100%', height: 'auto', display: 'block', overflow: 'visible' }}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * W;
          const clamped = Math.max(pad.left, Math.min(W - pad.right, relX));
          const order = Math.round(((clamped - pad.left) / plotW) * (sampleIdx.length - 1));
          setHoverPos(order);
        }}
        onMouseLeave={() => setHoverPos(null)}
      >
        {/* Stress regime shading */}
        {regimeBands.map((b, idx) => (
          <rect
            key={idx}
            x={b.x1}
            y={pad.top}
            width={Math.max(1, b.x2 - b.x1)}
            height={plotH}
            fill={b.kind === 'crisis' ? 'rgba(220, 38, 38, 0.08)' : 'rgba(217, 119, 6, 0.08)'}
          />
        ))}

        {/* Horizontal gridlines */}
        {yTicks.map((t, i) => {
          const y = pad.top + ((maxY - t) / Math.max(maxY - minY, 1e-6)) * plotH;
          const displayVal = useLogScale ? Math.exp(t) : t;
          return (
            <g key={i}>
              <line x1={pad.left} y1={y} x2={W - pad.right} y2={y} stroke="var(--border)" strokeWidth="1" />
              <text
                x={pad.left - 8}
                y={y + 4}
                textAnchor="end"
                fill="var(--ink-muted)"
                fontSize="11"
                fontFamily="var(--font-mono)"
              >
                ${(displayVal * 10000).toLocaleString('en-US', { maximumFractionDigits: 0 })}
              </text>
            </g>
          );
        })}

        {/* X axis dates */}
        {xTickOrders.map((ord, idx) => {
          const x = xOf(ord);
          const dateStr = dates[sampleIdx[ord]] ?? '';
          return (
            <text
              key={idx}
              x={x}
              y={H - 10}
              textAnchor={idx === 0 ? 'start' : idx === xTickOrders.length - 1 ? 'end' : 'middle'}
              fill="var(--ink-muted)"
              fontSize="11"
              fontFamily="var(--font-mono)"
            >
              {dateStr.slice(0, 7)}
            </text>
          );
        })}

        {/* Optional Gross VeriFolio dashed curve */}
        {showGrossVerifolio && strategies.verifolio && (
          <path
            d={sampleIdx
              .map(
                (dayIdx, i) =>
                  `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(
                    strategies.verifolio.equityGross[dayIdx + 1] ?? 1,
                  ).toFixed(1)}`,
              )
              .join(' ')}
            fill="none"
            stroke="#10B981"
            strokeWidth="1.5"
            strokeDasharray="4 4"
            opacity="0.7"
          />
        )}

        {/* Strategy net curves */}
        {visibleKeys.map((key) => {
          const s = strategies[key];
          if (!s) return null;
          const d = sampleIdx
            .map(
              (dayIdx, i) =>
                `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(s.equityNet[dayIdx + 1] ?? 1).toFixed(1)}`,
            )
            .join(' ');
          const isMain = key === 'verifolio';
          const isLeaky = key === 'leaky_oracle';
          return (
            <path
              key={key}
              d={d}
              fill="none"
              stroke={STRATEGY_COLORS[key] ?? '#64748B'}
              strokeWidth={isMain ? 2.8 : isLeaky ? 2.0 : 1.7}
              strokeDasharray={isLeaky ? '6 4' : undefined}
              opacity={isMain ? 1 : 0.85}
            />
          );
        })}

        {/* Interactive crosshair */}
        {hoverPos !== null && hoverDay !== null && (
          <g>
            <line
              x1={xOf(hoverPos)}
              y1={pad.top}
              x2={xOf(hoverPos)}
              y2={pad.top + plotH}
              stroke="var(--ink-muted)"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            {visibleKeys.map((k) => {
              const s = strategies[k];
              if (!s) return null;
              const v = s.equityNet[hoverDay + 1] ?? 1;
              return (
                <circle
                  key={k}
                  cx={xOf(hoverPos)}
                  cy={yOf(v)}
                  r={k === 'verifolio' ? 4.5 : 3.2}
                  fill={STRATEGY_COLORS[k]}
                  stroke="var(--bg-elevated)"
                  strokeWidth="1.5"
                />
              );
            })}
          </g>
        )}
      </svg>

      {hoverPos !== null && hoverDay !== null && (
        <div
          style={{
            position: 'absolute',
            top: 8,
            left: hoverPos > sampleIdx.length * 0.62 ? 72 : undefined,
            right: hoverPos <= sampleIdx.length * 0.62 ? 26 : undefined,
            background: 'var(--bg-elevated)',
            border: '1px solid var(--border-strong)',
            borderRadius: 10,
            padding: '10px 13px',
            boxShadow: 'var(--shadow-md)',
            fontSize: 12,
            pointerEvents: 'none',
            minWidth: 210,
          }}
        >
          <div className="mono" style={{ fontWeight: 700, marginBottom: 6, color: 'var(--ink)' }}>
            {dates[hoverDay]} ·{' '}
            <span style={{ color: 'var(--ink-muted)', fontWeight: 500 }}>
              {regimeTimeline[hoverDay]?.dominantRegime === 2
                ? 'Stress/Crisis'
                : regimeTimeline[hoverDay]?.dominantRegime === 1
                  ? 'Inflation/Dispersion'
                  : 'Calm Expansion'}
            </span>
          </div>
          {visibleKeys.map((k) => {
            const s = strategies[k];
            if (!s) return null;
            const val = (s.equityNet[hoverDay + 1] ?? 1) * 10000;
            return (
              <div
                key={k}
                style={{ display: 'flex', justifyContent: 'space-between', gap: 14, marginTop: 2 }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <span className="legend-dot" style={{ background: STRATEGY_COLORS[k] }} />
                  {s.name}
                </span>
                <span className="mono" style={{ fontWeight: 600 }}>
                  ${val.toLocaleString('en-US', { maximumFractionDigits: 0 })}
                </span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

/* -------------------------------------------------------------------------- */
/* 2. Underwater Drawdown Chart                                               */
/* -------------------------------------------------------------------------- */
export const DrawdownChart: React.FC<{
  dates: string[];
  strategies: Record<string, StrategySeries>;
  keys?: string[];
  height?: number;
}> = ({ dates, strategies, keys = ['verifolio', 'classic_60_40', 'buy_hold_spy'], height = 200 }) => {
  const W = 860;
  const H = height;
  const pad = { top: 14, right: 20, bottom: 28, left: 60 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sampleIdx = useMemo(() => downsampleIndices(dates.length, 260), [dates.length]);
  const minDD = useMemo(() => {
    let m = -0.05;
    for (const k of keys) {
      const s = strategies[k];
      if (!s) continue;
      for (const idx of sampleIdx) {
        const d = s.drawdownNet[idx + 1] ?? 0;
        if (d < m) m = d;
      }
    }
    return Math.min(-0.1, Math.floor(m * 20) / 20);
  }, [strategies, keys, sampleIdx]);

  const xOf = (i: number) => pad.left + (i / Math.max(1, sampleIdx.length - 1)) * plotW;
  const yOf = (dd: number) => pad.top + ((0 - dd) / Math.max(-minDD, 0.05)) * plotH;

  const ticks = [0, minDD * 0.33, minDD * 0.66, minDD];

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
      {ticks.map((t, i) => (
        <g key={i}>
          <line x1={pad.left} y1={yOf(t)} x2={W - pad.right} y2={yOf(t)} stroke="var(--border)" />
          <text
            x={pad.left - 8}
            y={yOf(t) + 4}
            textAnchor="end"
            fill="var(--ink-muted)"
            fontSize="11"
            fontFamily="var(--font-mono)"
          >
            {(t * 100).toFixed(0)}%
          </text>
        </g>
      ))}
      {keys.map((k) => {
        const s = strategies[k];
        if (!s) return null;
        const pts = sampleIdx
          .map((idx, i) => `${xOf(i).toFixed(1)},${yOf(s.drawdownNet[idx + 1] ?? 0).toFixed(1)}`)
          .join(' ');
        const isMain = k === 'verifolio';
        const areaPath = `M${xOf(0)},${yOf(0)} L${pts.replace(/ /g, ' L')} L${xOf(sampleIdx.length - 1)},${yOf(0)} Z`;
        return (
          <g key={k}>
            {isMain && <path d={areaPath} fill="rgba(5, 150, 105, 0.14)" />}
            <polyline
              points={pts}
              fill="none"
              stroke={STRATEGY_COLORS[k]}
              strokeWidth={isMain ? 2.4 : 1.5}
              opacity={isMain ? 1 : 0.72}
            />
          </g>
        );
      })}
    </svg>
  );
};

/* -------------------------------------------------------------------------- */
/* 3. Causal Regime Posterior Stacked Probability Chart                       */
/* -------------------------------------------------------------------------- */
export const RegimeProbabilityChart: React.FC<{
  timeline: RegimeObservation[];
  selectedDayIndex?: number;
  onSelectDate?: (dayIndex: number) => void;
}> = ({ timeline, selectedDayIndex, onSelectDate }) => {
  const W = 860;
  const H = 225;
  const pad = { top: 14, right: 18, bottom: 30, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sampleIdx = useMemo(() => downsampleIndices(timeline.length, 260), [timeline.length]);
  const xOf = (i: number) => pad.left + (i / Math.max(1, sampleIdx.length - 1)) * plotW;
  const yOf = (p: number) => pad.top + (1 - p) * plotH;

  // Stacked paths: bottom = Calm (0), middle = Inflation (1), top = Stress/Crisis (2)
  const { pathCalm, pathInfl, pathStress } = useMemo(() => {
    const n = sampleIdx.length;
    if (n === 0) return { pathCalm: '', pathInfl: '', pathStress: '' };
    const top0: string[] = [];
    const top1: string[] = [];
    const top2: string[] = [];
    for (let i = 0; i < n; i++) {
      const p = timeline[sampleIdx[i]].probs;
      const x = xOf(i).toFixed(1);
      top0.push(`${x},${yOf(p[0]).toFixed(1)}`);
      top1.push(`${x},${yOf(Math.min(1, p[0] + p[1])).toFixed(1)}`);
      top2.push(`${x},${yOf(1).toFixed(1)}`);
    }
    const baseRight = `${xOf(n - 1).toFixed(1)},${yOf(0).toFixed(1)}`;
    const baseLeft = `${xOf(0).toFixed(1)},${yOf(0).toFixed(1)}`;
    return {
      pathCalm: `M${baseLeft} L${top0.join(' L')} L${baseRight} Z`,
      pathInfl: `M${top0[0]} L${top1.join(' L')} L${[...top0].reverse().join(' L')} Z`,
      pathStress: `M${top1[0]} L${top2.join(' L')} L${[...top1].reverse().join(' L')} Z`,
    };
  }, [sampleIdx, timeline]);

  const selPos = useMemo(() => {
    if (selectedDayIndex === undefined) return null;
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < sampleIdx.length; i++) {
      const d = Math.abs(timeline[sampleIdx[i]].dayIndex - selectedDayIndex);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  }, [selectedDayIndex, sampleIdx, timeline]);

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      style={{ width: '100%', height: 'auto', display: 'block', cursor: onSelectDate ? 'pointer' : 'default' }}
      onClick={(e) => {
        if (!onSelectDate || sampleIdx.length === 0) return;
        const rect = e.currentTarget.getBoundingClientRect();
        const relX = ((e.clientX - rect.left) / rect.width) * W;
        const clamped = Math.max(pad.left, Math.min(W - pad.right, relX));
        const order = Math.round(((clamped - pad.left) / plotW) * (sampleIdx.length - 1));
        onSelectDate(timeline[sampleIdx[order]].dayIndex);
      }}
    >
      <path d={pathCalm} fill="rgba(16, 185, 129, 0.55)" />
      <path d={pathInfl} fill="rgba(245, 158, 11, 0.65)" />
      <path d={pathStress} fill="rgba(220, 38, 38, 0.68)" />

      {[0, 0.5, 1].map((p) => (
        <g key={p}>
          <line x1={pad.left} y1={yOf(p)} x2={W - pad.right} y2={yOf(p)} stroke="var(--border)" strokeDasharray="3 3" />
          <text x={pad.left - 8} y={yOf(p) + 4} textAnchor="end" fontSize="11" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
            {(p * 100).toFixed(0)}%
          </text>
        </g>
      ))}

      {[0, 0.25, 0.5, 0.75, 1].map((f, idx) => {
        const ord = Math.round(f * (sampleIdx.length - 1));
        const d = timeline[sampleIdx[ord]]?.date ?? '';
        return (
          <text
            key={idx}
            x={xOf(ord)}
            y={H - 8}
            textAnchor={idx === 0 ? 'start' : idx === 4 ? 'end' : 'middle'}
            fontSize="11"
            fill="var(--ink-muted)"
            fontFamily="var(--font-mono)"
          >
            {d.slice(0, 7)}
          </text>
        );
      })}

      {selPos !== null && (
        <line
          x1={xOf(selPos)}
          y1={pad.top}
          x2={xOf(selPos)}
          y2={pad.top + plotH}
          stroke="var(--ink)"
          strokeWidth="2"
        />
      )}
    </svg>
  );
};

/* -------------------------------------------------------------------------- */
/* 4. Rolling 63-Day Stock-Bond Correlation Monitor                           */
/* -------------------------------------------------------------------------- */
export const StockBondCorrChart: React.FC<{ timeline: RegimeObservation[] }> = ({ timeline }) => {
  const W = 860;
  const H = 190;
  const pad = { top: 14, right: 18, bottom: 28, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sampleIdx = useMemo(() => downsampleIndices(timeline.length, 240), [timeline.length]);
  const xOf = (i: number) => pad.left + (i / Math.max(1, sampleIdx.length - 1)) * plotW;
  const yOf = (c: number) => pad.top + ((1 - c) / 2) * plotH;

  const pts = sampleIdx
    .map((idx, i) => `${xOf(i).toFixed(1)},${yOf(timeline[idx].stockBondCorr63).toFixed(1)}`)
    .join(' ');

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
      {/* Positive correlation danger zone */}
      <rect x={pad.left} y={pad.top} width={plotW} height={yOf(0) - pad.top} fill="rgba(217, 119, 6, 0.08)" />
      {/* Negative correlation hedging zone */}
      <rect x={pad.left} y={yOf(0)} width={plotW} height={pad.top + plotH - yOf(0)} fill="rgba(5, 150, 105, 0.06)" />

      {[-0.6, 0, 0.6].map((v) => (
        <g key={v}>
          <line
            x1={pad.left}
            y1={yOf(v)}
            x2={W - pad.right}
            y2={yOf(v)}
            stroke={v === 0 ? 'var(--ink-muted)' : 'var(--border)'}
            strokeDasharray={v === 0 ? '4 4' : undefined}
          />
          <text x={pad.left - 8} y={yOf(v) + 4} textAnchor="end" fontSize="11" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
            {v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1)}
          </text>
        </g>
      ))}
      <text x={pad.left + 8} y={pad.top + 14} fontSize="10.5" fill="var(--amber)" fontWeight="600">
        + Corr: Bonds Fail to Hedge Equities (Rate-Shock Zone)
      </text>
      <text x={pad.left + 8} y={pad.top + plotH - 8} fontSize="10.5" fill="var(--brand)" fontWeight="600">
        - Corr: Traditional Stock-Bond Diversification Active
      </text>
      <polyline points={pts} fill="none" stroke="var(--sky)" strokeWidth="2.1" />
    </svg>
  );
};

/* -------------------------------------------------------------------------- */
/* 5. Dynamic Allocation History Stacked Bar Chart                            */
/* -------------------------------------------------------------------------- */
export const AllocationHistoryChart: React.FC<{
  decisions: RebalanceDecision[];
  assets: AssetMeta[];
  selectedIdx: number;
  onSelectIdx: (idx: number) => void;
}> = ({ decisions, assets, selectedIdx, onSelectIdx }) => {
  const W = 860;
  const H = 220;
  const pad = { top: 14, right: 16, bottom: 28, left: 44 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  if (decisions.length === 0) return null;
  const barW = Math.max(2, plotW / decisions.length - 1);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
      {[0, 0.5, 1].map((v) => {
        const y = pad.top + (1 - v) * plotH;
        return (
          <g key={v}>
            <line x1={pad.left} y1={y} x2={W - pad.right} y2={y} stroke="var(--border)" />
            <text x={pad.left - 6} y={y + 4} textAnchor="end" fontSize="10.5" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
              {(v * 100).toFixed(0)}%
            </text>
          </g>
        );
      })}
      {decisions.map((dec, idx) => {
        const x = pad.left + (idx / decisions.length) * plotW;
        let cum = 0;
        const isSel = idx === selectedIdx;
        return (
          <g
            key={dec.date}
            style={{ cursor: 'pointer' }}
            onClick={() => onSelectIdx(idx)}
          >
            {dec.weights.map((w, aIdx) => {
              const h = w * plotH;
              const y = pad.top + plotH - (cum + w) * plotH;
              cum += w;
              return (
                <rect
                  key={aIdx}
                  x={x}
                  y={y}
                  width={barW}
                  height={Math.max(0.5, h)}
                  fill={assets[aIdx]?.color ?? '#64748B'}
                  opacity={isSel ? 1 : 0.82}
                />
              );
            })}
            {isSel && (
              <rect
                x={x - 1}
                y={pad.top}
                width={barW + 2}
                height={plotH}
                fill="none"
                stroke="var(--ink)"
                strokeWidth="2"
              />
            )}
          </g>
        );
      })}
      {[0, 0.33, 0.66, 1].map((f, i) => {
        const idx = Math.min(decisions.length - 1, Math.round(f * (decisions.length - 1)));
        const x = pad.left + (idx / Math.max(1, decisions.length - 1)) * plotW;
        return (
          <text
            key={i}
            x={x}
            y={H - 8}
            textAnchor={i === 0 ? 'start' : i === 3 ? 'end' : 'middle'}
            fontSize="10.5"
            fill="var(--ink-muted)"
            fontFamily="var(--font-mono)"
          >
            {decisions[idx]?.date.slice(0, 7)}
          </text>
        );
      })}
    </svg>
  );
};

/* -------------------------------------------------------------------------- */
/* 6. Cost Sensitivity Line Chart (0..50 bps)                                 */
/* -------------------------------------------------------------------------- */
export const CostSensitivityChart: React.FC<{ points: CostSensitivityPoint[] }> = ({ points }) => {
  const W = 560;
  const H = 220;
  const pad = { top: 18, right: 24, bottom: 32, left: 50 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const allVals = points.flatMap((p) => [
    p.verifolioSharpe,
    p.bench6040Sharpe,
    p.eqWeightSharpe,
    p.markowitzSharpe,
  ]);
  const minY = Math.min(0, Math.floor(Math.min(...allVals) * 5) / 5);
  const maxY = Math.ceil(Math.max(...allVals, 0.8) * 5) / 5;

  const xOf = (bps: number) => pad.left + (bps / 50) * plotW;
  const yOf = (v: number) => pad.top + ((maxY - v) / Math.max(maxY - minY, 0.2)) * plotH;

  const series = [
    { label: 'VeriFolio AI', color: STRATEGY_COLORS.verifolio, get: (p: CostSensitivityPoint) => p.verifolioSharpe, w: 2.8 },
    { label: 'Equal-Weight 1/N', color: STRATEGY_COLORS.equal_weight, get: (p: CostSensitivityPoint) => p.eqWeightSharpe, w: 1.8 },
    { label: 'Classic 60/40', color: STRATEGY_COLORS.classic_60_40, get: (p: CostSensitivityPoint) => p.bench6040Sharpe, w: 1.8 },
    { label: 'Static Markowitz', color: STRATEGY_COLORS.static_markowitz, get: (p: CostSensitivityPoint) => p.markowitzSharpe, w: 1.8 },
  ];

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
      {[minY, (minY + maxY) / 2, maxY].map((v, i) => (
        <g key={i}>
          <line x1={pad.left} y1={yOf(v)} x2={W - pad.right} y2={yOf(v)} stroke="var(--border)" />
          <text x={pad.left - 8} y={yOf(v) + 4} textAnchor="end" fontSize="11" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
            {v.toFixed(2)}
          </text>
        </g>
      ))}
      {points.map((p) => (
        <text
          key={p.commissionBps}
          x={xOf(p.commissionBps)}
          y={H - 10}
          textAnchor="middle"
          fontSize="11"
          fill="var(--ink-muted)"
          fontFamily="var(--font-mono)"
        >
          {p.commissionBps} bps
        </text>
      ))}
      {series.map((s) => (
        <g key={s.label}>
          <polyline
            points={points.map((p) => `${xOf(p.commissionBps)},${yOf(s.get(p))}`).join(' ')}
            fill="none"
            stroke={s.color}
            strokeWidth={s.w}
          />
          {points.map((p) => (
            <circle key={p.commissionBps} cx={xOf(p.commissionBps)} cy={yOf(s.get(p))} r="3.6" fill={s.color} />
          ))}
        </g>
      ))}
    </svg>
  );
};

/* -------------------------------------------------------------------------- */
/* 7. Bootstrap 95% CI Whisker Plot                                           */
/* -------------------------------------------------------------------------- */
export const BootstrapWhiskerChart: React.FC<{ metricsList: StrategyMetrics[] }> = ({
  metricsList,
}) => {
  const W = 560;
  const rowH = 38;
  const pad = { top: 18, right: 28, bottom: 28, left: 175 };
  const H = pad.top + pad.bottom + metricsList.length * rowH;
  const plotW = W - pad.left - pad.right;

  const minX = Math.min(-0.4, ...metricsList.map((m) => m.sharpeCI.lower95)) - 0.1;
  const maxX = Math.max(1.2, ...metricsList.map((m) => m.sharpeCI.upper95)) + 0.1;
  const xOf = (v: number) => pad.left + ((v - minX) / Math.max(maxX - minX, 0.5)) * plotW;

  const ticks = [0, 0.5, 1.0, 1.5].filter((t) => t >= minX && t <= maxX);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
      {ticks.map((t) => (
        <g key={t}>
          <line
            x1={xOf(t)}
            y1={pad.top}
            x2={xOf(t)}
            y2={H - pad.bottom}
            stroke={t === 0 ? 'var(--ink-muted)' : 'var(--border)'}
            strokeDasharray={t === 0 ? '4 4' : undefined}
          />
          <text x={xOf(t)} y={H - 8} textAnchor="middle" fontSize="11" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
            {t.toFixed(1)}
          </text>
        </g>
      ))}
      {metricsList.map((m, idx) => {
        const cy = pad.top + idx * rowH + rowH / 2;
        const col = STRATEGY_COLORS[m.key] ?? '#64748B';
        return (
          <g key={m.key}>
            <text
              x={pad.left - 10}
              y={cy + 4}
              textAnchor="end"
              fontSize="12"
              fontWeight={m.key === 'verifolio' ? '700' : '500'}
              fill="var(--ink)"
            >
              {m.name}
            </text>
            <line
              x1={xOf(m.sharpeCI.lower95)}
              y1={cy}
              x2={xOf(m.sharpeCI.upper95)}
              y2={cy}
              stroke={col}
              strokeWidth="3"
              strokeLinecap="round"
              opacity="0.7"
            />
            <line x1={xOf(m.sharpeCI.lower95)} y1={cy - 6} x2={xOf(m.sharpeCI.lower95)} y2={cy + 6} stroke={col} strokeWidth="2" />
            <line x1={xOf(m.sharpeCI.upper95)} y1={cy - 6} x2={xOf(m.sharpeCI.upper95)} y2={cy + 6} stroke={col} strokeWidth="2" />
            <circle cx={xOf(m.sharpeCI.point)} cy={cy} r="5.5" fill={col} stroke="var(--bg-elevated)" strokeWidth="2" />
          </g>
        );
      })}
    </svg>
  );
};
