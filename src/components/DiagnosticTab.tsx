import React, { useMemo, useState } from 'react';
import { AlertCircle, Compass, Info, ShieldAlert } from 'lucide-react';
import type { BacktestReport, MarketDataset } from '../types/finance';
import { evaluateHypotheticalPortfolio } from '../engine/backtest';

interface DiagnosticTabProps {
  dataset: MarketDataset;
  report: BacktestReport;
  commissionBps: number;
}

const PRESETS: { label: string; desc: string; weights: number[] }[] = [
  {
    label: 'Balanced Student 60/40',
    desc: '60% US Large-Cap, 40% Interm Treasuries',
    weights: [60, 0, 0, 0, 0, 40, 0, 0],
  },
  {
    label: 'Concentrated Tech Growth',
    desc: 'Heavy equity & tech risk concentration',
    weights: [25, 55, 15, 5, 0, 0, 0, 0],
  },
  {
    label: 'All-Weather Inspired',
    desc: 'Broad stocks, long/mid bonds, gold & cash',
    weights: [20, 5, 5, 10, 25, 15, 12, 8],
  },
  {
    label: 'Conservative Saver',
    desc: 'Capital preservation tilt toward cash & bonds',
    weights: [15, 0, 0, 5, 10, 30, 10, 30],
  },
];

const fmtPct = (v: number, signed = true) =>
  `${signed && v >= 0 ? '+' : ''}${(v * 100).toFixed(2)}%`;

export const DiagnosticTab: React.FC<DiagnosticTabProps> = ({
  dataset,
  report,
  commissionBps,
}) => {
  const nAssets = report.assets.length;
  const [rawSlider, setRawSlider] = useState<number[]>(() =>
    nAssets === 8 ? [25, 55, 15, 5, 0, 0, 0, 0] : Array.from({ length: nAssets }, () => Math.round(100 / nAssets)),
  );

  // Safely align slider length if user switches to a custom CSV with different asset count
  const alignedSliders = useMemo(() => {
    if (rawSlider.length === nAssets) return rawSlider;
    return Array.from({ length: nAssets }, () => Math.round(100 / nAssets));
  }, [rawSlider, nAssets]);

  const totalRaw = alignedSliders.reduce((a, b) => a + b, 0);

  const diag = useMemo(
    () => evaluateHypotheticalPortfolio(dataset, alignedSliders, commissionBps, report.warmupDays),
    [dataset, alignedSliders, commissionBps, report.warmupDays],
  );

  const vf = report.strategies.verifolio.metrics;
  const b60 = report.strategies.classic_60_40.metrics;

  // Mini SVG comparison curve: User Hypothetical Mix vs VeriFolio
  const sparkSvg = useMemo(() => {
    const W = 540;
    const H = 175;
    const pad = { top: 14, right: 16, bottom: 24, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const vfEq = report.strategies.verifolio.equityNet;
    const uEq = diag.equityCurve;
    const len = Math.min(vfEq.length, uEq.length);
    const step = Math.max(1, Math.floor(len / 180));
    const idxs: number[] = [];
    for (let i = 0; i < len; i += step) idxs.push(i);
    if (idxs[idxs.length - 1] !== len - 1) idxs.push(len - 1);

    let mn = Infinity;
    let mx = -Infinity;
    for (const i of idxs) {
      mn = Math.min(mn, vfEq[i], uEq[i]);
      mx = Math.max(mx, vfEq[i], uEq[i]);
    }
    const span = Math.max(mx - mn, 0.1);
    const xOf = (k: number) => pad.left + (k / Math.max(1, idxs.length - 1)) * plotW;
    const yOf = (v: number) => pad.top + ((mx - v) / span) * plotH;

    const uPts = idxs.map((i, k) => `${xOf(k).toFixed(1)},${yOf(uEq[i]).toFixed(1)}`).join(' ');
    const vPts = idxs.map((i, k) => `${xOf(k).toFixed(1)},${yOf(vfEq[i]).toFixed(1)}`).join(' ');

    return (
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[mn, (mn + mx) / 2, mx].map((v, i) => (
          <g key={i}>
            <line x1={pad.left} y1={yOf(v)} x2={W - pad.right} y2={yOf(v)} stroke="var(--border)" />
            <text x={pad.left - 6} y={yOf(v) + 4} textAnchor="end" fontSize="10.5" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
              ${(v * 10000).toLocaleString('en-US', { maximumFractionDigits: 0 })}
            </text>
          </g>
        ))}
        <polyline points={vPts} fill="none" stroke="var(--brand)" strokeWidth="2.3" />
        <polyline points={uPts} fill="none" stroke="var(--sky)" strokeWidth="2.3" />
      </svg>
    );
  }, [diag.equityCurve, report.strategies.verifolio.equityNet]);

  return (
    <div className="stack-md">
      <div className="callout amber" style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
        <Info size={18} color="var(--amber)" style={{ flexShrink: 0 }} />
        <span>
          <strong>Educational Stress-Tester (No Personal Financial Data):</strong> Enter any hypothetical asset weights below to inspect concentration risk, diversification ratio, and regime drawdowns. All calculations run locally in your browser — never personalized investment advice.
        </span>
      </div>

      <div className="grid-lab">
        {/* Left Allocation Builder */}
        <div className="card stack-sm">
          <div className="card-header" style={{ marginBottom: 4 }}>
            <div>
              <h2 className="card-title">
                <Compass size={16} color="var(--brand)" /> Hypothetical Mix
              </h2>
              <p className="card-sub">Weights auto-normalize to 100%.</p>
            </div>
            <span className="badge badge-neutral mono">Sum: {totalRaw}%</span>
          </div>

          {nAssets === 8 && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
              {PRESETS.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  className="btn"
                  style={{ fontSize: 11.5, padding: '6px 8px', justifyContent: 'center', textAlign: 'center' }}
                  title={p.desc}
                  onClick={() => setRawSlider([...p.weights])}
                >
                  {p.label}
                </button>
              ))}
            </div>
          )}

          <div className="stack-sm" style={{ gap: 10, marginTop: 6 }}>
            {report.assets.map((a, idx) => {
              const normPct = (diag.weights[idx] ?? 0) * 100;
              return (
                <div key={a.symbol}>
                  <div className="control-label">
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      <span className="legend-dot" style={{ background: a.color }} />
                      <strong className="mono">{a.symbol}</strong>
                      <span style={{ color: 'var(--ink-muted)', fontWeight: 400, fontSize: 11.5 }}>
                        {a.assetClass}
                      </span>
                    </span>
                    <span className="mono">{normPct.toFixed(1)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={alignedSliders[idx]}
                    onChange={(e) => {
                      const next = [...alignedSliders];
                      next[idx] = Number(e.target.value);
                      setRawSlider(next);
                    }}
                  />
                </div>
              );
            })}
          </div>
        </div>

        {/* Right Diagnostic Output */}
        <div className="stack-md">
          <div className="grid-4">
            <div className="kpi-card">
              <div className="kpi-label">Your Mix Sharpe</div>
              <div className={`kpi-value ${diag.sharpeNet >= vf.sharpeNet ? 'pos' : ''}`}>
                {diag.sharpeNet.toFixed(2)}
              </div>
              <div className="kpi-meta">
                VeriFolio: {vf.sharpeNet.toFixed(2)} · 60/40: {b60.sharpeNet.toFixed(2)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Simulated Max DD</div>
              <div className={`kpi-value ${diag.maxDrawdownNet > 0.22 ? 'neg' : ''}`}>
                -{(diag.maxDrawdownNet * 100).toFixed(1)}%
              </div>
              <div className="kpi-meta">
                VeriFolio: -{(vf.maxDrawdownNet * 100).toFixed(1)}% · Daily CVaR: -{(diag.cvar95Daily * 100).toFixed(2)}%
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Effective Assets (1/HHI)</div>
              <div className="kpi-value">{diag.effectiveAssetCount.toFixed(1)}</div>
              <div className="kpi-meta">
                Diversification Ratio: <span className="mono">{diag.diversificationRatio.toFixed(2)}x</span>
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Stress Regime Impact</div>
              <div className={`kpi-value ${diag.inflationShockReturn < -0.1 ? 'neg' : ''}`}>
                {fmtPct(diag.inflationShockReturn)}
              </div>
              <div className="kpi-meta">
                Inflation Shock · Crisis: <span className="mono">{fmtPct(diag.crisisShockReturn)}</span>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Hypothetical Growth Comparison vs VeriFolio AI</h2>
                <p className="card-sub">
                  Net CAGR: <strong className="mono">{fmtPct(diag.cagrNet)}</strong> · Ann. Vol:{' '}
                  <strong className="mono">{(diag.annVolNet * 100).toFixed(1)}%</strong> · Est. Rebalance Friction:{' '}
                  <strong className="mono">{diag.annualFeeDragBps.toFixed(1)} bps/yr</strong>
                </p>
              </div>
              <div className="legend-row">
                <span className="legend-item">
                  <span className="legend-dot" style={{ background: 'var(--sky)' }} /> Your Hypothetical Mix
                </span>
                <span className="legend-item">
                  <span className="legend-dot" style={{ background: 'var(--brand)' }} /> VeriFolio AI (Causal)
                </span>
              </div>
            </div>
            {sparkSvg}
          </div>

          <div className="card stack-sm">
            <h2 className="card-title">Automated Risk &amp; Concentration Diagnostics</h2>
            {diag.warnings.map((w, idx) => (
              <div
                key={idx}
                className={`callout ${w.severity === 'high' ? 'rose' : w.severity === 'medium' ? 'amber' : ''}`}
                style={{ display: 'flex', gap: 10, alignItems: 'flex-start' }}
              >
                {w.severity === 'high' ? (
                  <ShieldAlert size={18} color="var(--rose)" style={{ flexShrink: 0, marginTop: 2 }} />
                ) : w.severity === 'medium' ? (
                  <AlertCircle size={18} color="var(--amber)" style={{ flexShrink: 0, marginTop: 2 }} />
                ) : (
                  <Info size={18} color="var(--sky)" style={{ flexShrink: 0, marginTop: 2 }} />
                )}
                <div>
                  <strong style={{ color: 'var(--ink)' }}>{w.title}</strong>
                  <p style={{ margin: '3px 0 0', fontSize: 12.8 }}>{w.detail}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
