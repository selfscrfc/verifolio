import React, { useRef, useState } from 'react';
import {
  AlertTriangle,
  Database,
  Download,
  RotateCcw,
  ShieldCheck,
  Sliders,
  Upload,
} from 'lucide-react';
import type { BacktestConfig, BacktestReport, MarketDataset } from '../types/finance';
import { DEFAULT_BACKTEST_CONFIG } from '../engine/backtest';
import { parseCustomPricesCsv } from '../engine/csvParser';
import { DrawdownChart, EquityCurveChart, STRATEGY_COLORS } from './Charts';

interface OverviewTabProps {
  report: BacktestReport;
  config: BacktestConfig;
  setConfig: React.Dispatch<React.SetStateAction<BacktestConfig>>;
  datasetKey: 'benchmark_10y' | 'stress_ood_2026' | 'custom';
  onSelectPresetDataset: (key: 'benchmark_10y' | 'stress_ood_2026') => void;
  onLoadCustomDataset: (ds: MarketDataset) => void;
  audienceMode: 'plain' | 'quant';
}

const fmtPct = (v: number, signed = true) =>
  `${signed && v >= 0 ? '+' : ''}${(v * 100).toFixed(2)}%`;

export const OverviewTab: React.FC<OverviewTabProps> = ({
  report,
  config,
  setConfig,
  datasetKey,
  onSelectPresetDataset,
  onLoadCustomDataset,
  audienceMode,
}) => {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [csvError, setCsvError] = useState<string | null>(null);
  const [useLogScale, setUseLogScale] = useState(false);
  const [showGross, setShowGross] = useState(false);
  const [showLeaky, setShowLeaky] = useState(false);
  const [visibleKeys, setVisibleKeys] = useState<string[]>([
    'verifolio',
    'classic_60_40',
    'equal_weight',
    'buy_hold_spy',
  ]);

  const vf = report.strategies.verifolio.metrics;
  const b60 = report.strategies.classic_60_40.metrics;
  const spy = report.strategies.buy_hold_spy.metrics;

  const activeChartKeys = showLeaky
    ? [...visibleKeys.filter((k) => k !== 'leaky_oracle'), 'leaky_oracle']
    : visibleKeys.filter((k) => k !== 'leaky_oracle');

  const toggleStrategy = (key: string) => {
    setVisibleKeys((prev) =>
      prev.includes(key) ? (prev.length > 1 ? prev.filter((k) => k !== key) : prev) : [...prev, key],
    );
  };

  const handleCsvUpload = async (file: File) => {
    setCsvError(null);
    try {
      const text = await file.text();
      const parsed = parseCustomPricesCsv(text, file.name);
      onLoadCustomDataset(parsed);
    } catch (err) {
      setCsvError(err instanceof Error ? err.message : 'Failed to parse CSV file.');
    }
  };

  const downloadSampleCsv = () => {
    const header = ['Date', 'SPY', 'TLT', 'GLD', 'SHY'].join(',');
    const lines = [header];
    const src = report;
    // Generate clean 4-asset sample CSV directly from current dataset
    const idxs = [0, Math.min(4, src.assets.length - 1), Math.min(6, src.assets.length - 1), src.assets.length - 1];
    const eq = src.strategies.verifolio.equityNet;
    const len = Math.min(420, src.oosDates.length);
    for (let i = 0; i < len; i++) {
      const d = src.oosDates[i];
      const base = 100 * (eq[i] ?? 1);
      const vals = idxs.map((_, j) => (base * (1 + 0.03 * Math.sin(i / (9 + j * 4)))).toFixed(4));
      lines.push([d, ...vals].join(','));
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'verifolio_sample_prices.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  const ddReductionVsSpy =
    spy.maxDrawdownNet > 0 ? (1 - vf.maxDrawdownNet / spy.maxDrawdownNet) * 100 : 0;

  return (
    <div className="stack-md">
      {/* Top 4 KPI Cards */}
      <div className="grid-4">
        <div className="kpi-card">
          <div className="kpi-label">
            <span>Net Sharpe Ratio</span>
            <span className="badge badge-emerald">Causal OOS</span>
          </div>
          <div className={`kpi-value ${vf.sharpeNet >= b60.sharpeNet ? 'pos' : ''}`}>
            {vf.sharpeNet.toFixed(2)}
          </div>
          <div className="kpi-meta">
            <span className="mono">
              95% CI [{vf.sharpeCI.lower95.toFixed(2)}, {vf.sharpeCI.upper95.toFixed(2)}]
            </span>
            <br />
            vs 60/40 ({b60.sharpeNet.toFixed(2)}) · SPY ({spy.sharpeNet.toFixed(2)})
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>Max Drawdown (Net)</span>
            <span className="badge badge-sky">-{ddReductionVsSpy.toFixed(0)}% vs SPY</span>
          </div>
          <div className="kpi-value">-{ (vf.maxDrawdownNet * 100).toFixed(2) }%</div>
          <div className="kpi-meta">
            60/40: -{(b60.maxDrawdownNet * 100).toFixed(1)}% · SPY: -{(spy.maxDrawdownNet * 100).toFixed(1)}%
            <br />
            95% Daily CVaR: -{(vf.cvar95Daily * 100).toFixed(2)}%
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>Net CAGR / Volatility</span>
            <span className="badge badge-neutral">Net of Fees</span>
          </div>
          <div className="kpi-value">
            {fmtPct(vf.cagrNet)}{' '}
            <span style={{ fontSize: 15, color: 'var(--ink-muted)', fontWeight: 500 }}>
              / {(vf.annVolNet * 100).toFixed(1)}%
            </span>
          </div>
          <div className="kpi-meta">
            Gross CAGR: {fmtPct(vf.cagrGross)} · Cost drag:{' '}
            <span className="mono">{vf.totalCostDragBpsPerYear.toFixed(1)} bps/yr</span>
            <br />
            Turnover: <span className="mono">{(vf.annualizedTurnover * 100).toFixed(0)}%/yr</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>Deflated Sharpe Prob.</span>
            <span className={`badge ${vf.deflatedSharpeProb >= 0.7 ? 'badge-emerald' : 'badge-amber'}`}>
              M={config.numTrialsTested} trials
            </span>
          </div>
          <div className={`kpi-value ${vf.deflatedSharpeProb < 0.65 ? 'warn' : 'pos'}`}>
            {(vf.deflatedSharpeProb * 100).toFixed(1)}%
          </div>
          <div className="kpi-meta">
            {audienceMode === 'plain'
              ? 'Honest overfitting check: adjusts confidence for testing multiple variants.'
              : 'Bailey & Lopez de Prado (2014) DSR adjusted for skew, kurtosis & multiple testing.'}
          </div>
        </div>
      </div>

      {/* Main Lab Grid: Left Parameter Studio + Right Charts */}
      <div className="grid-lab">
        {/* Left Studio */}
        <aside className="card stack-sm">
          <div className="card-header" style={{ marginBottom: 4 }}>
            <div>
              <h2 className="card-title">
                <Database size={16} color="var(--brand)" /> Dataset & Protocol
              </h2>
              <p className="card-sub">
                OOS: <span className="mono">{report.oosStartDate}</span> →{' '}
                <span className="mono">{report.oosEndDate}</span> ({report.oosTradingDays}d)
              </p>
            </div>
          </div>

          <div className="stack-sm" style={{ gap: 6 }}>
            <button
              type="button"
              className={`btn ${datasetKey === 'benchmark_10y' ? 'btn-primary' : ''}`}
              style={{ justifyContent: 'space-between', width: '100%' }}
              onClick={() => onSelectPresetDataset('benchmark_10y')}
            >
              <span>10Y Multi-Regime (8 Assets)</span>
              <span className="mono" style={{ fontSize: 11 }}>2,520d</span>
            </button>
            <button
              type="button"
              className={`btn ${datasetKey === 'stress_ood_2026' ? 'btn-primary' : ''}`}
              style={{ justifyContent: 'space-between', width: '100%' }}
              onClick={() => onSelectPresetDataset('stress_ood_2026')}
            >
              <span>OOD Flash Crash & Stagflation</span>
              <span className="mono" style={{ fontSize: 11 }}>756d</span>
            </button>

            <div style={{ display: 'flex', gap: 6 }}>
              <button
                type="button"
                className="btn"
                style={{ flex: 1, justifyContent: 'center', fontSize: 12 }}
                onClick={() => fileRef.current?.click()}
              >
                <Upload size={14} /> Upload Public CSV
              </button>
              <button
                type="button"
                className="btn"
                title="Download sample CSV template"
                style={{ padding: '7px 10px' }}
                onClick={downloadSampleCsv}
              >
                <Download size={14} />
              </button>
              <input
                ref={fileRef}
                type="file"
                accept=".csv,text/csv"
                style={{ display: 'none' }}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleCsvUpload(f);
                  e.target.value = '';
                }}
              />
            </div>
            {csvError && (
              <div className="callout rose" style={{ padding: '8px 10px', fontSize: 12 }}>
                {csvError}
              </div>
            )}
          </div>

          <hr style={{ border: 'none', borderTop: '1px solid var(--border)', margin: '6px 0' }} />

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <h3 className="card-title" style={{ fontSize: 14 }}>
              <Sliders size={15} color="var(--brand)" /> Live Parameters
            </h3>
            <button
              type="button"
              className="btn"
              style={{ padding: '4px 9px', fontSize: 11.5 }}
              onClick={() => setConfig(DEFAULT_BACKTEST_CONFIG)}
            >
              <RotateCcw size={12} /> Reset
            </button>
          </div>

          <div>
            <div className="control-group">
              <div className="control-label">
                <span>Target Volatility</span>
                <span className="mono">{(config.targetVolatility * 100).toFixed(1)}%</span>
              </div>
              <input
                type="range"
                min={5}
                max={16}
                step={0.5}
                value={config.targetVolatility * 100}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, targetVolatility: Number(e.target.value) / 100 }))
                }
              />
            </div>

            <div className="control-group">
              <div className="control-label">
                <span>Explicit Commission</span>
                <span className="mono">{config.commissionBps} bps</span>
              </div>
              <input
                type="range"
                min={0}
                max={50}
                step={5}
                value={config.commissionBps}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, commissionBps: Number(e.target.value) }))
                }
              />
            </div>

            <div className="control-group">
              <div className="control-label">
                <span>Slippage Impact Multiplier</span>
                <span className="mono">{config.slippageScale.toFixed(1)}x</span>
              </div>
              <input
                type="range"
                min={0}
                max={2.5}
                step={0.5}
                value={config.slippageScale}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, slippageScale: Number(e.target.value) }))
                }
              />
            </div>

            <div className="control-group">
              <div className="control-label">
                <span>Rebalance Cadence</span>
                <span className="mono">
                  {config.rebalanceEveryDays === 5
                    ? 'Weekly (5d)'
                    : config.rebalanceEveryDays === 21
                      ? 'Monthly (21d)'
                      : 'Quarterly (63d)'}
                </span>
              </div>
              <div className="seg-group" style={{ width: '100%' }}>
                {[5, 21, 63].map((d) => (
                  <button
                    key={d}
                    type="button"
                    className={`seg-btn ${config.rebalanceEveryDays === d ? 'active' : ''}`}
                    style={{ flex: 1, justifyContent: 'center' }}
                    onClick={() => setConfig((c) => ({ ...c, rebalanceEveryDays: d }))}
                  >
                    {d === 5 ? '5d' : d === 21 ? '21d' : '63d'}
                  </button>
                ))}
              </div>
            </div>

            <div className="control-group" style={{ marginBottom: 4 }}>
              <div className="control-label">
                <span>Causal Trend Tilt</span>
                <span className="mono">{config.momentumTiltStrength.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={0.8}
                step={0.05}
                value={config.momentumTiltStrength}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, momentumTiltStrength: Number(e.target.value) }))
                }
              />
            </div>
          </div>

          <hr style={{ border: 'none', borderTop: '1px solid var(--border)', margin: '4px 0' }} />

          <div>
            <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--ink-muted)', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Live Architecture Toggles
            </div>
            {[
              {
                key: 'useRegimeConditioning' as const,
                label: 'Causal HMM Regime Mixture',
              },
              {
                key: 'useLedoitWolf' as const,
                label: 'Ledoit-Wolf Shrinkage',
              },
              {
                key: 'useUncertaintyDamping' as const,
                label: 'Shannon Entropy Damping',
              },
              {
                key: 'useTurnoverPenalty' as const,
                label: 'L1 Friction Turnover Band',
              },
            ].map((item) => (
              <div className="toggle-row" key={item.key}>
                <span>{item.label}</span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={config[item.key]}
                  className={`switch ${config[item.key] ? 'on' : ''}`}
                  onClick={() => setConfig((c) => ({ ...c, [item.key]: !c[item.key] }))}
                />
              </div>
            ))}
          </div>
        </aside>

        {/* Right Charts Column */}
        <div className="stack-md">
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">
                  Walk-Forward Cumulative Growth ($10,000 Hypothetical, Net of Costs)
                </h2>
                <p className="card-sub">
                  Shaded vertical zones mark causal HMM detected Stress/Crisis (rose) and Inflation/Rate-Shock (amber) periods. Hover to inspect daily values.
                </p>
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className={`btn ${useLogScale ? 'btn-primary' : ''}`}
                  style={{ padding: '5px 10px', fontSize: 12 }}
                  onClick={() => setUseLogScale((v) => !v)}
                >
                  {useLogScale ? 'Log Scale' : 'Linear'}
                </button>
                <button
                  type="button"
                  className={`btn ${showGross ? 'btn-primary' : ''}`}
                  style={{ padding: '5px 10px', fontSize: 12 }}
                  onClick={() => setShowGross((v) => !v)}
                >
                  Gross vs Net
                </button>
                <button
                  type="button"
                  className={`btn ${showLeaky ? 'btn-primary' : ''}`}
                  style={{
                    padding: '5px 10px',
                    fontSize: 12,
                    borderColor: showLeaky ? 'var(--rose)' : undefined,
                    background: showLeaky ? 'var(--rose)' : undefined,
                    color: showLeaky ? '#fff' : undefined,
                  }}
                  onClick={() => setShowLeaky((v) => !v)}
                >
                  <AlertTriangle size={13} /> {showLeaky ? 'Hide' : 'Show'} Look-Ahead Trap
                </button>
              </div>
            </div>

            <div className="legend-row" style={{ marginBottom: 10 }}>
              {[
                { key: 'verifolio', label: 'VeriFolio AI (Causal)' },
                { key: 'classic_60_40', label: 'Classic 60/40' },
                { key: 'equal_weight', label: 'Equal-Weight 1/N' },
                { key: 'static_markowitz', label: 'Static Markowitz' },
                { key: 'buy_hold_spy', label: `Buy & Hold (${report.assets[0]?.symbol})` },
              ].map((s) => {
                const on = visibleKeys.includes(s.key);
                return (
                  <button
                    key={s.key}
                    type="button"
                    onClick={() => toggleStrategy(s.key)}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 6,
                      padding: '3px 9px',
                      borderRadius: 999,
                      border: '1px solid var(--border)',
                      background: on ? 'var(--bg-subtle)' : 'transparent',
                      opacity: on ? 1 : 0.45,
                      color: 'var(--ink)',
                      fontSize: 12,
                      fontWeight: s.key === 'verifolio' ? 700 : 500,
                      cursor: 'pointer',
                    }}
                  >
                    <span className="legend-dot" style={{ background: STRATEGY_COLORS[s.key] }} />
                    {s.label}
                  </button>
                );
              })}
              {showLeaky && (
                <span className="badge badge-rose">
                  Dashed Red = Leaky Oracle (+{report.leakageAudit.phantomSharpeInflation.toFixed(2)} fake Sharpe)
                </span>
              )}
            </div>

            <EquityCurveChart
              dates={report.oosDates}
              strategies={report.strategies}
              regimeTimeline={report.regimeTimeline}
              visibleKeys={activeChartKeys}
              useLogScale={useLogScale}
              showGrossVerifolio={showGross}
            />
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Underwater Drawdown Profile (Peak-to-Trough Losses)</h2>
                <p className="card-sub">
                  Comparing peak-to-trough pain across VeriFolio AI, Classic 60/40, and 100% {report.assets[0]?.symbol}.
                </p>
              </div>
              <div className="legend-row">
                <span className="legend-item">
                  <span className="legend-dot" style={{ background: STRATEGY_COLORS.verifolio }} />
                  VeriFolio (-{(vf.maxDrawdownNet * 100).toFixed(1)}%)
                </span>
                <span className="legend-item">
                  <span className="legend-dot" style={{ background: STRATEGY_COLORS.classic_60_40 }} />
                  60/40 (-{(b60.maxDrawdownNet * 100).toFixed(1)}%)
                </span>
                <span className="legend-item">
                  <span className="legend-dot" style={{ background: STRATEGY_COLORS.buy_hold_spy }} />
                  {report.assets[0]?.symbol} (-{(spy.maxDrawdownNet * 100).toFixed(1)}%)
                </span>
              </div>
            </div>
            <DrawdownChart dates={report.oosDates} strategies={report.strategies} />
          </div>

          <div className="callout emerald" style={{ display: 'flex', gap: 12, alignItems: 'flex-start' }}>
            <ShieldCheck size={20} color="var(--brand)" style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong style={{ color: 'var(--ink)' }}>
                {audienceMode === 'plain' ? 'What this experiment honestly shows' : 'Causal Methodology Summary'}
              </strong>
              <p style={{ margin: '4px 0 0', lineHeight: 1.55 }}>
                {audienceMode === 'plain'
                  ? `VeriFolio watches market stress and stock-bond correlation using only past prices, automatically reducing risk when markets break down. On this ${report.oosTradingDays}-day test after trading fees, it achieved a higher risk-adjusted score (Sharpe ${vf.sharpeNet.toFixed(2)} vs ${b60.sharpeNet.toFixed(2)} for 60/40) and cut worst-case drawdown by ${ddReductionVsSpy.toFixed(0)}% compared to holding stocks alone. The honest trade-off: during calm, fast bull rallies it deliberately trails 100% equities because of its risk budget.`
                  : `At every rebalance t, VeriFolio refits a 3-state Diagonal Gaussian HMM strictly on expanding history F(t-1), forms a posterior mixture covariance via the Law of Total Covariance with analytical Ledoit-Wolf shrinkage, solves Equal Risk Contribution (ERC), damps tilts by normalized Shannon entropy (1 - 0.72 H_norm), applies long-only volatility targeting, and enforces an L1 friction deadband calibrated to ${config.commissionBps} bps commission + asset-tier spreads + sqrt-turnover market impact.`}
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
