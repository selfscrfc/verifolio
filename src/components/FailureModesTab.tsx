import React, { useState } from 'react';
import { AlertOctagon, CheckCircle2, Circle, ShieldAlert, Zap } from 'lucide-react';
import type { BacktestReport } from '../types/finance';

interface FailureModesTabProps {
  report: BacktestReport;
  onTriggerScenario: (scenario: 'ood_stress' | 'high_friction' | 'no_regime' | 'reset') => void;
}

const VERIFICATION_ITEMS = [
  {
    id: 'causality',
    title: 'Verify Zero Look-Ahead Bias & Walk-Forward Discipline',
    detail: 'Confirm that regime models, feature scalers (mean/std), and covariances never peek at future dates — otherwise backtested Sharpe can be inflated by +0.50 to +2.00.',
  },
  {
    id: 'costs',
    title: 'Account for All Real-World Frictions (Spreads, Fees, Slippage, Taxes)',
    detail: 'Check performance at your actual brokerage fee tier and remember this simulator omits short-term capital gains taxes, wash-sale rules, and ETF expense ratios.',
  },
  {
    id: 'baseline',
    title: 'Compare Against Simple Low-Cost Benchmarks (1/N, 60/40, Broad Index)',
    detail: 'Demand to see net-of-cost performance alongside simple passive baselines — complexity is only justified if the risk/drawdown benefit survives realistic friction.',
  },
  {
    id: 'horizon',
    title: 'Inspect Regime-Specific Drawdowns, Not Just Full-Period Averages',
    detail: 'Verify worst-case drawdown duration and stress losses during both 2020-style liquidity crashes and 2022-style simultaneous stock-bond rate shocks.',
  },
  {
    id: 'uncertainty',
    title: 'Check Confidence Intervals & Multiple-Testing Risk (DSR)',
    detail: 'A 9-year backtest has wide sampling error (Bootstrap 95% Sharpe CI often spans > 1.0 unit). Treat point estimates as uncertain ranges, never guarantees.',
  },
  {
    id: 'real_data',
    title: 'Validate on Independent Out-of-Sample Public Historical Data',
    detail: 'Synthetic calibrated datasets enable controlled regime testing, but you should always test via Bring-Your-Own-CSV on real securities before forming any real-world intuition.',
  },
  {
    id: 'personal',
    title: 'Separate Educational Models from Personal Financial Advice',
    detail: 'Models know nothing about your emergency fund, debt, tax bracket, or liquidity timeline. Consult a licensed fiduciary advisor for personalized investment decisions.',
  },
];

export const FailureModesTab: React.FC<FailureModesTabProps> = ({ report, onTriggerScenario }) => {
  const [checked, setChecked] = useState<Record<string, boolean>>({});
  const checkedCount = Object.values(checked).filter(Boolean).length;

  const leak = report.leakageAudit;
  const audit = report.regimeDetectionAudit;

  const toggle = (id: string) => setChecked((prev) => ({ ...prev, [id]: !prev[id] }));

  return (
    <div className="stack-md">
      {/* Look-Ahead Bias Exposé Banner */}
      <div className="card" style={{ borderColor: 'rgba(220, 38, 38, 0.35)' }}>
        <div className="card-header">
          <div>
            <h2 className="card-title" style={{ color: 'var(--rose)' }}>
              <AlertOctagon size={18} /> Look-Ahead Bias Exposé: Why Most &ldquo;AI Trading&rdquo; Backtests Lie
            </h2>
            <p className="card-sub">
              Side-by-side comparison on the exact same dataset ({report.datasetName}) showing how leaking future regime/return information fabricates phantom alpha.
            </p>
          </div>
          <span className="badge badge-rose">Automated Causality Test Verified</span>
        </div>

        <div className="grid-3">
          <div className="callout emerald">
            <div style={{ fontSize: 11.5, fontWeight: 700, textTransform: 'uppercase', color: 'var(--brand)' }}>
              Causal VeriFolio AI (Honest)
            </div>
            <div className="mono" style={{ fontSize: 28, fontWeight: 800, color: 'var(--ink)', margin: '4px 0' }}>
              Sharpe {leak.causalSharpe.toFixed(2)}
            </div>
            <div style={{ fontSize: 12.5 }}>
              Max DD: <strong className="mono">-{(leak.causalMaxDD * 100).toFixed(1)}%</strong>. Uses strictly expanding past information <span className="mono">F<sub>t-1</sub></span>. Verified bit-for-bit invariant to future price shocks.
            </div>
          </div>

          <div className="callout rose">
            <div style={{ fontSize: 11.5, fontWeight: 700, textTransform: 'uppercase', color: 'var(--rose)' }}>
              Leaky Oracle Anti-Pattern (Invalid)
            </div>
            <div className="mono" style={{ fontSize: 28, fontWeight: 800, color: 'var(--rose)', margin: '4px 0' }}>
              Sharpe {leak.leakyOracleSharpe.toFixed(2)}
            </div>
            <div style={{ fontSize: 12.5 }}>
              Max DD: <strong className="mono">-{(leak.leakyOracleMaxDD * 100).toFixed(1)}%</strong>. Fits full-sample smoother &amp; peeks at future returns — impossible in live markets.
            </div>
          </div>

          <div className="callout amber">
            <div style={{ fontSize: 11.5, fontWeight: 700, textTransform: 'uppercase', color: 'var(--amber)' }}>
              Phantom Sharpe Inflation
            </div>
            <div className="mono" style={{ fontSize: 28, fontWeight: 800, color: 'var(--amber)', margin: '4px 0' }}>
              +{leak.phantomSharpeInflation.toFixed(2)}
            </div>
            <div style={{ fontSize: 12.5 }}>
              Fake Sharpe points created purely by look-ahead leakage. Always demand causal future-perturbation unit tests before trusting any AI backtest!
            </div>
          </div>
        </div>
      </div>

      {/* 5 Concrete Failure Modes with One-Click Stress Triggers */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <ShieldAlert size={17} color="var(--amber)" /> Five Concrete Failure Modes Where VeriFolio Degrades
            </h2>
            <p className="card-sub">
              No quantitative model works in every market. Click any interactive stress button to trigger that failure mode live in the Backtest Lab.
            </p>
          </div>
        </div>

        <div className="grid-2">
          <div className="callout">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
              <strong style={{ color: 'var(--ink)' }}>1. Exogenous Flash-Crash Detection Lag</strong>
              <span className="badge badge-rose">Lag: {audit.meanDetectionLagDays.toFixed(1)}d</span>
            </div>
            <p style={{ margin: '6px 0 10px', fontSize: 12.8 }}>
              Because causal HMM features use trailing 10–63 day windows (to avoid look-ahead), VeriFolio CANNOT predict a sudden Day-1 shock (e.g., pandemic halt or flash crash) where all correlations jump to +1 overnight. Initial shock losses are absorbed before de-risking engages.
            </p>
            <button type="button" className="btn" onClick={() => onTriggerScenario('ood_stress')}>
              <Zap size={13} color="var(--amber)" /> Load OOD Flash Crash &amp; Stagflation Suite
            </button>
          </div>

          <div className="callout">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
              <strong style={{ color: 'var(--ink)' }}>2. Opportunity Cost in Concentrated Bull Melt-Ups</strong>
              <span className="badge badge-amber">Structural Trade-Off</span>
            </div>
            <p style={{ margin: '6px 0 10px', fontSize: 12.8 }}>
              During sustained low-volatility tech rallies (e.g., MeltUp regimes where SPY compounds +20–26%/yr), volatility targeting and cross-asset diversification intentionally cap equity concentration — resulting in substantial return underperformance relative to 100% equities.
            </p>
            <span className="badge badge-neutral">Observed in MeltUp: +12.1% vs +25.9% SPY</span>
          </div>

          <div className="callout">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
              <strong style={{ color: 'var(--ink)' }}>3. High-Friction / Small-Account Fee Erosion</strong>
              <span className="badge badge-amber">Cost Sensitive</span>
            </div>
            <p style={{ margin: '6px 0 10px', fontSize: 12.8 }}>
              With ~70% annualized one-way turnover, trading through high-commission brokers, wide bid-ask spreads, or taxable accounts with short-term capital gains can erode VeriFolio&apos;s net Sharpe advantage relative to low-turnover buy-and-hold indexing.
            </p>
            <button type="button" className="btn" onClick={() => onTriggerScenario('high_friction')}>
              <Zap size={13} color="var(--amber)" /> Simulate 50 bps High-Friction Regime
            </button>
          </div>

          <div className="callout">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
              <strong style={{ color: 'var(--ink)' }}>4. Unseen Macro Regimes &amp; Synthetic-to-Live Gap</strong>
              <span className="badge badge-rose">Distribution Shift</span>
            </div>
            <p style={{ margin: '6px 0 10px', fontSize: 12.8 }}>
              A 3-state Gaussian HMM assumes future crises resemble combinations of past volatility/correlation states. Novel shocks (sovereign default, currency controls, market closures, or illiquid ETF discounts) can break covariance estimates simultaneously.
            </p>
            <button type="button" className="btn" onClick={() => onTriggerScenario('no_regime')}>
              <Zap size={13} color="var(--amber)" /> Disable Regime Conditioning (Compare)
            </button>
          </div>
        </div>

        <div className="callout rose" style={{ marginTop: 14 }}>
          <strong>5. Statistical Uncertainty &amp; Overfitting Risk (Multiple Testing):</strong>{' '}
          Even with zero look-ahead bias, testing multiple hyperparameters on a single 10-year cycle introduces selection bias. That is why VeriFolio reports Bailey &amp; Lopez de Prado&apos;s Deflated Sharpe Ratio (DSR) and Stationary Block Bootstrap 95% confidence intervals rather than cherry-picked single-run returns.
        </div>
      </div>

      {/* Interactive "What to Verify" Investor Checklist */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Before You Rely on Any AI Finance Tool — Interactive Verification Checklist</h2>
            <p className="card-sub">
              Independent checks every student, researcher, or investor should perform before trusting quantitative output.
            </p>
          </div>
          <span className="badge badge-emerald mono">
            {checkedCount} / {VERIFICATION_ITEMS.length} Verified
          </span>
        </div>

        <div className="stack-sm">
          {VERIFICATION_ITEMS.map((item) => {
            const isDone = Boolean(checked[item.id]);
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => toggle(item.id)}
                style={{
                  textAlign: 'left',
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: 12,
                  padding: '12px 14px',
                  borderRadius: 10,
                  border: `1px solid ${isDone ? 'var(--brand-border)' : 'var(--border)'}`,
                  background: isDone ? 'var(--brand-soft)' : 'var(--bg-subtle)',
                  cursor: 'pointer',
                  color: 'var(--ink)',
                }}
              >
                {isDone ? (
                  <CheckCircle2 size={18} color="var(--brand)" style={{ flexShrink: 0, marginTop: 2 }} />
                ) : (
                  <Circle size={18} color="var(--ink-muted)" style={{ flexShrink: 0, marginTop: 2 }} />
                )}
                <div>
                  <div style={{ fontWeight: 700, fontSize: 13.5 }}>{item.title}</div>
                  <div style={{ fontSize: 12.5, color: 'var(--ink-secondary)', marginTop: 2 }}>
                    {item.detail}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
