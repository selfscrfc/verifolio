import React, { useMemo, useState } from 'react';
import { Activity, Eye, Gauge } from 'lucide-react';
import type { BacktestReport } from '../types/finance';
import {
  AllocationHistoryChart,
  RegimeProbabilityChart,
  StockBondCorrChart,
} from './Charts';

interface RegimeTabProps {
  report: BacktestReport;
  audienceMode: 'plain' | 'quant';
}

export const RegimeTab: React.FC<RegimeTabProps> = ({ report, audienceMode }) => {
  // Default inspector to a dramatic Inflation Shock or Stress rebalance date if present
  const defaultIdx = useMemo(() => {
    const stressIdx = report.decisions.findIndex(
      (d) => d.regimeProbs[1] + d.regimeProbs[2] > 0.65 && d.dayIndex > report.warmupDays + 400,
    );
    return stressIdx >= 0 ? stressIdx : Math.floor(report.decisions.length / 2);
  }, [report]);

  const [selectedDecisionIdx, setSelectedDecisionIdx] = useState(defaultIdx);
  const clampedIdx = Math.max(0, Math.min(report.decisions.length - 1, selectedDecisionIdx));
  const decision = report.decisions[clampedIdx];
  const audit = report.regimeDetectionAudit;

  const selectNearestDecision = (dayIndex: number) => {
    let best = 0;
    let bestDist = Infinity;
    report.decisions.forEach((d, idx) => {
      const dist = Math.abs(d.dayIndex - dayIndex);
      if (dist < bestDist) {
        bestDist = dist;
        best = idx;
      }
    });
    setSelectedDecisionIdx(best);
  };

  return (
    <div className="stack-md">
      {/* Scientific Regime Detection Audit Strip */}
      <div className="grid-4">
        <div className="kpi-card">
          <div className="kpi-label">Stress / Crisis Recall</div>
          <div className="kpi-value pos">{(audit.crisisRecall * 100).toFixed(1)}%</div>
          <div className="kpi-meta">Share of true Stress & Inflation days flagged causally (p &ge; 50%)</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Stress Precision</div>
          <div className="kpi-value">{(audit.stressPrecision * 100).toFixed(1)}%</div>
          <div className="kpi-meta">Share of flagged alerts occurring during genuine macro stress</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Brier Calibration Score</div>
          <div className="kpi-value mono">{audit.brierScoreStress.toFixed(3)}</div>
          <div className="kpi-meta">Lower is better (0.00 = perfect calibration, 0.25 = coin flip)</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Mean Detection Lag</div>
          <div className="kpi-value warn">{audit.meanDetectionLagDays.toFixed(1)}d</div>
          <div className="kpi-meta">Honest causal lag: rolling filters cannot foresee day-1 shocks</div>
        </div>
      </div>

      {/* Causal Regime Posterior Timeline */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <Activity size={16} color="var(--brand)" /> Causal HMM Posterior Regime Probabilities
            </h2>
            <p className="card-sub">
              Click anywhere on the timeline to inspect VeriFolio&apos;s exact causal reasoning and asset weights on that rebalance date.
            </p>
          </div>
          <div className="legend-row">
            <span className="legend-item">
              <span className="legend-dot" style={{ background: 'rgba(16, 185, 129, 0.75)' }} /> Calm Expansion
            </span>
            <span className="legend-item">
              <span className="legend-dot" style={{ background: 'rgba(245, 158, 11, 0.8)' }} /> Inflation / Dispersion
            </span>
            <span className="legend-item">
              <span className="legend-dot" style={{ background: 'rgba(220, 38, 38, 0.8)' }} /> Stress / Crisis
            </span>
          </div>
        </div>
        <RegimeProbabilityChart
          timeline={report.regimeTimeline}
          selectedDayIndex={decision?.dayIndex}
          onSelectDate={selectNearestDecision}
        />
      </div>

      <div className="grid-2">
        {/* Stock-Bond Correlation Monitor */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Rolling 63-Day Stock–Bond Correlation</h2>
              <p className="card-sub">
                {audienceMode === 'plain'
                  ? 'When this line crosses above 0, bonds stop protecting your stocks during selloffs.'
                  : 'Causal 63d Pearson correlation rho_SB(t) entering HMM feature f_4 and duration-trimming logic.'}
              </p>
            </div>
          </div>
          <StockBondCorrChart timeline={report.regimeTimeline} />
        </div>

        {/* Interactive Decision Inspector */}
        {decision && (
          <div className="card stack-sm">
            <div className="card-header" style={{ marginBottom: 4 }}>
              <div>
                <h2 className="card-title">
                  <Eye size={16} color="var(--brand)" /> Rebalance Decision Inspector
                </h2>
                <p className="card-sub">
                  Date: <strong className="mono">{decision.date}</strong> · Rebalance #{clampedIdx + 1} of {report.decisions.length}
                </p>
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  type="button"
                  className="btn"
                  style={{ padding: '4px 10px', fontSize: 12 }}
                  disabled={clampedIdx <= 0}
                  onClick={() => setSelectedDecisionIdx((i) => Math.max(0, i - 1))}
                >
                  Prev
                </button>
                <button
                  type="button"
                  className="btn"
                  style={{ padding: '4px 10px', fontSize: 12 }}
                  disabled={clampedIdx >= report.decisions.length - 1}
                  onClick={() => setSelectedDecisionIdx((i) => Math.min(report.decisions.length - 1, i + 1))}
                >
                  Next
                </button>
              </div>
            </div>

            <div className="callout" style={{ padding: '10px 13px' }}>
              {audienceMode === 'plain' ? decision.explanationPlain : decision.explanationQuant}
            </div>

            {/* Posterior + Uncertainty Gauge */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 8 }}>
              <div style={{ background: 'var(--bg-subtle)', borderRadius: 8, padding: '8px 10px' }}>
                <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>Entropy Uncertainty</div>
                <div className="mono" style={{ fontWeight: 700, fontSize: 15, display: 'flex', alignItems: 'center', gap: 5 }}>
                  <Gauge size={14} color="var(--amber)" /> {(decision.entropyNormalized * 100).toFixed(0)}%
                </div>
              </div>
              <div style={{ background: 'var(--bg-subtle)', borderRadius: 8, padding: '8px 10px' }}>
                <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>Ledoit-Wolf Shrinkage</div>
                <div className="mono" style={{ fontWeight: 700, fontSize: 15 }}>
                  &alpha; = {decision.shrinkageAlpha.toFixed(2)}
                </div>
              </div>
              <div style={{ background: 'var(--bg-subtle)', borderRadius: 8, padding: '8px 10px' }}>
                <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>Trade Cost Paid</div>
                <div className="mono" style={{ fontWeight: 700, fontSize: 15 }}>
                  {decision.transactionCostBps.toFixed(1)} bps
                </div>
              </div>
            </div>

            {/* Weight bars for selected date */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {report.assets.map((asset, i) => {
                const w = decision.weights[i] ?? 0;
                return (
                  <div key={asset.symbol} style={{ display: 'grid', gridTemplateColumns: '56px 1fr 48px', alignItems: 'center', gap: 8, fontSize: 12 }}>
                    <span className="mono" style={{ fontWeight: 700 }}>{asset.symbol}</span>
                    <div style={{ height: 8, background: 'var(--bg-subtle)', borderRadius: 999, overflow: 'hidden' }}>
                      <div
                        style={{
                          width: `${Math.min(100, w * 100)}%`,
                          height: '100%',
                          background: asset.color,
                          borderRadius: 999,
                        }}
                      />
                    </div>
                    <span className="mono" style={{ textAlign: 'right', color: 'var(--ink-secondary)' }}>
                      {(w * 100).toFixed(1)}%
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Full Allocation History Stacked Bars */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Dynamic Asset Allocation Across Rebalances</h2>
            <p className="card-sub">
              Click any rebalance bar to jump the Decision Inspector above to that date. Observe defensive rotation into SHY (T-Bills) and GLD during macro shocks.
            </p>
          </div>
          <div className="legend-row">
            {report.assets.map((a) => (
              <span key={a.symbol} className="legend-item">
                <span className="legend-dot" style={{ background: a.color }} />
                <span className="mono">{a.symbol}</span>
              </span>
            ))}
          </div>
        </div>
        <AllocationHistoryChart
          decisions={report.decisions}
          assets={report.assets}
          selectedIdx={clampedIdx}
          onSelectIdx={setSelectedDecisionIdx}
        />
      </div>
    </div>
  );
};
