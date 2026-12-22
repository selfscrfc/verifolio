import { describe, expect, it } from 'vitest';
import { BUNDLED_DATASETS } from '../../data/bundledDatasets';
import {
  DEFAULT_BACKTEST_CONFIG,
  evaluateHypotheticalPortfolio,
  runAblationStudy,
  runCostSensitivitySweep,
  runFullBacktest,
} from '../backtest';
import { parseCustomPricesCsv } from '../csvParser';
import { ledoitWolfShrinkage, projectBoundedSimplex } from '../matrix';
import { computeDeflatedSharpeProb, stationaryBlockBootstrapCI, annualizedSharpe } from '../metrics';

describe('VeriFolio Quantitative Engine & Causality Proofs', () => {
  it('STRICT ZERO LOOK-AHEAD BIAS PROOF: mutating future prices never changes past causal weights or regime posteriors', () => {
    const base = BUNDLED_DATASETS.primary10y;
    const cutDay = 900; // Price row index (return index 899; OOS index 900 - 252 = 648)

    // Adversarially shock ALL prices strictly after cutDay (+400% spike then -95% crash)
    const mutatedPrices = base.prices.map((row, idx) => {
      if (idx <= cutDay) return [...row];
      const shock = idx % 2 === 0 ? 5.0 : 0.08;
      return row.map((p) => Number((p * shock).toFixed(4)));
    });

    const mutatedDataset = { ...base, prices: mutatedPrices };

    const cfg = { ...DEFAULT_BACKTEST_CONFIG, bootstrapSamples: 30 };
    const cleanRep = runFullBacktest(base, cfg);
    const mutatedRep = runFullBacktest(mutatedDataset, cfg);

    // Every OOS day t whose decision is made strictly from returns[0..t-1] (prices[0..t])
    // must have BIT-FOR-BIT IDENTICAL weights and regime posteriors for t < cutDay!
    const checkOosCount = cutDay - cfg.warmupDays;
    expect(checkOosCount).toBeGreaterThan(500);

    for (let i = 0; i < checkOosCount; i++) {
      const wClean = cleanRep.strategies.verifolio.weightsHistory[i];
      const wMut = mutatedRep.strategies.verifolio.weightsHistory[i];
      for (let a = 0; a < wClean.length; a++) {
        expect(wMut[a]).toBeCloseTo(wClean[a], 12);
      }

      const pClean = cleanRep.regimeTimeline[i].probs;
      const pMut = mutatedRep.regimeTimeline[i].probs;
      for (let k = 0; k < 3; k++) {
        expect(pMut[k]).toBeCloseTo(pClean[k], 12);
      }
    }

    // Sanity check: confirm our test CATCHES real leakage on the Leaky Oracle anti-pattern!
    let leakyDiffSum = 0;
    for (let i = 0; i < checkOosCount; i++) {
      const lw1 = cleanRep.strategies.leaky_oracle.weightsHistory[i];
      const lw2 = mutatedRep.strategies.leaky_oracle.weightsHistory[i];
      for (let a = 0; a < lw1.length; a++) leakyDiffSum += Math.abs(lw1[a] - lw2[a]);
    }
    expect(leakyDiffSum).toBeGreaterThan(1.0);
  });

  it('maintains long-only simplex invariants (weights >= 0, sum == 1) on every OOS day across all strategies', () => {
    const rep = runFullBacktest(BUNDLED_DATASETS.primary10y, {
      ...DEFAULT_BACKTEST_CONFIG,
      bootstrapSamples: 40,
    });

    for (const strat of Object.values(rep.strategies)) {
      expect(strat.equityNet.length).toBe(rep.oosTradingDays + 1);
      for (const w of strat.weightsHistory) {
        const sum = w.reduce((a, b) => a + b, 0);
        expect(sum).toBeCloseTo(1.0, 6);
        for (const wi of w) {
          expect(wi).toBeGreaterThanOrEqual(-1e-9);
          expect(wi).toBeLessThanOrEqual(1.0 + 1e-9);
        }
      }
    }
  });

  it('enforces transaction cost monotonicity: higher commission bps reduces net CAGR and increases cost drag', () => {
    const lowCost = runFullBacktest(BUNDLED_DATASETS.primary10y, {
      ...DEFAULT_BACKTEST_CONFIG,
      commissionBps: 0,
      bootstrapSamples: 30,
    });
    const highCost = runFullBacktest(BUNDLED_DATASETS.primary10y, {
      ...DEFAULT_BACKTEST_CONFIG,
      commissionBps: 40,
      bootstrapSamples: 30,
    });

    expect(lowCost.strategies.verifolio.metrics.cagrNet).toBeGreaterThan(
      highCost.strategies.verifolio.metrics.cagrNet,
    );
    expect(highCost.strategies.verifolio.metrics.totalCostDragBpsPerYear).toBeGreaterThan(
      lowCost.strategies.verifolio.metrics.totalCostDragBpsPerYear,
    );
    expect(lowCost.strategies.verifolio.metrics.cagrGross).toBeGreaterThanOrEqual(
      lowCost.strategies.verifolio.metrics.cagrNet,
    );
  });

  it('produces valid Ledoit-Wolf shrinkage and bounded simplex projections', () => {
    const sample = [
      [0.01, -0.005, 0.002],
      [-0.012, 0.008, 0.001],
      [0.005, -0.002, -0.003],
      [0.018, -0.011, 0.004],
      [-0.007, 0.004, 0.002],
    ];
    const lw = ledoitWolfShrinkage(sample);
    expect(lw.alpha).toBeGreaterThanOrEqual(0.05);
    expect(lw.alpha).toBeLessThanOrEqual(0.92);
    expect(lw.cov.length).toBe(3);
    for (let i = 0; i < 3; i++) {
      expect(lw.cov[i][i]).toBeGreaterThan(0);
      for (let j = 0; j < 3; j++) {
        expect(lw.cov[i][j]).toBeCloseTo(lw.cov[j][i], 12);
      }
    }

    const proj = projectBoundedSimplex([0.8, 0.1, 0.05, 0.05], 0.45);
    expect(proj.reduce((a, b) => a + b, 0)).toBeCloseTo(1.0, 9);
    for (const v of proj) expect(v).toBeLessThanOrEqual(0.45 + 1e-6);
  });

  it('computes calibrated Deflated Sharpe Ratio, Bootstrap CIs, Ablations, Cost Sweep, and OOD stress report', () => {
    const rep = runFullBacktest(BUNDLED_DATASETS.primary10y, DEFAULT_BACKTEST_CONFIG);
    const vf = rep.strategies.verifolio.metrics;
    const b60 = rep.strategies.classic_60_40.metrics;

    // Realistic, honest risk protection: VeriFolio cuts max drawdown vs SPY and 60/40
    expect(vf.maxDrawdownNet).toBeLessThan(rep.strategies.buy_hold_spy.metrics.maxDrawdownNet);
    expect(vf.maxDrawdownNet).toBeLessThan(b60.maxDrawdownNet);
    expect(vf.deflatedSharpeProb).toBeGreaterThan(0);
    expect(vf.deflatedSharpeProb).toBeLessThanOrEqual(1);
    expect(vf.sharpeCI.lower95).toBeLessThanOrEqual(vf.sharpeCI.point);
    expect(vf.sharpeCI.upper95).toBeGreaterThanOrEqual(vf.sharpeCI.point);

    // Leakage audit confirms look-ahead trap inflates Sharpe artificially
    expect(rep.leakageAudit.phantomSharpeInflation).toBeGreaterThan(0.2);

    // Ablation study & Cost sensitivity sweep
    const ablations = runAblationStudy(BUNDLED_DATASETS.primary10y, DEFAULT_BACKTEST_CONFIG);
    expect(ablations.length).toBe(6);

    const costCurve = runCostSensitivitySweep(BUNDLED_DATASETS.primary10y, DEFAULT_BACKTEST_CONFIG);
    expect(costCurve.length).toBe(5);
    expect(costCurve[0].verifolioCagr).toBeGreaterThan(costCurve[4].verifolioCagr);

    // OOD stress suite runs cleanly
    const stressRep = runFullBacktest(BUNDLED_DATASETS.stressOod, {
      ...DEFAULT_BACKTEST_CONFIG,
      bootstrapSamples: 50,
    });
    expect(stressRep.oosTradingDays).toBeGreaterThan(400);

    // Deflated Sharpe monotonicity in number of trials
    const dsr1 = computeDeflatedSharpeProb(rep.strategies.verifolio.dailyReturnsNet, undefined, 1);
    const dsr50 = computeDeflatedSharpeProb(rep.strategies.verifolio.dailyReturnsNet, undefined, 50);
    expect(dsr1).toBeGreaterThanOrEqual(dsr50);

    // Deterministic bootstrap repeatability
    const ci1 = stationaryBlockBootstrapCI(
      rep.strategies.verifolio.dailyReturnsNet,
      undefined,
      annualizedSharpe,
      100,
      42,
    );
    const ci2 = stationaryBlockBootstrapCI(
      rep.strategies.verifolio.dailyReturnsNet,
      undefined,
      annualizedSharpe,
      100,
      42,
    );
    expect(ci1.lower95).toBe(ci2.lower95);
    expect(ci1.upper95).toBe(ci2.upper95);
  });

  it('parses custom public CSVs cleanly and runs portfolio diagnostic without PII', () => {
    const header = 'Date,SPY,TLT,GLD,SHY';
    const rows = [header];
    for (let i = 0; i < 400; i++) {
      const d = `2024-${String(Math.floor(i / 28) + 1).padStart(2, '0')}-${String((i % 28) + 1).padStart(2, '0')}`;
      const spy = (100 * Math.pow(1.0003, i) * (1 + 0.02 * Math.sin(i / 7))).toFixed(4);
      const tlt = (100 * Math.pow(1.0001, i) * (1 - 0.015 * Math.sin(i / 9))).toFixed(4);
      const gld = (100 * Math.pow(1.0002, i) * (1 + 0.01 * Math.cos(i / 11))).toFixed(4);
      const shy = (100 * Math.pow(1.00012, i)).toFixed(4);
      rows.push(`${d},${spy},${tlt},${gld},${shy}`);
    }
    const ds = parseCustomPricesCsv(rows.join('\n'), 'demo.csv');
    expect(ds.dates.length).toBe(400);
    expect(ds.assets?.length).toBe(4);

    const rep = runFullBacktest(ds, { ...DEFAULT_BACKTEST_CONFIG, bootstrapSamples: 30 });
    expect(rep.oosTradingDays).toBeGreaterThan(100);

    const diag = evaluateHypotheticalPortfolio(
      BUNDLED_DATASETS.primary10y,
      [0.6, 0.2, 0, 0, 0.1, 0.1, 0, 0],
    );
    expect(diag.effectiveAssetCount).toBeGreaterThan(1);
    expect(diag.warnings.length).toBeGreaterThanOrEqual(2);
  });
});
