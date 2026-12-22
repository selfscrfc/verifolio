import { describe, expect, it } from 'vitest';
import pySummary from '../../../research/results/summary.json';
import { BUNDLED_DATASETS } from '../../data/bundledDatasets';
import { DEFAULT_BACKTEST_CONFIG, runFullBacktest } from '../backtest';

describe('Cross-Language Reproducibility Parity (TypeScript Web Engine === Python CLI Engine)', () => {
  it('matches research/results/summary.json within 1e-4 across all 5 causal strategies on 10Y benchmark', () => {
    const tsReport = runFullBacktest(BUNDLED_DATASETS.primary10y, DEFAULT_BACKTEST_CONFIG);

    expect(tsReport.oosStartDate).toBe(pySummary.oosStartDate);
    expect(tsReport.oosEndDate).toBe(pySummary.oosEndDate);
    expect(tsReport.oosTradingDays).toBe(pySummary.oosTradingDays);

    for (const key of [
      'verifolio',
      'equal_weight',
      'classic_60_40',
      'static_markowitz',
      'buy_hold_spy',
    ] as const) {
      const tsM = tsReport.strategies[key].metrics;
      const pyM = pySummary.primary10yMetrics[key];

      expect(tsM.cagrNet).toBeCloseTo(pyM.cagrNet, 4);
      expect(tsM.annVolNet).toBeCloseTo(pyM.annVolNet, 4);
      expect(tsM.sharpeNet).toBeCloseTo(pyM.sharpeNet, 4);
      expect(tsM.maxDrawdownNet).toBeCloseTo(pyM.maxDrawdownNet, 4);
      expect(tsM.annualizedTurnover).toBeCloseTo(pyM.annualizedTurnover, 3);
      expect(tsM.deflatedSharpeProb).toBeCloseTo(pyM.deflatedSharpeProb, 3);
      expect(tsM.sharpeCI.lower95).toBeCloseTo(pyM.sharpeCI.lower95, 3);
      expect(tsM.sharpeCI.upper95).toBeCloseTo(pyM.sharpeCI.upper95, 3);
    }
  });
});
