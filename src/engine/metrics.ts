import type { BootstrapCI, StrategyMetrics } from '../types/finance';
import { mean, stdDev } from './matrix';
import { SeededRng } from './prng';

const SQRT_252 = Math.sqrt(252);

/** Standard normal CDF via Abramowitz-Stegun rational approximation (error < 7.5e-8). */
export function normalCdf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const erf = 1 - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t) * Math.exp(-z * z);
  return 0.5 * (1 + sign * erf);
}

/** Inverse standard normal quantile (Acklam approximation) for DSR threshold. */
export function normalInv(p: number): number {
  const clamped = Math.max(1e-9, Math.min(1 - 1e-9, p));
  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2,
    -3.066479806614716e1, 2.506628277459239,
  ];
  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1,
    -1.328068155288572e1,
  ];
  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734,
    4.374664141464968, 2.938163982698783,
  ];
  const d = [
    7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416,
  ];
  const pLow = 0.02425;
  const pHigh = 1 - pLow;
  let q: number;
  if (clamped < pLow) {
    q = Math.sqrt(-2 * Math.log(clamped));
    return (
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  }
  if (clamped <= pHigh) {
    q = clamped - 0.5;
    const r = q * q;
    return (
      ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    );
  }
  q = Math.sqrt(-2 * Math.log(1 - clamped));
  return -(
    (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
    ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
  );
}

export function computeEquityAndDrawdown(dailyReturns: number[]): {
  equity: number[];
  drawdown: number[];
  maxDrawdown: number;
  maxDrawdownDurationDays: number;
} {
  const T = dailyReturns.length;
  const equity = new Array<number>(T + 1);
  const drawdown = new Array<number>(T + 1);
  equity[0] = 1.0;
  drawdown[0] = 0.0;

  let peak = 1.0;
  let maxDD = 0;
  let curDur = 0;
  let maxDur = 0;

  for (let t = 0; t < T; t++) {
    equity[t + 1] = equity[t] * (1 + dailyReturns[t]);
    if (equity[t + 1] >= peak) {
      peak = equity[t + 1];
      curDur = 0;
    } else {
      curDur++;
      if (curDur > maxDur) maxDur = curDur;
    }
    const dd = equity[t + 1] / peak - 1; // <= 0
    drawdown[t + 1] = dd;
    if (-dd > maxDD) maxDD = -dd;
  }

  return { equity, drawdown, maxDrawdown: maxDD, maxDrawdownDurationDays: maxDur };
}

export function annualizedSharpe(dailyReturns: number[], rfDaily?: number[]): number {
  const n = dailyReturns.length;
  if (n < 2) return 0;
  const excess = rfDaily
    ? dailyReturns.map((r, i) => r - (rfDaily[i] ?? 0))
    : dailyReturns;
  const m = mean(excess);
  const s = stdDev(excess);
  if (s <= 1e-12) return 0;
  return (m / s) * SQRT_252;
}

export function annualizedCagr(dailyReturns: number[]): number {
  if (dailyReturns.length === 0) return 0;
  let eq = 1.0;
  for (let i = 0; i < dailyReturns.length; i++) eq *= 1 + dailyReturns[i];
  if (eq <= 0) return -1;
  return Math.pow(eq, 252 / dailyReturns.length) - 1;
}

/**
 * Deflated Sharpe Ratio (Bailey & López de Prado, 2014).
 * Corrects Sharpe ratio for non-normality (skewness, kurtosis) and multiple testing across M trials.
 */
export function computeDeflatedSharpeProb(
  dailyReturns: number[],
  rfDaily: number[] | undefined,
  numTrialsTested: number,
): number {
  const n = dailyReturns.length;
  if (n < 10) return 0.5;
  const excess = rfDaily ? dailyReturns.map((r, i) => r - (rfDaily[i] ?? 0)) : dailyReturns;
  const m = mean(excess);
  const s = stdDev(excess);
  if (s <= 1e-12) return 0.5;

  const srDaily = m / s;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const z = (excess[i] - m) / s;
    const z2 = z * z;
    m3 += z2 * z;
    m4 += z2 * z2;
  }
  const skew = m3 / n;
  const kurt = m4 / n; // Pearson kurtosis (3 for Normal)

  // Expected maximum spurious daily Sharpe across M independent trials under null SR=0
  // Using variance across trials ≈ 1 / (n - 1) as conservative benchmark dispersion
  const M = Math.max(1, numTrialsTested);
  const eulerGamma = 0.5772156649;
  let srZeroDaily = 0;
  if (M > 1) {
    const z1 = normalInv(1 - 1 / M);
    const z2 = normalInv(1 - 1 / (M * Math.E));
    const expectedMaxZ = (1 - eulerGamma) * z1 + eulerGamma * z2;
    srZeroDaily = expectedMaxZ / Math.sqrt(n - 1);
  }

  const denomSq = Math.max(0.15, 1 - skew * srDaily + ((kurt - 1) / 4) * srDaily * srDaily);
  const zStat = ((srDaily - srZeroDaily) * Math.sqrt(n - 1)) / Math.sqrt(denomSq);
  return normalCdf(zStat);
}

/**
 * Stationary Block Bootstrap (Politis & Romano 1994) with geometric block lengths
 * (mean block length = 21 trading days) preserving serial dependence & volatility clustering.
 */
export function stationaryBlockBootstrapCI(
  seriesA: number[],
  rfDaily: number[] | undefined,
  metricFn: (rets: number[], rf?: number[]) => number,
  numSamples: number,
  seed: number,
  seriesB?: number[],
): BootstrapCI {
  const T = seriesA.length;
  const point = seriesB
    ? metricFn(seriesA, rfDaily) - metricFn(seriesB, rfDaily)
    : metricFn(seriesA, rfDaily);

  if (T < 25 || numSamples < 10) {
    return { point, lower95: point, upper95: point };
  }

  const rng = new SeededRng(seed);
  const pStop = 1 / 21; // expected block length 21 trading days
  const stats = new Array<number>(numSamples);

  for (let b = 0; b < numSamples; b++) {
    const sampleA = new Array<number>(T);
    const sampleB = seriesB ? new Array<number>(T) : undefined;
    const sampleRf = rfDaily ? new Array<number>(T) : undefined;

    let idx = rng.nextInt(T);
    for (let t = 0; t < T; t++) {
      sampleA[t] = seriesA[idx];
      if (sampleB && seriesB) sampleB[t] = seriesB[idx];
      if (sampleRf && rfDaily) sampleRf[t] = rfDaily[idx];
      if (rng.next() < pStop) {
        idx = rng.nextInt(T);
      } else {
        idx = (idx + 1) % T;
      }
    }

    stats[b] = sampleB
      ? metricFn(sampleA, sampleRf) - metricFn(sampleB, sampleRf)
      : metricFn(sampleA, sampleRf);
  }

  stats.sort((a, b) => a - b);
  const loIdx = Math.floor(0.025 * (numSamples - 1));
  const hiIdx = Math.ceil(0.975 * (numSamples - 1));
  return {
    point,
    lower95: stats[loIdx],
    upper95: stats[hiIdx],
  };
}

export function computeStrategyMetrics(params: {
  key: string;
  name: string;
  isCausal: boolean;
  dailyReturnsNet: number[];
  dailyReturnsGross: number[];
  benchReturns: number[];
  rfDaily: number[];
  totalOneWayTurnover: number;
  totalCostDragSum: number;
  numTrialsTested: number;
  bootstrapSamples: number;
  bootstrapSeed: number;
}): StrategyMetrics {
  const {
    key,
    name,
    isCausal,
    dailyReturnsNet,
    dailyReturnsGross,
    benchReturns,
    rfDaily,
    totalOneWayTurnover,
    totalCostDragSum,
    numTrialsTested,
    bootstrapSamples,
    bootstrapSeed,
  } = params;

  const T = dailyReturnsNet.length;
  const years = Math.max(T / 252, 1 / 252);

  const cagrNet = annualizedCagr(dailyReturnsNet);
  const cagrGross = annualizedCagr(dailyReturnsGross);
  const annVolNet = stdDev(dailyReturnsNet) * SQRT_252;
  const sharpeNet = annualizedSharpe(dailyReturnsNet, rfDaily);
  const sharpeGross = annualizedSharpe(dailyReturnsGross, rfDaily);

  // Sortino ratio (downside deviation below daily risk-free rate)
  const excess = dailyReturnsNet.map((r, i) => r - (rfDaily[i] ?? 0));
  const downsideSq = excess.reduce((acc, e) => acc + (e < 0 ? e * e : 0), 0) / Math.max(T, 1);
  const downsideDevAnn = Math.sqrt(downsideSq) * SQRT_252;
  const sortinoNet = downsideDevAnn > 1e-12 ? (mean(excess) * 252) / downsideDevAnn : 0;

  const { maxDrawdown, maxDrawdownDurationDays } = computeEquityAndDrawdown(dailyReturnsNet);
  const calmarNet = maxDrawdown > 1e-6 ? cagrNet / maxDrawdown : 0;

  // 95% Historical VaR and CVaR (Expected Shortfall) reported as positive loss magnitudes
  const sorted = [...dailyReturnsNet].sort((a, b) => a - b);
  const tailCount = Math.max(1, Math.floor(0.05 * T));
  const var95Daily = -sorted[tailCount - 1];
  const cvar95Daily = -mean(sorted.slice(0, tailCount));

  // Monthly (21-day block) hit rate
  let posMonths = 0;
  let totalMonths = 0;
  for (let i = 0; i + 20 < T; i += 21) {
    let mRet = 1;
    for (let k = 0; k < 21; k++) mRet *= 1 + dailyReturnsNet[i + k];
    if (mRet - 1 > 0) posMonths++;
    totalMonths++;
  }
  const hitRateMonthly = totalMonths > 0 ? posMonths / totalMonths : 0;

  // Upside & Downside capture vs benchmark (SPY / Asset 0)
  let upPort = 0;
  let upBench = 0;
  let dnPort = 0;
  let dnBench = 0;
  for (let i = 0; i < T; i++) {
    const br = benchReturns[i] ?? 0;
    const pr = dailyReturnsNet[i];
    if (br > 0) {
      upPort += pr;
      upBench += br;
    } else if (br < 0) {
      dnPort += pr;
      dnBench += br;
    }
  }
  const upsideCaptureVsBench = upBench > 1e-9 ? upPort / upBench : 0;
  const downsideCaptureVsBench = Math.abs(dnBench) > 1e-9 ? dnPort / dnBench : 0;

  const annualizedTurnover = totalOneWayTurnover / years;
  const totalCostDragBpsPerYear = (totalCostDragSum * 10000) / years;

  const deflatedSharpeProb = computeDeflatedSharpeProb(
    dailyReturnsNet,
    rfDaily,
    numTrialsTested,
  );
  const sharpeCI = stationaryBlockBootstrapCI(
    dailyReturnsNet,
    rfDaily,
    annualizedSharpe,
    bootstrapSamples,
    bootstrapSeed,
  );
  const cagrCI = stationaryBlockBootstrapCI(
    dailyReturnsNet,
    undefined,
    annualizedCagr,
    bootstrapSamples,
    bootstrapSeed + 17,
  );

  return {
    name,
    key,
    isCausal,
    cagrNet,
    cagrGross,
    annVolNet,
    sharpeNet,
    sharpeGross,
    sortinoNet,
    calmarNet,
    maxDrawdownNet: maxDrawdown,
    maxDrawdownDurationDays,
    var95Daily,
    cvar95Daily,
    annualizedTurnover,
    totalCostDragBpsPerYear,
    hitRateMonthly,
    upsideCaptureVsBench,
    downsideCaptureVsBench,
    deflatedSharpeProb,
    sharpeCI,
    cagrCI,
  };
}
