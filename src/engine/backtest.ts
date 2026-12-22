import type {
  AblationRow,
  AssetMeta,
  BacktestConfig,
  BacktestReport,
  CostSensitivityPoint,
  MarketDataset,
  PortfolioDiagnosticResult,
  RebalanceDecision,
  RegimeObservation,
  RegimeStratifiedRow,
  StrategySeries,
} from '../types/finance';
import { BUNDLED_DATASETS } from '../data/bundledDatasets';
import { mean, quadForm, stdDev, weightedMeanAndCov } from './matrix';
import {
  annualizedSharpe,
  computeEquityAndDrawdown,
  computeStrategyMetrics,
  stationaryBlockBootstrapCI,
} from './metrics';
import { optimizeStaticMarkowitz, optimizeVeriFolioWeights } from './optimizer';
import {
  computeCausalMacroFeatures,
  fitCausalGaussianHmm,
  forwardFilterCausal,
  forwardStepCausal,
  normalizedEntropy,
  smoothNonCausalLeaky,
  type HmmModelParams,
} from './regimeHmm';

export const DEFAULT_BACKTEST_CONFIG: BacktestConfig = {
  warmupDays: 252,
  rebalanceEveryDays: 21,
  targetVolatility: 0.095,
  commissionBps: 5,
  slippageScale: 1.0,
  useLedoitWolf: true,
  useRegimeConditioning: true,
  useUncertaintyDamping: true,
  useTurnoverPenalty: true,
  maxAssetWeight: 0.45,
  momentumTiltStrength: 0.35,
  turnoverPenaltyLambda: 0.30,
  numTrialsTested: 12,
  bootstrapSamples: 300,
  bootstrapSeed: 20261222,
};

const REGIME_NAMES = ['Calm Expansion', 'Inflation / Dispersion', 'Stress / Crisis'] as const;

export function computeDailyReturns(prices: number[][]): number[][] {
  const T = prices.length - 1;
  const N = prices[0]?.length ?? 0;
  const rets: number[][] = new Array(T);
  for (let t = 0; t < T; t++) {
    const row = new Array<number>(N);
    const prev = prices[t];
    const curr = prices[t + 1];
    for (let i = 0; i < N; i++) {
      row[i] = curr[i] / prev[i] - 1;
    }
    rets[t] = row;
  }
  return rets;
}

/**
 * Compute explicit realistic transaction cost + volatility-linked market impact slippage
 * for rebalancing from `prevW` to `targetW` at day t using ONLY causal 21d realized volatility
 * from returns[t-21..t-1].
 */
export function computeRebalanceFriction(
  prevW: number[],
  targetW: number[],
  histReturns: number[][],
  assets: AssetMeta[],
  commissionBps: number,
  slippageScale: number,
): { oneWayTurnover: number; costFraction: number } {
  const N = assets.length;
  const T = histReturns.length;
  const win = Math.min(21, T);
  let l1 = 0;
  let cost = 0;

  for (let i = 0; i < N; i++) {
    const dw = Math.abs(targetW[i] - prevW[i]);
    l1 += dw;
    if (dw <= 1e-12) continue;

    // Causal 21-day realized daily volatility of asset i
    const slice = new Array<number>(win);
    for (let k = 0; k < win; k++) slice[k] = histReturns[T - win + k][i];
    const dailyVol = stdDev(slice);

    const spreadAndComm = (assets[i].halfSpreadBps + commissionBps) / 10000;
    const marketImpact = slippageScale * assets[i].impactCoeff * dailyVol * Math.sqrt(dw);
    cost += dw * (spreadAndComm + marketImpact);
  }

  return {
    oneWayTurnover: 0.5 * l1,
    costFraction: Math.min(0.05, cost),
  };
}

function driftWeights(weights: number[], dayReturn: number[]): number[] {
  const N = weights.length;
  let total = 0;
  const grown = new Array<number>(N);
  for (let i = 0; i < N; i++) {
    const v = weights[i] * (1 + dayReturn[i]);
    grown[i] = Math.max(0, v);
    total += grown[i];
  }
  if (total <= 1e-12) return new Array<number>(N).fill(1 / N);
  return grown.map((v) => v / total);
}

function buildDecisionExplanation(params: {
  probs: [number, number, number];
  entropyNorm: number;
  stockBondCorr63: number;
  forecastVol: number;
  volScaleFactor: number;
  weights: number[];
  assets: AssetMeta[];
}): { plain: string; quant: string } {
  const { probs, entropyNorm, stockBondCorr63, forecastVol, volScaleFactor, weights, assets } = params;
  const domIdx = probs[2] >= probs[1] && probs[2] >= probs[0] ? 2 : probs[1] >= probs[0] ? 1 : 0;
  const domName = REGIME_NAMES[domIdx];
  const domPct = Math.round(probs[domIdx] * 100);
  const topPairs = weights
    .map((w, i) => ({ sym: assets[i].symbol, w }))
    .sort((a, b) => b.w - a.w)
    .slice(0, 3)
    .map((x) => `${x.sym} ${(x.w * 100).toFixed(1)}%`)
    .join(', ');

  const uncertaintyNote =
    entropyNorm > 0.65
      ? 'High regime uncertainty: active tilts were automatically damped toward diversified risk parity.'
      : entropyNorm > 0.38
        ? 'Moderate regime ambiguity: position tilts were partially moderated.'
        : 'High regime conviction: full uncertainty-adjusted risk budget applied.';

  const bondWarning =
    stockBondCorr63 > 0.25
      ? ` Stocks and bonds moved together (corr ${stockBondCorr63.toFixed(2)}), reducing traditional bond hedging.`
      : '';

  const cashNote =
    volScaleFactor < 0.98
      ? ` Volatility targeting scaled risky exposure to ${(volScaleFactor * 100).toFixed(0)}% to respect the risk budget.`
      : ' Portfolio risk sat comfortably inside the volatility target without cash de-risking.';

  const plain = `${domName} signal (${domPct}% confidence). Top holdings: ${topPairs}.${cashNote}${bondWarning} ${uncertaintyNote}`;
  const quant = `pi=[${probs.map((p) => p.toFixed(2)).join(',')}], H_norm=${entropyNorm.toFixed(2)}, rho_SB(63d)=${stockBondCorr63.toFixed(2)}, sigma_hat=${(forecastVol * 100).toFixed(2)}%, volScale=${volScaleFactor.toFixed(2)}.`;
  return { plain, quant };
}

/**
 * Run a strictly causal walk-forward simulation for a named weight-policy function.
 */
function simulatePolicy(params: {
  key: string;
  name: string;
  isCausal: boolean;
  returns: number[][];
  dates: string[];
  assets: AssetMeta[];
  config: BacktestConfig;
  benchReturns: number[];
  rfDaily: number[];
  bootstrapSeed: number;
  getTargetWeights: (t: number, drifted: number[] | null) => {
    weights: number[];
    recordDecision?: RebalanceDecision;
  };
}): { series: StrategySeries; decisions: RebalanceDecision[] } {
  const {
    key,
    name,
    isCausal,
    returns,
    assets,
    config,
    benchReturns,
    rfDaily,
    bootstrapSeed,
    getTargetWeights,
  } = params;

  const T = returns.length;
  const N = assets.length;
  const start = config.warmupDays;
  const oosLen = T - start;

  const dailyReturnsNet = new Array<number>(oosLen);
  const dailyReturnsGross = new Array<number>(oosLen);
  const weightsHistory: number[][] = new Array(oosLen);
  const decisions: RebalanceDecision[] = [];

  let currentWeights: number[] | null = null;
  let totalOneWayTurnover = 0;
  let totalCostDragSum = 0;

  for (let t = start; t < T; t++) {
    const oosIdx = t - start;
    const isRebalance = oosIdx === 0 || oosIdx % config.rebalanceEveryDays === 0;
    let costFrac = 0;

    if (isRebalance || currentWeights === null) {
      const { weights: targetW, recordDecision } = getTargetWeights(t, currentWeights);
      if (currentWeights !== null) {
        const fric = computeRebalanceFriction(
          currentWeights,
          targetW,
          returns.slice(0, t),
          assets,
          config.commissionBps,
          config.slippageScale,
        );
        totalOneWayTurnover += fric.oneWayTurnover;
        costFrac = fric.costFraction;
        totalCostDragSum += costFrac;
        if (recordDecision) {
          recordDecision.turnoverOneWay = fric.oneWayTurnover;
          recordDecision.transactionCostBps = costFrac * 10000;
        }
      } else {
        // Initial entry transaction cost (one-way entry from cash)
        const zeroW = new Array<number>(N).fill(0);
        const fric = computeRebalanceFriction(
          zeroW,
          targetW,
          returns.slice(0, t),
          assets,
          config.commissionBps,
          config.slippageScale,
        );
        costFrac = fric.costFraction;
        totalCostDragSum += costFrac;
        if (recordDecision) {
          recordDecision.turnoverOneWay = 0.5;
          recordDecision.transactionCostBps = costFrac * 10000;
        }
      }
      currentWeights = targetW;
      if (recordDecision) decisions.push(recordDecision);
    }

    weightsHistory[oosIdx] = [...currentWeights];

    // Realize day t return using weights chosen strictly from F_{t-1}
    let grossRet = 0;
    for (let i = 0; i < N; i++) grossRet += currentWeights[i] * returns[t][i];
    const netRet = (1 + grossRet) * (1 - costFrac) - 1;

    dailyReturnsGross[oosIdx] = grossRet;
    dailyReturnsNet[oosIdx] = netRet;

    // Drift weights to end of day t
    currentWeights = driftWeights(currentWeights, returns[t]);
  }

  const { equity: equityNet, drawdown: drawdownNet } = computeEquityAndDrawdown(dailyReturnsNet);
  const { equity: equityGross } = computeEquityAndDrawdown(dailyReturnsGross);

  const metrics = computeStrategyMetrics({
    key,
    name,
    isCausal,
    dailyReturnsNet,
    dailyReturnsGross,
    benchReturns,
    rfDaily,
    totalOneWayTurnover,
    totalCostDragSum,
    numTrialsTested: key === 'verifolio' ? config.numTrialsTested : 1,
    bootstrapSamples: config.bootstrapSamples,
    bootstrapSeed,
  });

  return {
    series: {
      key,
      name,
      isCausal,
      equityNet,
      equityGross,
      drawdownNet,
      dailyReturnsNet,
      dailyReturnsGross,
      weightsHistory,
      metrics,
    },
    decisions,
  };
}

/**
 * Build strictly causal daily regime timeline across OOS days.
 * Refits HMM parameters quarterly (every 63 trading days) ONLY on expanding history [63..t-1],
 * then applies the strictly causal forward filter on [63..t-1].
 */
export function runCausalRegimeTimeline(
  returns: number[][],
  dates: string[],
  assets: AssetMeta[],
  warmupDays: number,
  rebalanceEveryDays: number,
  trueRegimes?: string[],
): {
  timeline: RegimeObservation[];
  causalProbsByDay: Map<number, [number, number, number]>;
  causalHistoryProbsByRebalance: Map<number, [number, number, number][]>;
} {
  const macroFeatures = computeCausalMacroFeatures(returns, assets);
  const featByDay = new Map<number, (typeof macroFeatures)[number]>();
  for (const row of macroFeatures) featByDay.set(row.dayIndex, row);

  const T = returns.length;
  const timeline: RegimeObservation[] = [];
  const causalProbsByDay = new Map<number, [number, number, number]>();
  const causalHistoryProbsByRebalance = new Map<number, [number, number, number][]>();

  let currentModel: HmmModelParams | null = null;
  let lastRefitDay = -999;
  let currentFilteredPrefix: [number, number, number][] = [];
  let macroCursor = 0;
  const rawSoFar: number[][] = [];

  for (let t = warmupDays; t < T; t++) {
    // Information available BEFORE day t return is returns[0..t-1] (macro dayIndex <= t-1)
    const infoDay = t - 1;
    while (macroCursor < macroFeatures.length && macroFeatures[macroCursor].dayIndex <= infoDay) {
      const rawFeat = macroFeatures[macroCursor].raw as number[];
      rawSoFar.push(rawFeat);
      if (currentModel !== null) {
        const prevProb =
          currentFilteredPrefix.length > 0
            ? currentFilteredPrefix[currentFilteredPrefix.length - 1]
            : null;
        currentFilteredPrefix.push(forwardStepCausal(currentModel, prevProb, rawFeat));
      }
      macroCursor++;
    }

    if (currentModel === null || t - lastRefitDay >= 63) {
      currentModel = fitCausalGaussianHmm(rawSoFar, 10);
      lastRefitDay = t;
      currentFilteredPrefix = forwardFilterCausal(currentModel, rawSoFar);
    }

    const latestProb = currentFilteredPrefix[currentFilteredPrefix.length - 1] ?? [0.6, 0.25, 0.15];
    causalProbsByDay.set(t, latestProb);
    const oosIdx = t - warmupDays;
    if (oosIdx === 0 || oosIdx % rebalanceEveryDays === 0) {
      causalHistoryProbsByRebalance.set(t, currentFilteredPrefix.slice());
    }

    const feat = featByDay.get(infoDay);
    const domIdx =
      latestProb[2] >= latestProb[1] && latestProb[2] >= latestProb[0]
        ? 2
        : latestProb[1] >= latestProb[0]
          ? 1
          : 0;

    timeline.push({
      date: dates[t + 1], // price date for return day t
      dayIndex: t,
      probs: latestProb,
      dominantRegime: domIdx as 0 | 1 | 2,
      entropyNormalized: normalizedEntropy(latestProb),
      rollingVol21: feat?.rollingVol21 ?? 0,
      rollingAvgCorr63: feat?.rollingAvgCorr63 ?? 0,
      stockBondCorr63: feat?.stockBondCorr63 ?? 0,
      marketDrawdown63: feat?.marketDrawdown63 ?? 0,
      trueRegime: trueRegimes ? trueRegimes[t + 1] : undefined,
    });
  }

  return { timeline, causalProbsByDay, causalHistoryProbsByRebalance };
}

/**
 * Full reproducible walk-forward backtest comparing:
 *   1. VeriFolio (Causal Regime-Aware Risk Parity + Uncertainty Damping)
 *   2. Equal-Weight (1/N Monthly Rebalanced)
 *   3. Classic 60/40 (SPY 60% / IEF 40%)
 *   4. Static Sample Markowitz (Unshrunk Mean-Variance)
 *   5. Buy-and-Hold Market Proxy (SPY 100%)
 *   6. Leaky Oracle (Non-Causal Anti-Pattern for Look-Ahead Bias Audit)
 */
export function runFullBacktest(
  dataset: MarketDataset,
  partialConfig?: Partial<BacktestConfig>,
  precomputedRegime?: ReturnType<typeof runCausalRegimeTimeline>,
): BacktestReport {
  const config: BacktestConfig = { ...DEFAULT_BACKTEST_CONFIG, ...partialConfig };
  const assets = dataset.assets ?? BUNDLED_DATASETS.assets;
  const returns = computeDailyReturns(dataset.prices);
  const T = returns.length;
  const N = assets.length;
  const start = Math.min(config.warmupDays, Math.max(126, Math.floor(T * 0.25)));
  const effectiveConfig: BacktestConfig = { ...config, warmupDays: start };

  const oosDates = dataset.dates.slice(start + 1);
  const cashIdx = Math.max(
    0,
    assets.findIndex((a) => a.assetClass === 'Cash'),
  );
  const rfDaily = returns.slice(start).map((r) => (assets[cashIdx]?.assetClass === 'Cash' ? r[cashIdx] : 0));
  const benchReturns = returns.slice(start).map((r) => r[0]);

  // 1. Causal Regime Timeline (ZERO look-ahead)
  const { timeline, causalProbsByDay, causalHistoryProbsByRebalance } =
    precomputedRegime ??
    runCausalRegimeTimeline(
      returns,
      dataset.dates,
      assets,
      start,
      effectiveConfig.rebalanceEveryDays,
      dataset.trueRegimes,
    );
  const obsByDay = new Map<number, RegimeObservation>();
  for (const obs of timeline) obsByDay.set(obs.dayIndex, obs);

  // 2. VeriFolio Causal Strategy
  const verifolioRun = simulatePolicy({
    key: 'verifolio',
    name: 'VeriFolio AI (Causal)',
    isCausal: true,
    returns,
    dates: dataset.dates,
    assets,
    config: effectiveConfig,
    benchReturns,
    rfDaily,
    bootstrapSeed: effectiveConfig.bootstrapSeed,
    getTargetWeights: (t, drifted) => {
      const probs = causalProbsByDay.get(t) ?? [0.6, 0.25, 0.15];
      const histProbs = causalHistoryProbsByRebalance.get(t) ?? [];
      // Align histReturns with macroFeature history [63..t-1]
      const histReturns = returns.slice(63, t);
      const obs = obsByDay.get(t);
      const ent = normalizedEntropy(probs);
      const sbCorr = obs?.stockBondCorr63 ?? 0;

      const opt = optimizeVeriFolioWeights({
        histReturns,
        histRegimeProbs: histProbs,
        currentProbs: probs,
        entropyNorm: ent,
        stockBondCorr63: sbCorr,
        driftedWeights: drifted,
        assets,
        config: effectiveConfig,
      });

      const expl = buildDecisionExplanation({
        probs,
        entropyNorm: ent,
        stockBondCorr63: sbCorr,
        forecastVol: opt.forecastVol,
        volScaleFactor: opt.volScaleFactor,
        weights: opt.weights,
        assets,
      });

      return {
        weights: opt.weights,
        recordDecision: {
          date: dataset.dates[t + 1],
          dayIndex: t,
          regimeProbs: probs,
          entropyNormalized: ent,
          forecastVol: opt.forecastVol,
          volScaleFactor: opt.volScaleFactor,
          turnoverOneWay: 0,
          transactionCostBps: 0,
          weights: [...opt.weights],
          shrinkageAlpha: opt.shrinkageAlpha,
          explanationPlain: expl.plain,
          explanationQuant: expl.quant,
        },
      };
    },
  });

  // 3. Baseline 1: Equal-Weight (1/N)
  const eqRun = simulatePolicy({
    key: 'equal_weight',
    name: 'Equal-Weight (1/N)',
    isCausal: true,
    returns,
    dates: dataset.dates,
    assets,
    config: effectiveConfig,
    benchReturns,
    rfDaily,
    bootstrapSeed: effectiveConfig.bootstrapSeed + 101,
    getTargetWeights: () => ({ weights: new Array<number>(N).fill(1 / N) }),
  });

  // 4. Baseline 2: Classic 60/40 (SPY 60% / IEF or first Bond 40%)
  const iefIdx = assets.findIndex((a) => a.symbol === 'IEF');
  const bondFallback = assets.findIndex((a) => a.assetClass === 'Bond');
  const b40Idx = iefIdx >= 0 ? iefIdx : bondFallback >= 0 ? bondFallback : Math.min(1, N - 1);
  const w6040 = new Array<number>(N).fill(0);
  w6040[0] = 0.6;
  w6040[b40Idx] += 0.4;

  const bench6040Run = simulatePolicy({
    key: 'classic_60_40',
    name: 'Classic 60/40',
    isCausal: true,
    returns,
    dates: dataset.dates,
    assets,
    config: effectiveConfig,
    benchReturns,
    rfDaily,
    bootstrapSeed: effectiveConfig.bootstrapSeed + 202,
    getTargetWeights: () => ({ weights: [...w6040] }),
  });

  // 5. Baseline 3: Static Sample Mean-Variance (Markowitz)
  const markowitzRun = simulatePolicy({
    key: 'static_markowitz',
    name: 'Static Markowitz (Unshrunk)',
    isCausal: true,
    returns,
    dates: dataset.dates,
    assets,
    config: effectiveConfig,
    benchReturns,
    rfDaily,
    bootstrapSeed: effectiveConfig.bootstrapSeed + 303,
    getTargetWeights: (t) => ({
      weights: optimizeStaticMarkowitz(returns.slice(0, t), effectiveConfig.maxAssetWeight),
    }),
  });

  // 6. Baseline 4: Buy-and-Hold SPY (100% Asset 0, zero rebalances after entry)
  const spyWeights = new Array<number>(N).fill(0);
  spyWeights[0] = 1.0;
  const spyRun = simulatePolicy({
    key: 'buy_hold_spy',
    name: `Buy & Hold (${assets[0].symbol})`,
    isCausal: true,
    returns,
    dates: dataset.dates,
    assets,
    config: { ...effectiveConfig, rebalanceEveryDays: T + 10 },
    benchReturns,
    rfDaily,
    bootstrapSeed: effectiveConfig.bootstrapSeed + 404,
    getTargetWeights: () => ({ weights: [...spyWeights] }),
  });

  // 7. NON-CAUSAL ANTI-PATTERN: Leaky Oracle (fits HMM & forward returns on FULL dataset!)
  const fullFeatures = computeCausalMacroFeatures(returns, assets);
  const fullRaw = fullFeatures.map((r) => r.raw as number[]);
  const leakyModel = fitCausalGaussianHmm(fullRaw, 12);
  const leakySmoothed = smoothNonCausalLeaky(leakyModel, fullRaw);
  const leakyProbByDay = new Map<number, [number, number, number]>();
  fullFeatures.forEach((f, idx) => leakyProbByDay.set(f.dayIndex, leakySmoothed[idx]));

  const leakyRun = simulatePolicy({
    key: 'leaky_oracle',
    name: 'Leaky Oracle (Look-Ahead Trap)',
    isCausal: false,
    returns,
    dates: dataset.dates,
    assets,
    config: effectiveConfig,
    benchReturns,
    rfDaily,
    bootstrapSeed: effectiveConfig.bootstrapSeed + 505,
    getTargetWeights: (t) => {
      // INTENTIONAL LOOK-AHEAD LEAKAGE: peeks at next 21-day realized returns & full-sample smoothed state
      const futureSlice = returns.slice(t, Math.min(T, t + 21));
      const leakyProbs = leakyProbByDay.get(Math.min(T - 1, t + 10)) ?? [0.33, 0.33, 0.34];
      const scores = new Array<number>(N).fill(0);
      for (let i = 0; i < N; i++) {
        const fwdMean = futureSlice.length > 0 ? mean(futureSlice.map((r) => r[i])) : 0;
        // Mix 55% real ERC discipline with 45% peeking at future realized returns & regime
        scores[i] = Math.exp(Math.max(-2, Math.min(2, fwdMean * 180 + (leakyProbs[2] > 0.5 && assets[i].assetClass === 'Cash' ? 0.9 : 0))));
      }
      const sum = scores.reduce((a, b) => a + b, 0);
      return { weights: scores.map((v) => v / sum) };
    },
  });

  // Add paired Stationary Block Bootstrap delta-Sharpe CIs for VeriFolio vs 60/40 and vs 1/N
  verifolioRun.series.metrics.deltaSharpeVs6040CI = stationaryBlockBootstrapCI(
    verifolioRun.series.dailyReturnsNet,
    rfDaily,
    annualizedSharpe,
    effectiveConfig.bootstrapSamples,
    effectiveConfig.bootstrapSeed + 701,
    bench6040Run.series.dailyReturnsNet,
  );
  verifolioRun.series.metrics.deltaSharpeVsEqWeightCI = stationaryBlockBootstrapCI(
    verifolioRun.series.dailyReturnsNet,
    rfDaily,
    annualizedSharpe,
    effectiveConfig.bootstrapSamples,
    effectiveConfig.bootstrapSeed + 702,
    eqRun.series.dailyReturnsNet,
  );

  // Regime-stratified breakdown (uses trueRegimes if available, else inferred dominant regime)
  const groups = new Map<string, number[]>();
  for (let i = 0; i < timeline.length; i++) {
    const label = timeline[i].trueRegime ?? REGIME_NAMES[timeline[i].dominantRegime];
    const arr = groups.get(label) ?? [];
    arr.push(i);
    groups.set(label, arr);
  }

  const regimeStratified: RegimeStratifiedRow[] = [];
  for (const [regime, idxs] of groups.entries()) {
    if (idxs.length < 5) continue;
    const vfR = idxs.map((i) => verifolioRun.series.dailyReturnsNet[i]);
    const b60R = idxs.map((i) => bench6040Run.series.dailyReturnsNet[i]);
    const eqR = idxs.map((i) => eqRun.series.dailyReturnsNet[i]);
    const spR = idxs.map((i) => spyRun.series.dailyReturnsNet[i]);
    const rfR = idxs.map((i) => rfDaily[i]);

    const vfAnnRet = mean(vfR) * 252;
    const vfAnnVol = stdDev(vfR) * Math.sqrt(252);
    const vfSharpe = annualizedSharpe(vfR, rfR);
    const b60AnnRet = mean(b60R) * 252;
    const b60Sharpe = annualizedSharpe(b60R, rfR);

    regimeStratified.push({
      regime,
      days: idxs.length,
      verifolioAnnRet: vfAnnRet,
      verifolioAnnVol: vfAnnVol,
      verifolioSharpe: vfSharpe,
      bench6040AnnRet: b60AnnRet,
      bench6040Sharpe: b60Sharpe,
      eqWeightAnnRet: mean(eqR) * 252,
      spyAnnRet: mean(spR) * 252,
      verifolioOutperforms6040: vfSharpe >= b60Sharpe,
    });
  }

  // Scientific Regime Detection Audit (when ground-truth synthetic regimes are present)
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let brierSum = 0;
  const detectionLags: number[] = [];
  let inTrueStress = false;
  let stressStartIdx = -1;
  let detectedCurrentStress = false;

  for (let i = 0; i < timeline.length; i++) {
    const obs = timeline[i];
    const tr = obs.trueRegime;
    const isTrueStress = tr === 'Crisis' || tr === 'InflationShock' || tr === 'FlashCrash' || tr === 'Stagflation';
    const pStress = obs.probs[2];
    const predStress = pStress >= 0.5;

    if (tr) {
      if (isTrueStress && predStress) tp++;
      else if (!isTrueStress && predStress) fp++;
      else if (isTrueStress && !predStress) fn++;

      const y = isTrueStress ? 1 : 0;
      brierSum += (pStress - y) ** 2;

      if (isTrueStress && !inTrueStress) {
        inTrueStress = true;
        stressStartIdx = i;
        detectedCurrentStress = false;
      }
      if (isTrueStress && predStress && !detectedCurrentStress) {
        detectionLags.push(i - stressStartIdx);
        detectedCurrentStress = true;
      }
      if (!isTrueStress && inTrueStress) {
        inTrueStress = false;
      }
    }
  }

  const crisisRecall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const stressPrecision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const brierScoreStress = timeline.length > 0 ? brierSum / timeline.length : 0;
  const meanDetectionLagDays = detectionLags.length > 0 ? mean(detectionLags) : 0;

  return {
    datasetId: dataset.id,
    datasetName: dataset.name,
    oosStartDate: oosDates[0] ?? '',
    oosEndDate: oosDates[oosDates.length - 1] ?? '',
    oosTradingDays: oosDates.length,
    warmupDays: start,
    config: effectiveConfig,
    assets,
    oosDates,
    strategies: {
      verifolio: verifolioRun.series,
      equal_weight: eqRun.series,
      classic_60_40: bench6040Run.series,
      static_markowitz: markowitzRun.series,
      buy_hold_spy: spyRun.series,
      leaky_oracle: leakyRun.series,
    },
    regimeTimeline: timeline,
    decisions: verifolioRun.decisions,
    regimeStratified,
    regimeDetectionAudit: {
      crisisRecall,
      stressPrecision,
      brierScoreStress,
      meanDetectionLagDays,
    },
    leakageAudit: {
      causalSharpe: verifolioRun.series.metrics.sharpeNet,
      leakyOracleSharpe: leakyRun.series.metrics.sharpeNet,
      phantomSharpeInflation:
        leakyRun.series.metrics.sharpeNet - verifolioRun.series.metrics.sharpeNet,
      causalMaxDD: verifolioRun.series.metrics.maxDrawdownNet,
      leakyOracleMaxDD: leakyRun.series.metrics.maxDrawdownNet,
    },
  };
}

/**
 * Automated Ablation Study: removes one architectural pillar at a time to measure marginal impact.
 */
export function runAblationStudy(
  dataset: MarketDataset,
  baseConfig: BacktestConfig,
): AblationRow[] {
  const fastBase: BacktestConfig = { ...baseConfig, bootstrapSamples: 30 };
  const assets = dataset.assets ?? BUNDLED_DATASETS.assets;
  const returns = computeDailyReturns(dataset.prices);
  const start = Math.min(fastBase.warmupDays, Math.max(126, Math.floor(returns.length * 0.25)));
  const sharedRegime = runCausalRegimeTimeline(
    returns,
    dataset.dates,
    assets,
    start,
    fastBase.rebalanceEveryDays,
    dataset.trueRegimes,
  );
  const full = runFullBacktest(dataset, fastBase, sharedRegime).strategies.verifolio.metrics;

  const variants: { label: string; desc: string; patch: Partial<BacktestConfig> }[] = [
    {
      label: 'Full VeriFolio AI',
      desc: 'Causal HMM + Ledoit-Wolf + Entropy Damping + L1 Friction Penalty',
      patch: {},
    },
    {
      label: 'w/o Regime Conditioning',
      desc: 'Single recency-weighted covariance (no causal HMM state mixture)',
      patch: { useRegimeConditioning: false },
    },
    {
      label: 'w/o Ledoit-Wolf Shrinkage',
      desc: 'Raw unshrunk sample covariance (higher estimation noise)',
      patch: { useLedoitWolf: false },
    },
    {
      label: 'w/o Entropy Uncertainty Damping',
      desc: 'Applies full tilts even when regime posterior is ambiguous',
      patch: { useUncertaintyDamping: false },
    },
    {
      label: 'w/o Turnover Friction Penalty',
      desc: 'Trades immediately to raw target weights without deadband/blending',
      patch: { useTurnoverPenalty: false },
    },
    {
      label: 'w/o Momentum Tilt (Pure ERC + Vol)',
      desc: 'Sets momentum tilt strength = 0 (risk parity & vol target only)',
      patch: { momentumTiltStrength: 0 },
    },
  ];

  return variants.map((v, idx) => {
    const m =
      idx === 0
        ? full
        : runFullBacktest(dataset, { ...fastBase, ...v.patch }, sharedRegime).strategies.verifolio
            .metrics;
    return {
      variant: v.label,
      description: v.desc,
      cagrNet: m.cagrNet,
      annVolNet: m.annVolNet,
      sharpeNet: m.sharpeNet,
      maxDrawdownNet: m.maxDrawdownNet,
      annualizedTurnover: m.annualizedTurnover,
      deltaSharpeVsFull: m.sharpeNet - full.sharpeNet,
    };
  });
}

/**
 * Transaction Cost Sensitivity Sweep across 0, 5, 10, 25, and 50 bps explicit commission.
 */
export function runCostSensitivitySweep(
  dataset: MarketDataset,
  baseConfig: BacktestConfig,
): CostSensitivityPoint[] {
  const bpsGrid = [0, 5, 10, 25, 50];
  const assets = dataset.assets ?? BUNDLED_DATASETS.assets;
  const returns = computeDailyReturns(dataset.prices);
  const start = Math.min(baseConfig.warmupDays, Math.max(126, Math.floor(returns.length * 0.25)));
  const sharedRegime = runCausalRegimeTimeline(
    returns,
    dataset.dates,
    assets,
    start,
    baseConfig.rebalanceEveryDays,
    dataset.trueRegimes,
  );
  return bpsGrid.map((bps) => {
    const rep = runFullBacktest(
      dataset,
      {
        ...baseConfig,
        commissionBps: bps,
        bootstrapSamples: 30,
      },
      sharedRegime,
    );
    return {
      commissionBps: bps,
      verifolioSharpe: rep.strategies.verifolio.metrics.sharpeNet,
      verifolioCagr: rep.strategies.verifolio.metrics.cagrNet,
      markowitzSharpe: rep.strategies.static_markowitz.metrics.sharpeNet,
      eqWeightSharpe: rep.strategies.equal_weight.metrics.sharpeNet,
      bench6040Sharpe: rep.strategies.classic_60_40.metrics.sharpeNet,
    };
  });
}

/**
 * Educational Hypothetical Portfolio Diagnostic (zero PII, zero personalized advice).
 * Evaluates a user-specified hypothetical weight vector on the OOS window.
 */
export function evaluateHypotheticalPortfolio(
  dataset: MarketDataset,
  rawWeights: number[],
  commissionBps = 5,
  warmupDays = 252,
): PortfolioDiagnosticResult {
  const assets = dataset.assets ?? BUNDLED_DATASETS.assets;
  const returns = computeDailyReturns(dataset.prices);
  const N = assets.length;
  const sumW = rawWeights.reduce((a, b) => a + Math.max(0, b), 0);
  const weights =
    sumW > 1e-9
      ? rawWeights.map((v) => Math.max(0, v) / sumW)
      : new Array<number>(N).fill(1 / N);

  const start = Math.min(warmupDays, Math.max(126, Math.floor(returns.length * 0.25)));
  const oosRets = returns.slice(start);
  const cashIdx = Math.max(
    0,
    assets.findIndex((a) => a.assetClass === 'Cash'),
  );
  const rfDaily = oosRets.map((r) => (assets[cashIdx]?.assetClass === 'Cash' ? r[cashIdx] : 0));

  // Monthly rebalanced simulation of user's static mix with same friction model
  let curW = [...weights];
  const dailyNet: number[] = [];
  let costSum = 0;

  for (let t = 0; t < oosRets.length; t++) {
    let cost = 0;
    if (t > 0 && t % 21 === 0) {
      const fric = computeRebalanceFriction(
        curW,
        weights,
        returns.slice(0, start + t),
        assets,
        commissionBps,
        1.0,
      );
      cost = fric.costFraction;
      costSum += cost;
      curW = [...weights];
    }
    let gr = 0;
    for (let i = 0; i < N; i++) gr += curW[i] * oosRets[t][i];
    dailyNet.push((1 + gr) * (1 - cost) - 1);
    curW = driftWeights(curW, oosRets[t]);
  }

  const { equity, drawdown, maxDrawdown } = computeEquityAndDrawdown(dailyNet);
  const years = Math.max(oosRets.length / 252, 1 / 252);
  const cagrNet = Math.pow(equity[equity.length - 1], 1 / years) - 1;
  const annVolNet = stdDev(dailyNet) * Math.sqrt(252);
  const sharpeNet = annualizedSharpe(dailyNet, rfDaily);

  const sorted = [...dailyNet].sort((a, b) => a - b);
  const tailN = Math.max(1, Math.floor(0.05 * sorted.length));
  const cvar95Daily = -mean(sorted.slice(0, tailN));

  // Effective number of independent bets (Herfindahl inverse)
  const hhi = weights.reduce((s, w) => s + w * w, 0);
  const effectiveAssetCount = hhi > 1e-9 ? 1 / hhi : 1;

  // Choueifaty-Coignard Diversification Ratio: (sum w_i sigma_i) / sigma_p
  const { cov } = weightedMeanAndCov(oosRets);
  let weightedIndivVol = 0;
  for (let i = 0; i < N; i++) weightedIndivVol += weights[i] * Math.sqrt(Math.max(cov[i][i], 1e-10));
  const portDailyVol = Math.sqrt(Math.max(quadForm(weights, cov), 1e-10));
  const diversificationRatio = weightedIndivVol / portDailyVol;

  const equityWeight = assets.reduce(
    (s, a, i) => s + (a.assetClass === 'Equity' ? weights[i] : 0),
    0,
  );
  const bondWeight = assets.reduce(
    (s, a, i) => s + (a.assetClass === 'Bond' ? weights[i] : 0),
    0,
  );
  const maxSingleWeight = Math.max(...weights);

  // Regime stress performance (InflationShock & Crisis if labels exist)
  const trueRegimes = dataset.trueRegimes?.slice(start + 1);
  let inflEq = 1;
  let crisisEq = 1;
  if (trueRegimes) {
    for (let i = 0; i < dailyNet.length; i++) {
      if (trueRegimes[i] === 'InflationShock' || trueRegimes[i] === 'Stagflation') {
        inflEq *= 1 + dailyNet[i];
      }
      if (trueRegimes[i] === 'Crisis' || trueRegimes[i] === 'FlashCrash') {
        crisisEq *= 1 + dailyNet[i];
      }
    }
  }

  const warnings: PortfolioDiagnosticResult['warnings'] = [];
  if (maxSingleWeight > 0.5) {
    const maxIdx = weights.indexOf(maxSingleWeight);
    warnings.push({
      severity: 'high',
      title: 'Single-Asset Concentration Risk',
      detail: `${assets[maxIdx].symbol} accounts for ${(maxSingleWeight * 100).toFixed(0)}% of your hypothetical mix (effective asset count: ${effectiveAssetCount.toFixed(1)}). One sector or issuer shock can dominate total losses.`,
    });
  }
  if (equityWeight > 0.75) {
    warnings.push({
      severity: 'high',
      title: 'Heavy Equity Drawdown Exposure',
      detail: `${(equityWeight * 100).toFixed(0)}% equity allocation produced a simulated max drawdown of -${(maxDrawdown * 100).toFixed(1)}%. Verify whether you could emotionally and financially hold through a multi-quarter loss of that size.`,
    });
  }
  if (equityWeight > 0.4 && bondWeight > 0.25) {
    warnings.push({
      severity: 'medium',
      title: 'Inflation / Rate-Shock Correlation Vulnerability',
      detail: `In 2022-style rate shocks, equity-bond correlation flips positive (+0.55), causing stocks and long bonds to lose money together (cumulative inflation-regime impact: ${((inflEq - 1) * 100).toFixed(1)}%).`,
    });
  }
  if (diversificationRatio < 1.15) {
    warnings.push({
      severity: 'medium',
      title: 'Low Structural Diversification Ratio',
      detail: `Diversification ratio is ${diversificationRatio.toFixed(2)}x (near 1.0x means holdings move together in stress). Adding low-correlation cash/defensive assets usually reduces tail CVaR.`,
    });
  }
  warnings.push({
    severity: 'info',
    title: 'Educational Simulation Boundary',
    detail: 'These figures come from historical-style calibrated simulation and exclude taxes, real brokerage margin/funding rules, and future regime shifts not seen in this dataset.',
  });

  return {
    weights,
    cagrNet,
    annVolNet,
    sharpeNet,
    maxDrawdownNet: maxDrawdown,
    cvar95Daily,
    effectiveAssetCount,
    diversificationRatio,
    equityWeight,
    inflationShockReturn: inflEq - 1,
    crisisShockReturn: crisisEq - 1,
    annualFeeDragBps: (costSum * 10000) / years,
    equityCurve: equity,
    drawdownCurve: drawdown,
    warnings,
  };
}
