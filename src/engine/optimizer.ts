import type { AssetMeta, BacktestConfig } from '../types/finance';
import {
  ledoitWolfShrinkage,
  matVec,
  mean,
  projectBoundedSimplex,
  quadForm,
  solveLinearSystem,
  stdDev,
  weightedMeanAndCov,
} from './matrix';

export interface OptimizationOutput {
  weights: number[];
  forecastVol: number;
  volScaleFactor: number;
  shrinkageAlpha: number;
  covMatrix: number[][];
}

/**
 * Equal Risk Contribution (ERC / Risk Parity) solver on long-only simplex.
 * Uses damped multiplicative Spinu/Roncalli iteration converging to uniform
 * marginal risk contributions w_i * (Sigma w)_i / (w^T Sigma w) = 1/N.
 */
export function solveEqualRiskContribution(cov: number[][], maxWeight: number): number[] {
  const n = cov.length;
  if (n === 0) return [];
  // Initialize with inverse volatility
  let w = new Array<number>(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const invVol = 1 / Math.sqrt(Math.max(cov[i][i], 1e-10));
    w[i] = invVol;
    sum += invVol;
  }
  for (let i = 0; i < n; i++) w[i] /= sum;

  for (let iter = 0; iter < 80; iter++) {
    const sw = matVec(cov, w);
    const portVar = Math.max(quadForm(w, cov), 1e-12);
    const targetRC = portVar / n;
    let maxDiff = 0;
    const nextW = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const rc = Math.max(w[i] * sw[i], 1e-14);
      const ratio = Math.sqrt(targetRC / rc);
      // Damped update prevents oscillation with negative correlations
      nextW[i] = w[i] * (0.5 + 0.5 * Math.max(0.25, Math.min(2.5, ratio)));
      maxDiff = Math.max(maxDiff, Math.abs(rc / portVar - 1 / n));
    }
    const s = nextW.reduce((a, b) => a + b, 0);
    w = nextW.map((v) => v / s);
    if (maxDiff < 1e-6) break;
  }

  return projectBoundedSimplex(w, maxWeight);
}

/**
 * Compute regime-conditioned posterior covariance via the Law of Total Covariance:
 *   Sigma_t = sum_k pi_k Sigma_k + sum_k pi_k (mu_k - mu_bar)(mu_k - mu_bar)^T
 * Uses ONLY historical return rows strictly prior to t.
 */
export function estimateRegimeCovariance(
  histReturns: number[][],
  histRegimeProbs: [number, number, number][],
  currentProbs: [number, number, number],
  useRegimeConditioning: boolean,
  useLedoitWolf: boolean,
): { cov: number[][]; mu: number[]; shrinkageAlpha: number } {
  const N = histReturns[0]?.length ?? 0;

  if (!useRegimeConditioning || histRegimeProbs.length !== histReturns.length) {
    // Recency-weighted (exponential half-life 126d) single-regime estimate
    const T = histReturns.length;
    const decay = Math.pow(0.5, 1 / 126);
    const w = Array.from({ length: T }, (_, i) => Math.pow(decay, T - 1 - i));
    if (useLedoitWolf) {
      const lw = ledoitWolfShrinkage(histReturns, w);
      return { cov: lw.cov, mu: lw.mu, shrinkageAlpha: lw.alpha };
    }
    const raw = weightedMeanAndCov(histReturns, w);
    return { cov: raw.cov, mu: raw.mu, shrinkageAlpha: 0 };
  }

  const T = histReturns.length;
  const decay = Math.pow(0.5, 1 / 252);
  const regimeMeans: number[][] = [];
  const regimeCovs: number[][][] = [];
  let avgAlpha = 0;

  for (let k = 0; k < 3; k++) {
    const weights = new Array<number>(T);
    let wSum = 0;
    for (let t = 0; t < T; t++) {
      // Combine causal regime responsibility with gentle exponential recency weight
      const wt = (histRegimeProbs[t][k] + 0.03) * Math.pow(decay, T - 1 - t);
      weights[t] = wt;
      wSum += wt;
    }
    if (wSum <= 1e-9) {
      weights.fill(1 / T);
    }
    if (useLedoitWolf) {
      const lw = ledoitWolfShrinkage(histReturns, weights);
      regimeMeans.push(lw.mu);
      regimeCovs.push(lw.cov);
      avgAlpha += currentProbs[k] * lw.alpha;
    } else {
      const raw = weightedMeanAndCov(histReturns, weights);
      regimeMeans.push(raw.mu);
      regimeCovs.push(raw.cov);
    }
  }

  // Law of total expectation & total covariance
  const muBar = new Array<number>(N).fill(0);
  for (let k = 0; k < 3; k++) {
    for (let i = 0; i < N; i++) muBar[i] += currentProbs[k] * regimeMeans[k][i];
  }

  const cov: number[][] = Array.from({ length: N }, () => new Array<number>(N).fill(0));
  for (let k = 0; k < 3; k++) {
    const pk = currentProbs[k];
    for (let i = 0; i < N; i++) {
      const di = regimeMeans[k][i] - muBar[i];
      for (let j = 0; j < N; j++) {
        cov[i][j] += pk * (regimeCovs[k][i][j] + di * (regimeMeans[k][j] - muBar[j]));
      }
    }
  }

  // Blend in 25% recent 63-day shrunk covariance so sudden volatility spikes enter quickly
  const recent63 = histReturns.slice(Math.max(0, T - 63));
  const recentEst = useLedoitWolf
    ? ledoitWolfShrinkage(recent63)
    : weightedMeanAndCov(recent63);

  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      cov[i][j] = 0.72 * cov[i][j] + 0.28 * recentEst.cov[i][j];
    }
    cov[i][i] = Math.max(cov[i][i], 1e-10);
  }

  return { cov, mu: muBar, shrinkageAlpha: avgAlpha };
}

/**
 * VeriFolio Regime-Aware, Uncertainty-Damped, Friction-Penalized Allocation Optimizer.
 */
export function optimizeVeriFolioWeights(params: {
  histReturns: number[][];
  histRegimeProbs: [number, number, number][];
  currentProbs: [number, number, number];
  entropyNorm: number;
  stockBondCorr63: number;
  driftedWeights: number[] | null;
  assets: AssetMeta[];
  config: BacktestConfig;
}): OptimizationOutput {
  const {
    histReturns,
    histRegimeProbs,
    currentProbs,
    entropyNorm,
    stockBondCorr63,
    driftedWeights,
    assets,
    config,
  } = params;
  const T = histReturns.length;
  const N = assets.length;

  const { cov, shrinkageAlpha } = estimateRegimeCovariance(
    histReturns,
    histRegimeProbs,
    currentProbs,
    config.useRegimeConditioning,
    config.useLedoitWolf,
  );

  // Identify cash/defensive index (Cash asset class, else lowest variance asset)
  let cashIdx = assets.findIndex((a) => a.assetClass === 'Cash');
  if (cashIdx < 0) {
    let minVar = Infinity;
    for (let i = 0; i < N; i++) {
      if (cov[i][i] < minVar) {
        minVar = cov[i][i];
        cashIdx = i;
      }
    }
  }

  // Step 1: Equal Risk Contribution base weights across non-cash sleeve (or all assets if N <= 2)
  const riskyIndices =
    N > 2
      ? Array.from({ length: N }, (_, i) => i).filter((i) => i !== cashIdx)
      : Array.from({ length: N }, (_, i) => i);
  const subCov = riskyIndices.map((i) => riskyIndices.map((j) => cov[i][j]));
  const ercSub = solveEqualRiskContribution(subCov, Math.min(0.55, config.maxAssetWeight + 0.05));

  // Step 2: Causal dual-horizon volatility-scaled trend signal (strictly F_{t-1})
  const w63 = Math.min(63, T);
  const w126 = Math.min(126, T);
  const confidence = config.useUncertaintyDamping ? 1 - 0.72 * entropyNorm : 1.0;

  // Risk-free reference return from cash asset over 63d
  const cashRet63 = mean(histReturns.slice(T - w63).map((r) => r[cashIdx]));

  const tiltedSub = riskyIndices.map((assetIdx, k) => {
    const r63 = histReturns.slice(T - w63).map((r) => r[assetIdx]);
    const r126 = histReturns.slice(T - w126).map((r) => r[assetIdx]);
    const m63 = mean(r63) - cashRet63;
    const m126 = mean(r126) - cashRet63;
    const v63 = Math.max(stdDev(r63), 0.003);
    const tStat = ((0.55 * m63 + 0.45 * m126) / v63) * Math.sqrt(63);
    const momSignal = Math.tanh(tStat * 0.65); // bounded in (-1, 1)

    // Regime-aware structural discipline:
    // During Inflation/Rate Shock with positive stock-bond correlation, dampen long-bond exposure
    let regimeAdj = 0;
    if (config.useRegimeConditioning) {
      const pInfl = currentProbs[1];
      const pStress = currentProbs[2];
      const cls = assets[assetIdx].assetClass;
      if (cls === 'Equity') {
        regimeAdj -= 0.45 * pStress + 0.20 * pInfl * Math.max(0, stockBondCorr63);
      } else if (cls === 'Bond' && stockBondCorr63 > 0.2) {
        // Positive stock-bond correlation breaks bond hedging -> trim duration tilt
        regimeAdj -= 0.55 * (pInfl + 0.5 * pStress) * Math.min(1, stockBondCorr63);
      } else if (cls === 'Commodity') {
        regimeAdj += 0.25 * pInfl * Math.max(0, stockBondCorr63);
      }
    }

    const exponent =
      config.momentumTiltStrength * confidence * momSignal + 0.55 * confidence * regimeAdj;
    return ercSub[k] * Math.exp(Math.max(-1.2, Math.min(1.2, exponent)));
  });

  const normSub = projectBoundedSimplex(tiltedSub, Math.min(0.55, config.maxAssetWeight + 0.05));

  // Map back to full universe
  const fullWeights = new Array<number>(N).fill(0);
  riskyIndices.forEach((assetIdx, k) => {
    fullWeights[assetIdx] = normSub[k];
  });

  // Step 3: Adaptive Volatility Targeting (long-only, zero leverage -> scales into cash)
  const rawAnnVol = Math.sqrt(Math.max(252 * quadForm(fullWeights, cov), 1e-10));
  // Effective target vol tightens smoothly in high-stress or high-uncertainty regimes
  const stressTightening = config.useRegimeConditioning
    ? 1 - 0.28 * currentProbs[2] - 0.10 * currentProbs[1] * Math.max(0, stockBondCorr63)
    : 1.0;
  const effTargetVol = Math.max(0.04, config.targetVolatility * stressTightening);

  let volScale = 1.0;
  if (N > 2 && rawAnnVol > effTargetVol) {
    volScale = Math.max(0.22, Math.min(1.0, effTargetVol / rawAnnVol));
    for (let i = 0; i < N; i++) {
      fullWeights[i] *= volScale;
    }
    fullWeights[cashIdx] += 1 - volScale;
  }

  // Enforce per-asset cap on non-cash assets while letting cash absorb defensive de-risking
  let candidate = fullWeights;
  if (N > 2) {
    const cashW = Math.min(0.82, Math.max(0, candidate[cashIdx]));
    const riskyBudget = 1 - cashW;
    if (riskyBudget > 1e-6) {
      const riskyRaw = riskyIndices.map((i) => candidate[i]);
      const riskyProj = projectBoundedSimplex(
        riskyRaw,
        Math.min(1.0, config.maxAssetWeight / Math.max(riskyBudget, 1e-4)),
      );
      candidate = new Array<number>(N).fill(0);
      riskyIndices.forEach((i, k) => {
        candidate[i] = riskyProj[k] * riskyBudget;
      });
      candidate[cashIdx] = cashW;
    }
  } else {
    candidate = projectBoundedSimplex(candidate, config.maxAssetWeight);
  }

  // Step 4: Friction-Aware L1 Turnover Penalty / No-Trade Band Blend
  let finalWeights = candidate;
  if (config.useTurnoverPenalty && driftedWeights && driftedWeights.length === N) {
    const driftedVol = Math.sqrt(Math.max(252 * quadForm(driftedWeights, cov), 1e-10));
    const urgentDeRisk = driftedVol > config.targetVolatility * 1.25;
    // Higher commission -> stronger smoothing toward current drifted portfolio
    const costFactor = Math.min(0.35, config.commissionBps / 120);
    const blendHold = urgentDeRisk
      ? Math.min(0.2, config.turnoverPenaltyLambda * 0.35)
      : Math.min(0.75, config.turnoverPenaltyLambda + costFactor);

    const deadband = 0.008 + config.commissionBps * 0.0004;
    const blended = candidate.map((wNew, i) => {
      const diff = wNew - driftedWeights[i];
      if (!urgentDeRisk && Math.abs(diff) < deadband) {
        return driftedWeights[i];
      }
      return (1 - blendHold) * wNew + blendHold * driftedWeights[i];
    });
    const bSum = blended.reduce((a, b) => a + b, 0);
    finalWeights = blended.map((v) => Math.max(0, v) / bSum);
  }

  const forecastVol = Math.sqrt(Math.max(252 * quadForm(finalWeights, cov), 1e-10));

  return {
    weights: finalWeights,
    forecastVol,
    volScaleFactor: volScale,
    shrinkageAlpha,
    covMatrix: cov,
  };
}

/**
 * Baseline 3: Static Expanding-Window Sample Mean-Variance Optimizer (unshrunk Markowitz).
 * Demonstrates classic Markowitz error-maximization and turnover sensitivity.
 */
export function optimizeStaticMarkowitz(
  histReturns: number[][],
  maxWeight: number,
): number[] {
  const N = histReturns[0]?.length ?? 0;
  if (N === 0) return [];
  const { mu, cov } = weightedMeanAndCov(histReturns);
  // Solve Sigma * x = max(mu, 0.00005) (long-only tangency proxy with weak regularization)
  const targetMu = mu.map((m) => Math.max(m, 0.00005));
  const raw = solveLinearSystem(cov, targetMu, 1e-7);
  const clipped = raw.map((v) => Math.max(0, v));
  const s = clipped.reduce((a, b) => a + b, 0);
  if (s <= 1e-12) {
    return new Array<number>(N).fill(1 / N);
  }
  return projectBoundedSimplex(
    clipped.map((v) => v / s),
    Math.max(maxWeight, 0.65),
  );
}
