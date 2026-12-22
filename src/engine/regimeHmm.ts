import type { AssetMeta } from '../types/finance';
import { mean, pearsonCorr, stdDev } from './matrix';

export interface MacroFeatureRow {
  dayIndex: number; // corresponds to return row index t (uses returns [0..t] inclusive)
  raw: [number, number, number, number, number];
  rollingVol21: number;
  rollingAvgCorr63: number;
  stockBondCorr63: number;
  marketDrawdown63: number;
}

export interface HmmModelParams {
  K: number;
  means: number[][];     // [K][D]
  variances: number[][]; // [K][D]
  transition: number[][];// [K][K]
  initProbs: number[];   // [K]
  featureMeans: number[];
  featureStds: number[];
}

const LOG_2PI = Math.log(2 * Math.PI);

/**
 * Compute strictly causal observable macro-market features for every day t >= 63.
 * Feature vector at index t depends ONLY on returns[0..t].
 */
export function computeCausalMacroFeatures(
  returns: number[][],
  assets: AssetMeta[],
): MacroFeatureRow[] {
  const T = returns.length;
  const N = returns[0]?.length ?? 0;
  const rows: MacroFeatureRow[] = [];
  if (T < 64 || N === 0) return rows;

  // Identify equity & bond indices (gracefully falls back for custom CSVs)
  const eqIdx = assets
    .map((a, i) => (a.assetClass === 'Equity' ? i : -1))
    .filter((i) => i >= 0);
  const bondIdx = assets
    .map((a, i) => (a.assetClass === 'Bond' ? i : -1))
    .filter((i) => i >= 0);
  const riskyIdx =
    eqIdx.length > 0
      ? eqIdx
      : Array.from({ length: Math.max(1, N - 1) }, (_, i) => i);
  const hedgeIdx = bondIdx.length > 0 ? bondIdx : [Math.min(N - 1, Math.max(1, N - 2))];

  // Build equal-weight risky index curve causally
  const eqRetSeries = new Array<number>(T);
  const bondRetSeries = new Array<number>(T);
  const eqCurve = new Array<number>(T + 1);
  eqCurve[0] = 1.0;

  for (let t = 0; t < T; t++) {
    let er = 0;
    for (const i of riskyIdx) er += returns[t][i];
    er /= riskyIdx.length;
    eqRetSeries[t] = er;
    eqCurve[t + 1] = eqCurve[t] * (1 + er);

    let br = 0;
    for (const i of hedgeIdx) br += returns[t][i];
    br /= hedgeIdx.length;
    bondRetSeries[t] = br;
  }

  for (let t = 63; t < T; t++) {
    const win21 = eqRetSeries.slice(t - 20, t + 1);
    const win10 = eqRetSeries.slice(t - 9, t + 1);
    const win63 = eqRetSeries.slice(t - 62, t + 1);

    const vol21 = stdDev(win21) * Math.sqrt(252);
    const vol10 = stdDev(win10) * Math.sqrt(252);
    const vol63 = stdDev(win63) * Math.sqrt(252);
    const volRatio = vol10 / Math.max(vol63, 0.03);

    // 63-day drawdown depth of equity sleeve (positive magnitude)
    let peak = eqCurve[t - 62];
    for (let k = t - 62; k <= t + 1; k++) {
      if (eqCurve[k] > peak) peak = eqCurve[k];
    }
    const dd63 = Math.max(0, 1 - eqCurve[t + 1] / Math.max(peak, 1e-9));

    // Average pairwise cross-asset correlation over trailing 63 days
    let corrSum = 0;
    let corrPairs = 0;
    const assetSlice: number[][] = Array.from({ length: N }, (_, i) => {
      const s = new Array<number>(63);
      for (let k = 0; k < 63; k++) s[k] = returns[t - 62 + k][i];
      return s;
    });
    for (let i = 0; i < N; i++) {
      for (let j = i + 1; j < N; j++) {
        corrSum += pearsonCorr(assetSlice[i], assetSlice[j]);
        corrPairs++;
      }
    }
    const avgCorr63 = corrPairs > 0 ? corrSum / corrPairs : 0;

    // Stock-bond trailing 63-day correlation
    const sbCorr63 = pearsonCorr(win63, bondRetSeries.slice(t - 62, t + 1));

    rows.push({
      dayIndex: t,
      raw: [vol21, dd63, avgCorr63, sbCorr63, volRatio],
      rollingVol21: vol21,
      rollingAvgCorr63: avgCorr63,
      stockBondCorr63: sbCorr63,
      marketDrawdown63: dd63,
    });
  }

  return rows;
}

function logGaussianDiag(x: number[], mu: number[], vars: number[]): number {
  let s = 0;
  for (let d = 0; d < x.length; d++) {
    const v = Math.max(vars[d], 0.12);
    const diff = x[d] - mu[d];
    s += -0.5 * (LOG_2PI + Math.log(v) + (diff * diff) / v);
  }
  return s;
}

function logSumExp(vals: number[]): number {
  let m = -Infinity;
  for (let i = 0; i < vals.length; i++) if (vals[i] > m) m = vals[i];
  let s = 0;
  for (let i = 0; i < vals.length; i++) s += Math.exp(vals[i] - m);
  return m + Math.log(Math.max(s, 1e-300));
}

/**
 * Fit a deterministic 3-state Diagonal Gaussian HMM via Baum-Welch EM
 * ONLY on the supplied causal prefix `rawFeatures`.
 * States are canonically ordered:
 *   0 = Calm Expansion (lowest stress)
 *   1 = Inflation / Dispersion (elevated rate/stock-bond corr & moderate stress)
 *   2 = Stress / Crisis (highest vol + drawdown stress)
 */
export function fitCausalGaussianHmm(rawFeatures: number[][], emIters = 12): HmmModelParams {
  const T = rawFeatures.length;
  const D = rawFeatures[0]?.length ?? 5;
  const K = 3;

  // Strictly causal standardization on training prefix ONLY
  const featureMeans = new Array<number>(D).fill(0);
  const featureStds = new Array<number>(D).fill(1);
  for (let d = 0; d < D; d++) {
    const col = rawFeatures.map((r) => r[d]);
    featureMeans[d] = mean(col);
    featureStds[d] = Math.max(stdDev(col), 1e-4);
  }

  const X = rawFeatures.map((r) =>
    r.map((v, d) => Math.max(-4.5, Math.min(4.5, (v - featureMeans[d]) / featureStds[d]))),
  );

  // Deterministic quantile initialization using composite stress score:
  // stress = 0.45*vol21_z + 0.35*dd63_z + 0.20*volRatio_z + 0.15*max(0, sbCorr_z)
  const stressScores = X.map(
    (x, idx) => ({
      idx,
      score: 0.45 * x[0] + 0.35 * x[1] + 0.15 * x[2] + 0.15 * Math.max(0, x[3]) + 0.15 * x[4],
    }),
  ).sort((a, b) => a.score - b.score);

  const cut1 = Math.floor(T * 0.55);
  const cut2 = Math.floor(T * 0.85);
  const buckets = [
    stressScores.slice(0, Math.max(5, cut1)).map((o) => X[o.idx]),
    stressScores.slice(Math.max(5, cut1), Math.max(10, cut2)).map((o) => X[o.idx]),
    stressScores.slice(Math.max(10, cut2)).map((o) => X[o.idx]),
  ];

  const means: number[][] = buckets.map((b) =>
    Array.from({ length: D }, (_, d) => (b.length > 0 ? mean(b.map((r) => r[d])) : 0)),
  );
  const variances: number[][] = buckets.map((b) =>
    Array.from({ length: D }, (_, d) => {
      if (b.length < 3) return 0.75;
      const sd = stdDev(b.map((r) => r[d]));
      return Math.max(0.2, sd * sd);
    }),
  );

  let transition: number[][] = [
    [0.94, 0.045, 0.015],
    [0.05, 0.90, 0.05],
    [0.02, 0.08, 0.90],
  ];
  let initProbs = [0.6, 0.28, 0.12];

  // Baum-Welch EM (strictly inside causal training window [0..T-1])
  for (let iter = 0; iter < emIters; iter++) {
    const logEmit: number[][] = Array.from({ length: T }, (_, t) =>
      Array.from({ length: K }, (_, k) => logGaussianDiag(X[t], means[k], variances[k])),
    );
    const logA = transition.map((row) => row.map((p) => Math.log(Math.max(p, 1e-6))));

    // Forward pass (log-domain)
    const logAlpha: number[][] = Array.from({ length: T }, () => new Array<number>(K).fill(0));
    for (let k = 0; k < K; k++) {
      logAlpha[0][k] = Math.log(Math.max(initProbs[k], 1e-6)) + logEmit[0][k];
    }
    for (let t = 1; t < T; t++) {
      for (let j = 0; j < K; j++) {
        const terms = [
          logAlpha[t - 1][0] + logA[0][j],
          logAlpha[t - 1][1] + logA[1][j],
          logAlpha[t - 1][2] + logA[2][j],
        ];
        logAlpha[t][j] = logSumExp(terms) + logEmit[t][j];
      }
    }

    // Backward pass (used ONLY inside historical training window [0..T-1] to fit params)
    const logBeta: number[][] = Array.from({ length: T }, () => new Array<number>(K).fill(0));
    for (let t = T - 2; t >= 0; t--) {
      for (let i = 0; i < K; i++) {
        const terms = [
          logA[i][0] + logEmit[t + 1][0] + logBeta[t + 1][0],
          logA[i][1] + logEmit[t + 1][1] + logBeta[t + 1][1],
          logA[i][2] + logEmit[t + 1][2] + logBeta[t + 1][2],
        ];
        logBeta[t][i] = logSumExp(terms);
      }
    }

    // State responsibilities gamma[t][k]
    const gamma: number[][] = Array.from({ length: T }, (_, t) => {
      const logG = [
        logAlpha[t][0] + logBeta[t][0],
        logAlpha[t][1] + logBeta[t][1],
        logAlpha[t][2] + logBeta[t][2],
      ];
      const norm = logSumExp(logG);
      return logG.map((v) => Math.exp(v - norm));
    });

    // Transition counts xi with sticky Dirichlet prior
    const transCounts = [
      [8.0, 0.8, 0.3],
      [0.8, 7.0, 0.8],
      [0.3, 0.8, 7.0],
    ];
    for (let t = 0; t < T - 1; t++) {
      const terms: number[] = [];
      for (let i = 0; i < K; i++) {
        for (let j = 0; j < K; j++) {
          terms.push(logAlpha[t][i] + logA[i][j] + logEmit[t + 1][j] + logBeta[t + 1][j]);
        }
      }
      const norm = logSumExp(terms);
      let idx = 0;
      for (let i = 0; i < K; i++) {
        for (let j = 0; j < K; j++) {
          transCounts[i][j] += Math.exp(terms[idx++] - norm);
        }
      }
    }

    transition = transCounts.map((row) => {
      const s = row.reduce((a, b) => a + b, 0);
      return row.map((v) => v / s);
    });
    initProbs = [
      Math.max(0.02, gamma[0][0]),
      Math.max(0.02, gamma[0][1]),
      Math.max(0.02, gamma[0][2]),
    ];
    const iSum = initProbs.reduce((a, b) => a + b, 0);
    initProbs = initProbs.map((p) => p / iSum);

    // M-step for Gaussian means & variances
    for (let k = 0; k < K; k++) {
      let gSum = 0;
      for (let t = 0; t < T; t++) gSum += gamma[t][k];
      if (gSum < 2.0) continue;
      for (let d = 0; d < D; d++) {
        let m = 0;
        for (let t = 0; t < T; t++) m += gamma[t][k] * X[t][d];
        m /= gSum;
        let v = 0;
        for (let t = 0; t < T; t++) {
          const diff = X[t][d] - m;
          v += gamma[t][k] * diff * diff;
        }
        means[k][d] = m;
        variances[k][d] = Math.max(0.18, v / gSum);
      }
    }
  }

  // Canonical state ordering by learned volatility + drawdown severity (0=Calm, 1=Inflation/Mid, 2=Stress)
  const order = [0, 1, 2].sort((a, b) => {
    const scoreA = 0.55 * means[a][0] + 0.45 * means[a][1] + 0.15 * means[a][4];
    const scoreB = 0.55 * means[b][0] + 0.45 * means[b][1] + 0.15 * means[b][4];
    return scoreA - scoreB;
  });

  const sortedMeans = order.map((i) => means[i]);
  const sortedVars = order.map((i) => variances[i]);
  const sortedInit = order.map((i) => initProbs[i]);
  const sortedTrans = order.map((i) => order.map((j) => transition[i][j]));

  return {
    K,
    means: sortedMeans,
    variances: sortedVars,
    transition: sortedTrans,
    initProbs: sortedInit,
    featureMeans,
    featureStds,
  };
}

/**
 * Single strictly causal forward filter step: P(S_t = k | x_0..x_t) given P(S_{t-1} | x_0..x_{t-1}).
 */
export function forwardStepCausal(
  model: HmmModelParams,
  prevProbs: [number, number, number] | null,
  rawFeature: number[],
): [number, number, number] {
  const K = model.K;
  const x = rawFeature.map((v, d) =>
    Math.max(-4.5, Math.min(4.5, (v - model.featureMeans[d]) / model.featureStds[d])),
  );
  const logA = model.transition.map((row) => row.map((p) => Math.log(Math.max(p, 1e-6))));
  const curLogAlpha = new Array<number>(K);

  if (prevProbs === null) {
    for (let k = 0; k < K; k++) {
      curLogAlpha[k] =
        Math.log(Math.max(model.initProbs[k], 1e-6)) +
        logGaussianDiag(x, model.means[k], model.variances[k]);
    }
  } else {
    const prevLogAlpha = [
      Math.log(Math.max(prevProbs[0], 1e-12)),
      Math.log(Math.max(prevProbs[1], 1e-12)),
      Math.log(Math.max(prevProbs[2], 1e-12)),
    ];
    for (let k = 0; k < K; k++) {
      const pred = logSumExp([
        prevLogAlpha[0] + logA[0][k],
        prevLogAlpha[1] + logA[1][k],
        prevLogAlpha[2] + logA[2][k],
      ]);
      curLogAlpha[k] = pred + logGaussianDiag(x, model.means[k], model.variances[k]);
    }
  }

  const norm = logSumExp(curLogAlpha);
  return [
    Math.exp(curLogAlpha[0] - norm),
    Math.exp(curLogAlpha[1] - norm),
    Math.exp(curLogAlpha[2] - norm),
  ];
}

/**
 * Strictly causal Forward Filter: returns P(S_t = k | x_0..x_t) for every t in rawFeatures.
 * Never looks ahead past t.
 */
export function forwardFilterCausal(
  model: HmmModelParams,
  rawFeatures: number[][],
): [number, number, number][] {
  const T = rawFeatures.length;
  const probs: [number, number, number][] = new Array(T);
  let prev: [number, number, number] | null = null;
  for (let t = 0; t < T; t++) {
    prev = forwardStepCausal(model, prev, rawFeatures[t]);
    probs[t] = prev;
  }
  return probs;
}

/**
 * NON-CAUSAL Forward-Backward Smoother — USED ONLY FOR THE "LEAKY ORACLE" ANTI-PATTERN
 * TO EXPOSE LOOK-AHEAD BIAS IN BACKTESTS.
 */
export function smoothNonCausalLeaky(
  model: HmmModelParams,
  rawFeatures: number[][],
): [number, number, number][] {
  const T = rawFeatures.length;
  const K = model.K;
  const X = rawFeatures.map((r) =>
    r.map((v, d) => Math.max(-4.5, Math.min(4.5, (v - model.featureMeans[d]) / model.featureStds[d]))),
  );
  const logEmit = X.map((x) =>
    Array.from({ length: K }, (_, k) => logGaussianDiag(x, model.means[k], model.variances[k])),
  );
  const logA = model.transition.map((row) => row.map((p) => Math.log(Math.max(p, 1e-6))));

  const logAlpha: number[][] = Array.from({ length: T }, () => new Array<number>(K).fill(0));
  for (let k = 0; k < K; k++) {
    logAlpha[0][k] = Math.log(Math.max(model.initProbs[k], 1e-6)) + logEmit[0][k];
  }
  for (let t = 1; t < T; t++) {
    for (let j = 0; j < K; j++) {
      logAlpha[t][j] =
        logSumExp([
          logAlpha[t - 1][0] + logA[0][j],
          logAlpha[t - 1][1] + logA[1][j],
          logAlpha[t - 1][2] + logA[2][j],
        ]) + logEmit[t][j];
    }
  }

  const logBeta: number[][] = Array.from({ length: T }, () => new Array<number>(K).fill(0));
  for (let t = T - 2; t >= 0; t--) {
    for (let i = 0; i < K; i++) {
      logBeta[t][i] = logSumExp([
        logA[i][0] + logEmit[t + 1][0] + logBeta[t + 1][0],
        logA[i][1] + logEmit[t + 1][1] + logBeta[t + 1][1],
        logA[i][2] + logEmit[t + 1][2] + logBeta[t + 1][2],
      ]);
    }
  }

  return Array.from({ length: T }, (_, t) => {
    const lg = [
      logAlpha[t][0] + logBeta[t][0],
      logAlpha[t][1] + logBeta[t][1],
      logAlpha[t][2] + logBeta[t][2],
    ];
    const norm = logSumExp(lg);
    return [Math.exp(lg[0] - norm), Math.exp(lg[1] - norm), Math.exp(lg[2] - norm)];
  });
}

export function normalizedEntropy(probs: [number, number, number]): number {
  let h = 0;
  for (let k = 0; k < 3; k++) {
    const p = Math.max(probs[k], 1e-12);
    h -= p * Math.log(p);
  }
  return Math.max(0, Math.min(1, h / Math.log(3)));
}
