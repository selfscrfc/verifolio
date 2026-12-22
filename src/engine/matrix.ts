/**
 * Clean, zero-dependency numerical linear algebra & analytical Ledoit-Wolf
 * covariance shrinkage for portfolio optimization.
 */

export function mean(arr: number[]): number {
  if (arr.length === 0) return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

export function stdDev(arr: number[], sample = true): number {
  if (arr.length < 2) return 0;
  const m = mean(arr);
  let s = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m;
    s += d * d;
  }
  return Math.sqrt(s / (sample ? arr.length - 1 : arr.length));
}

export function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function matVec(A: number[][], x: number[]): number[] {
  const n = A.length;
  const out = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    let s = 0;
    const row = A[i];
    for (let j = 0; j < x.length; j++) s += row[j] * x[j];
    out[i] = s;
  }
  return out;
}

export function quadForm(x: number[], A: number[][]): number {
  return dot(x, matVec(A, x));
}

export function weightedMeanAndCov(
  rows: number[][],
  weights?: number[],
): { mu: number[]; cov: number[][]; effN: number } {
  const T = rows.length;
  const N = rows[0]?.length ?? 0;
  if (T === 0 || N === 0) {
    return { mu: [], cov: [], effN: 0 };
  }

  let wSum = 0;
  let wSqSum = 0;
  const w = new Array<number>(T);
  if (weights && weights.length === T) {
    for (let t = 0; t < T; t++) {
      const wt = Math.max(0, weights[t]);
      w[t] = wt;
      wSum += wt;
      wSqSum += wt * wt;
    }
  }
  if (wSum <= 1e-12) {
    for (let t = 0; t < T; t++) w[t] = 1 / T;
    wSum = 1;
    wSqSum = 1 / T;
  } else {
    for (let t = 0; t < T; t++) w[t] /= wSum;
    wSqSum /= wSum * wSum;
  }

  const effN = wSqSum > 0 ? 1 / wSqSum : T;
  const mu = new Array<number>(N).fill(0);
  for (let t = 0; t < T; t++) {
    const row = rows[t];
    const wt = w[t];
    for (let i = 0; i < N; i++) mu[i] += wt * row[i];
  }

  const cov: number[][] = Array.from({ length: N }, () => new Array<number>(N).fill(0));
  const denom = Math.max(1e-9, 1 - wSqSum);
  for (let t = 0; t < T; t++) {
    const row = rows[t];
    const wt = w[t];
    if (wt <= 0) continue;
    for (let i = 0; i < N; i++) {
      const di = row[i] - mu[i];
      for (let j = i; j < N; j++) {
        cov[i][j] += wt * di * (row[j] - mu[j]);
      }
    }
  }
  for (let i = 0; i < N; i++) {
    for (let j = i; j < N; j++) {
      const v = cov[i][j] / denom;
      cov[i][j] = v;
      cov[j][i] = v;
    }
    cov[i][i] = Math.max(cov[i][i], 1e-10);
  }
  return { mu, cov, effN };
}

/**
 * Analytical Ledoit-Wolf (2004) Shrinkage toward scaled identity target F = v_bar * I.
 * Strictly deterministic; handles weighted regime observations via effective sample size.
 */
export function ledoitWolfShrinkage(
  rows: number[][],
  weights?: number[],
): { mu: number[]; cov: number[][]; alpha: number } {
  const { mu, cov: S, effN } = weightedMeanAndCov(rows, weights);
  const N = mu.length;
  if (N === 0) return { mu: [], cov: [], alpha: 0 };

  let traceS = 0;
  for (let i = 0; i < N; i++) traceS += S[i][i];
  const avgVar = traceS / N;

  // Squared Frobenius distance ||S - F||_F^2
  let gamma = 0;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const target = i === j ? avgVar : 0;
      const diff = S[i][j] - target;
      gamma += diff * diff;
    }
  }

  if (gamma <= 1e-16 || effN <= 3) {
    const shrunk = S.map((row, i) =>
      row.map((v, j) => 0.5 * v + 0.5 * (i === j ? avgVar : 0)),
    );
    return { mu, cov: shrunk, alpha: 0.5 };
  }

  // Estimate finite-sample dispersion pi = (1 / effN) * sum_t w_t || (r_t - mu)(r_t - mu)^T - S ||_F^2
  const T = rows.length;
  let wSum = 0;
  if (weights && weights.length === T) {
    for (let t = 0; t < T; t++) wSum += Math.max(0, weights[t]);
  }
  const useUniform = !weights || weights.length !== T || wSum <= 1e-12;

  let phi = 0;
  for (let t = 0; t < T; t++) {
    const wt = useUniform ? 1 / T : Math.max(0, weights![t]) / wSum;
    if (wt <= 1e-12) continue;
    const row = rows[t];
    let frobSq = 0;
    for (let i = 0; i < N; i++) {
      const di = row[i] - mu[i];
      for (let j = 0; j < N; j++) {
        const diff = di * (row[j] - mu[j]) - S[i][j];
        frobSq += diff * diff;
      }
    }
    phi += wt * frobSq;
  }

  const rawAlpha = phi / (effN * gamma);
  const alpha = Math.max(0.05, Math.min(0.92, rawAlpha));

  const cov: number[][] = Array.from({ length: N }, (_, i) =>
    Array.from({ length: N }, (_, j) => {
      const target = i === j ? avgVar : 0;
      const val = (1 - alpha) * S[i][j] + alpha * target;
      return i === j ? Math.max(val, 1e-10) : val;
    }),
  );

  return { mu, cov, alpha };
}

/**
 * Solve linear system A x = b via Gaussian elimination with partial pivoting
 * (small N <= 32, ridge stabilized).
 */
export function solveLinearSystem(A: number[][], b: number[], ridge = 1e-8): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row.map((v, j) => (i === j ? v + ridge : v)), b[i]]);

  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivot = r;
      }
    }
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = Math.abs(M[col][col]) < 1e-12 ? 1e-12 : M[col][col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / diag;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = M[i][n];
    for (let j = i + 1; j < n; j++) s -= M[i][j] * x[j];
    const diag = Math.abs(M[i][i]) < 1e-12 ? 1e-12 : M[i][i];
    x[i] = s / diag;
  }
  return x;
}

/**
 * Project weights onto bounded probability simplex:
 *   sum(w) = 1, 0 <= w_i <= maxWeight
 */
export function projectBoundedSimplex(raw: number[], maxWeight: number): number[] {
  const n = raw.length;
  if (n === 0) return [];
  const cap = Math.max(1 / n + 1e-9, Math.min(1.0, maxWeight));
  const w = raw.map((v) => (Number.isFinite(v) && v > 0 ? v : 0));
  let sum = w.reduce((a, b) => a + b, 0);
  if (sum <= 1e-12) {
    return new Array<number>(n).fill(1 / n);
  }
  for (let i = 0; i < n; i++) w[i] /= sum;

  // Iterative water-filling cap enforcement
  for (let iter = 0; iter < 25; iter++) {
    let excess = 0;
    let freeSum = 0;
    let anyCapped = false;
    for (let i = 0; i < n; i++) {
      if (w[i] > cap + 1e-12) {
        excess += w[i] - cap;
        w[i] = cap;
        anyCapped = true;
      } else if (w[i] < cap - 1e-12) {
        freeSum += w[i];
      }
    }
    if (!anyCapped || excess <= 1e-12) break;
    if (freeSum > 1e-12) {
      for (let i = 0; i < n; i++) {
        if (w[i] < cap - 1e-12) {
          w[i] += (w[i] / freeSum) * excess;
        }
      }
    } else {
      const freeIdx = w.map((v, i) => (v < cap - 1e-12 ? i : -1)).filter((i) => i >= 0);
      if (freeIdx.length === 0) break;
      const add = excess / freeIdx.length;
      for (const i of freeIdx) w[i] += add;
    }
  }

  sum = w.reduce((a, b) => a + b, 0);
  return w.map((v) => v / sum);
}

/**
 * Compute pairwise Pearson correlation between two equal-length series.
 */
export function pearsonCorr(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  if (n < 3) return 0;
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < n; i++) {
    ma += a[i];
    mb += b[i];
  }
  ma /= n;
  mb /= n;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < n; i++) {
    const xa = a[i] - ma;
    const xb = b[i] - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  const den = Math.sqrt(da * db);
  if (den <= 1e-12) return 0;
  return Math.max(-1, Math.min(1, num / den));
}
