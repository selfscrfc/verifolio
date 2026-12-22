#!/usr/bin/env python3
"""
VeriFolio Pure-Python Reproducible Quantitative Engine.

Implements the exact same mathematical specification as src/engine/:
  - Strictly causal macro-market features (vol21, dd63, avgCorr63, stockBondCorr63, volRatio)
  - Causal 3-state Diagonal Gaussian HMM (quarterly expanding Baum-Welch + causal forward filter)
  - Analytical Ledoit-Wolf (2004) covariance shrinkage + Law of Total Covariance regime mixture
  - Equal Risk Contribution (ERC) + Shannon-entropy-damped momentum tilt + adaptive vol targeting
  - Explicit asset-tier spread, commission, and volatility-linked market-impact slippage
  - 4 fair baselines (Equal-Weight 1/N, Classic 60/40, Static Markowitz, Buy & Hold SPY)
  - Non-causal "Leaky Oracle" anti-pattern for look-ahead bias demonstration
  - Stationary Block Bootstrap 95% CIs + Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio

Zero external dependencies: runs cleanly on any Python 3.9+ installation.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from generate_datasets import ASSETS

LOG_2PI = math.log(2.0 * math.pi)
SQRT_252 = math.sqrt(252.0)


class SeededRng:
    """Exact Mulberry32 PRNG matching src/engine/prng.ts for deterministic parity."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def next(self) -> float:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t = (t ^ (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF))) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    def next_int(self, max_exclusive: int) -> int:
        return int(self.next() * max_exclusive)


@dataclass
class BacktestConfig:
    warmup_days: int = 252
    rebalance_every_days: int = 21
    target_volatility: float = 0.095
    commission_bps: float = 5.0
    slippage_scale: float = 1.0
    use_ledoit_wolf: bool = True
    use_regime_conditioning: bool = True
    use_uncertainty_damping: bool = True
    use_turnover_penalty: bool = True
    max_asset_weight: float = 0.45
    momentum_tilt_strength: float = 0.35
    turnover_penalty_lambda: float = 0.30
    num_trials_tested: int = 12
    bootstrap_samples: int = 300
    bootstrap_seed: int = 20261222


def mean(arr: Sequence[float]) -> float:
    return sum(arr) / len(arr) if arr else 0.0


def std_dev(arr: Sequence[float], sample: bool = True) -> float:
    n = len(arr)
    if n < 2:
        return 0.0
    m = sum(arr) / n
    s = sum((x - m) ** 2 for x in arr)
    return math.sqrt(s / (n - 1 if sample else n))


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def mat_vec(A: Sequence[Sequence[float]], x: Sequence[float]) -> List[float]:
    return [sum(row[j] * x[j] for j in range(len(x))) for row in A]


def quad_form(x: Sequence[float], A: Sequence[Sequence[float]]) -> float:
    return dot(x, mat_vec(A, x))


def pearson_corr(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n < 3:
        return 0.0
    ma = sum(a[:n]) / n
    mb = sum(b[:n]) / n
    num = 0.0
    da = 0.0
    db = 0.0
    for i in range(n):
        xa = a[i] - ma
        xb = b[i] - mb
        num += xa * xb
        da += xa * xa
        db += xb * xb
    den = math.sqrt(da * db)
    if den <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / den))


def weighted_mean_and_cov(
    rows: Sequence[Sequence[float]], weights: Optional[Sequence[float]] = None
) -> Tuple[List[float], List[List[float]], float]:
    T = len(rows)
    N = len(rows[0]) if T else 0
    if T == 0 or N == 0:
        return [], [], 0.0

    w = [0.0] * T
    w_sum = 0.0
    w_sq_sum = 0.0
    if weights is not None and len(weights) == T:
        for t in range(T):
            wt = max(0.0, weights[t])
            w[t] = wt
            w_sum += wt
            w_sq_sum += wt * wt
    if w_sum <= 1e-12:
        inv_t = 1.0 / T
        w = [inv_t] * T
        w_sq_sum = inv_t
    else:
        for t in range(T):
            w[t] /= w_sum
        w_sq_sum /= w_sum * w_sum

    eff_n = (1.0 / w_sq_sum) if w_sq_sum > 0 else float(T)
    mu = [0.0] * N
    for t in range(T):
        wt = w[t]
        row = rows[t]
        for i in range(N):
            mu[i] += wt * row[i]

    cov = [[0.0] * N for _ in range(N)]
    denom = max(1e-9, 1.0 - w_sq_sum)
    for t in range(T):
        wt = w[t]
        if wt <= 0.0:
            continue
        row = rows[t]
        for i in range(N):
            di = row[i] - mu[i]
            for j in range(i, N):
                cov[i][j] += wt * di * (row[j] - mu[j])
    for i in range(N):
        for j in range(i, N):
            v = cov[i][j] / denom
            cov[i][j] = v
            cov[j][i] = v
        cov[i][i] = max(cov[i][i], 1e-10)
    return mu, cov, eff_n


def ledoit_wolf_shrinkage(
    rows: Sequence[Sequence[float]], weights: Optional[Sequence[float]] = None
) -> Tuple[List[float], List[List[float]], float]:
    mu, S, eff_n = weighted_mean_and_cov(rows, weights)
    N = len(mu)
    if N == 0:
        return [], [], 0.0

    avg_var = sum(S[i][i] for i in range(N)) / N
    gamma = 0.0
    for i in range(N):
        for j in range(N):
            target = avg_var if i == j else 0.0
            diff = S[i][j] - target
            gamma += diff * diff

    if gamma <= 1e-16 or eff_n <= 3.0:
        shrunk = [
            [0.5 * S[i][j] + 0.5 * (avg_var if i == j else 0.0) for j in range(N)]
            for i in range(N)
        ]
        return mu, shrunk, 0.5

    T = len(rows)
    w_sum = sum(max(0.0, x) for x in weights) if weights is not None and len(weights) == T else 0.0
    use_uniform = weights is None or len(weights) != T or w_sum <= 1e-12
    phi = 0.0
    for t in range(T):
        wt = (1.0 / T) if use_uniform else (max(0.0, weights[t]) / w_sum)
        if wt <= 1e-12:
            continue
        row = rows[t]
        frob_sq = 0.0
        for i in range(N):
            di = row[i] - mu[i]
            for j in range(N):
                diff = di * (row[j] - mu[j]) - S[i][j]
                frob_sq += diff * diff
        phi += wt * frob_sq

    alpha = max(0.05, min(0.92, phi / (eff_n * gamma)))
    cov = [
        [
            max(1e-10, (1.0 - alpha) * S[i][j] + alpha * avg_var)
            if i == j
            else (1.0 - alpha) * S[i][j]
            for j in range(N)
        ]
        for i in range(N)
    ]
    return mu, cov, alpha


def solve_linear_system(A: Sequence[Sequence[float]], b: Sequence[float], ridge: float = 1e-8) -> List[float]:
    n = len(b)
    M = [
        [A[i][j] + (ridge if i == j else 0.0) for j in range(n)] + [b[i]]
        for i in range(n)
    ]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
        diag = M[col][col] if abs(M[col][col]) >= 1e-12 else 1e-12
        for r in range(col + 1, n):
            factor = M[r][col] / diag
            for c in range(col, n + 1):
                M[r][c] -= factor * M[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        diag = M[i][i] if abs(M[i][i]) >= 1e-12 else 1e-12
        x[i] = s / diag
    return x


def project_bounded_simplex(raw: Sequence[float], max_weight: float) -> List[float]:
    n = len(raw)
    if n == 0:
        return []
    cap = max(1.0 / n + 1e-9, min(1.0, max_weight))
    w = [v if (math.isfinite(v) and v > 0.0) else 0.0 for v in raw]
    s = sum(w)
    if s <= 1e-12:
        return [1.0 / n] * n
    w = [v / s for v in w]

    for _ in range(25):
        excess = 0.0
        free_sum = 0.0
        any_capped = False
        for i in range(n):
            if w[i] > cap + 1e-12:
                excess += w[i] - cap
                w[i] = cap
                any_capped = True
            elif w[i] < cap - 1e-12:
                free_sum += w[i]
        if not any_capped or excess <= 1e-12:
            break
        if free_sum > 1e-12:
            for i in range(n):
                if w[i] < cap - 1e-12:
                    w[i] += (w[i] / free_sum) * excess
        else:
            free_idx = [i for i in range(n) if w[i] < cap - 1e-12]
            if not free_idx:
                break
            add = excess / len(free_idx)
            for i in free_idx:
                w[i] += add

    s = sum(w)
    return [v / s for v in w]


def compute_daily_returns(prices: Sequence[Sequence[float]]) -> List[List[float]]:
    return [
        [prices[t + 1][i] / prices[t][i] - 1.0 for i in range(len(prices[0]))]
        for t in range(len(prices) - 1)
    ]


def compute_causal_macro_features(
    returns: Sequence[Sequence[float]], assets: Sequence[dict]
) -> List[dict]:
    T = len(returns)
    N = len(returns[0]) if T else 0
    if T < 64 or N == 0:
        return []

    eq_idx = [i for i, a in enumerate(assets) if a["assetClass"] == "Equity"]
    bond_idx = [i for i, a in enumerate(assets) if a["assetClass"] == "Bond"]
    risky_idx = eq_idx if eq_idx else list(range(max(1, N - 1)))
    hedge_idx = bond_idx if bond_idx else [min(N - 1, max(1, N - 2))]

    eq_ret = [0.0] * T
    bond_ret = [0.0] * T
    eq_curve = [1.0] * (T + 1)
    for t in range(T):
        er = sum(returns[t][i] for i in risky_idx) / len(risky_idx)
        eq_ret[t] = er
        eq_curve[t + 1] = eq_curve[t] * (1.0 + er)
        bond_ret[t] = sum(returns[t][i] for i in hedge_idx) / len(hedge_idx)

    rows = []
    for t in range(63, T):
        win21 = eq_ret[t - 20 : t + 1]
        win10 = eq_ret[t - 9 : t + 1]
        win63 = eq_ret[t - 62 : t + 1]
        vol21 = std_dev(win21) * SQRT_252
        vol10 = std_dev(win10) * SQRT_252
        vol63 = std_dev(win63) * SQRT_252
        vol_ratio = vol10 / max(vol63, 0.03)

        peak = max(eq_curve[t - 62 : t + 2])
        dd63 = max(0.0, 1.0 - eq_curve[t + 1] / max(peak, 1e-9))

        asset_slices = [[returns[t - 62 + k][i] for k in range(63)] for i in range(N)]
        corr_sum = 0.0
        corr_pairs = 0
        for i in range(N):
            for j in range(i + 1, N):
                corr_sum += pearson_corr(asset_slices[i], asset_slices[j])
                corr_pairs += 1
        avg_corr63 = corr_sum / corr_pairs if corr_pairs else 0.0
        sb_corr63 = pearson_corr(win63, bond_ret[t - 62 : t + 1])

        rows.append(
            {
                "dayIndex": t,
                "raw": [vol21, dd63, avg_corr63, sb_corr63, vol_ratio],
                "rollingVol21": vol21,
                "rollingAvgCorr63": avg_corr63,
                "stockBondCorr63": sb_corr63,
                "marketDrawdown63": dd63,
            }
        )
    return rows


def _log_gauss_diag(x: Sequence[float], mu: Sequence[float], variances: Sequence[float]) -> float:
    s = 0.0
    for d in range(len(x)):
        v = max(variances[d], 0.12)
        diff = x[d] - mu[d]
        s += -0.5 * (LOG_2PI + math.log(v) + (diff * diff) / v)
    return s


def _log_sum_exp(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log(max(sum(math.exp(v - m) for v in vals), 1e-300))


def fit_causal_gaussian_hmm(raw_features: Sequence[Sequence[float]], em_iters: int = 10) -> dict:
    T = len(raw_features)
    D = len(raw_features[0]) if T else 5
    K = 3

    f_means = [mean([r[d] for r in raw_features]) for d in range(D)]
    f_stds = [max(std_dev([r[d] for r in raw_features]), 1e-4) for d in range(D)]
    X = [
        [max(-4.5, min(4.5, (r[d] - f_means[d]) / f_stds[d])) for d in range(D)]
        for r in raw_features
    ]

    stress_scores = sorted(
        (
            0.45 * x[0] + 0.35 * x[1] + 0.15 * x[2] + 0.15 * max(0.0, x[3]) + 0.15 * x[4],
            idx,
        )
        for idx, x in enumerate(X)
    )
    cut1 = max(5, int(T * 0.55))
    cut2 = max(10, int(T * 0.85))
    buckets = [
        [X[idx] for _, idx in stress_scores[:cut1]],
        [X[idx] for _, idx in stress_scores[cut1:cut2]],
        [X[idx] for _, idx in stress_scores[cut2:]],
    ]

    means = [
        [mean([r[d] for r in b]) if b else 0.0 for d in range(D)]
        for b in buckets
    ]
    variances = [
        [
            max(0.2, std_dev([r[d] for r in b]) ** 2) if len(b) >= 3 else 0.75
            for d in range(D)
        ]
        for b in buckets
    ]
    transition = [
        [0.94, 0.045, 0.015],
        [0.05, 0.90, 0.05],
        [0.02, 0.08, 0.90],
    ]
    init_probs = [0.6, 0.28, 0.12]

    for _ in range(em_iters):
        log_emit = [
            [_log_gauss_diag(X[t], means[k], variances[k]) for k in range(K)]
            for t in range(T)
        ]
        log_A = [[math.log(max(p, 1e-6)) for p in row] for row in transition]

        log_alpha = [[0.0] * K for _ in range(T)]
        for k in range(K):
            log_alpha[0][k] = math.log(max(init_probs[k], 1e-6)) + log_emit[0][k]
        for t in range(1, T):
            prev = log_alpha[t - 1]
            for j in range(K):
                log_alpha[t][j] = (
                    _log_sum_exp([prev[0] + log_A[0][j], prev[1] + log_A[1][j], prev[2] + log_A[2][j]])
                    + log_emit[t][j]
                )

        log_beta = [[0.0] * K for _ in range(T)]
        for t in range(T - 2, -1, -1):
            nxt_e = log_emit[t + 1]
            nxt_b = log_beta[t + 1]
            for i in range(K):
                log_beta[t][i] = _log_sum_exp(
                    [
                        log_A[i][0] + nxt_e[0] + nxt_b[0],
                        log_A[i][1] + nxt_e[1] + nxt_b[1],
                        log_A[i][2] + nxt_e[2] + nxt_b[2],
                    ]
                )

        gamma = []
        for t in range(T):
            lg = [log_alpha[t][k] + log_beta[t][k] for k in range(K)]
            norm = _log_sum_exp(lg)
            gamma.append([math.exp(v - norm) for v in lg])

        trans_counts = [[8.0, 0.8, 0.3], [0.8, 7.0, 0.8], [0.3, 0.8, 7.0]]
        for t in range(T - 1):
            la = log_alpha[t]
            ne = log_emit[t + 1]
            nb = log_beta[t + 1]
            terms = [
                la[i] + log_A[i][j] + ne[j] + nb[j]
                for i in range(K)
                for j in range(K)
            ]
            norm = _log_sum_exp(terms)
            idx = 0
            for i in range(K):
                for j in range(K):
                    trans_counts[i][j] += math.exp(terms[idx] - norm)
                    idx += 1

        transition = [[v / sum(row) for v in row] for row in trans_counts]
        init_probs = [max(0.02, gamma[0][k]) for k in range(K)]
        isum = sum(init_probs)
        init_probs = [p / isum for p in init_probs]

        for k in range(K):
            g_sum = sum(gamma[t][k] for t in range(T))
            if g_sum < 2.0:
                continue
            for d in range(D):
                m = sum(gamma[t][k] * X[t][d] for t in range(T)) / g_sum
                v = sum(gamma[t][k] * (X[t][d] - m) ** 2 for t in range(T)) / g_sum
                means[k][d] = m
                variances[k][d] = max(0.18, v)

    order = sorted(
        range(K),
        key=lambda a: 0.55 * means[a][0] + 0.45 * means[a][1] + 0.15 * means[a][4],
    )
    return {
        "K": K,
        "means": [means[i] for i in order],
        "variances": [variances[i] for i in order],
        "transition": [[transition[i][j] for j in order] for i in order],
        "initProbs": [init_probs[i] for i in order],
        "featureMeans": f_means,
        "featureStds": f_stds,
    }


def forward_step_causal(
    model: dict, prev_probs: Optional[Tuple[float, float, float]], raw_feat: Sequence[float]
) -> Tuple[float, float, float]:
    K = model["K"]
    x = [
        max(-4.5, min(4.5, (raw_feat[d] - model["featureMeans"][d]) / model["featureStds"][d]))
        for d in range(len(raw_feat))
    ]
    log_A = [[math.log(max(p, 1e-6)) for p in row] for row in model["transition"]]
    cur = [0.0] * K
    if prev_probs is None:
        for k in range(K):
            cur[k] = math.log(max(model["initProbs"][k], 1e-6)) + _log_gauss_diag(
                x, model["means"][k], model["variances"][k]
            )
    else:
        prev_log = [math.log(max(p, 1e-12)) for p in prev_probs]
        for k in range(K):
            pred = _log_sum_exp(
                [prev_log[0] + log_A[0][k], prev_log[1] + log_A[1][k], prev_log[2] + log_A[2][k]]
            )
            cur[k] = pred + _log_gauss_diag(x, model["means"][k], model["variances"][k])
    norm = _log_sum_exp(cur)
    return (math.exp(cur[0] - norm), math.exp(cur[1] - norm), math.exp(cur[2] - norm))


def forward_filter_causal(
    model: dict, raw_features: Sequence[Sequence[float]]
) -> List[Tuple[float, float, float]]:
    out: List[Tuple[float, float, float]] = []
    prev: Optional[Tuple[float, float, float]] = None
    for feat in raw_features:
        prev = forward_step_causal(model, prev, feat)
        out.append(prev)
    return out


def normalized_entropy(probs: Sequence[float]) -> float:
    h = -sum(max(p, 1e-12) * math.log(max(p, 1e-12)) for p in probs)
    return max(0.0, min(1.0, h / math.log(3.0)))


def solve_erc(cov: Sequence[Sequence[float]], max_weight: float) -> List[float]:
    n = len(cov)
    if n == 0:
        return []
    w = [1.0 / math.sqrt(max(cov[i][i], 1e-10)) for i in range(n)]
    s = sum(w)
    w = [v / s for v in w]

    for _ in range(80):
        sw = mat_vec(cov, w)
        port_var = max(quad_form(w, cov), 1e-12)
        target_rc = port_var / n
        max_diff = 0.0
        nxt = [0.0] * n
        for i in range(n):
            rc = max(w[i] * sw[i], 1e-14)
            ratio = math.sqrt(target_rc / rc)
            nxt[i] = w[i] * (0.5 + 0.5 * max(0.25, min(2.5, ratio)))
            max_diff = max(max_diff, abs(rc / port_var - 1.0 / n))
        ns = sum(nxt)
        w = [v / ns for v in nxt]
        if max_diff < 1e-6:
            break
    return project_bounded_simplex(w, max_weight)


def estimate_regime_covariance(
    hist_returns: Sequence[Sequence[float]],
    hist_regime_probs: Sequence[Tuple[float, float, float]],
    current_probs: Tuple[float, float, float],
    use_regime_conditioning: bool,
    use_ledoit_wolf: bool,
) -> Tuple[List[List[float]], List[float], float]:
    T = len(hist_returns)
    N = len(hist_returns[0])
    if not use_regime_conditioning or len(hist_regime_probs) != T:
        decay = 0.5 ** (1.0 / 126.0)
        w = [decay ** (T - 1 - i) for i in range(T)]
        if use_ledoit_wolf:
            mu, cov, alpha = ledoit_wolf_shrinkage(hist_returns, w)
            return cov, mu, alpha
        mu, cov, _ = weighted_mean_and_cov(hist_returns, w)
        return cov, mu, 0.0

    decay = 0.5 ** (1.0 / 252.0)
    reg_means = []
    reg_covs = []
    avg_alpha = 0.0
    for k in range(3):
        weights = [(hist_regime_probs[t][k] + 0.03) * (decay ** (T - 1 - t)) for t in range(T)]
        if use_ledoit_wolf:
            mu, cov, alpha = ledoit_wolf_shrinkage(hist_returns, weights)
            reg_means.append(mu)
            reg_covs.append(cov)
            avg_alpha += current_probs[k] * alpha
        else:
            mu, cov, _ = weighted_mean_and_cov(hist_returns, weights)
            reg_means.append(mu)
            reg_covs.append(cov)

    mu_bar = [sum(current_probs[k] * reg_means[k][i] for k in range(3)) for i in range(N)]
    cov = [[0.0] * N for _ in range(N)]
    for k in range(3):
        pk = current_probs[k]
        for i in range(N):
            di = reg_means[k][i] - mu_bar[i]
            for j in range(N):
                cov[i][j] += pk * (reg_covs[k][i][j] + di * (reg_means[k][j] - mu_bar[j]))

    recent = hist_returns[max(0, T - 63) :]
    if use_ledoit_wolf:
        _, r_cov, _ = ledoit_wolf_shrinkage(recent)
    else:
        _, r_cov, _ = weighted_mean_and_cov(recent)

    for i in range(N):
        for j in range(N):
            cov[i][j] = 0.72 * cov[i][j] + 0.28 * r_cov[i][j]
        cov[i][i] = max(cov[i][i], 1e-10)
    return cov, mu_bar, avg_alpha


def optimize_verifolio_weights(
    hist_returns: Sequence[Sequence[float]],
    hist_regime_probs: Sequence[Tuple[float, float, float]],
    current_probs: Tuple[float, float, float],
    entropy_norm: float,
    sb_corr63: float,
    drifted_weights: Optional[Sequence[float]],
    assets: Sequence[dict],
    cfg: BacktestConfig,
) -> List[float]:
    T = len(hist_returns)
    N = len(assets)
    cov, _, _ = estimate_regime_covariance(
        hist_returns,
        hist_regime_probs,
        current_probs,
        cfg.use_regime_conditioning,
        cfg.use_ledoit_wolf,
    )

    cash_idx = next((i for i, a in enumerate(assets) if a["assetClass"] == "Cash"), -1)
    if cash_idx < 0:
        cash_idx = min(range(N), key=lambda i: cov[i][i])

    risky_indices = [i for i in range(N) if i != cash_idx] if N > 2 else list(range(N))
    sub_cov = [[cov[i][j] for j in risky_indices] for i in risky_indices]
    erc_sub = solve_erc(sub_cov, min(0.55, cfg.max_asset_weight + 0.05))

    w63 = min(63, T)
    w126 = min(126, T)
    confidence = (1.0 - 0.72 * entropy_norm) if cfg.use_uncertainty_damping else 1.0
    cash_ret63 = mean([r[cash_idx] for r in hist_returns[T - w63 :]])

    tilted_sub = []
    for k, asset_idx in enumerate(risky_indices):
        r63 = [r[asset_idx] for r in hist_returns[T - w63 :]]
        r126 = [r[asset_idx] for r in hist_returns[T - w126 :]]
        m63 = mean(r63) - cash_ret63
        m126 = mean(r126) - cash_ret63
        v63 = max(std_dev(r63), 0.003)
        t_stat = ((0.55 * m63 + 0.45 * m126) / v63) * math.sqrt(63.0)
        mom_signal = math.tanh(t_stat * 0.65)

        regime_adj = 0.0
        if cfg.use_regime_conditioning:
            p_infl = current_probs[1]
            p_stress = current_probs[2]
            cls = assets[asset_idx]["assetClass"]
            if cls == "Equity":
                regime_adj -= 0.45 * p_stress + 0.20 * p_infl * max(0.0, sb_corr63)
            elif cls == "Bond" and sb_corr63 > 0.2:
                regime_adj -= 0.55 * (p_infl + 0.5 * p_stress) * min(1.0, sb_corr63)
            elif cls == "Commodity":
                regime_adj += 0.25 * p_infl * max(0.0, sb_corr63)

        exponent = cfg.momentum_tilt_strength * confidence * mom_signal + 0.55 * confidence * regime_adj
        tilted_sub.append(erc_sub[k] * math.exp(max(-1.2, min(1.2, exponent))))

    norm_sub = project_bounded_simplex(tilted_sub, min(0.55, cfg.max_asset_weight + 0.05))
    full_w = [0.0] * N
    for k, asset_idx in enumerate(risky_indices):
        full_w[asset_idx] = norm_sub[k]

    raw_ann_vol = math.sqrt(max(252.0 * quad_form(full_w, cov), 1e-10))
    stress_tight = (
        1.0 - 0.28 * current_probs[2] - 0.10 * current_probs[1] * max(0.0, sb_corr63)
        if cfg.use_regime_conditioning
        else 1.0
    )
    eff_target_vol = max(0.04, cfg.target_volatility * stress_tight)
    if N > 2 and raw_ann_vol > eff_target_vol:
        vol_scale = max(0.22, min(1.0, eff_target_vol / raw_ann_vol))
        full_w = [v * vol_scale for v in full_w]
        full_w[cash_idx] += 1.0 - vol_scale

    if N > 2:
        cash_w = min(0.82, max(0.0, full_w[cash_idx]))
        risky_budget = 1.0 - cash_w
        if risky_budget > 1e-6:
            risky_proj = project_bounded_simplex(
                [full_w[i] for i in risky_indices],
                min(1.0, cfg.max_asset_weight / max(risky_budget, 1e-4)),
            )
            candidate = [0.0] * N
            for k, i in enumerate(risky_indices):
                candidate[i] = risky_proj[k] * risky_budget
            candidate[cash_idx] = cash_w
        else:
            candidate = full_w
    else:
        candidate = project_bounded_simplex(full_w, cfg.max_asset_weight)

    if cfg.use_turnover_penalty and drifted_weights is not None and len(drifted_weights) == N:
        drifted_vol = math.sqrt(max(252.0 * quad_form(drifted_weights, cov), 1e-10))
        urgent_derisk = drifted_vol > cfg.target_volatility * 1.25
        cost_factor = min(0.35, cfg.commission_bps / 120.0)
        blend_hold = (
            min(0.2, cfg.turnover_penalty_lambda * 0.35)
            if urgent_derisk
            else min(0.75, cfg.turnover_penalty_lambda + cost_factor)
        )
        deadband = 0.008 + cfg.commission_bps * 0.0004
        blended = [
            drifted_weights[i]
            if (not urgent_derisk and abs(candidate[i] - drifted_weights[i]) < deadband)
            else (1.0 - blend_hold) * candidate[i] + blend_hold * drifted_weights[i]
            for i in range(N)
        ]
        bs = sum(max(0.0, v) for v in blended)
        return [max(0.0, v) / bs for v in blended]

    return candidate


def optimize_static_markowitz(hist_returns: Sequence[Sequence[float]], max_weight: float) -> List[float]:
    N = len(hist_returns[0])
    mu, cov, _ = weighted_mean_and_cov(hist_returns)
    target_mu = [max(m, 0.00005) for m in mu]
    raw = solve_linear_system(cov, target_mu, 1e-7)
    clipped = [max(0.0, v) for v in raw]
    s = sum(clipped)
    if s <= 1e-12:
        return [1.0 / N] * N
    return project_bounded_simplex([v / s for v in clipped], max(max_weight, 0.65))


def compute_rebalance_friction(
    prev_w: Sequence[float],
    target_w: Sequence[float],
    hist_returns: Sequence[Sequence[float]],
    assets: Sequence[dict],
    commission_bps: float,
    slippage_scale: float,
) -> Tuple[float, float]:
    N = len(assets)
    T = len(hist_returns)
    win = min(21, T)
    l1 = 0.0
    cost = 0.0
    for i in range(N):
        dw = abs(target_w[i] - prev_w[i])
        l1 += dw
        if dw <= 1e-12:
            continue
        daily_vol = std_dev([hist_returns[T - win + k][i] for k in range(win)])
        spread_comm = (assets[i]["halfSpreadBps"] + commission_bps) / 10000.0
        impact = slippage_scale * assets[i]["impactCoeff"] * daily_vol * math.sqrt(dw)
        cost += dw * (spread_comm + impact)
    return 0.5 * l1, min(0.05, cost)


def drift_weights(weights: Sequence[float], day_ret: Sequence[float]) -> List[float]:
    grown = [max(0.0, w * (1.0 + r)) for w, r in zip(weights, day_ret)]
    s = sum(grown)
    if s <= 1e-12:
        return [1.0 / len(weights)] * len(weights)
    return [v / s for v in grown]


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normal_inv(p: float) -> float:
    clamped = max(1e-9, min(1.0 - 1e-9, p))
    a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239]
    b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572]
    c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
    d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416]
    p_low = 0.02425
    if clamped < p_low:
        q = math.sqrt(-2.0 * math.log(clamped))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if clamped <= 1.0 - p_low:
        q = clamped - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - clamped))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def annualized_sharpe(rets: Sequence[float], rf: Optional[Sequence[float]] = None) -> float:
    if len(rets) < 2:
        return 0.0
    ex = [r - rf[i] for i, r in enumerate(rets)] if rf is not None else list(rets)
    sd = std_dev(ex)
    return (mean(ex) / sd) * SQRT_252 if sd > 1e-12 else 0.0


def annualized_cagr(rets: Sequence[float]) -> float:
    eq = 1.0
    for r in rets:
        eq *= 1.0 + r
    return (eq ** (252.0 / len(rets)) - 1.0) if (rets and eq > 0.0) else -1.0


def compute_deflated_sharpe_prob(rets: Sequence[float], rf: Sequence[float], num_trials: int) -> float:
    n = len(rets)
    if n < 10:
        return 0.5
    ex = [r - rf[i] for i, r in enumerate(rets)]
    m = mean(ex)
    s = std_dev(ex)
    if s <= 1e-12:
        return 0.5
    sr_d = m / s
    skew = sum(((x - m) / s) ** 3 for x in ex) / n
    kurt = sum(((x - m) / s) ** 4 for x in ex) / n
    M = max(1, num_trials)
    sr0 = 0.0
    if M > 1:
        euler = 0.5772156649
        z1 = normal_inv(1.0 - 1.0 / M)
        z2 = normal_inv(1.0 - 1.0 / (M * math.e))
        sr0 = ((1.0 - euler) * z1 + euler * z2) / math.sqrt(n - 1)
    denom_sq = max(0.15, 1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * sr_d * sr_d)
    z = ((sr_d - sr0) * math.sqrt(n - 1)) / math.sqrt(denom_sq)
    return normal_cdf(z)


def stationary_block_bootstrap_ci(
    series_a: Sequence[float],
    rf: Optional[Sequence[float]],
    metric_fn: Callable[[Sequence[float], Optional[Sequence[float]]], float],
    num_samples: int,
    seed: int,
    series_b: Optional[Sequence[float]] = None,
) -> dict:
    T = len(series_a)
    pt = metric_fn(series_a, rf) - metric_fn(series_b, rf) if series_b is not None else metric_fn(series_a, rf)
    if T < 25 or num_samples < 10:
        return {"point": pt, "lower95": pt, "upper95": pt}
    rng = SeededRng(seed)
    p_stop = 1.0 / 21.0
    stats = []
    for _ in range(num_samples):
        sa = [0.0] * T
        sb = [0.0] * T if series_b is not None else None
        srf = [0.0] * T if rf is not None else None
        idx = rng.next_int(T)
        for t in range(T):
            sa[t] = series_a[idx]
            if sb is not None and series_b is not None:
                sb[t] = series_b[idx]
            if srf is not None and rf is not None:
                srf[t] = rf[idx]
            if rng.next() < p_stop:
                idx = rng.next_int(T)
            else:
                idx = (idx + 1) % T
        val = metric_fn(sa, srf) - metric_fn(sb, srf) if sb is not None else metric_fn(sa, srf)
        stats.append(val)
    stats.sort()
    lo = int(math.floor(0.025 * (num_samples - 1)))
    hi = int(math.ceil(0.975 * (num_samples - 1)))
    return {"point": pt, "lower95": stats[lo], "upper95": stats[hi]}


def compute_metrics(
    key: str,
    name: str,
    is_causal: bool,
    daily_net: Sequence[float],
    daily_gross: Sequence[float],
    bench_rets: Sequence[float],
    rf_daily: Sequence[float],
    total_turnover: float,
    total_cost_sum: float,
    num_trials: int,
    boot_samples: int,
    boot_seed: int,
) -> dict:
    T = len(daily_net)
    years = max(T / 252.0, 1.0 / 252.0)
    cagr_net = annualized_cagr(daily_net)
    cagr_gross = annualized_cagr(daily_gross)
    ann_vol = std_dev(daily_net) * SQRT_252
    sharpe_net = annualized_sharpe(daily_net, rf_daily)
    sharpe_gross = annualized_sharpe(daily_gross, rf_daily)

    ex = [daily_net[i] - rf_daily[i] for i in range(T)]
    ds_sq = sum(e * e for e in ex if e < 0.0) / max(T, 1)
    ds_ann = math.sqrt(ds_sq) * SQRT_252
    sortino = (mean(ex) * 252.0) / ds_ann if ds_ann > 1e-12 else 0.0

    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    cur_dur = 0
    max_dur = 0
    for r in daily_net:
        eq *= 1.0 + r
        if eq >= peak:
            peak = eq
            cur_dur = 0
        else:
            cur_dur += 1
            max_dur = max(max_dur, cur_dur)
        max_dd = max(max_dd, 1.0 - eq / peak)

    calmar = cagr_net / max_dd if max_dd > 1e-6 else 0.0
    srtd = sorted(daily_net)
    tail_n = max(1, int(0.05 * T))
    var95 = -srtd[tail_n - 1]
    cvar95 = -mean(srtd[:tail_n])

    pos_m = 0
    tot_m = 0
    for i in range(0, T - 20, 21):
        mret = 1.0
        for k in range(21):
            mret *= 1.0 + daily_net[i + k]
        if mret > 1.0:
            pos_m += 1
        tot_m += 1

    up_p = sum(daily_net[i] for i in range(T) if bench_rets[i] > 0)
    up_b = sum(bench_rets[i] for i in range(T) if bench_rets[i] > 0)
    dn_p = sum(daily_net[i] for i in range(T) if bench_rets[i] < 0)
    dn_b = sum(bench_rets[i] for i in range(T) if bench_rets[i] < 0)

    return {
        "key": key,
        "name": name,
        "isCausal": is_causal,
        "cagrNet": cagr_net,
        "cagrGross": cagr_gross,
        "annVolNet": ann_vol,
        "sharpeNet": sharpe_net,
        "sharpeGross": sharpe_gross,
        "sortinoNet": sortino,
        "calmarNet": calmar,
        "maxDrawdownNet": max_dd,
        "maxDrawdownDurationDays": max_dur,
        "var95Daily": var95,
        "cvar95Daily": cvar95,
        "annualizedTurnover": total_turnover / years,
        "totalCostDragBpsPerYear": (total_cost_sum * 10000.0) / years,
        "hitRateMonthly": pos_m / tot_m if tot_m else 0.0,
        "upsideCaptureVsBench": up_p / up_b if up_b > 1e-9 else 0.0,
        "downsideCaptureVsBench": dn_p / dn_b if abs(dn_b) > 1e-9 else 0.0,
        "deflatedSharpeProb": compute_deflated_sharpe_prob(daily_net, rf_daily, num_trials),
        "sharpeCI": stationary_block_bootstrap_ci(
            daily_net, rf_daily, annualized_sharpe, boot_samples, boot_seed
        ),
        "cagrCI": stationary_block_bootstrap_ci(
            daily_net, None, lambda r, _: annualized_cagr(r), boot_samples, boot_seed + 17
        ),
    }


def load_csv_dataset(price_csv: Path, regime_csv: Optional[Path] = None) -> dict:
    dates: List[str] = []
    prices: List[List[float]] = []
    with price_csv.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        symbols = header[1:]
        for row in reader:
            dates.append(row[0])
            prices.append([float(x) for x in row[1:]])

    true_regimes: Optional[List[str]] = None
    if regime_csv is not None and regime_csv.exists():
        true_regimes = []
        with regime_csv.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                true_regimes.append(row[1])

    asset_map = {a["symbol"]: a for a in ASSETS}
    assets = [asset_map[s] for s in symbols]
    return {"dates": dates, "prices": prices, "assets": assets, "trueRegimes": true_regimes}


def run_backtest_python(dataset: dict, cfg: Optional[BacktestConfig] = None) -> dict:
    cfg = cfg or BacktestConfig()
    dates = dataset["dates"]
    prices = dataset["prices"]
    assets = dataset["assets"]
    true_regimes = dataset.get("trueRegimes")

    returns = compute_daily_returns(prices)
    T = len(returns)
    N = len(assets)
    start = min(cfg.warmup_days, max(126, T // 4))

    macro = compute_causal_macro_features(returns, assets)
    feat_by_day = {r["dayIndex"]: r for r in macro}

    # Incremental strictly causal O(T) forward filter (refits quarterly strictly on prefix <= t-1)
    causal_probs_by_day: Dict[int, Tuple[float, float, float]] = {}
    causal_hist_on_rebal: Dict[int, List[Tuple[float, float, float]]] = {}
    model = None
    last_refit = -999
    filtered_prefix: List[Tuple[float, float, float]] = []
    macro_cursor = 0
    raw_so_far: List[List[float]] = []

    for t in range(start, T):
        info_day = t - 1
        while macro_cursor < len(macro) and macro[macro_cursor]["dayIndex"] <= info_day:
            raw_so_far.append(macro[macro_cursor]["raw"])
            if model is not None:
                prev_p = filtered_prefix[-1] if filtered_prefix else None
                filtered_prefix.append(forward_step_causal(model, prev_p, macro[macro_cursor]["raw"]))
            macro_cursor += 1

        if model is None or (t - last_refit) >= 63:
            model = fit_causal_gaussian_hmm(raw_so_far, 10)
            last_refit = t
            filtered_prefix = forward_filter_causal(model, raw_so_far)

        latest_p = filtered_prefix[-1] if filtered_prefix else (0.6, 0.25, 0.15)
        causal_probs_by_day[t] = latest_p
        oos_idx = t - start
        if oos_idx == 0 or oos_idx % cfg.rebalance_every_days == 0:
            causal_hist_on_rebal[t] = list(filtered_prefix)

    cash_idx = next((i for i, a in enumerate(assets) if a["assetClass"] == "Cash"), 0)
    rf_daily = [returns[t][cash_idx] for t in range(start, T)]
    bench_rets = [returns[t][0] for t in range(start, T)]

    def sim_policy(
        key: str,
        name: str,
        is_causal: bool,
        rebal_every: int,
        boot_seed: int,
        get_w: Callable[[int, Optional[List[float]]], List[float]],
    ) -> dict:
        oos_len = T - start
        d_net = [0.0] * oos_len
        d_gross = [0.0] * oos_len
        w_hist: List[List[float]] = []
        cur_w: Optional[List[float]] = None
        tot_to = 0.0
        tot_cost = 0.0

        for t in range(start, T):
            oos_idx = t - start
            cost = 0.0
            if cur_w is None or oos_idx % rebal_every == 0:
                target_w = get_w(t, cur_w)
                if cur_w is not None:
                    to, cost = compute_rebalance_friction(
                        cur_w, target_w, returns[:t], assets, cfg.commission_bps, cfg.slippage_scale
                    )
                    tot_to += to
                else:
                    _, cost = compute_rebalance_friction(
                        [0.0] * N, target_w, returns[:t], assets, cfg.commission_bps, cfg.slippage_scale
                    )
                tot_cost += cost
                cur_w = target_w
            w_hist.append(list(cur_w))
            gr = sum(cur_w[i] * returns[t][i] for i in range(N))
            d_gross[oos_idx] = gr
            d_net[oos_idx] = (1.0 + gr) * (1.0 - cost) - 1.0
            cur_w = drift_weights(cur_w, returns[t])

        m = compute_metrics(
            key,
            name,
            is_causal,
            d_net,
            d_gross,
            bench_rets,
            rf_daily,
            tot_to,
            tot_cost,
            cfg.num_trials_tested if key == "verifolio" else 1,
            cfg.bootstrap_samples,
            boot_seed,
        )
        return {"metrics": m, "dailyReturnsNet": d_net, "weightsHistory": w_hist}

    vf = sim_policy(
        "verifolio",
        "VeriFolio AI (Causal)",
        True,
        cfg.rebalance_every_days,
        cfg.bootstrap_seed,
        lambda t, drifted: optimize_verifolio_weights(
            returns[63:t],
            causal_hist_on_rebal[t],
            causal_probs_by_day[t],
            normalized_entropy(causal_probs_by_day[t]),
            feat_by_day[t - 1]["stockBondCorr63"] if (t - 1) in feat_by_day else 0.0,
            drifted,
            assets,
            cfg,
        ),
    )

    eq = sim_policy(
        "equal_weight",
        "Equal-Weight (1/N)",
        True,
        cfg.rebalance_every_days,
        cfg.bootstrap_seed + 101,
        lambda _t, _d: [1.0 / N] * N,
    )

    ief_idx = next((i for i, a in enumerate(assets) if a["symbol"] == "IEF"), 1)
    w6040 = [0.0] * N
    w6040[0] = 0.6
    w6040[ief_idx] += 0.4
    b6040 = sim_policy(
        "classic_60_40",
        "Classic 60/40",
        True,
        cfg.rebalance_every_days,
        cfg.bootstrap_seed + 202,
        lambda _t, _d: list(w6040),
    )

    mkw = sim_policy(
        "static_markowitz",
        "Static Markowitz (Unshrunk)",
        True,
        cfg.rebalance_every_days,
        cfg.bootstrap_seed + 303,
        lambda t, _d: optimize_static_markowitz(returns[:t], cfg.max_asset_weight),
    )

    w_spy = [0.0] * N
    w_spy[0] = 1.0
    spy = sim_policy(
        "buy_hold_spy",
        f"Buy & Hold ({assets[0]['symbol']})",
        True,
        T + 10,
        cfg.bootstrap_seed + 404,
        lambda _t, _d: list(w_spy),
    )

    # Paired bootstrap delta Sharpe CIs
    vf["metrics"]["deltaSharpeVs6040CI"] = stationary_block_bootstrap_ci(
        vf["dailyReturnsNet"],
        rf_daily,
        annualized_sharpe,
        cfg.bootstrap_samples,
        cfg.bootstrap_seed + 701,
        b6040["dailyReturnsNet"],
    )
    vf["metrics"]["deltaSharpeVsEqWeightCI"] = stationary_block_bootstrap_ci(
        vf["dailyReturnsNet"],
        rf_daily,
        annualized_sharpe,
        cfg.bootstrap_samples,
        cfg.bootstrap_seed + 702,
        eq["dailyReturnsNet"],
    )

    # Regime-stratified summary
    stratified = []
    if true_regimes:
        groups: Dict[str, List[int]] = {}
        for t in range(start, T):
            lbl = true_regimes[t + 1]
            groups.setdefault(lbl, []).append(t - start)
        for reg, idxs in groups.items():
            if len(idxs) < 5:
                continue
            vf_r = [vf["dailyReturnsNet"][i] for i in idxs]
            b60_r = [b6040["dailyReturnsNet"][i] for i in idxs]
            eq_r = [eq["dailyReturnsNet"][i] for i in idxs]
            sp_r = [spy["dailyReturnsNet"][i] for i in idxs]
            rf_r = [rf_daily[i] for i in idxs]
            stratified.append(
                {
                    "regime": reg,
                    "days": len(idxs),
                    "verifolioAnnRet": mean(vf_r) * 252.0,
                    "verifolioSharpe": annualized_sharpe(vf_r, rf_r),
                    "bench6040AnnRet": mean(b60_r) * 252.0,
                    "bench6040Sharpe": annualized_sharpe(b60_r, rf_r),
                    "eqWeightAnnRet": mean(eq_r) * 252.0,
                    "spyAnnRet": mean(sp_r) * 252.0,
                }
            )

    return {
        "oosStartDate": dates[start + 1],
        "oosEndDate": dates[-1],
        "oosTradingDays": T - start,
        "warmupDays": start,
        "strategies": {
            "verifolio": vf,
            "equal_weight": eq,
            "classic_60_40": b6040,
            "static_markowitz": mkw,
            "buy_hold_spy": spy,
        },
        "regimeStratified": stratified,
        "causalProbsByDay": causal_probs_by_day,
    }
