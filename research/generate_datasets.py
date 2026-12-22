#!/usr/bin/env python3
"""
Deterministic Multi-Regime Market Dataset Generator for VeriFolio.

Generates open, CC0-licensed, reproducible synthetic multi-asset market series
calibrated to empirical stylized facts (fat-tailed Student-t innovations,
GARCH(1,1) volatility clustering, regime-dependent correlation structures
including positive stock-bond correlation during inflation/rate shocks).

Zero external dependencies: pure Python standard library.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SRC_DATA_DIR = ROOT / "src" / "data"

ASSETS = [
    {
        "symbol": "SPY",
        "name": "US Large-Cap Equities",
        "assetClass": "Equity",
        "halfSpreadBps": 1.5,
        "impactCoeff": 0.08,
        "color": "#0F766E",
    },
    {
        "symbol": "QQQ",
        "name": "US Tech & Growth",
        "assetClass": "Equity",
        "halfSpreadBps": 2.0,
        "impactCoeff": 0.10,
        "color": "#0284C7",
    },
    {
        "symbol": "IWM",
        "name": "US Small-Cap Equities",
        "assetClass": "Equity",
        "halfSpreadBps": 3.5,
        "impactCoeff": 0.16,
        "color": "#7C3AED",
    },
    {
        "symbol": "EFA",
        "name": "Int'l Developed Equities",
        "assetClass": "Equity",
        "halfSpreadBps": 3.0,
        "impactCoeff": 0.13,
        "color": "#2563EB",
    },
    {
        "symbol": "TLT",
        "name": "US 20+ Yr Treasuries",
        "assetClass": "Bond",
        "halfSpreadBps": 2.5,
        "impactCoeff": 0.12,
        "color": "#D97706",
    },
    {
        "symbol": "IEF",
        "name": "US 7-10 Yr Treasuries",
        "assetClass": "Bond",
        "halfSpreadBps": 1.5,
        "impactCoeff": 0.07,
        "color": "#EA580C",
    },
    {
        "symbol": "GLD",
        "name": "Gold Bullion",
        "assetClass": "Commodity",
        "halfSpreadBps": 2.0,
        "impactCoeff": 0.11,
        "color": "#CA8A04",
    },
    {
        "symbol": "SHY",
        "name": "US 1-3 Yr T-Bill Cash",
        "assetClass": "Cash",
        "halfSpreadBps": 0.8,
        "impactCoeff": 0.03,
        "color": "#475569",
    },
]

SYMBOLS = [a["symbol"] for a in ASSETS]


def cholesky(mat: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(mat)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = mat[i][i] - s
                if val <= 1e-12:
                    val = 1e-12
                L[i][j] = math.sqrt(val)
            else:
                L[i][j] = (mat[i][j] - s) / L[j][j]
    return L


def build_corr_matrix(
    eq_eq: float,
    eq_bond: float,
    bond_bond: float,
    eq_gold: float,
    bond_gold: float,
    cash_bond: float = 0.25,
) -> List[List[float]]:
    """Construct positive-definite 8x8 correlation matrix for [SPY,QQQ,IWM,EFA,TLT,IEF,GLD,SHY]."""
    # Indices: 0..3 equities, 4..5 bonds, 6 gold, 7 cash
    n = 8
    C = [[0.0] * n for _ in range(n)]
    for i in range(n):
        C[i][i] = 1.0
    for i in range(n):
        for j in range(i + 1, n):
            if i < 4 and j < 4:
                c = eq_eq
                if (i == 0 and j == 1) or (i == 0 and j == 2):
                    c = min(0.95, eq_eq + 0.06)
                elif j == 3:
                    c = max(0.35, eq_eq - 0.08)
            elif i < 4 and j in (4, 5):
                c = eq_bond if j == 4 else eq_bond * 0.90
            elif i in (4, 5) and j in (4, 5):
                c = bond_bond
            elif i < 4 and j == 6:
                c = eq_gold
            elif i in (4, 5) and j == 6:
                c = bond_gold
            elif j == 7:
                c = cash_bond if i in (4, 5) else (0.04 if i == 6 else -0.05)
            else:
                c = 0.0
            C[i][j] = c
            C[j][i] = c
    # Small ridge toward identity to guarantee strict positive definiteness
    for i in range(n):
        for j in range(n):
            if i != j:
                C[i][j] *= 0.97
    return C


REGIME_SPECS: Dict[str, dict] = {
    "Expansion": {
        "id": 0,
        "label": "Calm Expansion",
        "mu_ann": [0.125, 0.165, 0.115, 0.085, 0.035, 0.028, 0.055, 0.018],
        "vol_ann": [0.115, 0.155, 0.165, 0.125, 0.115, 0.055, 0.120, 0.012],
        "corr": build_corr_matrix(0.76, -0.34, 0.88, 0.06, 0.22),
        "df": 7.0,
    },
    "MeltUp": {
        "id": 1,
        "label": "Concentrated Bull Melt-Up",
        "mu_ann": [0.175, 0.255, 0.140, 0.105, 0.015, 0.020, 0.085, 0.025],
        "vol_ann": [0.145, 0.205, 0.200, 0.150, 0.130, 0.062, 0.135, 0.014],
        "corr": build_corr_matrix(0.72, -0.10, 0.85, 0.12, 0.15),
        "df": 6.0,
    },
    "InflationShock": {
        "id": 2,
        "label": "Inflation & Rate Shock",
        "mu_ann": [-0.165, -0.255, -0.200, -0.145, -0.235, -0.115, 0.045, 0.036],
        "vol_ann": [0.225, 0.295, 0.265, 0.210, 0.215, 0.105, 0.155, 0.022],
        "corr": build_corr_matrix(0.84, 0.56, 0.90, 0.14, 0.18),
        "df": 5.0,
    },
    "Crisis": {
        "id": 3,
        "label": "Crisis & Liquidity Shock",
        "mu_ann": [-0.420, -0.360, -0.520, -0.450, 0.145, 0.095, 0.110, 0.028],
        "vol_ann": [0.390, 0.420, 0.460, 0.370, 0.230, 0.110, 0.205, 0.018],
        "corr": build_corr_matrix(0.90, -0.52, 0.86, 0.18, 0.32),
        "df": 4.2,
    },
    "Recovery": {
        "id": 4,
        "label": "Disinflation Recovery",
        "mu_ann": [0.155, 0.215, 0.185, 0.135, 0.055, 0.042, 0.095, 0.038],
        "vol_ann": [0.165, 0.210, 0.220, 0.170, 0.150, 0.072, 0.140, 0.015],
        "corr": build_corr_matrix(0.78, -0.12, 0.86, 0.10, 0.24),
        "df": 6.0,
    },
    "FlashCrash": {
        "id": 5,
        "label": "Exogenous Flash Crash (Corr→1)",
        "mu_ann": [-0.850, -0.920, -0.950, -0.820, -0.220, -0.090, -0.180, 0.030],
        "vol_ann": [0.550, 0.600, 0.620, 0.520, 0.280, 0.140, 0.280, 0.020],
        "corr": build_corr_matrix(0.94, 0.68, 0.90, 0.62, 0.55),
        "df": 4.0,
    },
    "Stagflation": {
        "id": 6,
        "label": "Prolonged Stagflation OOD",
        "mu_ann": [-0.120, -0.185, -0.165, -0.130, -0.190, -0.095, 0.125, 0.048],
        "vol_ann": [0.240, 0.290, 0.280, 0.225, 0.225, 0.112, 0.175, 0.020],
        "corr": build_corr_matrix(0.85, 0.62, 0.91, -0.18, -0.10),
        "df": 4.8,
    },
}


def trading_days(start: dt.date, count: int) -> List[str]:
    days: List[str] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return days


def sample_student_t_factor(rng: random.Random, df: float) -> float:
    """Return scaling factor sqrt((df - 2) / chi2(df)) so Var(t_scaled) == 1."""
    # Gamma(df/2, 2) has mean df (chi-square with df degrees of freedom)
    chi2 = rng.gammavariate(df / 2.0, 2.0)
    if chi2 < 1e-6:
        chi2 = 1e-6
    return math.sqrt((df - 2.0) / chi2)


def simulate_dataset(
    schedule: List[Tuple[str, int]],
    start_date: dt.date,
    seed: int,
) -> Tuple[List[str], List[List[float]], List[str]]:
    rng = random.Random(seed)
    total_days = sum(length for _, length in schedule)
    dates = trading_days(start_date, total_days + 1)  # +1 for initial price day 0

    n_assets = len(SYMBOLS)
    prices: List[List[float]] = [[100.0] * n_assets]
    regimes: List[str] = [schedule[0][0]]

    # Precompute Cholesky factors per regime
    chols = {k: cholesky(v["corr"]) for k, v in REGIME_SPECS.items()}

    # GARCH(1,1) normalized variance state per asset (mean 1.0)
    garch_h = [1.0] * n_assets
    garch_alpha = 0.08
    garch_beta = 0.87
    garch_omega = 1.0 - garch_alpha - garch_beta

    for reg_key, length in schedule:
        spec = REGIME_SPECS[reg_key]
        L = chols[reg_key]
        mu_d = [m / 252.0 for m in spec["mu_ann"]]
        vol_d = [v / math.sqrt(252.0) for v in spec["vol_ann"]]
        df = spec["df"]

        for _ in range(length):
            z_raw = [rng.gauss(0.0, 1.0) for _ in range(n_assets)]
            t_scale = sample_student_t_factor(rng, df)
            # Correlated standardized shocks
            eps = [0.0] * n_assets
            for i in range(n_assets):
                s = sum(L[i][j] * z_raw[j] for j in range(i + 1))
                eps[i] = s * t_scale

            prev = prices[-1]
            nxt = [0.0] * n_assets
            for i in range(n_assets):
                vol_t = vol_d[i] * math.sqrt(max(0.35, min(3.2, garch_h[i])))
                # Geometric Brownian log-return with Ito drift adjustment
                log_r = (mu_d[i] - 0.5 * vol_t * vol_t) + vol_t * eps[i]
                # Clamp extreme single-day moves at realistic circuit-breaker bounds
                log_r = max(-0.18, min(0.18, log_r))
                nxt[i] = round(prev[i] * math.exp(log_r), 4)
                # Update normalized GARCH variance
                shock_sq = min(12.0, eps[i] * eps[i])
                garch_h[i] = garch_omega + garch_alpha * shock_sq + garch_beta * garch_h[i]

            prices.append(nxt)
            regimes.append(reg_key)

    return dates, prices, regimes


def compute_empirical_moments(prices: List[List[float]]) -> Dict[str, dict]:
    n_days = len(prices) - 1
    out: Dict[str, dict] = {}
    for idx, sym in enumerate(SYMBOLS):
        rets = [(prices[t][idx] / prices[t - 1][idx]) - 1.0 for t in range(1, len(prices))]
        mean = sum(rets) / n_days
        var = sum((r - mean) ** 2 for r in rets) / (n_days - 1)
        std = math.sqrt(var)
        m3 = sum(((r - mean) / std) ** 3 for r in rets) / n_days if std > 0 else 0.0
        m4 = sum(((r - mean) / std) ** 4 for r in rets) / n_days if std > 0 else 0.0
        # Lag-1 autocorrelation of squared returns (volatility clustering check)
        sq = [r * r for r in rets]
        sq_m = sum(sq) / len(sq)
        num = sum((sq[i] - sq_m) * (sq[i - 1] - sq_m) for i in range(1, len(sq)))
        den = sum((x - sq_m) ** 2 for x in sq)
        ac1_sq = num / den if den > 0 else 0.0
        out[sym] = {
            "cagr": round((prices[-1][idx] / prices[0][idx]) ** (252.0 / n_days) - 1.0, 4),
            "annVol": round(std * math.sqrt(252.0), 4),
            "skewness": round(m3, 3),
            "excessKurtosis": round(m4 - 3.0, 3),
            "sqRetAutocorr1": round(ac1_sq, 3),
        }
    return out


def write_csv(path: Path, dates: List[str], prices: List[List[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", *SYMBOLS])
        for d, row in zip(dates, prices):
            writer.writerow([d, *[f"{v:.4f}" for v in row]])


def write_regimes_csv(path: Path, dates: List[str], regimes: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "RegimeKey", "RegimeLabel"])
        for d, r in zip(dates, regimes):
            writer.writerow([d, r, REGIME_SPECS[r]["label"]])


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SRC_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Primary 10-Year Multi-Regime Benchmark (2,520 trading days ≈ 10 years, 2016..2025)
    primary_schedule = [
        ("Expansion", 440),       # 2016 - late 2017: calm growth, negative stock-bond corr
        ("InflationShock", 64),   # late 2018-style tightening wobble
        ("MeltUp", 252),          # 2019-style concentration rally
        ("Crisis", 84),           # 2020-style liquidity crisis
        ("Recovery", 210),        # post-crisis V-rebound
        ("MeltUp", 210),          # 2021-style low-rate melt-up
        ("InflationShock", 252),  # 2022-style rate shock (+stock-bond correlation flip!)
        ("Recovery", 252),        # 2023-style disinflation recovery
        ("Expansion", 336),       # 2024-style calm expansion
        ("MeltUp", 168),          # 2025 H1 concentrated rally
        ("Crisis", 84),           # 2025 Q3 credit/growth shock
        ("Recovery", 168),        # 2025 Q4 stabilization
    ]
    assert sum(n for _, n in primary_schedule) == 2520

    dates_10y, prices_10y, regimes_10y = simulate_dataset(
        primary_schedule, dt.date(2016, 1, 4), seed=20261222
    )
    write_csv(DATA_DIR / "market_benchmark_10y.csv", dates_10y, prices_10y)
    write_regimes_csv(DATA_DIR / "market_benchmark_regimes.csv", dates_10y, regimes_10y)

    # 2. Out-of-Distribution Stress Suite (756 trading days ≈ 3 years):
    # Warm-up expansion + Sudden Flash Crash (corr->1) + Prolonged Stagflation + Whipsaw
    stress_schedule = [
        ("Expansion", 260),       # causal warm-up period
        ("FlashCrash", 35),       # sudden exogenous shock where ALL risk assets fall together
        ("Stagflation", 240),     # prolonged stagflation (stocks & bonds fall, gold/cash hold)
        ("MeltUp", 110),          # sharp whipsaw rally (tests lag & opportunity cost)
        ("Stagflation", 111),     # second inflation wave
    ]
    assert sum(n for _, n in stress_schedule) == 756

    dates_ood, prices_ood, regimes_ood = simulate_dataset(
        stress_schedule, dt.date(2026, 1, 2), seed=20269901
    )
    write_csv(DATA_DIR / "stress_ood_2026.csv", dates_ood, prices_ood)
    write_regimes_csv(DATA_DIR / "stress_ood_regimes.csv", dates_ood, regimes_ood)

    # 3. Compact 4-Asset Sample Custom CSV for judges testing Bring-Your-Own-CSV mode
    sample_cols = [0, 4, 6, 7]  # SPY, TLT, GLD, SHY
    sample_path = DATA_DIR / "sample_custom_prices.csv"
    with sample_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Date", *[SYMBOLS[i] for i in sample_cols]])
        for d, row in zip(dates_10y[::2], prices_10y[::2]):
            w.writerow([d, *[f"{row[i]:.4f}" for i in sample_cols]])

    moments_10y = compute_empirical_moments(prices_10y)
    moments_ood = compute_empirical_moments(prices_ood)

    # Emit TypeScript bundled dataset module so Browser UI & Python Research run on IDENTICAL series
    ts_payload = {
        "assets": ASSETS,
        "primary10y": {
            "id": "benchmark_10y",
            "name": "10-Year Multi-Regime Benchmark (2016–2025)",
            "description": "Calibrated synthetic 8-asset benchmark across 5 macro regimes (Expansion, Melt-Up, Inflation/Rate Shock with positive stock-bond correlation, Crisis, Recovery). Seed 20261222.",
            "seed": 20261222,
            "dates": dates_10y,
            "prices": prices_10y,
            "trueRegimes": regimes_10y,
            "empiricalMoments": moments_10y,
        },
        "stressOod": {
            "id": "stress_ood_2026",
            "name": "OOD Stress Suite: Flash Crash & Stagflation",
            "description": "Adversarial out-of-distribution stress benchmark with a sudden correlation-1 flash crash, prolonged stagflation, and whipsaw rally designed to expose model lag and failure modes. Seed 20269901.",
            "seed": 20269901,
            "dates": dates_ood,
            "prices": prices_ood,
            "trueRegimes": regimes_ood,
            "empiricalMoments": moments_ood,
        },
    }

    ts_file = SRC_DATA_DIR / "bundledDatasets.ts"
    ts_content = (
        "// AUTO-GENERATED by research/generate_datasets.py — DO NOT EDIT MANUALLY\n"
        "// Guarantees byte-for-byte identical market series between Python CLI and Web App.\n"
        "import type { BundledDatasetsPayload } from '../types/finance';\n\n"
        f"export const BUNDLED_DATASETS: BundledDatasetsPayload = {json.dumps(ts_payload, separators=(',', ':'))};\n"
    )
    ts_file.write_text(ts_content, encoding="utf-8")

    print("Generated datasets successfully:")
    print(f"  - {DATA_DIR / 'market_benchmark_10y.csv'} ({len(dates_10y)} rows)")
    print(f"  - {DATA_DIR / 'stress_ood_2026.csv'} ({len(dates_ood)} rows)")
    print(f"  - {sample_path}")
    print(f"  - {ts_file}")
    print("Empirical moments (10Y Benchmark):")
    for sym, m in moments_10y.items():
        print(
            f"  {sym:4s} CAGR={m['cagr']*100:+6.2f}%  Vol={m['annVol']*100:5.2f}%  "
            f"Skew={m['skewness']:+5.2f}  ExKurt={m['excessKurtosis']:+5.2f}  SqAC1={m['sqRetAutocorr1']:+5.2f}"
        )


if __name__ == "__main__":
    main()
