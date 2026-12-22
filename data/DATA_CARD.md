# VeriFolio Dataset Card

## Overview
VeriFolio ships three open, **CC0-1.0 (Public Domain)** reproducible CSV datasets in `data/` generated deterministically by `research/generate_datasets.py`, plus full **Bring-Your-Own-CSV** support for any public historical price file (e.g., Stooq, FRED, or Yahoo Finance exports).

## 1. Primary 10-Year Multi-Regime Benchmark (`data/market_benchmark_10y.csv`)
- **Time Span**: `2016-01-04` to `2025-09-01` (2,521 price rows = 2,520 daily return observations ≈ 10 trading years).
- **Random Seed**: `20261222` (pure Python `random.Random(20261222)` — zero external dependencies, 100% deterministic across machines).
- **Asset Universe (8 ETF-Style Multi-Asset Proxies)**:
  - Equities: `SPY` (US Large-Cap), `QQQ` (US Tech/Growth), `IWM` (US Small-Cap), `EFA` (Int'l Developed)
  - Fixed Income: `TLT` (20+ Yr Treasuries), `IEF` (7–10 Yr Treasuries)
  - Real Assets / Cash: `GLD` (Gold Bullion), `SHY` (1–3 Yr T-Bill Cash Proxy)
- **Data-Generating Process (Stylized Empirical Calibration)**:
  - **Multivariate Student-$t$ Innovations** ($\nu \in [4.2, 7.0]$) scaled to unit variance $\sqrt{(\nu-2)/\chi^2_\nu}$ to reproduce empirical heavy tails (excess kurtosis +3.3 to +8.9).
  - **GARCH(1,1) Normalized Volatility Clustering** ($\omega = 0.05, \alpha = 0.08, \beta = 0.87$) generating realistic volatility persistence (squared-return autocorrelation +0.07 to +0.17).
  - **5 Macro Regimes** modeled across a full 10-year cycle:
    1. `Expansion`: Calm growth, classic negative stock-bond correlation ($\rho_{SB} = -0.34$).
    2. `MeltUp`: Concentrated growth/tech rally, moderate vol, weakening bond hedge ($\rho_{SB} = -0.10$).
    3. `InflationShock`: 2022-style rate shock where **equities AND long bonds fall simultaneously** with **positive stock-bond correlation ($\rho_{SB} = +0.56$)** — breaking naive 60/40 hedging.
    4. `Crisis`: 2020-style liquidity crash, high vol (~39–46%), equity correlations spiking to $+0.90$, flight-to-safety bonds/gold.
    5. `Recovery`: Post-stress disinflation rebound.
- **Ground-Truth Regime Labels (`data/market_benchmark_regimes.csv`)**:
  - Used **ONLY** for post-hoc scientific validation (regime detection recall, Brier calibration score, regime-stratified performance). **NEVER** passed to the causal AI portfolio engine.

## 2. Out-of-Distribution Stress Suite (`data/stress_ood_2026.csv`)
- **Time Span**: 756 trading days (3 years, seed `20269901`).
- **Purpose**: Adversarial benchmark intentionally crafted to expose VeriFolio's lag and failure modes:
  - 260-day calm warm-up followed by a sudden **35-day Correlation→1 Exogenous Flash Crash** (stocks, bonds, AND gold all drop simultaneously), **Prolonged Stagflation**, and a sharp **Whipsaw Rally**.

## 3. Sample Custom CSV (`data/sample_custom_prices.csv`)
- Lightweight 4-asset (`SPY, TLT, GLD, SHY`) sample file judges can drag-and-drop into the browser UI to test local-only CSV ingestion.

## Why Open Calibrated Synthetic Data + Custom CSV Upload?
1. **Clean Licensing & Zero Private Data**: Avoids redistributing proprietary exchange feeds or scraping copyrighted data while including zero personal financial information.
2. **Ground-Truth Scientific Validation**: Real markets do not provide ground-truth latent regime labels; a calibrated structural benchmark lets us measure **exact regime detection lag, precision/recall, and Brier calibration** alongside out-of-sample portfolio metrics.
3. **Zero Survivorship Bias**: All 8 asset classes exist for the entire window with documented liquidity-tier spreads.
4. **Honest Limitation**: Synthetic Student-$t$ GARCH processes cannot capture every real-world microstructure event (earnings jumps, central-bank surprise announcements, market halts, ETF tracking error, or tax-lot friction). Judges should always validate on public historical CSVs via the built-in CSV uploader before drawing conclusions about real securities.
