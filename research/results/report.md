# VeriFolio Reproducible Evaluation Report

- **Out-of-Sample Window**: `2016-12-22` to `2025-09-01` (2268 trading days after 252-day causal warm-up)
- **Friction Assumptions**: Asset-tier half-spread (0.8–3.5 bps) + 5 bps explicit commission + volatility-linked square-root market impact slippage
- **Causality**: Strictly causal expanding estimation; zero look-ahead bias (verified by automated future-perturbation invariance tests)
- **Repro Runtime**: 81.47s (pure Python stdlib, seed `20261222`)

## 1. Primary 10-Year Multi-Regime Benchmark (Net of Costs)

| Strategy | CAGR (Net) | Ann. Vol | Sharpe (95% Boot CI) | Sortino | Max DD | 95% CVaR (d) | Turnover/yr | Cost Drag (bps/yr) | DSR Prob |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VeriFolio AI (Causal) | +7.57% | 7.78% | 0.55 [-0.06, 1.13] | 0.80 | -12.41% | -1.12% | 70% | 12.1 | 48.8% |
| Equal-Weight (1/N) | +7.38% | 9.88% | 0.42 [-0.35, 1.00] | 0.61 | -17.53% | -1.45% | 18% | 3.8 | 89.9% |
| Classic 60/40 | +7.98% | 10.93% | 0.44 [-0.20, 1.12] | 0.63 | -20.13% | -1.63% | 13% | 2.8 | 90.7% |
| Static Markowitz (Unshrunk) | +5.16% | 5.24% | 0.34 [-0.32, 1.04] | 0.49 | -5.98% | -0.76% | 44% | 8.7 | 84.7% |
| Buy & Hold (SPY) | +7.64% | 17.36% | 0.31 [-0.34, 0.98] | 0.44 | -38.01% | -2.61% | 0% | 1.0 | 82.5% |

## 2. Regime-Stratified Breakdown (Honest Performance Across Macro States)

| Ground-Truth Regime | Days | VeriFolio Ann Ret | VeriFolio Sharpe | 60/40 Ann Ret | 60/40 Sharpe | Equal-Weight Ret | SPY Ret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Expansion | 524 | +9.61% | 1.48 | +13.68% | 1.77 | +9.62% | +18.62% |
| InflationShock | 316 | +1.31% | -0.32 | -10.95% | -1.02 | -2.38% | -15.67% |
| MeltUp | 630 | +12.08% | 1.24 | +18.90% | 1.73 | +15.16% | +25.85% |
| Crisis | 168 | -12.71% | -1.53 | -15.43% | -0.93 | -20.37% | -32.91% |
| Recovery | 630 | +10.01% | 0.83 | +9.12% | 0.51 | +10.86% | +7.23% |

## 3. Ablation Study

| Variant | CAGR (Net) | Ann. Vol | Sharpe | Max DD | Turnover/yr | Delta Sharpe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VeriFolio AI | +7.57% | 7.78% | 0.55 | -12.41% | 70% | +0.00 |
| w/o Regime Conditioning | +7.58% | 8.55% | 0.50 | -13.97% | 25% | -0.04 |
| w/o Ledoit-Wolf Shrinkage | +7.61% | 7.66% | 0.56 | -12.01% | 70% | +0.01 |
| w/o Entropy Uncertainty Damping | +7.57% | 7.78% | 0.55 | -12.41% | 71% | +0.00 |
| w/o Turnover Friction Penalty | +7.58% | 7.81% | 0.54 | -11.39% | 104% | -0.00 |
| w/o Momentum Tilt (Pure ERC + Vol) | +7.76% | 7.68% | 0.57 | -11.26% | 65% | +0.03 |

## 4. Transaction Cost Sensitivity (Net Sharpe)

| Commission (bps) | VeriFolio Sharpe | VeriFolio CAGR | 60/40 Sharpe | Equal-Weight Sharpe | Markowitz Sharpe |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.56 | +7.69% | 0.44 | 0.43 | 0.35 |
| 5 | 0.55 | +7.57% | 0.44 | 0.42 | 0.34 |
| 10 | 0.54 | +7.50% | 0.44 | 0.42 | 0.33 |
| 25 | 0.51 | +7.29% | 0.44 | 0.42 | 0.30 |
| 50 | 0.49 | +7.06% | 0.43 | 0.40 | 0.25 |

## 5. Out-of-Distribution Stress Suite (Flash Crash + Prolonged Stagflation)

| Strategy | CAGR (Net) | Ann. Vol | Sharpe | Max DD |
| --- | ---: | ---: | ---: | ---: |
| VeriFolio AI (Causal) | +8.54% | 8.52% | 0.48 | -6.63% |
| Equal-Weight (1/N) | +6.02% | 11.98% | 0.17 | -10.47% |
| Classic 60/40 | +4.55% | 13.72% | 0.07 | -12.27% |
| Static Markowitz (Unshrunk) | +5.51% | 4.51% | 0.22 | -3.58% |
| Buy & Hold (SPY) | +4.01% | 19.67% | 0.07 | -19.32% |
