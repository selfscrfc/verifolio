<p align="center">
  <img src="brand/verifolio-wordmark.svg" alt="VeriFolio — Verify Before You Allocate" width="640" />
</p>

<h1 align="center">VeriFolio — Regime-Aware AI Portfolio &amp; Verification Laboratory</h1>

<p align="center">
  <strong>Causal walk-forward portfolio research · Zero look-ahead bias · Explicit spread, fee &amp; slippage modeling · Honest failure-mode diagnostics</strong>
</p>

<p align="center">
  <a href="https://selfscrfc.github.io/verifolio/"><strong>Live Interactive Demo</strong></a> ·
  <a href="data/DATA_CARD.md">Dataset Card</a> ·
  <a href="research/results/report.md">Reproduced Evaluation Report</a> ·
  <a href="brand/logo-spec.md">Brand &amp; Logo Spec</a>
</p>

> **Educational Simulation Only — Not Personalized Investment Advice.**  
> VeriFolio is an open-source educational research prototype built for *AI in Finance: Investing & Financial Decisions*. It uses open CC0 calibrated multi-regime datasets (or local public CSVs uploaded in your browser), stores zero personal financial data, makes zero return guarantees, and explicitly surfaces where quantitative models fail.

---

## 1. The Problem & Intended Users

Retail investors, students, and aspiring quants are flooded with "AI investing" tools and backtests that silently hide three fatal flaws:
1. **Look-ahead bias & overfitting** — fitting regime classifiers or feature scalers across the entire timeline fabricates +0.50 to +2.00 of phantom Sharpe ratio that disappears live.
2. **Correlation breakdown in macro shifts** — classic 60/40 portfolios rely on stocks and bonds moving oppositely, yet during 2022-style inflation/rate shocks stock-bond correlation flips **positive** (`+0.55`), causing both sleeves to drop together.
3. **Zero transparency on frictions, uncertainty, and failure modes** — backtests ignore bid-ask spreads, volatility-linked slippage, turnover drag, sampling confidence intervals, and multiple-testing inflation.

**Intended Users:** Finance/CS students, independent learners, and retail investors exploring how quantitative portfolio construction behaves across macro regimes—and what to verify before trusting any AI financial output.

---

## 2. Core AI & Quantitative Architecture

Every portfolio decision on day $t$ is computed strictly from past information $\mathcal{F}_{t-1} = \{r_1, \dots, r_{t-1}\}$ (verified by automated future-perturbation unit tests):

1. **Strictly Causal Macro-Market Feature Extraction ($\mathcal{F}_{t-1}$):**
   - 21-day realized equity volatility, 63-day drawdown depth, 63-day cross-asset average pairwise correlation, 63-day stock-bond correlation $\rho_{SB}(t)$, and short-to-medium volatility acceleration ratio $\sigma_{10}/\sigma_{63}$.
   - Standardized using **expanding causal mean and standard deviation** only (never full-sample z-scoring).
2. **Online Causal 3-State Diagonal Gaussian HMM:**
   - Quarterly expanding Baum-Welch EM with sticky Dirichlet transition priors and deterministic quantile initialization (canonical state ordering: *Calm Expansion*, *Inflation / Dispersion*, *Stress / Crisis*).
   - Computes **forward-filtered posteriors** $\pi_t = P(S_t = k \mid \mathcal{F}_{t-1})$ and **normalized Shannon entropy** $H_{\text{norm}}(\pi_t) = -\frac{1}{\ln 3}\sum_k \pi_{t,k}\ln \pi_{t,k}$ as a live uncertainty signal.
3. **Analytical Ledoit-Wolf Shrinkage + Law of Total Covariance:**
   $$\hat{\Sigma}_t = \sum_{k=1}^{3} \pi_{t,k}\hat{\Sigma}_t^{(k)} + \sum_{k=1}^{3} \pi_{t,k}(\hat{\mu}_t^{(k)} - \bar{\mu}_t)(\hat{\mu}_t^{(k)} - \bar{\mu}_t)^\top$$
   blended with trailing 63-day shrunk covariance for responsive crisis adaptation.
4. **Uncertainty-Damped Equal Risk Contribution (ERC) + Adaptive Vol Targeting + L1 Friction Band:**
   - Solves long-only Equal Risk Contribution $w_i (\hat{\Sigma}_t w)_i = \frac{1}{N} w^\top \hat{\Sigma}_t w$ across risky assets.
   - Applies bounded dual-horizon trend and inflation-correlation discipline **damped by $(1 - 0.72 H_{\text{norm}}(\pi_t))$** so ambiguous regimes automatically shrink back toward diversified risk parity.
   - Scales risky exposure smoothly into T-Bill Cash (`SHY`) whenever forecast volatility exceeds the target risk budget (zero leverage).
   - Enforces a friction-aware no-trade deadband and L1 turnover blend calibrated to explicit commission bps.
5. **Explicit Friction & Slippage Model:**
   $$\text{Cost}_t = \sum_{i=1}^{N} |\Delta w_{t,i}| \left(\frac{s_i + c_{\text{comm}}}{10000} + \kappa_{\text{slip}}\,\eta_i\,\hat{\sigma}_{t-1,i}^{(21)}\sqrt{|\Delta w_{t,i}|}\right)$$
   accounting for asset-tier half-spreads (`0.8–3.5 bps`), explicit commission (`5 bps` default, swept `0–50 bps`), and volatility-scaled square-root market impact.

---

## 3. Reproducible Evaluation Results

All results below are reproduced identically (within `1e-4`, verified by automated cross-language parity tests) by both the **browser TypeScript engine** and the **zero-dependency pure-Python research pipeline** (`python3 research/reproduce.py`).

### Primary 10-Year Multi-Regime Benchmark (`2016-12-22` to `2025-09-01`, 2,268 OOS Days, Net of Costs)
*Dataset: Open CC0 8-asset benchmark (`SPY, QQQ, IWM, EFA, TLT, IEF, GLD, SHY`, seed `20261222`, 252-day causal warm-up, 5 bps commission + asset spreads + volatility slippage).*

| Strategy | CAGR (Net) | Ann. Vol | Sharpe (95% Block Boot CI) | Sortino | Max DD | 95% CVaR (1d) | Turnover/yr | Cost Drag (bps/yr) | DSR Prob |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VeriFolio AI (Causal)** | **+7.57%** | **7.78%** | **0.55** `[-0.06, 1.13]` | **0.80** | **-12.41%** | **-1.12%** | 70% | 12.1 | 48.8% *(M=12)* |
| Equal-Weight (`1/N`) | +7.38% | 9.88% | 0.42 `[-0.35, 1.00]` | 0.61 | -17.53% | -1.45% | 18% | 3.8 | 89.9% *(M=1)* |
| Classic `60/40` | +7.98% | 10.93% | 0.44 `[-0.20, 1.12]` | 0.63 | -20.13% | -1.63% | 13% | 2.8 | 90.7% *(M=1)* |
| Static Markowitz (Unshrunk) | +5.16% | 5.24% | 0.34 `[-0.32, 1.04]` | 0.49 | -5.98% | -0.76% | 44% | 8.7 | 84.7% *(M=1)* |
| Buy & Hold (`SPY`) | +7.64% | 17.36% | 0.31 `[-0.34, 0.98]` | 0.44 | -38.01% | -2.61% | 0% | 1.0 | 82.5% *(M=1)* |

### Regime-Stratified Breakdown (Honest Gains & Trade-Offs)

| Ground-Truth Macro Regime | Days | VeriFolio Ann Ret | VeriFolio Sharpe | 60/40 Ann Ret | 60/40 Sharpe | 1/N Ret | SPY Ret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **InflationShock** *(+stock-bond corr)* | 316 | **+1.31%** | **-0.32** | -10.95% | -1.02 | -2.38% | -15.67% |
| **Crisis** *(liquidity crash)* | 168 | **-12.71%** | -1.53 | -15.43% | -0.93 | -20.37% | -32.91% |
| **Recovery** | 630 | **+10.01%** | **0.83** | +9.12% | 0.51 | +10.86% | +7.23% |
| **Expansion** *(risk-on)* | 524 | +9.61% | 1.48 | +13.68% | 1.77 | +9.62% | +18.62% |
| **MeltUp** *(concentrated bull)* | 630 | +12.08% | 1.24 | +18.90% | 1.73 | +15.16% | +25.85% |

### Out-of-Distribution Adversarial Stress Suite (`data/stress_ood_2026.csv`, Flash Crash + Stagflation)

| Strategy | CAGR (Net) | Ann. Vol | Sharpe (Net) | Max DD |
| --- | ---: | ---: | ---: | ---: |
| **VeriFolio AI (Causal)** | **+8.54%** | **8.52%** | **0.48** | **-6.63%** |
| Equal-Weight (`1/N`) | +6.02% | 11.98% | 0.17 | -10.47% |
| Classic `60/40` | +4.55% | 13.72% | 0.07 | -12.27% |
| Static Markowitz | +5.51% | 4.51% | 0.22 | -3.58% |
| Buy & Hold (`SPY`) | +4.01% | 19.67% | 0.07 | -19.32% |

### Component Ablation & Cost Sensitivity Highlights
- **Regime Conditioning Matters:** Removing causal HMM regime conditioning reduces net Sharpe (`0.55 → 0.50`) and deepens Max DD (`-12.41% → -13.97%`).
- **Friction Penalty Cuts Churn:** Removing the L1 turnover band spikes annualized turnover from `70%` to `104%` (+49% extra trading churn).
- **Honest Null Finding on Momentum Tilt:** Removing the active momentum tilt (`Pure ERC + Vol`) achieves `0.57` Sharpe and `-11.26%` Max DD — demonstrating why rigorous ablations are essential rather than assuming every added ML signal helps.
- **Survives High Fees:** Even at `50 bps` explicit commission, VeriFolio maintains `0.49` net Sharpe (above `60/40` at `0.43`, `1/N` at `0.40`, and unshrunk Markowitz which drops to `0.25`).

---

## 4. Limitations, Failure Modes & What Users Should Verify

1. **Detection Lag on Sudden Shocks:** Because causal rolling features cannot look ahead, sudden Day-1 exogenous crashes hit before de-risking engages.
2. **Opportunity Cost in Bull Melt-Ups:** Volatility targeting and diversification deliberately trail 100% equities during relentless low-volatility bull rallies (`+12.08%` vs `+25.85%` SPY in `MeltUp`).
3. **Statistical Uncertainty:** Nine years of daily returns still carry wide bootstrap uncertainty (`95% CI [-0.06, 1.13]`, `DSR = 48.8%` across 12 tested configurations). Drawdown and tail-risk reductions are structurally stronger than claims of guaranteed alpha.
4. **Excluded Real-World Frictions:** Taxes (short-term capital gains, wash-sale rules), ETF expense ratios, cash borrowing costs, market halts, and dividend withholding are not modeled.
5. **Synthetic-to-Live Gap:** Bundled datasets are calibrated synthetic multi-regime series (see [`data/DATA_CARD.md`](data/DATA_CARD.md)). Always test on public real-market CSVs via the built-in local CSV uploader before drawing conclusions about real securities.

---

## 5. Setup, Run & Exact Reproduction

### Prerequisites
- **Node.js 20+** (for the interactive web lab and TypeScript test suite)
- **Python 3.9+** (pure standard library — **zero `pip` packages required**!)

### Run the Interactive Web App Locally
```bash
npm install
npm run dev
```
Open `http://localhost:5173` to explore the interactive Backtest Lab, Regime Intelligence inspector, Research Benchmarks, Failure Modes Lab, and Portfolio Diagnostic (or upload `data/sample_custom_prices.csv` or any public price CSV).

### Reproduce All Research Tables & Verify Zero Look-Ahead Causality
```bash
# 1. Deterministically regenerate datasets & reproduce all tables -> research/results/report.md & summary.json
python3 research/reproduce.py

# 2. Run pure-Python unit & causality-invariance tests
python3 -m unittest discover -s research -p 'test_*.py' -v

# 3. Run TypeScript unit, causality-invariance & Python/TS parity tests
npm test

# 4. Production build check
npm run build
```

---

## 6. Attribution & References

- **Datasets:** Open CC0-1.0 synthetic multi-regime datasets generated deterministically in [`research/generate_datasets.py`](research/generate_datasets.py); compatible with public daily price CSVs (e.g., Stooq, FRED).
- **Quantitative Methods & Literature:**
  - Ledoit, O. & Wolf, M. (2004). *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*, Journal of Multivariate Analysis.
  - Maillard, S., Roncalli, T., & Teïletche, J. (2010). *The Properties of Equally Weighted Risk Contribution Portfolios*, Journal of Portfolio Management.
  - Bailey, D. H. & López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality*, Journal of Portfolio Management.
  - Politis, D. N. & Romano, J. P. (1994). *The Stationary Bootstrap*, Journal of the American Statistical Association.
  - DeMiguel, V., Garlappi, L., & Uppal, R. (2009). *Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?*, Review of Financial Studies.
- **Libraries & Tools:** React 19, TypeScript 5.8, Vite 6, Vitest 3, Lucide React icons, Plus Jakarta Sans & JetBrains Mono fonts. All quantitative ML, HMM, covariance shrinkage, ERC optimization, bootstrap, and SVG visualization engines were authored from scratch for this hackathon.
- **License:** MIT License ([`LICENSE`](LICENSE)).
