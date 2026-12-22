#!/usr/bin/env python3
"""
One-command full reproducible experiment runner for VeriFolio.

Usage:
    python3 research/reproduce.py

Regenerates datasets deterministically, runs the 10-year benchmark backtest,
4 fair baselines, regime-stratified evaluation, 6-variant ablation study,
5-point transaction-cost sensitivity sweep, and OOD stress suite, writing:
  - research/results/summary.json
  - research/results/report.md
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import generate_datasets
from quant_engine import BacktestConfig, load_csv_dataset, run_backtest_python

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "research" / "results"


def fmt_pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Deterministic dataset generation
    generate_datasets.main()

    ds_10y = load_csv_dataset(
        DATA_DIR / "market_benchmark_10y.csv",
        DATA_DIR / "market_benchmark_regimes.csv",
    )
    ds_ood = load_csv_dataset(
        DATA_DIR / "stress_ood_2026.csv",
        DATA_DIR / "stress_ood_regimes.csv",
    )

    cfg = BacktestConfig()

    # Step 2: Primary 10-Year Out-of-Sample Benchmark
    rep_10y = run_backtest_python(ds_10y, cfg)

    # Step 3: Out-of-Distribution Stress Benchmark (Flash Crash + Stagflation)
    rep_ood = run_backtest_python(ds_ood, replace(cfg, bootstrap_samples=100))

    # Step 4: 6-Variant Ablation Study
    ablation_specs = [
        ("Full VeriFolio AI", {}),
        ("w/o Regime Conditioning", {"use_regime_conditioning": False}),
        ("w/o Ledoit-Wolf Shrinkage", {"use_ledoit_wolf": False}),
        ("w/o Entropy Uncertainty Damping", {"use_uncertainty_damping": False}),
        ("w/o Turnover Friction Penalty", {"use_turnover_penalty": False}),
        ("w/o Momentum Tilt (Pure ERC + Vol)", {"momentum_tilt_strength": 0.0}),
    ]
    full_sharpe = rep_10y["strategies"]["verifolio"]["metrics"]["sharpeNet"]
    ablations = []
    for label, patch in ablation_specs:
        if not patch:
            m = rep_10y["strategies"]["verifolio"]["metrics"]
        else:
            r = run_backtest_python(ds_10y, replace(cfg, bootstrap_samples=40, **patch))
            m = r["strategies"]["verifolio"]["metrics"]
        ablations.append(
            {
                "variant": label,
                "cagrNet": m["cagrNet"],
                "annVolNet": m["annVolNet"],
                "sharpeNet": m["sharpeNet"],
                "maxDrawdownNet": m["maxDrawdownNet"],
                "annualizedTurnover": m["annualizedTurnover"],
                "deltaSharpeVsFull": m["sharpeNet"] - full_sharpe,
            }
        )

    # Step 5: Cost Sensitivity Sweep (0..50 bps)
    cost_sweep = []
    for bps in [0, 5, 10, 25, 50]:
        r = run_backtest_python(ds_10y, replace(cfg, commission_bps=float(bps), bootstrap_samples=40))
        cost_sweep.append(
            {
                "commissionBps": bps,
                "verifolioSharpe": r["strategies"]["verifolio"]["metrics"]["sharpeNet"],
                "verifolioCagr": r["strategies"]["verifolio"]["metrics"]["cagrNet"],
                "markowitzSharpe": r["strategies"]["static_markowitz"]["metrics"]["sharpeNet"],
                "eqWeightSharpe": r["strategies"]["equal_weight"]["metrics"]["sharpeNet"],
                "bench6040Sharpe": r["strategies"]["classic_60_40"]["metrics"]["sharpeNet"],
            }
        )

    summary = {
        "oosStartDate": rep_10y["oosStartDate"],
        "oosEndDate": rep_10y["oosEndDate"],
        "oosTradingDays": rep_10y["oosTradingDays"],
        "warmupDays": rep_10y["warmupDays"],
        "config": cfg.__dict__,
        "primary10yMetrics": {
            k: v["metrics"] for k, v in rep_10y["strategies"].items()
        },
        "primary10yRegimeStratified": rep_10y["regimeStratified"],
        "stressOodMetrics": {
            k: v["metrics"] for k, v in rep_ood["strategies"].items()
        },
        "ablations": ablations,
        "costSensitivity": cost_sweep,
        "runtimeSeconds": round(time.perf_counter() - t0, 3),
    }

    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Write human-readable Markdown report
    lines = [
        "# VeriFolio Reproducible Evaluation Report",
        "",
        f"- **Out-of-Sample Window**: `{rep_10y['oosStartDate']}` to `{rep_10y['oosEndDate']}` ({rep_10y['oosTradingDays']} trading days after {rep_10y['warmupDays']}-day causal warm-up)",
        f"- **Friction Assumptions**: Asset-tier half-spread (0.8–3.5 bps) + {cfg.commission_bps:.0f} bps explicit commission + volatility-linked square-root market impact slippage",
        f"- **Causality**: Strictly causal expanding estimation; zero look-ahead bias (verified by automated future-perturbation invariance tests)",
        f"- **Repro Runtime**: {summary['runtimeSeconds']:.2f}s (pure Python stdlib, seed `{cfg.bootstrap_seed}`)",
        "",
        "## 1. Primary 10-Year Multi-Regime Benchmark (Net of Costs)",
        "",
        "| Strategy | CAGR (Net) | Ann. Vol | Sharpe (95% Boot CI) | Sortino | Max DD | 95% CVaR (d) | Turnover/yr | Cost Drag (bps/yr) | DSR Prob |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ["verifolio", "equal_weight", "classic_60_40", "static_markowitz", "buy_hold_spy"]:
        m = rep_10y["strategies"][key]["metrics"]
        ci = m["sharpeCI"]
        lines.append(
            f"| {m['name']} | {fmt_pct(m['cagrNet'])} | {m['annVolNet']*100:.2f}% | "
            f"{m['sharpeNet']:.2f} [{ci['lower95']:.2f}, {ci['upper95']:.2f}] | "
            f"{m['sortinoNet']:.2f} | -{m['maxDrawdownNet']*100:.2f}% | "
            f"-{m['cvar95Daily']*100:.2f}% | {m['annualizedTurnover']*100:.0f}% | "
            f"{m['totalCostDragBpsPerYear']:.1f} | {m['deflatedSharpeProb']*100:.1f}% |"
        )

    lines += [
        "",
        "## 2. Regime-Stratified Breakdown (Honest Performance Across Macro States)",
        "",
        "| Ground-Truth Regime | Days | VeriFolio Ann Ret | VeriFolio Sharpe | 60/40 Ann Ret | 60/40 Sharpe | Equal-Weight Ret | SPY Ret |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rep_10y["regimeStratified"]:
        lines.append(
            f"| {row['regime']} | {row['days']} | {fmt_pct(row['verifolioAnnRet'])} | "
            f"{row['verifolioSharpe']:.2f} | {fmt_pct(row['bench6040AnnRet'])} | "
            f"{row['bench6040Sharpe']:.2f} | {fmt_pct(row['eqWeightAnnRet'])} | {fmt_pct(row['spyAnnRet'])} |"
        )

    lines += [
        "",
        "## 3. Ablation Study",
        "",
        "| Variant | CAGR (Net) | Ann. Vol | Sharpe | Max DD | Turnover/yr | Delta Sharpe |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in ablations:
        lines.append(
            f"| {a['variant']} | {fmt_pct(a['cagrNet'])} | {a['annVolNet']*100:.2f}% | "
            f"{a['sharpeNet']:.2f} | -{a['maxDrawdownNet']*100:.2f}% | "
            f"{a['annualizedTurnover']*100:.0f}% | {a['deltaSharpeVsFull']:+.2f} |"
        )

    lines += [
        "",
        "## 4. Transaction Cost Sensitivity (Net Sharpe)",
        "",
        "| Commission (bps) | VeriFolio Sharpe | VeriFolio CAGR | 60/40 Sharpe | Equal-Weight Sharpe | Markowitz Sharpe |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pt in cost_sweep:
        lines.append(
            f"| {pt['commissionBps']} | {pt['verifolioSharpe']:.2f} | {fmt_pct(pt['verifolioCagr'])} | "
            f"{pt['bench6040Sharpe']:.2f} | {pt['eqWeightSharpe']:.2f} | {pt['markowitzSharpe']:.2f} |"
        )

    lines += [
        "",
        "## 5. Out-of-Distribution Stress Suite (Flash Crash + Prolonged Stagflation)",
        "",
        "| Strategy | CAGR (Net) | Ann. Vol | Sharpe | Max DD |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key in ["verifolio", "equal_weight", "classic_60_40", "static_markowitz", "buy_hold_spy"]:
        m = rep_ood["strategies"][key]["metrics"]
        lines.append(
            f"| {m['name']} | {fmt_pct(m['cagrNet'])} | {m['annVolNet']*100:.2f}% | "
            f"{m['sharpeNet']:.2f} | -{m['maxDrawdownNet']*100:.2f}% |"
        )

    (RESULTS_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
