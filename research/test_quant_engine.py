#!/usr/bin/env python3
"""Unit and causality-invariance tests for VeriFolio Python research engine."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

RESEARCH_DIR = Path(__file__).resolve().parent
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from quant_engine import (
    BacktestConfig,
    ledoit_wolf_shrinkage,
    load_csv_dataset,
    project_bounded_simplex,
    run_backtest_python,
)

DATA_DIR = RESEARCH_DIR.parent / "data"


class TestVeriFolioQuantEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ds_10y = load_csv_dataset(
            DATA_DIR / "market_benchmark_10y.csv",
            DATA_DIR / "market_benchmark_regimes.csv",
        )

    def test_zero_lookahead_causality_invariance(self) -> None:
        """Mutating future prices strictly after cut_day must NOT alter any prior causal weight or regime posterior."""
        cut_day = 900
        mutated = copy.deepcopy(self.ds_10y)
        for idx in range(cut_day + 1, len(mutated["prices"])):
            mult = 4.5 if idx % 2 == 0 else 0.1
            mutated["prices"][idx] = [round(p * mult, 4) for p in mutated["prices"][idx]]

        cfg = BacktestConfig(bootstrap_samples=20)
        clean_rep = run_backtest_python(self.ds_10y, cfg)
        mut_rep = run_backtest_python(mutated, cfg)

        check_days = cut_day - cfg.warmup_days
        self.assertGreater(check_days, 500)

        w_clean = clean_rep["strategies"]["verifolio"]["weightsHistory"]
        w_mut = mut_rep["strategies"]["verifolio"]["weightsHistory"]
        for i in range(check_days):
            for a in range(len(w_clean[i])):
                self.assertAlmostEqual(w_clean[i][a], w_mut[i][a], places=12)

        for t in range(cfg.warmup_days, cut_day):
            p1 = clean_rep["causalProbsByDay"][t]
            p2 = mut_rep["causalProbsByDay"][t]
            for k in range(3):
                self.assertAlmostEqual(p1[k], p2[k], places=12)

    def test_simplex_and_ledoit_wolf_invariants(self) -> None:
        proj = project_bounded_simplex([0.9, 0.05, 0.03, 0.02], 0.45)
        self.assertAlmostEqual(sum(proj), 1.0, places=9)
        for v in proj:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 0.45 + 1e-6)

        rows = [
            [0.012, -0.004, 0.001],
            [-0.015, 0.007, 0.002],
            [0.008, -0.003, -0.002],
            [0.019, -0.011, 0.003],
            [-0.006, 0.005, 0.001],
        ]
        _, cov, alpha = ledoit_wolf_shrinkage(rows)
        self.assertGreaterEqual(alpha, 0.05)
        self.assertLessEqual(alpha, 0.92)
        for i in range(3):
            self.assertGreater(cov[i][i], 0.0)
            for j in range(3):
                self.assertAlmostEqual(cov[i][j], cov[j][i], places=12)

    def test_cost_monotonicity_and_drawdown_protection(self) -> None:
        low_c = run_backtest_python(self.ds_10y, BacktestConfig(commission_bps=0.0, bootstrap_samples=20))
        high_c = run_backtest_python(self.ds_10y, BacktestConfig(commission_bps=35.0, bootstrap_samples=20))

        vf_low = low_c["strategies"]["verifolio"]["metrics"]
        vf_high = high_c["strategies"]["verifolio"]["metrics"]
        self.assertGreater(vf_low["cagrNet"], vf_high["cagrNet"])
        self.assertGreater(vf_high["totalCostDragBpsPerYear"], vf_low["totalCostDragBpsPerYear"])

        # Drawdown reduction vs 100% equities and 60/40
        self.assertLess(
            vf_low["maxDrawdownNet"],
            low_c["strategies"]["buy_hold_spy"]["metrics"]["maxDrawdownNet"],
        )
        self.assertLess(
            vf_low["maxDrawdownNet"],
            low_c["strategies"]["classic_60_40"]["metrics"]["maxDrawdownNet"],
        )


if __name__ == "__main__":
    unittest.main()
