"""
Validation Framework
=====================
Walk-forward analysis, Monte Carlo simulation, bootstrap testing,
and regime-segmented performance evaluation.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from .strategy import SortinoStrategy
from .factors import FactorLibrary
from .regime import RegimeDetector
from .backtest import Backtester, PerformanceMetrics


class WalkForwardValidator:
    """Rolling walk-forward out-of-sample validation."""

    def __init__(
        self,
        train_years: int = 5,
        test_years: int = 1,
        step_years: int = 1,
    ):
        self.train_years = train_years
        self.test_years = test_years
        self.step_years = step_years

    def run(
        self,
        df: pd.DataFrame,
        strategy_cls=SortinoStrategy,
        strategy_params: Optional[dict] = None,
    ) -> List[dict]:
        """
        Run walk-forward validation.

        Returns list of dicts with OOS metrics per window.
        """
        if strategy_params is None:
            strategy_params = {}

        train_days = self.train_years * 252
        test_days = self.test_years * 252
        step_days = self.step_years * 252

        results = []
        start = 0

        while start + train_days + test_days <= len(df):
            train_end = start + train_days
            test_end = train_end + test_days

            train_df = df.iloc[start:train_end].copy()
            test_df = df.iloc[train_end:test_end].copy()

            # Build strategy and generate signals on OOS data
            strategy = strategy_cls(**strategy_params)
            test_signals = strategy.generate_signals(test_df)

            # Backtest OOS
            bt = Backtester()
            bt_results = bt.run(test_signals)
            metrics = PerformanceMetrics(bt_results)
            m = metrics.compute_all()

            m["window_start"] = df.index[train_end]
            m["window_end"] = df.index[min(test_end - 1, len(df) - 1)]
            results.append(m)

            start += step_days

        return results

    def summary(self, results: List[dict]) -> pd.DataFrame:
        """Aggregate walk-forward results into summary table."""
        rdf = pd.DataFrame(results)
        summary = {
            "mean_oos_sortino": rdf["strategy_sortino"].mean(),
            "median_oos_sortino": rdf["strategy_sortino"].median(),
            "min_oos_sortino": rdf["strategy_sortino"].min(),
            "max_oos_sortino": rdf["strategy_sortino"].max(),
            "mean_oos_win_rate": rdf["win_rate"].mean(),
            "mean_oos_max_dd": rdf["strategy_max_dd"].mean(),
            "pct_positive_sortino": (rdf["strategy_sortino"] > 0).mean(),
            "mean_bh_sortino": rdf["buy_hold_sortino"].mean(),
            "n_windows": len(rdf),
        }
        return pd.DataFrame([summary])


class MonteCarloSimulator:
    """Monte Carlo equity curve resampling."""

    def __init__(self, n_simulations: int = 1000, random_state: int = 42):
        self.n_simulations = n_simulations
        self.rng = np.random.RandomState(random_state)

    def run(self, trade_returns: np.ndarray) -> dict:
        """
        Resample trade returns with replacement to build
        distribution of equity curves.
        """
        n_trades = len(trade_returns)
        if n_trades == 0:
            return {"median_final": 0, "p5_final": 0, "p95_final": 0}

        final_values = np.zeros(self.n_simulations)
        max_dds = np.zeros(self.n_simulations)

        for i in range(self.n_simulations):
            resampled = self.rng.choice(trade_returns, size=n_trades, replace=True)
            equity = np.cumprod(1 + resampled)
            final_values[i] = equity[-1]

            peak = np.maximum.accumulate(equity)
            dd = (peak - equity) / peak
            max_dds[i] = dd.max()

        return {
            "median_final_equity": np.median(final_values),
            "p5_final_equity": np.percentile(final_values, 5),
            "p95_final_equity": np.percentile(final_values, 95),
            "mean_max_dd": np.mean(max_dds),
            "p95_max_dd": np.percentile(max_dds, 95),
            "prob_profitable": np.mean(final_values > 1.0),
        }


class BootstrapTester:
    """Bootstrap hypothesis test: strategy vs buy-and-hold."""

    def __init__(self, n_bootstrap: int = 10000, random_state: int = 42):
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.RandomState(random_state)

    def test_sortino_difference(
        self,
        strategy_returns: np.ndarray,
        benchmark_returns: np.ndarray,
    ) -> dict:
        """
        Test H0: Sortino(strategy) <= Sortino(benchmark)
        Returns p-value and confidence interval.
        """
        observed_diff = self._sortino(strategy_returns) - self._sortino(
            benchmark_returns
        )

        n = len(strategy_returns)
        boot_diffs = np.zeros(self.n_bootstrap)

        for i in range(self.n_bootstrap):
            idx = self.rng.choice(n, size=n, replace=True)
            s_sample = strategy_returns[idx]
            b_sample = benchmark_returns[idx]
            boot_diffs[i] = self._sortino(s_sample) - self._sortino(b_sample)

        p_value = np.mean(boot_diffs <= 0)
        ci_lower = np.percentile(boot_diffs, 2.5)
        ci_upper = np.percentile(boot_diffs, 97.5)

        return {
            "observed_sortino_diff": observed_diff,
            "p_value": p_value,
            "ci_95_lower": ci_lower,
            "ci_95_upper": ci_upper,
            "significant_at_5pct": p_value < 0.05,
        }

    @staticmethod
    def _sortino(returns: np.ndarray) -> float:
        """Annualised Sortino from daily returns."""
        ann_return = np.mean(returns) * 252
        downside = returns[returns < 0]
        if len(downside) == 0:
            return float("inf")
        dd = np.sqrt(np.mean(downside**2)) * np.sqrt(252)
        return ann_return / dd if dd > 0 else 0


class RegimePerformance:
    """Evaluate strategy performance segmented by regime."""

    @staticmethod
    def analyze(results_df: pd.DataFrame) -> pd.DataFrame:
        """Group backtest results by regime and compute metrics."""
        regime_groups = results_df.groupby("regime")

        records = []
        for regime, group in regime_groups:
            rets = group["strategy_returns"]
            bh_rets = group["bh_returns"]

            n_days = len(rets)
            ann_ret = rets.mean() * 252
            downside = rets[rets < 0]
            dd_dev = np.sqrt(np.mean(downside**2)) * np.sqrt(252) if len(downside) > 0 else 1e-6
            sortino = ann_ret / dd_dev

            bh_ann = bh_rets.mean() * 252
            bh_down = bh_rets[bh_rets < 0]
            bh_dd_dev = np.sqrt(np.mean(bh_down**2)) * np.sqrt(252) if len(bh_down) > 0 else 1e-6
            bh_sortino = bh_ann / bh_dd_dev

            records.append({
                "regime": regime,
                "n_days": n_days,
                "strategy_ann_return": ann_ret,
                "strategy_sortino": sortino,
                "bh_ann_return": bh_ann,
                "bh_sortino": bh_sortino,
                "alpha": ann_ret - bh_ann,
            })

        return pd.DataFrame(records)
