"""
Backtesting Engine
===================
Event-driven backtest that respects no-lookahead constraints.
"""

import pandas as pd
import numpy as np
from typing import Optional


class Backtester:
    """Runs backtest on signal-enriched DataFrame."""

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        commission_bps: float = 2.0,
        slippage_bps: float = 2.0,
    ):
        self.initial_capital = initial_capital
        self.commission_bps = commission_bps
        self.slippage_bps = slippage_bps
        self.results: Optional[pd.DataFrame] = None

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Execute backtest.

        Expects columns: close, returns, signal, position_size
        Signal applied with 1-bar delay (trade on next bar).
        """
        df = df.copy()

        # Position changes → transaction costs
        df["pos_change"] = df["signal"].diff().abs().fillna(0)
        cost_rate = (self.commission_bps + self.slippage_bps) / 10_000
        df["costs"] = df["pos_change"] * cost_rate

        # Strategy returns: position_size * returns - costs
        df["strategy_returns"] = (
            df["signal"].shift(1) * df["position_size"].shift(1) * df["returns"]
            - df["costs"]
        )
        df["strategy_returns"] = df["strategy_returns"].fillna(0)

        # Buy & hold returns (fully invested)
        df["bh_returns"] = df["returns"]

        # Equity curves
        df["strategy_equity"] = (
            self.initial_capital * (1 + df["strategy_returns"]).cumprod()
        )
        df["bh_equity"] = (
            self.initial_capital * (1 + df["bh_returns"]).cumprod()
        )

        # Drawdowns
        df["strategy_peak"] = df["strategy_equity"].cummax()
        df["strategy_dd"] = (
            (df["strategy_peak"] - df["strategy_equity"]) / df["strategy_peak"]
        )
        df["bh_peak"] = df["bh_equity"].cummax()
        df["bh_dd"] = (df["bh_peak"] - df["bh_equity"]) / df["bh_peak"]

        # Trade log: track full entry-to-exit returns
        df["trade_return"] = np.nan
        signals = df["signal"].values
        equity = df["strategy_equity"].values
        trade_returns = np.full(len(df), np.nan)
        entry_equity = 0.0
        in_trade = False

        for i in range(len(df)):
            if signals[i] == 1 and not in_trade:
                # Trade entry
                entry_equity = equity[max(i - 1, 0)]
                in_trade = True
            elif signals[i] == 0 and in_trade:
                # Trade exit: record full trade return
                if entry_equity > 0:
                    trade_returns[i] = equity[i] / entry_equity - 1
                in_trade = False

        df["trade_return"] = trade_returns

        self.results = df
        return df

    def trade_log(self) -> pd.DataFrame:
        """Extract completed trades with returns."""
        if self.results is None:
            raise ValueError("Run backtest first")

        df = self.results
        trades = df.dropna(subset=["trade_return"])[["trade_return"]].copy()
        trades["win"] = trades["trade_return"] > 0
        return trades


class PerformanceMetrics:
    """Compute all required performance metrics."""

    def __init__(self, results: pd.DataFrame, risk_free_rate: float = 0.0):
        self.df = results
        self.rf = risk_free_rate

    def compute_all(self) -> dict:
        """Return dict of all metrics for strategy and benchmark."""
        strat = self._metrics(
            self.df["strategy_returns"],
            self.df["strategy_equity"],
            self.df["strategy_dd"],
            prefix="strategy",
        )
        bh = self._metrics(
            self.df["bh_returns"],
            self.df["bh_equity"],
            self.df["bh_dd"],
            prefix="buy_hold",
        )

        # Trade-level metrics
        trade_rets = self.df.dropna(subset=["trade_return"])["trade_return"]
        if len(trade_rets) > 0:
            wins = trade_rets[trade_rets > 0]
            losses = trade_rets[trade_rets <= 0]
            strat["win_rate"] = len(wins) / len(trade_rets)
            strat["avg_win"] = wins.mean() if len(wins) > 0 else 0
            strat["avg_loss"] = losses.mean() if len(losses) > 0 else 0
            strat["profit_factor"] = (
                wins.sum() / abs(losses.sum()) if len(losses) > 0 and losses.sum() != 0 else float("inf")
            )
            strat["total_trades"] = len(trade_rets)
        else:
            strat["win_rate"] = 0
            strat["avg_win"] = 0
            strat["avg_loss"] = 0
            strat["profit_factor"] = 0
            strat["total_trades"] = 0

        return {**strat, **bh}

    def _metrics(
        self,
        returns: pd.Series,
        equity: pd.Series,
        dd: pd.Series,
        prefix: str,
    ) -> dict:
        """Compute metrics for a single return stream."""
        n_years = len(returns) / 252
        total_return = equity.iloc[-1] / equity.iloc[0] - 1

        cagr = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0

        # Sortino Ratio
        excess = returns - self.rf / 252
        downside = returns[returns < 0]
        downside_std = np.sqrt(np.mean(downside**2)) * np.sqrt(252) if len(downside) > 0 else 1e-6
        sortino = (cagr - self.rf) / downside_std if downside_std > 0 else 0

        # Sharpe Ratio
        ann_vol = returns.std() * np.sqrt(252)
        sharpe = (cagr - self.rf) / ann_vol if ann_vol > 0 else 0

        # Calmar
        max_dd = dd.max()
        calmar = cagr / max_dd if max_dd > 0 else 0

        # Tail ratio: 95th percentile gain / abs(5th percentile loss)
        p95 = np.percentile(returns.dropna(), 95)
        p5 = np.percentile(returns.dropna(), 5)
        tail_ratio = abs(p95 / p5) if p5 != 0 else float("inf")

        # Downside deviation (annualised)
        downside_dev = downside_std

        # Ulcer Index
        dd_sq = dd**2
        ulcer = np.sqrt(dd_sq.mean())

        # MAR Ratio
        mar = cagr / max_dd if max_dd > 0 else 0

        return {
            f"{prefix}_cagr": cagr,
            f"{prefix}_total_return": total_return,
            f"{prefix}_max_dd": max_dd,
            f"{prefix}_sortino": sortino,
            f"{prefix}_sharpe": sharpe,
            f"{prefix}_calmar": calmar,
            f"{prefix}_tail_ratio": tail_ratio,
            f"{prefix}_downside_dev": downside_dev,
            f"{prefix}_ulcer_index": ulcer,
            f"{prefix}_mar": mar,
            f"{prefix}_ann_vol": ann_vol,
        }

    def rolling_sortino(self, window: int = 252) -> pd.DataFrame:
        """Compute rolling 1-year Sortino for strategy and benchmark."""
        result = pd.DataFrame(index=self.df.index)

        for col, name in [
            ("strategy_returns", "strategy_rolling_sortino"),
            ("bh_returns", "bh_rolling_sortino"),
        ]:
            rets = self.df[col]
            roll_mean = rets.rolling(window).mean() * 252
            roll_downside = (
                rets.rolling(window)
                .apply(
                    lambda x: np.sqrt(np.mean(np.minimum(x, 0) ** 2)) * np.sqrt(252),
                    raw=True,
                )
            )
            result[name] = roll_mean / roll_downside.replace(0, np.nan)

        return result
