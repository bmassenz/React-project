"""
Risk Management Module
=======================
Position sizing, stop-loss, and equity curve feedback control.
"""

import pandas as pd
import numpy as np


class RiskManager:
    """Manages position sizing and risk controls."""

    def __init__(
        self,
        max_risk_per_trade: float = 0.01,
        max_portfolio_dd: float = 0.20,
        vol_target: float = 0.12,
        kelly_fraction: float = 0.25,
        equity_curve_lookback: int = 100,
    ):
        self.max_risk_per_trade = max_risk_per_trade
        self.max_portfolio_dd = max_portfolio_dd
        self.vol_target = vol_target
        self.kelly_fraction = kelly_fraction
        self.equity_curve_lookback = equity_curve_lookback

    def position_size(
        self,
        current_vol: float,
        win_rate: float = 0.6,
        avg_win: float = 0.01,
        avg_loss: float = 0.007,
        equity_curve_health: float = 1.0,
    ) -> float:
        """
        Compute position size as fraction of capital [0, 1].

        Combines:
          1. Volatility targeting
          2. Fractional Kelly
          3. Equity curve feedback
        """
        if current_vol <= 0 or np.isnan(current_vol):
            return 0.0

        # 1. Volatility-targeted size
        # current_vol is already annualised (rvol_20), no need to re-annualise
        vol_size = self.vol_target / current_vol
        vol_size = min(vol_size, 1.0)

        # 2. Fractional Kelly
        if avg_loss > 0:
            b = avg_win / avg_loss  # odds ratio
            kelly = (win_rate * b - (1 - win_rate)) / b
            kelly = max(kelly, 0.0) * self.kelly_fraction
        else:
            kelly = 1.0

        # 3. Equity curve feedback
        size = min(vol_size, kelly) * equity_curve_health

        return np.clip(size, 0.0, 1.0)

    def compute_equity_health(self, equity_curve: pd.Series) -> float:
        """
        Returns a scalar [0, 1] reflecting equity curve health.
        1.0 = equity at or above lookback-period high
        0.0 = equity at max drawdown threshold
        """
        if len(equity_curve) < self.equity_curve_lookback:
            return 1.0

        recent = equity_curve.iloc[-self.equity_curve_lookback :]
        peak = recent.max()
        current = equity_curve.iloc[-1]

        if peak <= 0:
            return 0.0

        dd = (peak - current) / peak
        # Linear scale from 1.0 (no DD) to 0.0 (at max DD threshold)
        health = max(1.0 - dd / self.max_portfolio_dd, 0.0)
        return health

    def atr_stop_distance(self, atr: float, multiplier: float = 2.0) -> float:
        """ATR-based stop distance in price units."""
        return atr * multiplier

    def trailing_stop(
        self,
        entry_price: float,
        current_price: float,
        highest_since_entry: float,
        atr: float,
        multiplier: float = 2.5,
    ) -> bool:
        """Return True if trailing stop is hit."""
        stop_level = highest_since_entry - self.atr_stop_distance(atr, multiplier)
        return current_price <= stop_level

    def check_max_dd_breach(self, equity_curve: pd.Series) -> bool:
        """Return True if portfolio max drawdown exceeds threshold."""
        peak = equity_curve.cummax()
        dd = (peak - equity_curve) / peak
        return dd.iloc[-1] >= self.max_portfolio_dd
