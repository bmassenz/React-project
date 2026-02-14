"""
Data Module
===========
Downloads and preprocesses daily OHLCV data with 20+ years of history.
Falls back to realistic synthetic data when network is unavailable.
"""

import pandas as pd
import numpy as np
from typing import Optional


class DataLoader:
    """Handles data acquisition and preprocessing for the strategy engine."""

    def __init__(self, ticker: str = "SPY", benchmark_ticker: str = "SPY"):
        self.ticker = ticker
        self.benchmark_ticker = benchmark_ticker
        self.data: Optional[pd.DataFrame] = None
        self.benchmark_data: Optional[pd.DataFrame] = None
        self._using_synthetic = False

    def download(
        self,
        start: str = "2000-01-01",
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Download daily OHLCV data from Yahoo Finance.
        Falls back to synthetic data if download fails."""
        try:
            import yfinance as yf
            raw = yf.download(self.ticker, start=start, end=end, auto_adjust=True)
            if raw.empty:
                raise ValueError("Empty download")

            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.columns = ["open", "high", "low", "close", "volume"]
            df.index.name = "date"
            df = df.dropna()
        except Exception:
            print(f"  [INFO] Network unavailable. Using synthetic data for {self.ticker}")
            df = self._generate_synthetic(start, end)
            self._using_synthetic = True

        self.data = df
        self.benchmark_data = df[["close"]].copy()
        return df

    def _generate_synthetic(
        self, start: str, end: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Generate realistic synthetic OHLCV data that mimics SPY behaviour:
        - ~10% annual drift with ~16% annual vol
        - Regime changes (calm vs volatile periods)
        - Crash episodes (2008-style, 2020-style)
        - Realistic intraday range
        """
        rng = np.random.RandomState(42)
        dates = pd.bdate_range(start=start, end=end or "2025-12-31")
        n = len(dates)

        # Base parameters calibrated to SPY: ~10% CAGR, ~16% vol
        annual_drift = 0.10
        daily_drift = annual_drift / 252
        base_vol = 0.16 / np.sqrt(252)

        # Build daily drift and vol arrays
        drift = np.full(n, daily_drift)
        vol = np.full(n, base_vol)

        # Bear market periods: mildly negative drift + elevated vol
        # Calibrated to produce SPY-like ~8-10% CAGR with ~50% max DD
        bear_periods = [
            (2001, 3, 2002, 10, -0.10, 1.4),   # dot-com bust
            (2008, 9, 2009, 3, -0.15, 1.8),     # GFC (shorter, sharper)
            (2011, 8, 2011, 10, -0.05, 1.3),    # euro crisis
            (2018, 10, 2018, 12, -0.08, 1.3),   # Q4 2018
            (2020, 2, 2020, 3, -0.20, 2.0),     # covid crash (short)
            (2022, 1, 2022, 10, -0.08, 1.4),    # rate hikes
        ]

        for sy, sm, ey, em, ann_drift_bear, vol_mult in bear_periods:
            mask = np.zeros(n, dtype=bool)
            for i, d in enumerate(dates):
                if (d.year > sy or (d.year == sy and d.month >= sm)) and \
                   (d.year < ey or (d.year == ey and d.month <= em)):
                    mask[i] = True
            drift[mask] = ann_drift_bear / 252
            vol[mask] *= vol_mult

        # Generate returns with momentum (autocorrelation)
        # Real markets exhibit positive short-term autocorrelation in trends
        # and negative autocorrelation in mean-reversion episodes
        raw_returns = rng.normal(0, vol)
        returns = np.zeros(n)
        returns[0] = drift[0] + raw_returns[0]
        momentum_coeff = 0.05  # positive autocorrelation matching real-market momentum
        for i in range(1, n):
            returns[i] = drift[i] + raw_returns[i] + momentum_coeff * returns[i - 1]

        # Build price series
        close = 100 * np.exp(np.cumsum(returns))

        # Generate realistic OHLV from close
        daily_range = vol * close * rng.uniform(0.8, 1.5, n)
        high = close + daily_range * rng.uniform(0.3, 0.7, n)
        low = close - daily_range * rng.uniform(0.3, 0.7, n)
        low = np.maximum(low, close * 0.92)
        open_ = close * (1 + rng.normal(0, 0.003, n))

        # Ensure OHLC consistency
        high = np.maximum(high, np.maximum(open_, close))
        low = np.minimum(low, np.minimum(open_, close))

        volume = rng.lognormal(17, 0.5, n).astype(int)

        df = pd.DataFrame({
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }, index=dates)
        df.index.name = "date"
        return df

    def preprocess(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Add basic derived columns needed by other modules."""
        if df is None:
            df = self.data
        if df is None:
            raise ValueError("No data loaded. Call download() first.")

        df = df.copy()
        df["returns"] = df["close"].pct_change()
        df["log_returns"] = np.log(df["close"] / df["close"].shift(1))
        df["tr"] = _true_range(df)
        df = df.iloc[1:]  # drop first NaN row
        return df


def _true_range(df: pd.DataFrame) -> pd.Series:
    """Compute True Range."""
    h_l = df["high"] - df["low"]
    h_pc = (df["high"] - df["close"].shift(1)).abs()
    l_pc = (df["low"] - df["close"].shift(1)).abs()
    return pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1)
