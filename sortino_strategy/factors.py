"""
Factor / Indicator Library
==========================
Computes technical and statistical factors used by the strategy.
"""

import pandas as pd
import numpy as np
from typing import Optional


class FactorLibrary:
    """Computes all factors on a preprocessed DataFrame."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def compute_all(self) -> pd.DataFrame:
        """Compute every factor and return enriched DataFrame."""
        df = self.df
        df = self._trend_strength(df)
        df = self._volatility_factors(df)
        df = self._momentum_factors(df)
        df = self._distribution_factors(df)
        df = self._mean_reversion_factors(df)
        df = self._market_structure(df)
        return df

    # ── Trend Strength ─────────────────────────────────────────────

    @staticmethod
    def _trend_strength(df: pd.DataFrame) -> pd.DataFrame:
        """ADX, rolling slope, moving-average alignment."""
        # ADX (14-period)
        df = _compute_adx(df, period=14)

        # Rolling linear regression slope of log-close (20-day)
        df["slope_20"] = (
            df["log_returns"]
            .rolling(20)
            .apply(lambda x: np.polyfit(range(len(x)), x, 1)[0], raw=True)
        )

        # MA alignment: close > SMA50 > SMA200
        df["sma_50"] = df["close"].rolling(50).mean()
        df["sma_200"] = df["close"].rolling(200).mean()
        df["ma_bull"] = ((df["close"] > df["sma_50"]) & (df["sma_50"] > df["sma_200"])).astype(int)
        df["ma_bear"] = ((df["close"] < df["sma_50"]) & (df["sma_50"] < df["sma_200"])).astype(int)

        return df

    # ── Volatility ─────────────────────────────────────────────────

    @staticmethod
    def _volatility_factors(df: pd.DataFrame) -> pd.DataFrame:
        """ATR, realised vol, vol compression ratio."""
        df["atr_14"] = df["tr"].rolling(14).mean()
        df["atr_50"] = df["tr"].rolling(50).mean()

        # Realised volatility (20-day annualised)
        df["rvol_20"] = df["returns"].rolling(20).std() * np.sqrt(252)

        # Volatility compression: ATR14 / ATR50
        df["vol_compress"] = df["atr_14"] / df["atr_50"]

        # Bollinger Band width (20,2)
        sma20 = df["close"].rolling(20).mean()
        std20 = df["close"].rolling(20).std()
        df["bb_width"] = (2 * std20) / sma20

        return df

    # ── Momentum ───────────────────────────────────────────────────

    @staticmethod
    def _momentum_factors(df: pd.DataFrame) -> pd.DataFrame:
        """ROC, RSI, momentum persistence."""
        # Rate of Change
        for n in [5, 10, 20, 60]:
            df[f"roc_{n}"] = df["close"].pct_change(n)

        # RSI (14)
        df["rsi_14"] = _compute_rsi(df["close"], 14)

        # Momentum persistence: sign consistency of 5-day returns
        df["mom_persist"] = (
            df["returns"]
            .rolling(10)
            .apply(lambda x: np.mean(np.sign(x[-5:]) == np.sign(x[-5:].mean())), raw=True)
        )

        return df

    # ── Distribution ───────────────────────────────────────────────

    @staticmethod
    def _distribution_factors(df: pd.DataFrame) -> pd.DataFrame:
        """Rolling skew, kurtosis, downside semi-variance."""
        df["skew_60"] = df["returns"].rolling(60).skew()
        df["kurt_60"] = df["returns"].rolling(60).kurt()

        # Downside semi-variance (60-day)
        df["down_semivar"] = (
            df["returns"]
            .rolling(60)
            .apply(lambda x: np.mean(np.minimum(x, 0) ** 2), raw=True)
        )

        return df

    # ── Mean Reversion ─────────────────────────────────────────────

    @staticmethod
    def _mean_reversion_factors(df: pd.DataFrame) -> pd.DataFrame:
        """Z-score of close relative to moving average."""
        sma20 = df["close"].rolling(20).mean()
        std20 = df["close"].rolling(20).std()
        df["zscore_20"] = (df["close"] - sma20) / std20

        sma50 = df["close"].rolling(50).mean()
        std50 = df["close"].rolling(50).std()
        df["zscore_50"] = (df["close"] - sma50) / std50

        return df

    # ── Market Structure ───────────────────────────────────────────

    @staticmethod
    def _market_structure(df: pd.DataFrame) -> pd.DataFrame:
        """Higher-high / higher-low detection on 20-day rolling windows."""
        roll = 20
        df["roll_high"] = df["high"].rolling(roll).max()
        df["roll_low"] = df["low"].rolling(roll).min()
        df["hh"] = (df["roll_high"] > df["roll_high"].shift(roll)).astype(int)
        df["hl"] = (df["roll_low"] > df["roll_low"].shift(roll)).astype(int)
        df["struct_bull"] = ((df["hh"] == 1) & (df["hl"] == 1)).astype(int)
        return df


# ── Helper Functions ───────────────────────────────────────────────


def _compute_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Compute ADX and +DI / -DI."""
    high, low, close = df["high"], df["low"], df["close"]

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

    atr = df["tr"].rolling(period).mean()

    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(period).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(period).mean() / atr

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    df["adx"] = dx.rolling(period).mean()
    df["plus_di"] = plus_di
    df["minus_di"] = minus_di
    return df


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-style RSI."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))
