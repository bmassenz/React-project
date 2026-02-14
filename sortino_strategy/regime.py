"""
Regime Detection Module
========================
Classifies market into regimes using volatility and trend filters.
Supports both rule-based and HMM-based approaches.
"""

import pandas as pd
import numpy as np
from typing import Optional


class RegimeDetector:
    """Detects market regimes from factor-enriched data."""

    def __init__(self, method: str = "volatility_trend"):
        """
        Parameters
        ----------
        method : str
            'volatility_trend' - rule-based vol + trend filter
            'hmm' - Hidden Markov Model (requires hmmlearn)
        """
        self.method = method
        self.hmm_model = None

    def classify(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add regime column to DataFrame."""
        df = df.copy()
        if self.method == "volatility_trend":
            df = self._vol_trend_regime(df)
        elif self.method == "hmm":
            df = self._hmm_regime(df)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        return df

    @staticmethod
    def _vol_trend_regime(df: pd.DataFrame) -> pd.DataFrame:
        """
        Rule-based regime classification:
          - bull_quiet:  MA aligned bullish + low vol
          - bull_volatile: MA aligned bullish + high vol
          - bear_quiet:  MA aligned bearish + low vol
          - bear_volatile: MA aligned bearish + high vol
          - neutral: everything else

        Numeric encoding:
          2 = bull_quiet (best for trend-following)
          1 = bull_volatile
          0 = neutral
         -1 = bear_quiet
         -2 = bear_volatile
        """
        # Volatility regime: compare 20-day rvol to its 1-year median
        vol_median = df["rvol_20"].rolling(252).median()
        high_vol = df["rvol_20"] > vol_median

        bull = df["ma_bull"] == 1
        bear = df["ma_bear"] == 1

        conditions = [
            bull & ~high_vol,   # bull_quiet
            bull & high_vol,    # bull_volatile
            bear & ~high_vol,   # bear_quiet
            bear & high_vol,    # bear_volatile
        ]
        choices = [2, 1, -1, -2]
        df["regime"] = np.select(conditions, choices, default=0)

        return df

    def _hmm_regime(self, df: pd.DataFrame) -> pd.DataFrame:
        """HMM-based regime detection using returns and volatility."""
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            print("hmmlearn not installed, falling back to volatility_trend method")
            return self._vol_trend_regime(df)

        features = df[["returns", "rvol_20"]].dropna().values

        model = GaussianHMM(
            n_components=3,
            covariance_type="full",
            n_iter=200,
            random_state=42,
        )
        model.fit(features)
        self.hmm_model = model

        states = model.predict(features)

        # Order states by mean return: highest mean = bull, lowest = bear
        state_means = [features[states == s, 0].mean() for s in range(3)]
        order = np.argsort(state_means)  # bear, neutral, bull
        mapping = {order[0]: -1, order[1]: 0, order[2]: 1}

        regime_series = pd.Series(
            [mapping[s] for s in states],
            index=df[["returns", "rvol_20"]].dropna().index,
        )
        df["regime"] = regime_series.reindex(df.index).fillna(0).astype(int)
        return df
