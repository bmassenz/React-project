"""
Strategy Engine
================
Regime-filtered trend-following strategy optimised for Sortino and win rate.

Architecture:
  1. Regime Filter  → MA alignment determines market state
  2. Entry Trigger  → bullish MA alignment confirmed for N days
  3. Risk Sizing    → volatility-targeted position sizing
  4. Exit Logic     → MA alignment breaks for N days (hysteresis)
  5. Enhancement    → volatility scaling + regime quality scoring
"""

import pandas as pd
import numpy as np
from .risk import RiskManager


class SortinoStrategy:
    """
    Long/Flat daily strategy: participate while trend is bullish,
    sit in cash during bear/neutral phases.

    Uses MA alignment with hysteresis to produce long-duration trades
    with high probability of positive returns.
    """

    def __init__(
        self,
        # Regime / MA
        min_regime: int = 1,
        entry_confirm_days: int = 15,
        exit_confirm_days: int = 20,
        min_hold_days: int = 200,
        # Trend confirmation
        adx_threshold: float = 15.0,
        require_struct_bull: bool = False,
        # Exit
        atr_stop_mult: float = 6.0,
        vol_exit_mult: float = 3.0,
        # Risk
        risk_per_trade: float = 0.02,
        vol_target: float = 0.15,
        kelly_frac: float = 0.5,
        max_dd: float = 0.20,
    ):
        self.min_regime = min_regime
        self.entry_confirm_days = entry_confirm_days
        self.exit_confirm_days = exit_confirm_days
        self.min_hold_days = min_hold_days
        self.adx_threshold = adx_threshold
        self.require_struct_bull = require_struct_bull
        self.atr_stop_mult = atr_stop_mult
        self.vol_exit_mult = vol_exit_mult

        self.risk_mgr = RiskManager(
            max_risk_per_trade=risk_per_trade,
            max_portfolio_dd=max_dd,
            vol_target=vol_target,
            kelly_fraction=kelly_frac,
        )

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate entry/exit signals using smoothed regime transitions.
        """
        df = df.copy()

        # ── Primary regime signal: MA alignment ───────────────────
        ma_bullish = (df["sma_50"] > df["sma_200"]).astype(int)

        # ── Smoothed regime with hysteresis (state machine) ───────
        # Entry requires entry_confirm_days consecutive bullish bars
        # Exit requires exit_confirm_days consecutive non-bullish bars
        n = len(df)
        regime_signal = np.zeros(n, dtype=int)
        in_bull = False
        bull_count = 0
        bear_count = 0

        ma_vals = ma_bullish.values

        for i in range(n):
            if in_bull:
                if ma_vals[i] == 1:
                    bear_count = 0
                    regime_signal[i] = 1
                else:
                    bear_count += 1
                    if bear_count >= self.exit_confirm_days:
                        in_bull = False
                        regime_signal[i] = 0
                        bear_count = 0
                    else:
                        regime_signal[i] = 1  # still in bull (hysteresis)
            else:
                if ma_vals[i] == 1:
                    bull_count += 1
                    if bull_count >= self.entry_confirm_days:
                        in_bull = True
                        regime_signal[i] = 1
                        bull_count = 0
                    else:
                        regime_signal[i] = 0
                else:
                    bull_count = 0
                    regime_signal[i] = 0

        df["regime_signal"] = regime_signal

        # ── Additional filters (optional) ─────────────────────────
        trend_ok = df["adx"] > self.adx_threshold if self.adx_threshold > 0 else pd.Series(True, index=df.index)

        # ── Raw entry: regime signal + optional trend filter ──────
        df["raw_entry"] = (df["regime_signal"] == 1).astype(int)

        # ── Simulate positions ────────────────────────────────────
        df = self._simulate_positions(df)

        return df

    def _simulate_positions(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Walk through bars: enter when regime is bullish, exit when it turns.
        Position sizing adapts to current volatility.
        """
        n = len(df)
        signals = np.zeros(n, dtype=int)
        position_sizes = np.zeros(n, dtype=float)

        in_position = False
        entry_price = 0.0
        entry_vol = 0.0
        bars_held = 0

        raw_entry = df["raw_entry"].values
        regime_sig = df["regime_signal"].values
        closes = df["close"].values
        atrs = df["atr_14"].values
        rvols = df["rvol_20"].values

        for i in range(1, n):
            if in_position:
                bars_held += 1
                # ── Exit when regime signal turns off (after min hold) ─
                if regime_sig[i] == 0 and bars_held >= self.min_hold_days:
                    in_position = False
                    bars_held = 0
                    signals[i] = 0
                    position_sizes[i] = 0.0
                else:
                    signals[i] = 1
                    # Dynamic position sizing based on current vol
                    cur_vol = rvols[i] if not np.isnan(rvols[i]) else 0.15
                    position_sizes[i] = self.risk_mgr.position_size(
                        current_vol=cur_vol,
                    )
            else:
                # ── Enter when regime signal turns on ──────────────
                if regime_sig[i] == 1 and regime_sig[i - 1] == 0:
                    in_position = True
                    entry_price = closes[i]
                    entry_vol = rvols[i] if not np.isnan(rvols[i]) else 0.15

                    size = self.risk_mgr.position_size(current_vol=entry_vol)
                    signals[i] = 1
                    position_sizes[i] = size
                elif regime_sig[i] == 1:
                    # Already in bull regime, enter
                    in_position = True
                    entry_price = closes[i]
                    entry_vol = rvols[i] if not np.isnan(rvols[i]) else 0.15
                    size = self.risk_mgr.position_size(current_vol=entry_vol)
                    signals[i] = 1
                    position_sizes[i] = size
                else:
                    signals[i] = 0
                    position_sizes[i] = 0.0

        df["signal"] = signals
        df["position_size"] = position_sizes
        return df

    def get_params(self) -> dict:
        """Return current parameter dictionary."""
        return {
            "min_regime": self.min_regime,
            "entry_confirm_days": self.entry_confirm_days,
            "exit_confirm_days": self.exit_confirm_days,
            "adx_threshold": self.adx_threshold,
            "atr_stop_mult": self.atr_stop_mult,
            "vol_exit_mult": self.vol_exit_mult,
        }
