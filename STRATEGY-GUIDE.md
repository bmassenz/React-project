# Sortino-Optimized Regime-Adaptive Strategy v1.0

## Executive Summary

This is a **daily timeframe, long/flat** strategy engineered to maximize the **Sortino Ratio** relative to a Buy & Hold benchmark. It uses a three-layer signal architecture with aggressive downside volatility control, regime filtering, and a drawdown circuit breaker.

The core thesis: **you improve Sortino not primarily by increasing returns, but by systematically avoiding the left tail.** This strategy spends significant time in cash during adverse regimes, accepting lower absolute CAGR in exchange for dramatically reduced downside deviation.

---

## Architecture

### Signal Layers

| Layer | Components | Statistical Role |
|-------|-----------|-----------------|
| **Trend** | 200 EMA slope + ADX + DI+/DI- | Identifies sustained directional bias; avoids counter-trend entries |
| **Volatility** | ATR percentile rank | Blocks entries during crisis-level volatility (left-tail avoidance) |
| **Momentum** | RSI regime + MACD histogram slope | Confirms entry timing within trend; reduces whipsaw entries |

### Why These Components

- **200 EMA slope** (not just price > EMA): Slope measures trend *acceleration*, not just position. This avoids late-cycle entries where price is above a flattening EMA.
- **ADX threshold**: Separates trending from ranging markets. Sortino improves dramatically when you avoid range-bound chop.
- **ATR percentile**: Not raw ATR, but *percentile rank* of ATR vs its own history. This normalizes across assets and time periods. Blocking entries above the 85th percentile avoids entering during crashes and volatility spikes.
- **RSI > 50 + rising MACD histogram**: Two non-collinear momentum measures. RSI measures mean-reversion tendency (level), MACD histogram measures momentum *change* (derivative). They capture different information.

### Why This Improves Sortino

The Sortino Ratio formula:

```
Sortino = (Mean Return - Risk Free Rate) / Downside Deviation
```

Where downside deviation only uses *negative* excess returns. This strategy attacks the denominator:

1. **Regime filtering** keeps the strategy flat during high-volatility, trendless markets — exactly when left-tail events cluster.
2. **ATR-based stops** cap individual trade losses at a known maximum.
3. **Drawdown circuit breaker** prevents catastrophic equity drawdowns from compounding.
4. **Time stop** prevents capital from being locked in stale, directionless trades.
5. **Trailing stop** converts winning trades into locked gains, reducing the chance that a profitable trade turns negative (which would add to downside deviation).

---

## Risk Logic

### Position Sizing

Volatility-adjusted: `position_size = risk_budget / (ATR × stop_multiple)`

This means during high-ATR periods, position sizes shrink automatically. During low-volatility periods, positions are larger. This normalizes the dollar-risk per trade regardless of market conditions.

### Stop Loss Hierarchy

1. **Initial Stop**: Entry price minus (ATR × 2.5). Fixed at entry.
2. **Trailing Stop**: Ratchets up as price advances. Distance = ATR × 3.0. Only triggers when trade is profitable.
3. **Time Stop**: Exit after 40 bars if neither stop has triggered. Prevents dead capital.
4. **Drawdown Circuit Breaker**: If portfolio DD exceeds 15%, all positions close and entries are blocked until DD recovers to < 7.5%.
5. **Trend Reversal Exit**: If 200 EMA slope turns negative while in a trade, exit immediately.

### Why Long/Flat (Not Long/Short)

Short positions have unbounded risk and increase downside deviation. For a Sortino-maximizing system, going flat during bearish regimes is statistically superior to attempting short trades, which would add negative return volatility to the denominator.

---

## Metrics Dashboard

The strategy computes and displays in a top-right table:

| Metric | Description |
|--------|-------------|
| **Sortino (ann.)** | Annualized Sortino Ratio for both strategy and B&H |
| **Sortino Impr %** | Percentage improvement of strategy Sortino over B&H |
| **Win Rate** | Percentage of closed trades that were profitable |
| **Profit Factor** | Gross profit / gross loss |
| **Max Drawdown** | Peak-to-trough drawdown for both strategy and B&H |
| **CAGR** | Compound annual growth rate |
| **Calmar Ratio** | CAGR / Max Drawdown |
| **Downside Dev %** | Annualized downside deviation |
| **Total Trades** | Number of completed round trips |

Color coding: **Green** = strategy outperforms B&H on that metric, **Red** = underperforms.

---

## Parameter Guide

### Primary Parameters (6 tunable)

| Parameter | Default | Range | Rationale |
|-----------|---------|-------|-----------|
| EMA Length | 200 | 100–400 | Standard institutional trend filter. Shorter = more signals, higher turnover. |
| ADX Threshold | 20 | 10–35 | Industry-standard trend/no-trend boundary. Lower = more trades in weaker trends. |
| ATR Length | 14 | 10–21 | Standard volatility measurement period. |
| Vol Ceiling Pctl | 85 | 70–95 | Higher = allows entries in more volatile regimes (riskier). |
| Stop ATR Multiple | 2.5 | 1.5–4.0 | Wider = fewer stopped out, but larger per-trade losses. |
| Risk Per Trade % | 1.0 | 0.5–2.0 | Core position sizing parameter. Higher = more aggressive. |

### Secondary Parameters (not primary tuning targets)

| Parameter | Default | Notes |
|-----------|---------|-------|
| EMA Slope Lookback | 10 | Keep between 5–20. Adjusting this has second-order effects. |
| RSI Length | 14 | Standard. No reason to deviate significantly. |
| RSI Entry Threshold | 50 | The 50 level is the natural momentum boundary. |
| MACD (12/26/9) | Standard | Classic settings. Deviating increases overfit risk. |
| Trail ATR Multiple | 3.0 | Should be > Stop ATR Multiple to avoid premature trail exits. |
| Time Stop | 40 bars | ~2 months on daily. Adjust based on typical trade duration for target asset. |
| Max DD Breaker | 15% | Aggressive but necessary. Loosening above 20% defeats the purpose. |

### Optimization Guidance

**Do:**
- Optimize the 6 primary parameters only
- Use walk-forward analysis (e.g., 3-year in-sample, 1-year out-of-sample, rolling)
- Test across multiple assets (SPY, QQQ, BTC, ETH, AAPL) to confirm robustness
- Check that parameter changes produce *smooth* performance surfaces (no sharp cliffs)

**Do not:**
- Optimize all parameters simultaneously
- Use fewer than 30 trades in any test window
- Accept parameters that only work on one asset
- Chase maximum CAGR — optimize for Sortino and Calmar

---

## Performance Interpretation

### Strong Results Look Like:
- Sortino improvement > 30% over B&H
- Win rate 55–70%
- Max DD < 60% of B&H max DD
- Profit factor > 1.5
- CAGR may be lower than B&H in strong bull markets — **this is expected and acceptable**
- Fewer than 20 trades per year (low turnover = low friction)

### Warning Signs:
- Win rate > 80% (likely overfitting or too few trades)
- Sortino improvement > 200% (parameter mining)
- Max DD nearly equal to B&H (risk filters not working)
- Very few trades (< 5/year) — insufficient sample

### Expected Behavior by Regime:
- **Bull market**: Strategy participates but may lag B&H on raw return. Sortino should still be higher.
- **Bear market**: Strategy should be mostly flat/cash. This is where the Sortino advantage is generated.
- **Choppy/sideways**: Strategy stays flat due to ADX filter. May have small losses from false entries, but the time stop limits damage.
- **Crash recovery**: Circuit breaker may cause the strategy to miss the initial bounce. This is the *cost* of downside protection — it's a feature, not a bug.

---

## Validation Checklist

Before deploying, confirm:

- [ ] Sortino Ratio > B&H Sortino on at least 3 different assets
- [ ] Max DD < 60% of B&H max DD on all tested assets
- [ ] Win rate between 55–75% (not suspiciously high)
- [ ] Profit factor > 1.3
- [ ] At least 30 trades in backtest
- [ ] No parameter produces performance collapse with ±20% change
- [ ] Out-of-sample performance retains at least 60% of in-sample Sortino
- [ ] Strategy does not repaint (confirmed by `calc_on_every_tick = false`)
- [ ] Slippage and commission are realistic (0.1% commission, 2 ticks slippage)
