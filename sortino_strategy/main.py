#!/usr/bin/env python3
"""
Main Orchestrator
==================
Runs the full Sortino Strategy Engine pipeline:
  1. Data download & preprocessing
  2. Factor computation
  3. Regime classification
  4. Signal generation
  5. Backtesting
  6. ML enhancement (optional)
  7. Validation (walk-forward, Monte Carlo, bootstrap)
  8. Reporting

Usage:
    python -m sortino_strategy.main [--ticker SPY] [--start 2000-01-01] [--no-ml]
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DataLoader
from .factors import FactorLibrary
from .regime import RegimeDetector
from .strategy import SortinoStrategy
from .backtest import Backtester, PerformanceMetrics
from .validation import (
    WalkForwardValidator,
    MonteCarloSimulator,
    BootstrapTester,
    RegimePerformance,
)
from .ml_layer import MLEnhancer
from .reporting import Reporter

warnings.filterwarnings("ignore")


def run_pipeline(
    ticker: str = "SPY",
    start: str = "2000-01-01",
    end: str = None,
    use_ml: bool = True,
    output_dir: str = "output",
) -> dict:
    """Execute the full strategy pipeline."""

    print("=" * 60)
    print("  SORTINO STRATEGY ENGINE")
    print("=" * 60)

    # ── 1. Data ────────────────────────────────────────────────
    print("\n[1/8] Downloading data...")
    loader = DataLoader(ticker=ticker)
    raw = loader.download(start=start, end=end)
    df = loader.preprocess(raw)
    print(f"  Loaded {len(df)} daily bars from {df.index[0].date()} to {df.index[-1].date()}")

    # ── 2. Factors ─────────────────────────────────────────────
    print("[2/8] Computing factors...")
    fl = FactorLibrary(df)
    df = fl.compute_all()
    print(f"  {len(df.columns)} columns computed")

    # ── 3. Regime ──────────────────────────────────────────────
    print("[3/8] Classifying regimes...")
    rd = RegimeDetector(method="volatility_trend")
    df = rd.classify(df)
    regime_counts = df["regime"].value_counts().sort_index()
    for r, c in regime_counts.items():
        labels = {-2: "Bear Vol", -1: "Bear Quiet", 0: "Neutral", 1: "Bull Vol", 2: "Bull Quiet"}
        print(f"  {labels.get(r, r):>12}: {c:>5} days ({c/len(df)*100:.1f}%)")

    # Drop warmup period (need 252 for vol median)
    df = df.iloc[252:].copy()
    print(f"  After warmup: {len(df)} bars")

    # ── 4. Signals ─────────────────────────────────────────────
    print("[4/8] Generating signals...")
    strategy = SortinoStrategy()
    df = strategy.generate_signals(df)
    exposure = df["signal"].mean() * 100
    print(f"  Market exposure: {exposure:.1f}%")

    # ── 5. ML Enhancement ──────────────────────────────────────
    if use_ml:
        print("[5/8] Applying ML enhancement...")
        ml = MLEnhancer(probability_threshold=0.55)

        # Train on first 70% of data
        split_idx = int(len(df) * 0.7)
        train_df = df.iloc[:split_idx]
        X_train, y_train = ml.prepare_features(train_df)

        if len(X_train) > 100:
            try:
                # Purged CV score
                cv = ml.purged_cv_score(X_train, y_train)
                print(f"  Purged CV accuracy: {cv['mean_accuracy']:.3f}, AUC: {cv['mean_auc']:.3f}")

                # Only apply ML filter if model demonstrates skill (AUC > 0.52)
                if cv["mean_auc"] > 0.52:
                    ml.fit(X_train, y_train)
                    print(f"  Top features: {', '.join(ml.feature_importance.head(5).index.tolist())}")
                    df = ml.apply_filter(df)
                    new_exposure = df["signal"].mean() * 100
                    print(f"  Post-ML exposure: {new_exposure:.1f}%")
                else:
                    print("  ML AUC too low (<0.52), skipping filter to avoid degradation")
            except Exception as e:
                print(f"  ML enhancement failed: {e}, continuing without ML")
        else:
            print("  Insufficient training data for ML, skipping")
    else:
        print("[5/8] ML enhancement skipped")

    # ── 6. Backtest ────────────────────────────────────────────
    print("[6/8] Running backtest...")
    bt = Backtester()
    results = bt.run(df)
    perf = PerformanceMetrics(results)
    metrics = perf.compute_all()

    reporter = Reporter(output_dir=output_dir)
    print(reporter.print_metrics(metrics))

    # ── 7. Validation ──────────────────────────────────────────
    print("\n[7/8] Running validation...")

    # Walk-forward
    print("  Walk-forward analysis...")
    wf = WalkForwardValidator(train_years=5, test_years=1, step_years=1)
    wf_results = wf.run(df, SortinoStrategy)
    wf_summary = wf.summary(wf_results)
    print(f"    Mean OOS Sortino: {wf_summary['mean_oos_sortino'].values[0]:.3f}")
    print(f"    Mean OOS Win Rate: {wf_summary['mean_oos_win_rate'].values[0]:.3f}")
    print(f"    % Positive Sortino windows: {wf_summary['pct_positive_sortino'].values[0]*100:.0f}%")

    # Monte Carlo
    print("  Monte Carlo simulation...")
    trades = bt.trade_log()
    if len(trades) > 10:
        mc = MonteCarloSimulator(n_simulations=1000)
        mc_results = mc.run(trades["trade_return"].values)
        print(f"    Median final equity multiplier: {mc_results['median_final_equity']:.2f}x")
        print(f"    5th percentile: {mc_results['p5_final_equity']:.2f}x")
        print(f"    P(profitable): {mc_results['prob_profitable']*100:.1f}%")
        print(f"    95th pct max DD: {mc_results['p95_max_dd']*100:.1f}%")
    else:
        mc_results = {}
        print("    Too few trades for Monte Carlo")

    # Bootstrap test
    print("  Bootstrap hypothesis test...")
    bootstrap = BootstrapTester(n_bootstrap=5000)
    strat_rets = results["strategy_returns"].dropna().values
    bh_rets = results["bh_returns"].dropna().values
    boot_result = bootstrap.test_sortino_difference(strat_rets, bh_rets)
    print(f"    Sortino difference: {boot_result['observed_sortino_diff']:.3f}")
    print(f"    95% CI: [{boot_result['ci_95_lower']:.3f}, {boot_result['ci_95_upper']:.3f}]")
    print(f"    p-value: {boot_result['p_value']:.4f}")
    print(f"    Significant at 5%: {boot_result['significant_at_5pct']}")

    # Regime performance
    print("  Regime-segmented performance...")
    regime_perf = RegimePerformance.analyze(results)
    print(regime_perf.to_string(index=False))

    # ── 8. Charts ──────────────────────────────────────────────
    print("\n[8/8] Generating charts...")
    reporter.plot_equity_curves(results)
    rolling_sort = perf.rolling_sortino()
    reporter.plot_rolling_sortino(rolling_sort)
    reporter.plot_regime_performance(regime_perf)

    # Parameter sensitivity
    print("  Running parameter sensitivity scan...")
    sensitivity_results = _parameter_sensitivity(df)
    if sensitivity_results is not None and len(sensitivity_results) > 0:
        reporter.plot_parameter_sensitivity(
            sensitivity_results, "atr_stop_mult", "adx_threshold"
        )

    print(f"\n  Charts saved to {output_dir}/")

    # ── Final Verdict ──────────────────────────────────────────
    _print_verdict(metrics, boot_result, wf_summary)

    return {
        "metrics": metrics,
        "walk_forward": wf_summary,
        "monte_carlo": mc_results,
        "bootstrap": boot_result,
        "regime_perf": regime_perf,
    }


def _parameter_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """Scan key parameters and record Sortino + win rate."""
    records = []
    atr_stops = [2.5, 3.0, 3.5, 4.0, 5.0]
    adx_thresholds = [10.0, 15.0, 20.0, 25.0]

    for atr_s in atr_stops:
        for adx_t in adx_thresholds:
            try:
                strat = SortinoStrategy(atr_stop_mult=atr_s, adx_threshold=adx_t)
                signals = strat.generate_signals(df)
                bt = Backtester()
                res = bt.run(signals)
                perf = PerformanceMetrics(res)
                m = perf.compute_all()
                records.append({
                    "atr_stop_mult": atr_s,
                    "adx_threshold": adx_t,
                    "strategy_sortino": m["strategy_sortino"],
                    "win_rate": m["win_rate"],
                    "strategy_max_dd": m["strategy_max_dd"],
                    "strategy_cagr": m["strategy_cagr"],
                })
            except Exception:
                pass

    return pd.DataFrame(records) if records else None


def _print_verdict(metrics: dict, bootstrap: dict, wf_summary: pd.DataFrame) -> None:
    """Print final acceptance verdict."""
    print("\n" + "=" * 60)
    print("  ACCEPTANCE CRITERIA")
    print("=" * 60)

    checks = []

    # 1. Sortino > Buy & Hold
    s_sort = metrics.get("strategy_sortino", 0)
    bh_sort = metrics.get("buy_hold_sortino", 0)
    c1 = s_sort > bh_sort
    checks.append(c1)
    print(f"  [{'PASS' if c1 else 'FAIL'}] Sortino > B&H: {s_sort:.3f} vs {bh_sort:.3f}")

    # 2. Win rate >= 60%
    wr = metrics.get("win_rate", 0)
    c2 = wr >= 0.60
    checks.append(c2)
    print(f"  [{'PASS' if c2 else 'FAIL'}] Win Rate >= 60%: {wr*100:.1f}%")

    # 3. Max DD < Buy & Hold
    s_dd = metrics.get("strategy_max_dd", 1)
    bh_dd = metrics.get("buy_hold_max_dd", 1)
    c3 = s_dd < bh_dd
    checks.append(c3)
    print(f"  [{'PASS' if c3 else 'FAIL'}] Max DD < B&H: {s_dd*100:.1f}% vs {bh_dd*100:.1f}%")

    # 4. Statistical significance
    c4 = bootstrap.get("significant_at_5pct", False)
    checks.append(c4)
    print(f"  [{'PASS' if c4 else 'FAIL'}] Statistically significant (p<0.05): p={bootstrap.get('p_value', 1):.4f}")

    # 5. Walk-forward persistence
    pct_pos = wf_summary["pct_positive_sortino"].values[0] if len(wf_summary) > 0 else 0
    c5 = pct_pos >= 0.5
    checks.append(c5)
    print(f"  [{'PASS' if c5 else 'FAIL'}] Walk-forward persistence (>50% positive): {pct_pos*100:.0f}%")

    passed = sum(checks)
    total = len(checks)
    print(f"\n  Result: {passed}/{total} criteria passed")

    if all(checks):
        print("  >>> STRATEGY APPROVED <<<")
    else:
        print("  >>> NEEDS ITERATION <<<")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Sortino Strategy Engine")
    parser.add_argument("--ticker", default="SPY", help="Ticker symbol")
    parser.add_argument("--start", default="2000-01-01", help="Start date")
    parser.add_argument("--end", default=None, help="End date")
    parser.add_argument("--no-ml", action="store_true", help="Skip ML layer")
    parser.add_argument("--output-dir", default="output", help="Output directory")
    args = parser.parse_args()

    run_pipeline(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        use_ml=not args.no_ml,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
