"""
Reporting Module
=================
Generates performance charts, comparison tables, and sensitivity heatmaps.
"""

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from typing import Optional


class Reporter:
    """Generate all required charts and tables."""

    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def comparison_table(self, metrics: dict) -> pd.DataFrame:
        """Build strategy vs buy-and-hold comparison table."""
        strat_keys = [k for k in metrics if k.startswith("strategy_")]
        bh_keys = [k for k in metrics if k.startswith("buy_hold_")]

        rows = []
        for sk in strat_keys:
            label = sk.replace("strategy_", "")
            bk = f"buy_hold_{label}"
            s_val = metrics[sk]
            b_val = metrics.get(bk, "N/A")
            rows.append({"metric": label, "strategy": s_val, "buy_hold": b_val})

        # Add trade-level metrics
        for k in ["win_rate", "profit_factor", "total_trades", "avg_win", "avg_loss"]:
            if k in metrics:
                rows.append({"metric": k, "strategy": metrics[k], "buy_hold": "N/A"})

        return pd.DataFrame(rows)

    def plot_equity_curves(self, results: pd.DataFrame, save: bool = True) -> None:
        """Plot strategy vs buy-and-hold equity curves."""
        fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

        # Equity curves
        ax = axes[0]
        ax.plot(results.index, results["strategy_equity"], label="Strategy", linewidth=1.5)
        ax.plot(results.index, results["bh_equity"], label="Buy & Hold", linewidth=1.5, alpha=0.7)
        ax.set_ylabel("Equity ($)")
        ax.set_title("Equity Curves")
        ax.legend()
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

        # Drawdown
        ax = axes[1]
        ax.fill_between(results.index, -results["strategy_dd"] * 100, 0,
                         alpha=0.4, label="Strategy DD")
        ax.fill_between(results.index, -results["bh_dd"] * 100, 0,
                         alpha=0.3, label="Buy & Hold DD")
        ax.set_ylabel("Drawdown (%)")
        ax.set_title("Drawdown Curves")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Signal exposure
        ax = axes[2]
        ax.fill_between(results.index, results["signal"] * 100, 0, alpha=0.4, color="green")
        ax.set_ylabel("Exposure (%)")
        ax.set_title("Market Exposure")
        ax.set_ylim(-5, 105)
        ax.grid(True, alpha=0.3)

        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.xaxis.set_major_locator(mdates.YearLocator(2))

        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "equity_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_rolling_sortino(self, rolling_df: pd.DataFrame, save: bool = True) -> None:
        """Plot rolling 1-year Sortino ratio comparison."""
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(rolling_df.index, rolling_df["strategy_rolling_sortino"],
                label="Strategy", linewidth=1.2)
        ax.plot(rolling_df.index, rolling_df["bh_rolling_sortino"],
                label="Buy & Hold", linewidth=1.2, alpha=0.7)
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.set_ylabel("Rolling 1-Year Sortino")
        ax.set_title("Rolling Sortino Ratio")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "rolling_sortino.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_parameter_sensitivity(
        self,
        param_results: pd.DataFrame,
        param_x: str,
        param_y: str,
        metric: str = "strategy_sortino",
        save: bool = True,
    ) -> None:
        """Plot parameter sensitivity heatmap."""
        pivot = param_results.pivot_table(
            values=metric, index=param_y, columns=param_x, aggfunc="mean"
        )

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{v:.2f}" for v in pivot.columns], rotation=45)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{v:.2f}" for v in pivot.index])
        ax.set_xlabel(param_x)
        ax.set_ylabel(param_y)
        ax.set_title(f"Parameter Sensitivity: {metric}")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "param_sensitivity.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_regime_performance(self, regime_df: pd.DataFrame, save: bool = True) -> None:
        """Bar chart of strategy vs benchmark returns by regime."""
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(regime_df))
        width = 0.35

        ax.bar(x - width / 2, regime_df["strategy_ann_return"] * 100,
               width, label="Strategy", color="steelblue")
        ax.bar(x + width / 2, regime_df["bh_ann_return"] * 100,
               width, label="Buy & Hold", color="coral")

        regime_labels = {
            -2: "Bear Vol", -1: "Bear Quiet", 0: "Neutral",
            1: "Bull Vol", 2: "Bull Quiet",
        }
        ax.set_xticks(x)
        ax.set_xticklabels([regime_labels.get(r, str(r)) for r in regime_df["regime"]])
        ax.set_ylabel("Annualised Return (%)")
        ax.set_title("Performance by Market Regime")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "regime_performance.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def print_metrics(self, metrics: dict) -> str:
        """Format metrics as printable string."""
        table = self.comparison_table(metrics)
        lines = [
            "\n" + "=" * 60,
            "PERFORMANCE COMPARISON: Strategy vs Buy & Hold",
            "=" * 60,
        ]

        for _, row in table.iterrows():
            metric = row["metric"]
            s_val = row["strategy"]
            b_val = row["buy_hold"]

            if isinstance(s_val, float):
                s_str = f"{s_val:>12.4f}"
            else:
                s_str = f"{s_val:>12}"

            if isinstance(b_val, float):
                b_str = f"{b_val:>12.4f}"
            else:
                b_str = f"{b_val:>12}"

            lines.append(f"  {metric:<20s} {s_str}  {b_str}")

        lines.append("=" * 60)
        output = "\n".join(lines)
        return output
