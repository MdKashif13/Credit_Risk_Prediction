"""All matplotlib figures. Each function returns a Figure (never calls plt.show)."""
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAVY, TEAL, RED, AMBER, GREY = "#0f172a", "#0f766e", "#b91c1c", "#d97706", "#94a3b8"
TIER_COLORS = {"Auto-Approve": TEAL, "Manual Review": AMBER, "Auto-Decline": RED}


def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", color=NAVY)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def _fig(width=6.5, height=3.8):
    fig, ax = plt.subplots(figsize=(width, height), dpi=130)
    return fig, ax


def plot_target_distribution(default_rate: float):
    fig, ax = _fig(4.2, 3.6)
    ax.bar(["Repaid (0)", "Default (1)"], [1 - default_rate, default_rate], color=[TEAL, RED])
    for i, v in enumerate([1 - default_rate, default_rate]):
        ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontweight="bold")
    ax.set_ylim(0, 1.1)
    _style(ax, "Class balance", ylabel="Share of applications")
    fig.tight_layout()
    return fig


def plot_missing(table: pd.DataFrame):
    fig, ax = _fig(6.5, 5)
    data = table.iloc[::-1]
    ax.barh(data["column"], data["missing_share"] * 100, color=AMBER)
    _style(ax, "Columns with most missing values", xlabel="% missing")
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    return fig


def plot_numeric_by_target(df: pd.DataFrame, col: str, target: str):
    fig, ax = _fig()
    values = df[[col, target]].dropna()
    lo, hi = values[col].quantile([0.01, 0.99])
    values = values[(values[col] >= lo) & (values[col] <= hi)]
    bins = np.linspace(lo, hi, 40) if hi > lo else 10
    ax.hist(values.loc[values[target] == 0, col], bins=bins, alpha=0.6, color=TEAL, density=True, label="Repaid")
    ax.hist(values.loc[values[target] == 1, col], bins=bins, alpha=0.6, color=RED, density=True, label="Default")
    ax.legend(frameon=False)
    _style(ax, f"{col} distribution by outcome (1st-99th pct)", col, "Density")
    fig.tight_layout()
    return fig


def plot_default_by_category(table: pd.DataFrame, col: str, overall_rate: float):
    fig, ax = _fig(6.5, max(3, 0.35 * len(table) + 1))
    data = table.iloc[::-1]
    ax.barh(data[col], data["default_rate"] * 100, color=TEAL)
    ax.axvline(overall_rate * 100, color=RED, ls="--", lw=1, label=f"Portfolio {overall_rate:.1%}")
    ax.legend(frameon=False, loc="lower right")
    _style(ax, f"Default rate by {col}", xlabel="Default rate (%)")
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return fig


def plot_income_vs_loan(df: pd.DataFrame, income_col: str, loan_col: str, target: str, n: int = 6000):
    fig, ax = _fig(6.5, 4.2)
    sample = df[[income_col, loan_col, target]].dropna().sample(min(n, len(df)), random_state=1)
    for flag, colour, label in [(0, TEAL, "Repaid"), (1, RED, "Default")]:
        part = sample[sample[target] == flag]
        ax.scatter(part[income_col], part[loan_col], s=5, alpha=0.35, color=colour, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(frameon=False, markerscale=3)
    _style(ax, f"{income_col} vs {loan_col}", income_col, loan_col)
    fig.tight_layout()
    return fig


def plot_correlations(table: pd.DataFrame):
    fig, ax = _fig(6.5, 4.5)
    data = table.iloc[::-1]
    ax.barh(data["feature"], data["correlation"], color=[RED if v > 0 else TEAL for v in data["correlation"]])
    _style(ax, "Correlation with default flag", xlabel="Pearson r")
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return fig


def plot_roc(curves: Dict[str, tuple], aucs: Dict[str, float]):
    fig, ax = _fig(5, 4.4)
    colours = [TEAL, NAVY, AMBER]
    for (name, (fpr, tpr)), colour in zip(curves.items(), colours):
        ax.plot(fpr, tpr, color=colour, lw=2, label=f"{name} (AUC {aucs[name]:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=GREY)
    ax.legend(frameon=False, loc="lower right")
    _style(ax, "ROC curve (test set)", "False positive rate", "True positive rate")
    fig.tight_layout()
    return fig


def plot_calibration(tables: Dict[str, pd.DataFrame]):
    fig, ax = _fig(5, 4.4)
    top = max(float(t[["mean_pd", "observed"]].to_numpy().max()) for t in tables.values()) * 1.1
    ax.plot([0, top], [0, top], ls="--", color=GREY, label="Perfect calibration")
    for (name, table), colour in zip(tables.items(), [TEAL, NAVY, AMBER]):
        ax.plot(table["mean_pd"], table["observed"], marker="o", color=colour, label=name)
    ax.legend(frameon=False)
    _style(ax, "Calibration (decile bins, test set)", "Mean predicted PD", "Observed default rate")
    fig.tight_layout()
    return fig


def plot_score_distribution(pd_scores: np.ndarray, y: np.ndarray, approve: float, decline: float):
    fig, ax = _fig(6.5, 3.8)
    hi = float(np.quantile(pd_scores, 0.995))
    bins = np.linspace(0, hi, 26)
    ax.hist(pd_scores[y == 0], bins=bins, alpha=0.6, color=TEAL, density=True, label="Repaid")
    ax.hist(pd_scores[y == 1], bins=bins, alpha=0.6, color=RED, density=True, label="Default")
    ax.axvline(approve, color=NAVY, ls="--", lw=1.2)
    ax.axvline(decline, color=NAVY, ls="--", lw=1.2)
    ax.text(approve, ax.get_ylim()[1] * 0.92, f" approve < {approve:.1%}", fontsize=8, color=NAVY)
    ax.text(decline, ax.get_ylim()[1] * 0.80, f" decline > {decline:.1%}", fontsize=8, color=NAVY)
    ax.legend(frameon=False, loc="upper right")
    _style(ax, "Predicted PD distribution and routing thresholds", "Predicted probability of default", "Density")
    fig.tight_layout()
    return fig


def plot_ks(y: np.ndarray, scores: np.ndarray):
    fig, ax = _fig(5, 4.2)
    order = np.argsort(scores)
    y_sorted = y[order]
    cum_bad = np.cumsum(y_sorted) / max(y_sorted.sum(), 1)
    cum_good = np.cumsum(1 - y_sorted) / max((1 - y_sorted).sum(), 1)
    x = np.arange(len(y)) / len(y)
    ax.plot(x, cum_bad, color=RED, label="Defaulters")
    ax.plot(x, cum_good, color=TEAL, label="Non-defaulters")
    gap = np.abs(cum_bad - cum_good)
    i = int(gap.argmax())
    ax.vlines(x[i], cum_good[i], cum_bad[i], color=NAVY, lw=2)
    ax.text(x[i] + 0.02, (cum_good[i] + cum_bad[i]) / 2, f"KS = {gap[i]:.3f}", color=NAVY, fontweight="bold")
    ax.legend(frameon=False)
    _style(ax, "KS separation (test set)", "Share of applicants (low to high PD)", "Cumulative share")
    fig.tight_layout()
    return fig


def plot_tier_summary(summary: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), dpi=130)
    colours = [TIER_COLORS[str(t)] for t in summary["tier"]]
    axes[0].bar(summary["tier"].astype(str), summary["share"] * 100, color=colours)
    for i, v in enumerate(summary["share"] * 100):
        axes[0].text(i, v + 1, f"{v:.0f}%", ha="center", fontweight="bold", fontsize=9)
    _style(axes[0], "Share of applications", ylabel="%")
    axes[1].bar(summary["tier"].astype(str), summary["observed_default_rate"] * 100, color=colours)
    for i, v in enumerate(summary["observed_default_rate"] * 100):
        axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
    _style(axes[1], "Observed default rate", ylabel="%")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    return fig


def plot_risk_heatmap(matrix: pd.DataFrame):
    fig, ax = _fig(6.5, 3.8)
    values = matrix.to_numpy(dtype=float) * 100
    im = ax.imshow(values, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(matrix.shape[1]), matrix.columns)
    ax.set_yticks(range(matrix.shape[0]), [str(i) for i in matrix.index])
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if not np.isnan(values[i, j]):
                ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", fontsize=8)
    ax.set_title("Observed default rate (%) by DTI band and risk grade", fontsize=11, fontweight="bold",
                 loc="left", color=NAVY)
    ax.set_xlabel("Risk grade (A = lowest PD)")
    ax.set_ylabel("Instalment-to-income band")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


def plot_default_by_bins(table: pd.DataFrame, name: str, overall: float):
    fig, ax = _fig()
    ax.plot(range(len(table)), table["default_rate"] * 100, marker="o", color=TEAL)
    ax.axhline(overall * 100, color=RED, ls="--", lw=1, label="Portfolio")
    ax.set_xticks(range(len(table)), [f"{v:.2g}" for v in table["mean_value"]], rotation=45, fontsize=8)
    ax.legend(frameon=False)
    _style(ax, f"Default rate by {name} decile", f"{name} (bin mean)", "Default rate (%)")
    fig.tight_layout()
    return fig


def plot_importance(table: pd.DataFrame, value_col: str, title: str, top: int = 15):
    fig, ax = _fig(6.5, 4.6)
    data = table.head(top).iloc[::-1]
    ax.barh(data["feature"], data[value_col], color=TEAL)
    _style(ax, title, xlabel=value_col.replace("_", " "))
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return fig


def plot_air(table: pd.DataFrame, col: str, threshold: float = 0.80):
    fig, ax = _fig(6.0, max(2.8, 0.45 * len(table) + 1.2))
    data = table.iloc[::-1]
    colours = [TEAL if f == "PASS" else (RED if f == "REVIEW" else GREY) for f in data["flag"]]
    ax.barh(data["group"].astype(str), data["air"].fillna(0), color=colours)
    ax.axvline(threshold, color=RED, ls="--", lw=1.2, label=f"AIR = {threshold:.2f}")
    ax.set_xlim(0, 1.1)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _style(ax, f"Adverse Impact Ratio by {col}", xlabel="AIR (group approval / reference approval)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_confusion(counts: Dict[str, int], threshold: float):
    fig, ax = _fig(4.2, 3.6)
    matrix = np.array([[counts["TN"], counts["FP"]], [counts["FN"], counts["TP"]]])
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Pred. repay", "Pred. default"])
    ax.set_yticks([0, 1], ["Actual repay", "Actual default"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if matrix[i, j] > matrix.max() / 2 else NAVY)
    ax.set_title(f"Confusion matrix at PD >= {threshold:.1%}", fontsize=11, fontweight="bold", loc="left", color=NAVY)
    fig.tight_layout()
    return fig


def plot_woe_bins(table: pd.DataFrame, feature: str):
    fig, ax = _fig(6.0, 3.6)
    ax.bar(table["bin"].astype(str), table["woe"], color=[TEAL if w >= 0 else RED for w in table["woe"]])
    ax2 = ax.twinx()
    ax2.plot(table["bin"].astype(str), table["default_rate"] * 100, color=NAVY, marker="o")
    ax2.set_ylabel("Default rate (%)")
    _style(ax, f"WoE by bin: {feature}", "Bin", "Weight of evidence")
    fig.tight_layout()
    return fig
