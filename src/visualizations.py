"""Generate presentation-ready figures from the bank marketing dataset."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bank-full.csv"
FIGURES_PATH = ROOT / "outputs" / "figure"
REPORTS_PATH = ROOT / "outputs" / "reports"

NAVY = "#264653"
TEAL = "#2A9D8F"
CORAL = "#E76F51"
MUTED = "#65758B"
PALETTE = {"no": NAVY, "yes": TEAL}

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]

NUMERICAL_FEATURES = [
    "age",
    "balance",
    "duration",
    "campaign",
    "previous",
    "pdays",
]

BOX_PLOT_FEATURES = NUMERICAL_FEATURES + ["day"]
PRE_CALL_NUMERICAL_FEATURES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
]


def configure_style() -> None:
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font="DejaVu Sans",
        rc={
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D8E0E8",
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": "#E8EDF2",
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.titlesize": 17,
            "figure.titleweight": "bold",
        },
    )


def save_figure(figure: plt.Figure, filename: str) -> None:
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        FIGURES_PATH / filename,
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def plot_target_distribution(data: pd.DataFrame) -> None:
    counts = data["y"].value_counts().reindex(["no", "yes"], fill_value=0)
    total = int(counts.sum())
    labels = ["No subscription", "Subscribed"]
    colors = [NAVY, TEAL]

    figure, axis = plt.subplots(figsize=(7.5, 5))
    bars = axis.bar(labels, counts.values, color=colors, width=0.58, zorder=3)
    axis.set_title("Term deposit subscription")
    axis.set_ylabel("Customers")
    axis.set_ylim(0, int(counts.max() * 1.2))
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.grid(axis="y")
    axis.grid(axis="x", visible=False)
    axis.set_axisbelow(True)

    for bar, count in zip(bars, counts.values):
        percentage = count / total * 100
        axis.annotate(
            f"{count:,.0f}  ·  {percentage:.1f}%",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            color=NAVY,
        )

    save_figure(figure, "target_distribution.png")


def plot_categorical_rates(data: pd.DataFrame) -> None:
    figure, axes = plt.subplots(3, 3, figsize=(17, 13), sharex=True)
    figure.suptitle("Subscription rate by customer segment", y=1.01)

    for axis, feature in zip(axes.flat, CATEGORICAL_FEATURES):
        summary = (
            data.groupby(feature, observed=True)["target"]
            .agg(rate="mean", customers="size")
            .sort_values("rate")
        )
        labels = summary.index.astype(str)
        rates = summary["rate"] * 100
        bars = axis.barh(labels, rates, color=TEAL, height=0.68, zorder=3)
        axis.set_title(feature.replace("_", " ").title(), loc="left")
        axis.set_xlim(0, 70)
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=100))
        axis.tick_params(axis="y", labelsize=8)
        axis.grid(axis="x")
        axis.grid(axis="y", visible=False)
        axis.set_axisbelow(True)

        for bar, rate, count in zip(bars, rates, summary["customers"]):
            axis.annotate(
                f"{rate:.1f}%  (n={count:,})",
                (rate, bar.get_y() + bar.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.5,
                color=NAVY,
            )

    figure.supxlabel("Subscription rate")
    figure.supylabel("Customer category")
    figure.tight_layout()
    save_figure(figure, "categorical_features_target.png")


def plot_numerical_distributions(data: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    figure.suptitle("Distribution of numeric customer features", y=1.01)

    for axis, feature in zip(axes.flat, NUMERICAL_FEATURES):
        values = data[feature].dropna()
        upper_limit = values.quantile(0.99)
        sns.histplot(
            values.loc[values <= upper_limit],
            bins=32,
            color=NAVY,
            edgecolor="white",
            linewidth=0.35,
            ax=axis,
        )
        median = values.median()
        axis.axvline(median, color=CORAL, linestyle="--", linewidth=1.5)
        axis.set_title(feature.replace("_", " ").title(), loc="left")
        axis.set_xlabel(feature.replace("_", " ").title())
        axis.set_ylabel("Customers")
        axis.set_xlim(left=min(0, values.min()), right=upper_limit)
        axis.text(
            0.97,
            0.92,
            f"Median: {median:,.0f}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            color=CORAL,
            fontsize=9,
        )

    figure.text(
        0.5,
        0.01,
        "For readability, values above each feature's 99th percentile are clipped.",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    save_figure(figure, "numerical_distributions.png")


def plot_feature_boxplots(data: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    figure.suptitle("Numeric features by subscription outcome", y=1.01)
    axes_flat = list(axes.flat)

    for axis, feature in zip(axes_flat, BOX_PLOT_FEATURES):
        groups = [
            data.loc[data["y"] == label, feature].dropna().to_numpy()
            for label in ["no", "yes"]
        ]
        result = axis.boxplot(
            groups,
            tick_labels=["No", "Yes"],
            patch_artist=True,
            showfliers=False,
            whis=(5, 95),
            widths=0.55,
            medianprops={"color": CORAL, "linewidth": 2},
            whiskerprops={"color": MUTED},
            capprops={"color": MUTED},
            boxprops={"edgecolor": NAVY, "linewidth": 1},
        )
        for patch, label in zip(result["boxes"], ["no", "yes"]):
            patch.set_facecolor(PALETTE[label])
            patch.set_alpha(0.75)

        lower = data[feature].quantile(0.01)
        upper = data[feature].quantile(0.99)
        axis.set_ylim(lower, upper)
        axis.set_title(feature.replace("_", " ").title(), loc="left")
        axis.set_ylabel(feature.replace("_", " ").title())
        axis.grid(axis="y")
        axis.grid(axis="x", visible=False)
        axis.set_axisbelow(True)

    for axis in axes_flat[len(BOX_PLOT_FEATURES) :]:
        axis.remove()

    figure.text(
        0.5,
        0.01,
        "Outliers are hidden; whiskers show the 5th–95th percentiles and axes the 1st–99th.",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    save_figure(figure, "boxplots_comparison.png")


def plot_pre_call_correlation(data: pd.DataFrame) -> None:
    correlation_data = data[PRE_CALL_NUMERICAL_FEATURES].copy()
    correlation_data["Subscription"] = data["target"]
    correlation = correlation_data.corr()
    labels = [feature.replace("_", " ").title() for feature in correlation.columns]
    correlation.index = labels
    correlation.columns = labels
    mask = np.triu(np.ones_like(correlation, dtype=bool), k=1)

    figure, axis = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        correlation,
        mask=mask,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.7,
        linecolor="white",
        annot_kws={"fontsize": 9},
        cbar_kws={"shrink": 0.8, "label": "Pearson correlation"},
        ax=axis,
    )
    axis.set_title("Correlation of pre-call numeric features", pad=18)
    axis.tick_params(axis="x", rotation=35)
    axis.tick_params(axis="y", rotation=0)
    figure.text(
        0.5,
        0.02,
        "Call duration is excluded because it is only known after contacting the customer.",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(figure, "correlation_heatmap.png")


def plot_model_comparison(
    results: dict,
    selected_model: str,
    output_directory: Path = FIGURES_PATH,
) -> None:
    configure_style()
    names = list(results)
    positions = np.arange(len(names))
    average_precision = np.array(
        [results[name]["average_precision"] for name in names]
    )
    f1_scores = np.array([results[name]["f1"] for name in names])
    colors = [TEAL if name == selected_model else NAVY for name in names]

    figure, axis = plt.subplots(figsize=(10.5, 5.5))
    height = 0.34
    bars_ap = axis.barh(
        positions - height / 2,
        average_precision,
        height,
        color=colors,
        label="Average precision",
    )
    bars_f1 = axis.barh(
        positions + height / 2,
        f1_scores,
        height,
        color=colors,
        alpha=0.58,
        label="F1 at validation-selected threshold",
    )
    labels = [
        "HistGradientBoosting (selected)" if name == selected_model else name
        for name in names
    ]
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 0.62)
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.set_xlabel("Validation score")
    axis.set_title("Model comparison on validation data", loc="left")
    axis.grid(axis="x")
    axis.grid(axis="y", visible=False)
    axis.set_axisbelow(True)

    for bars in (bars_ap, bars_f1):
        for bar in bars:
            axis.annotate(
                f"{bar.get_width():.1%}",
                (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                color=NAVY,
            )

    figure.legend(
        handles=[bars_ap, bars_f1],
        labels=[
            "Average precision",
            "F1 at validation-selected threshold",
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    figure.text(
        0.5,
        0.005,
        "F1 thresholds were tuned on validation data; average precision is threshold-independent.",
        ha="center",
        color=MUTED,
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    output_directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_directory / "model_comparison.png",
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def write_visualization_summary(data: pd.DataFrame) -> None:
    target_rate = data["target"].mean()
    month_rates = data.groupby("month", observed=True)["target"].mean()
    poutcome_rates = data.groupby("poutcome", observed=True)["target"].mean()
    job_rates = data.groupby("job", observed=True)["target"].mean()

    summary = [
        "VISUALIZATION SUMMARY",
        "=" * 72,
        "",
        "Figures regenerated from data/bank-full.csv:",
        "- target_distribution.png",
        "- categorical_features_target.png",
        "- numerical_distributions.png",
        "- boxplots_comparison.png",
        "- correlation_heatmap.png (pre-call numeric features; duration excluded)",
        "- model_comparison.png (when model evaluation metrics are available)",
        "",
        f"Overall subscription rate: {target_rate:.1%}",
        f"Highest month rate: {month_rates.idxmax()} ({month_rates.max():.1%})",
        f"Lowest month rate: {month_rates.idxmin()} ({month_rates.min():.1%})",
        f"Highest prior-outcome rate: {poutcome_rates.idxmax()} ({poutcome_rates.max():.1%})",
        f"Highest job-segment rate: {job_rates.idxmax()} ({job_rates.max():.1%})",
        "",
        "Note: These are descriptive associations, not causal effects.",
        "Call duration is shown only in descriptive plots; it is unavailable before a call.",
    ]
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)
    (REPORTS_PATH / "visualization_summary.txt").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )


def generate_visualizations(data: pd.DataFrame) -> None:
    if "y" not in data:
        raise ValueError("Dataset must contain the 'y' target column")
    data = data.copy()
    data["target"] = data["y"].map({"no": 0, "yes": 1})
    if data["target"].isna().any():
        raise ValueError("Target column 'y' must contain only 'yes' and 'no'")

    configure_style()
    plot_target_distribution(data)
    plot_categorical_rates(data)
    plot_numerical_distributions(data)
    plot_feature_boxplots(data)
    plot_pre_call_correlation(data)
    write_visualization_summary(data)

    metrics_path = ROOT / "outputs" / "models" / "model_metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        plot_model_comparison(
            metrics["validation_comparison"],
            metrics["selected_model"],
        )


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    generate_visualizations(pd.read_csv(DATA_PATH, sep=";"))
    print(f"Figures and summary report saved under {ROOT / 'outputs'}")


if __name__ == "__main__":
    main()
