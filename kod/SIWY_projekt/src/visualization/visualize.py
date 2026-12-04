"""Generate PNG figures from TSP permutation benchmark CSV results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    BenchmarkConfig,
    resolve_path,
)
from src.enums import (  # noqa: E402
    MetricName,
    ModelName,
    PlotFilename,
    ResultColumn,
    StatSuffix,
    stat_column,
)

FIGURE_DPI = 200
LINE_WIDTH = 2.0
MARKER_SIZE = 6
BAND_ALPHA = 0.14
GRID_ALPHA = 0.35
R2_Y_LIMITS = (-0.25, 1.05)
MAX_PANEL_COLS = 2
MAX_LEGEND_COLS = 6
MIN_CITIES_FOR_SCALING = 2
HEATMAP_WHITE_TEXT_THRESHOLD = 0.62
DEFAULT_MODEL_STYLE: dict[str, str] = {
    "color": "#7f7f7f",
    "marker": "o",
    "linestyle": "-",
}

AGGREGATED_METRICS: tuple[MetricName, ...] = (
    MetricName.MAE,
    MetricName.NMAE,
    MetricName.RMSE,
    MetricName.R2,
    MetricName.TOTAL_TIME_S,
)


MODEL_STYLES: dict[str, dict[str, str]] = {
    ModelName.TABPFN: {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
    ModelName.LINEAR_REGRESSION: {"color": "#2ca02c", "marker": "s", "linestyle": "--"},
    ModelName.RIDGE: {"color": "#17becf", "marker": "D", "linestyle": "-."},
    ModelName.LIGHTGBM: {"color": "#ff7f0e", "marker": "^", "linestyle": "-"},
    ModelName.RANDOM_FOREST: {"color": "#9467bd", "marker": "v", "linestyle": "-"},
    ModelName.DECISION_TREE: {"color": "#d62728", "marker": "x", "linestyle": ":"},
}
MODEL_ORDER = list(MODEL_STYLES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate PNG plots from benchmark CSV results."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional override path for the benchmark results CSV.",
    )
    return parser.parse_args()


def _ordered_models(df: pd.DataFrame) -> list[str]:
    present = list(df[ResultColumn.MODEL].unique())
    return [m for m in MODEL_ORDER if m in present] + sorted(
        m for m in present if m not in MODEL_ORDER
    )


def _aggregate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[MetricName.TOTAL_TIME_S] = (
        df[MetricName.FIT_TIME_S] + df[MetricName.PREDICT_TIME_S]
    )
    group_cols = [
        ResultColumn.N_CITIES,
        ResultColumn.CONTEXT_SIZE,
        ResultColumn.MODEL,
    ]
    agg = df.groupby(group_cols, as_index=False).agg(
        **{
            stat_column(metric, stat): (metric, stat)
            for metric in AGGREGATED_METRICS
            for stat in (StatSuffix.MEAN, StatSuffix.STD)
        }
    )
    for metric in AGGREGATED_METRICS:
        std_col = stat_column(metric, StatSuffix.STD)
        agg[std_col] = agg[std_col].fillna(0.0)
    return agg


def _plot_series(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_col: ResultColumn,
    metric: MetricName,
    models: list[str],
) -> None:
    mean_col = stat_column(metric, StatSuffix.MEAN)
    std_col = stat_column(metric, StatSuffix.STD)
    for model in models:
        sub = df[df[ResultColumn.MODEL] == model].sort_values(x_col)
        if sub.empty:
            continue
        style = MODEL_STYLES.get(model, DEFAULT_MODEL_STYLE)
        x = sub[x_col].to_numpy()
        y = sub[mean_col].to_numpy()
        y_std = sub[std_col].to_numpy()
        ax.plot(
            x, y, label=model, linewidth=LINE_WIDTH, markersize=MARKER_SIZE, **style
        )
        if np.any(y_std > 0):
            ax.fill_between(
                x, y - y_std, y + y_std, color=style["color"], alpha=BAND_ALPHA
            )


def _save_fig(fig: plt.Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_learning_curves(
    agg_df: pd.DataFrame,
    metric: MetricName,
    ylabel: str,
    title: str,
    output_path: Path,
    y_limits: tuple[float, float] | None = None,
) -> Path:
    cities = sorted(agg_df[ResultColumn.N_CITIES].unique())
    models = _ordered_models(agg_df)
    n_cols = min(MAX_PANEL_COLS, len(cities))
    n_rows = int(np.ceil(len(cities) / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(6.2 * n_cols, 4.4 * n_rows), squeeze=False
    )
    for idx, n_cities in enumerate(cities):
        ax = axes[idx // n_cols][idx % n_cols]
        subset = agg_df[agg_df[ResultColumn.N_CITIES] == n_cities]
        _plot_series(ax, subset, ResultColumn.CONTEXT_SIZE, metric, models)
        ax.set_title(f"{n_cities} cities", fontsize=12, fontweight="bold")
        ax.set_xlabel("Training context size")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=GRID_ALPHA)
        if y_limits is not None:
            ax.set_ylim(*y_limits)

    for empty in range(len(cities), n_rows * n_cols):
        axes[empty // n_cols][empty % n_cols].set_visible(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=min(len(labels), MAX_LEGEND_COLS),
        frameon=True,
    )
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_fig(fig, output_path)


def plot_scaling_by_cities(agg_df: pd.DataFrame, output_path: Path) -> Path | None:
    cities = sorted(agg_df[ResultColumn.N_CITIES].unique())
    if len(cities) < MIN_CITIES_FOR_SCALING:
        return None

    counts = agg_df.groupby(ResultColumn.CONTEXT_SIZE)[ResultColumn.N_CITIES].nunique()
    common = sorted(counts[counts == len(cities)].index.tolist()) or sorted(
        counts[counts >= MIN_CITIES_FOR_SCALING].index.tolist()
    )
    if not common:
        return None

    chosen = [common[0], common[-1]] if len(common) >= 2 else [common[0]]
    models = _ordered_models(agg_df)
    fig, axes = plt.subplots(
        len(chosen), 2, figsize=(12, 4.3 * len(chosen)), squeeze=False
    )

    panels: tuple[tuple[MetricName, str, tuple[float, float] | None], ...] = (
        (MetricName.NMAE, "Normalized MAE (MAE / mean tour cost)", None),
        (MetricName.R2, "Coefficient of determination (R²)", R2_Y_LIMITS),
    )

    for row_idx, ctx in enumerate(chosen):
        sub = agg_df[agg_df[ResultColumn.CONTEXT_SIZE] == ctx]
        for col_idx, (metric, ylabel, ylim) in enumerate(panels):
            ax = axes[row_idx][col_idx]
            _plot_series(ax, sub, ResultColumn.N_CITIES, metric, models)
            ax.set_title(f"Context size = {ctx}", fontsize=11, fontweight="bold")
            ax.set_xlabel("Number of cities (permutation length)")
            ax.set_ylabel(ylabel)
            ax.set_xticks(cities)
            ax.grid(True, linestyle="--", alpha=GRID_ALPHA)
            if ylim is not None:
                ax.set_ylim(*ylim)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=min(len(labels), MAX_LEGEND_COLS),
        frameon=True,
    )
    fig.suptitle(
        "Effect of permutation length on prediction quality",
        fontsize=14,
        fontweight="bold",
        y=1.05,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_fig(fig, output_path)


def plot_tabpfn_heatmap(agg_df: pd.DataFrame, output_path: Path) -> Path | None:
    tabpfn_df = agg_df[agg_df[ResultColumn.MODEL] == ModelName.TABPFN]
    if tabpfn_df.empty:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    heatmap_specs = (
        (
            stat_column(MetricName.NMAE, StatSuffix.MEAN),
            "TabPFN: Normalized MAE (lower is better)",
            "YlOrRd",
        ),
        (
            stat_column(MetricName.R2, StatSuffix.MEAN),
            "TabPFN: R² (higher is better)",
            "YlGn",
        ),
    )

    for ax, (col, title, cmap) in zip(axes, heatmap_specs):
        pivot = tabpfn_df.pivot(
            index=ResultColumn.N_CITIES,
            columns=ResultColumn.CONTEXT_SIZE,
            values=col,
        ).sort_index()
        data = pivot.to_numpy(dtype=float)
        im = ax.imshow(data, aspect="auto", cmap=cmap)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(c) for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(r) for r in pivot.index])
        ax.set_xlabel("Training context size")
        ax.set_ylabel("Number of cities")
        ax.set_title(title, fontsize=11, fontweight="bold")

        vmin, vmax = float(np.nanmin(data)), float(np.nanmax(data))
        span = vmax - vmin if vmax > vmin else 1.0
        for r in range(data.shape[0]):
            for c in range(data.shape[1]):
                val = data[r, c]
                text = "—" if np.isnan(val) else f"{val:.3f}"
                is_dark = (
                    not np.isnan(val)
                    and (val - vmin) / span > HEATMAP_WHITE_TEXT_THRESHOLD
                )
                ax.text(
                    c,
                    r,
                    text,
                    ha="center",
                    va="center",
                    color="white" if is_dark else "black",
                    fontsize=9,
                    fontweight="bold",
                )

    fig.suptitle(
        "TabPFN performance map (permutation length × context size)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, output_path)


def plot_runtime_comparison(agg_df: pd.DataFrame, output_path: Path) -> Path:
    models = _ordered_models(agg_df)
    time_col = stat_column(MetricName.TOTAL_TIME_S, StatSuffix.MEAN)
    runtime_df = (
        agg_df.groupby(
            [ResultColumn.CONTEXT_SIZE, ResultColumn.MODEL], as_index=False
        )[time_col]
        .mean()
        .sort_values(ResultColumn.CONTEXT_SIZE)
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for model in models:
        sub = runtime_df[runtime_df[ResultColumn.MODEL] == model]
        if sub.empty:
            continue
        style = MODEL_STYLES.get(model, DEFAULT_MODEL_STYLE)
        ax.plot(
            sub[ResultColumn.CONTEXT_SIZE],
            sub[time_col],
            label=model,
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            **style,
        )

    ax.set_yscale("log")
    ax.set_xlabel("Training context size")
    ax.set_ylabel("Mean fit + predict time [s] (log scale)")
    ax.set_title("Model runtime comparison", fontsize=13, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=GRID_ALPHA)
    ax.legend(frameon=True)
    fig.tight_layout()
    return _save_fig(fig, output_path)


def generate_all_figures(input_path: Path, figures_dir: Path) -> list[Path]:
    df = pd.read_csv(input_path)
    if df.empty:
        raise ValueError(f"Input CSV contains no rows: {input_path}")

    agg_df = _aggregate(df)
    paths = [
        plot_learning_curves(
            agg_df,
            MetricName.NMAE,
            "Normalized MAE (MAE / mean tour cost)",
            "Learning curves: Normalized MAE vs. context size",
            figures_dir / PlotFilename.LEARNING_CURVES_NMAE,
        ),
        plot_learning_curves(
            agg_df,
            MetricName.R2,
            "Coefficient of determination (R²)",
            "Learning curves: R² vs. context size",
            figures_dir / PlotFilename.LEARNING_CURVES_R2,
            y_limits=R2_Y_LIMITS,
        ),
    ]
    for extra in (
        plot_scaling_by_cities(
            agg_df, figures_dir / PlotFilename.SCALING_BY_CITIES
        ),
        plot_tabpfn_heatmap(agg_df, figures_dir / PlotFilename.TABPFN_HEATMAP),
    ):
        if extra is not None:
            paths.append(extra)
    paths.append(
        plot_runtime_comparison(
            agg_df, figures_dir / PlotFilename.RUNTIME_COMPARISON
        )
    )
    return paths


def main() -> None:
    args = parse_args()
    config = BenchmarkConfig.from_yaml(args.config)
    input_path = (
        resolve_path(args.input)
        if args.input is not None
        else config.experiment.output_csv
    )
    paths = generate_all_figures(input_path, config.experiment.figures_dir)
    print("Generated figures:")
    for path in paths:
        print(f" - {path}")


if __name__ == "__main__":
    main()
