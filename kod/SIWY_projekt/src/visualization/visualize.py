"""Visualization utilities for TSP permutation benchmark results.

Reads benchmark_results.csv produced by permutation_benchmark.py and saves
publication-ready matplotlib figures into reports/figures/.

Usage:
    python src/visualization/visualize.py
    python src/visualization/visualize.py --input reports/benchmark_results.csv \
        --figures-dir reports/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "reports" / "benchmark_results.csv"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

MODEL_STYLES: dict[str, dict[str, str]] = {
    "TabPFN": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
    "LinearRegression": {"color": "#2ca02c", "marker": "s", "linestyle": "--"},
    "Ridge": {"color": "#17becf", "marker": "D", "linestyle": "-."},
    "LightGBM": {"color": "#ff7f0e", "marker": "^", "linestyle": "-"},
    "RandomForest": {"color": "#9467bd", "marker": "v", "linestyle": "-"},
    "DecisionTree": {"color": "#d62728", "marker": "x", "linestyle": ":"},
}

MODEL_ORDER = [
    "TabPFN",
    "LinearRegression",
    "Ridge",
    "LightGBM",
    "RandomForest",
    "DecisionTree",
]


def _ordered_models(df: pd.DataFrame) -> list[str]:
    present = list(df["model"].unique())
    ordered = [m for m in MODEL_ORDER if m in present]
    extras = sorted(m for m in present if m not in MODEL_ORDER)
    return ordered + extras


def _style_for(model: str) -> dict[str, str]:
    return MODEL_STYLES.get(
        model, {"color": "#7f7f7f", "marker": "o", "linestyle": "-"}
    )


def _aggregate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "total_time_s" not in df.columns:
        df["total_time_s"] = df["fit_time_s"] + df["predict_time_s"]
    metrics = ["mae", "nmae", "rmse", "r2", "total_time_s"]
    agg = (
        df.groupby(["n_cities", "context_size", "model"], as_index=False)
        .agg(
            **{
                f"{m}_mean": (m, "mean")
                for m in metrics
            },
            **{
                f"{m}_std": (m, "std")
                for m in metrics
            },
        )
    )
    for m in metrics:
        agg[f"{m}_std"] = agg[f"{m}_std"].fillna(0.0)
    return agg


def plot_learning_curves(
    agg_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    output_path: Path,
    y_limits: tuple[float, float] | None = None,
) -> Path:
    """Plot metric vs. context size with +/-1 std bands, faceted by n_cities."""
    cities = sorted(agg_df["n_cities"].unique())
    models = _ordered_models(agg_df)

    n_cols = min(2, len(cities))
    n_rows = int(np.ceil(len(cities) / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(6.2 * n_cols, 4.4 * n_rows), squeeze=False
    )

    for idx, n_cities in enumerate(cities):
        ax = axes[idx // n_cols][idx % n_cols]
        sub = agg_df[agg_df["n_cities"] == n_cities]

        for model in models:
            m_df = sub[sub["model"] == model].sort_values("context_size")
            if m_df.empty:
                continue
            style = _style_for(model)
            x = m_df["context_size"].to_numpy()
            y = m_df[f"{metric}_mean"].to_numpy()
            y_std = m_df[f"{metric}_std"].to_numpy()

            ax.plot(
                x,
                y,
                label=model,
                linewidth=2.0,
                markersize=6,
                **style,
            )
            if np.any(y_std > 0):
                ax.fill_between(
                    x,
                    y - y_std,
                    y + y_std,
                    color=style["color"],
                    alpha=0.14,
                )

        ax.set_title(f"{n_cities} miast", fontsize=12, fontweight="bold")
        ax.set_xlabel("Rozmiar kontekstu treningowego")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.35)
        if y_limits is not None:
            ax.set_ylim(*y_limits)

    for empty_idx in range(len(cities), n_rows * n_cols):
        axes[empty_idx // n_cols][empty_idx % n_cols].set_visible(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=min(len(labels), 6),
        frameon=True,
    )
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_scaling_by_cities(
    agg_df: pd.DataFrame,
    output_path: Path,
) -> Path | None:
    """Plot NMAE and R² vs. permutation length (n_cities) at selected context sizes."""
    cities = sorted(agg_df["n_cities"].unique())
    if len(cities) < 2:
        return None

    context_counts = (
        agg_df.groupby("context_size")["n_cities"].nunique()
    )
    common_contexts = sorted(
        context_counts[context_counts == len(cities)].index.tolist()
    )
    if not common_contexts:
        common_contexts = sorted(
            context_counts[context_counts >= 2].index.tolist()
        )
    if not common_contexts:
        return None

    chosen_contexts = (
        [common_contexts[0], common_contexts[-1]]
        if len(common_contexts) >= 2
        else [common_contexts[0]]
    )
    models = _ordered_models(agg_df)

    fig, axes = plt.subplots(
        len(chosen_contexts),
        2,
        figsize=(12, 4.3 * len(chosen_contexts)),
        squeeze=False,
    )

    for row_idx, ctx in enumerate(chosen_contexts):
        sub = agg_df[agg_df["context_size"] == ctx]
        for col_idx, (metric, ylabel, ylim) in enumerate(
            [
                ("nmae", "Znormalizowane MAE (MAE / średni koszt)", None),
                ("r2", "Współczynnik determinacji R²", (-0.25, 1.05)),
            ]
        ):
            ax = axes[row_idx][col_idx]
            for model in models:
                m_df = sub[sub["model"] == model].sort_values("n_cities")
                if m_df.empty:
                    continue
                style = _style_for(model)
                x = m_df["n_cities"].to_numpy()
                y = m_df[f"{metric}_mean"].to_numpy()
                y_std = m_df[f"{metric}_std"].to_numpy()
                ax.plot(
                    x,
                    y,
                    label=model,
                    linewidth=2.0,
                    markersize=6,
                    **style,
                )
                if np.any(y_std > 0):
                    ax.fill_between(
                        x, y - y_std, y + y_std, color=style["color"], alpha=0.14
                    )

            ax.set_title(
                f"Skalowanie z liczbą miast (kontekst = {ctx})",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_xlabel("Liczba miast (długość permutacji)")
            ax.set_ylabel(ylabel)
            ax.set_xticks(cities)
            ax.grid(True, linestyle="--", alpha=0.35)
            if ylim is not None:
                ax.set_ylim(*ylim)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=min(len(labels), 6),
        frameon=True,
    )
    fig.suptitle(
        "Wpływ długości permutacji na jakość predykcji",
        fontsize=14,
        fontweight="bold",
        y=1.05,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_tabpfn_heatmap(
    agg_df: pd.DataFrame,
    output_path: Path,
) -> Path | None:
    """Plot a (n_cities x context_size) heatmap of TabPFN NMAE and R²."""
    tabpfn_df = agg_df[agg_df["model"] == "TabPFN"]
    if tabpfn_df.empty:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    configs = [
        ("nmae_mean", "TabPFN: Znormalizowane MAE (mniej = lepiej)", "YlOrRd"),
        ("r2_mean", "TabPFN: R² (więcej = lepiej)", "YlGn"),
    ]

    for ax, (col, title, cmap) in zip(axes, configs):
        pivot = tabpfn_df.pivot(
            index="n_cities", columns="context_size", values=col
        ).sort_index()
        data = pivot.to_numpy(dtype=float)
        im = ax.imshow(data, aspect="auto", cmap=cmap)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(c) for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(r) for r in pivot.index])
        ax.set_xlabel("Rozmiar kontekstu")
        ax.set_ylabel("Liczba miast")
        ax.set_title(title, fontsize=11, fontweight="bold")

        vmin = float(np.nanmin(data))
        vmax = float(np.nanmax(data))
        span = vmax - vmin if vmax > vmin else 1.0
        for r in range(data.shape[0]):
            for c in range(data.shape[1]):
                val = data[r, c]
                text = "—" if np.isnan(val) else f"{val:.3f}"
                norm_val = 0.0 if np.isnan(val) else (val - vmin) / span
                text_color = "white" if norm_val > 0.62 else "black"
                ax.text(
                    c,
                    r,
                    text,
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold",
                )

    fig.suptitle(
        "Mapa jakości TabPFN (długość permutacji × rozmiar kontekstu)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_runtime_comparison(
    agg_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot average total runtime (fit + predict) vs. context size on log scale."""
    models = _ordered_models(agg_df)
    runtime_df = (
        agg_df.groupby(["context_size", "model"], as_index=False)[
            "total_time_s_mean"
        ]
        .mean()
        .sort_values("context_size")
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for model in models:
        sub = runtime_df[runtime_df["model"] == model]
        if sub.empty:
            continue
        style = _style_for(model)
        ax.plot(
            sub["context_size"],
            sub["total_time_s_mean"],
            label=model,
            linewidth=2.0,
            markersize=6,
            **style,
        )

    ax.set_yscale("log")
    ax.set_xlabel("Rozmiar kontekstu treningowego")
    ax.set_ylabel("Średni czas fit + predict [s] (skala log)")
    ax.set_title(
        "Porównanie czasu działania modeli", fontsize=13, fontweight="bold"
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_figures(
    input_path: Path,
    figures_dir: Path,
) -> list[Path]:
    """Generate the full suite of benchmark figures from a results CSV."""
    df = pd.read_csv(input_path)
    if df.empty:
        raise ValueError(f"Plik {input_path} nie zawiera żadnych wyników.")

    agg_df = _aggregate(df)
    generated: list[Path] = []

    generated.append(
        plot_learning_curves(
            agg_df,
            metric="nmae",
            ylabel="Znormalizowane MAE (MAE / średni koszt)",
            title="Krzywe uczenia: Znormalizowane MAE w funkcji rozmiaru kontekstu",
            output_path=figures_dir / "learning_curves_nmae.png",
        )
    )
    generated.append(
        plot_learning_curves(
            agg_df,
            metric="r2",
            ylabel="Współczynnik determinacji R²",
            title="Krzywe uczenia: R² w funkcji rozmiaru kontekstu",
            output_path=figures_dir / "learning_curves_r2.png",
            y_limits=(-0.25, 1.05),
        )
    )

    scaling_path = plot_scaling_by_cities(
        agg_df, figures_dir / "scaling_by_cities.png"
    )
    if scaling_path is not None:
        generated.append(scaling_path)

    heatmap_path = plot_tabpfn_heatmap(
        agg_df, figures_dir / "tabpfn_heatmap.png"
    )
    if heatmap_path is not None:
        generated.append(heatmap_path)

    generated.append(
        plot_runtime_comparison(
            agg_df, figures_dir / "runtime_comparison.png"
        )
    )

    return generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generuje wykresy z wyników benchmarku permutacyjnego TSP."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Ścieżka do pliku CSV z wynikami (domyślnie: {DEFAULT_INPUT}).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help=f"Katalog docelowy na wykresy (domyślnie: {DEFAULT_FIGURES_DIR}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = generate_all_figures(args.input, args.figures_dir)
    print("Wygenerowano wykresy:")
    for path in paths:
        print(f" - {path}")


if __name__ == "__main__":
    main()
