"""Generuje wykresy PNG z wyników benchmarku na podstawie configs/benchmark.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "benchmark.yaml"

MODEL_STYLES: dict[str, dict[str, str]] = {
    "TabPFN": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
    "LinearRegression": {"color": "#2ca02c", "marker": "s", "linestyle": "--"},
    "Ridge": {"color": "#17becf", "marker": "D", "linestyle": "-."},
    "LightGBM": {"color": "#ff7f0e", "marker": "^", "linestyle": "-"},
    "RandomForest": {"color": "#9467bd", "marker": "v", "linestyle": "-"},
    "DecisionTree": {"color": "#d62728", "marker": "x", "linestyle": ":"},
}
MODEL_ORDER = list(MODEL_STYLES)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _ordered_models(df: pd.DataFrame) -> list[str]:
    present = list(df["model"].unique())
    return [m for m in MODEL_ORDER if m in present] + sorted(
        m for m in present if m not in MODEL_ORDER
    )


def _aggregate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_time_s"] = df["fit_time_s"] + df["predict_time_s"]
    metrics = ["mae", "nmae", "rmse", "r2", "total_time_s"]
    agg = df.groupby(["n_cities", "context_size", "model"], as_index=False).agg(
        **{f"{m}_mean": (m, "mean") for m in metrics},
        **{f"{m}_std": (m, "std") for m in metrics},
    )
    for m in metrics:
        agg[f"{m}_std"] = agg[f"{m}_std"].fillna(0.0)
    return agg


def _plot_series(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_col: str,
    metric: str,
    models: list[str],
) -> None:
    for model in models:
        sub = df[df["model"] == model].sort_values(x_col)
        if sub.empty:
            continue
        style = MODEL_STYLES.get(
            model, {"color": "#7f7f7f", "marker": "o", "linestyle": "-"}
        )
        x = sub[x_col].to_numpy()
        y = sub[f"{metric}_mean"].to_numpy()
        y_std = sub[f"{metric}_std"].to_numpy()
        ax.plot(x, y, label=model, linewidth=2.0, markersize=6, **style)
        if np.any(y_std > 0):
            ax.fill_between(x, y - y_std, y + y_std, color=style["color"], alpha=0.14)


def _save_fig(fig: plt.Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_learning_curves(
    agg_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    output_path: Path,
    y_limits: tuple[float, float] | None = None,
) -> Path:
    cities = sorted(agg_df["n_cities"].unique())
    models = _ordered_models(agg_df)
    n_cols = min(2, len(cities))
    n_rows = int(np.ceil(len(cities) / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(6.2 * n_cols, 4.4 * n_rows), squeeze=False
    )
    for idx, n_cities in enumerate(cities):
        ax = axes[idx // n_cols][idx % n_cols]
        _plot_series(
            ax, agg_df[agg_df["n_cities"] == n_cities], "context_size", metric, models
        )
        ax.set_title(f"{n_cities} miast", fontsize=12, fontweight="bold")
        ax.set_xlabel("Rozmiar kontekstu treningowego")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.35)
        if y_limits is not None:
            ax.set_ylim(*y_limits)

    for empty in range(len(cities), n_rows * n_cols):
        axes[empty // n_cols][empty % n_cols].set_visible(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
        ncol=min(len(labels), 6), frameon=True,
    )
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_fig(fig, output_path)


def plot_scaling_by_cities(agg_df: pd.DataFrame, output_path: Path) -> Path | None:
    cities = sorted(agg_df["n_cities"].unique())
    if len(cities) < 2:
        return None

    counts = agg_df.groupby("context_size")["n_cities"].nunique()
    common = sorted(counts[counts == len(cities)].index.tolist()) or sorted(
        counts[counts >= 2].index.tolist()
    )
    if not common:
        return None

    chosen = [common[0], common[-1]] if len(common) >= 2 else [common[0]]
    models = _ordered_models(agg_df)
    fig, axes = plt.subplots(len(chosen), 2, figsize=(12, 4.3 * len(chosen)), squeeze=False)

    for row_idx, ctx in enumerate(chosen):
        sub = agg_df[agg_df["context_size"] == ctx]
        for col_idx, (metric, ylabel, ylim) in enumerate(
            [
                ("nmae", "Znormalizowane MAE (MAE / średni koszt)", None),
                ("r2", "Współczynnik determinacji R²", (-0.25, 1.05)),
            ]
        ):
            ax = axes[row_idx][col_idx]
            _plot_series(ax, sub, "n_cities", metric, models)
            ax.set_title(f"Kontekst = {ctx}", fontsize=11, fontweight="bold")
            ax.set_xlabel("Liczba miast (długość permutacji)")
            ax.set_ylabel(ylabel)
            ax.set_xticks(cities)
            ax.grid(True, linestyle="--", alpha=0.35)
            if ylim is not None:
                ax.set_ylim(*ylim)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=min(len(labels), 6), frameon=True,
    )
    fig.suptitle("Wpływ długości permutacji na jakość predykcji", fontsize=14, fontweight="bold", y=1.05)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_fig(fig, output_path)


def plot_tabpfn_heatmap(agg_df: pd.DataFrame, output_path: Path) -> Path | None:
    tabpfn_df = agg_df[agg_df["model"] == "TabPFN"]
    if tabpfn_df.empty:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (col, title, cmap) in zip(
        axes,
        [
            ("nmae_mean", "TabPFN: Znormalizowane MAE (mniej = lepiej)", "YlOrRd"),
            ("r2_mean", "TabPFN: R² (więcej = lepiej)", "YlGn"),
        ],
    ):
        pivot = tabpfn_df.pivot(index="n_cities", columns="context_size", values=col).sort_index()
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

        vmin, vmax = float(np.nanmin(data)), float(np.nanmax(data))
        span = vmax - vmin if vmax > vmin else 1.0
        for r in range(data.shape[0]):
            for c in range(data.shape[1]):
                val = data[r, c]
                text = "—" if np.isnan(val) else f"{val:.3f}"
                color = "white" if (not np.isnan(val) and (val - vmin) / span > 0.62) else "black"
                ax.text(c, r, text, ha="center", va="center", color=color, fontsize=9, fontweight="bold")

    fig.suptitle("Mapa jakości TabPFN (długość permutacji × rozmiar kontekstu)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, output_path)


def plot_runtime_comparison(agg_df: pd.DataFrame, output_path: Path) -> Path:
    models = _ordered_models(agg_df)
    runtime_df = (
        agg_df.groupby(["context_size", "model"], as_index=False)["total_time_s_mean"]
        .mean()
        .sort_values("context_size")
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for model in models:
        sub = runtime_df[runtime_df["model"] == model]
        if sub.empty:
            continue
        style = MODEL_STYLES.get(model, {"color": "#7f7f7f", "marker": "o", "linestyle": "-"})
        ax.plot(sub["context_size"], sub["total_time_s_mean"], label=model, linewidth=2.0, markersize=6, **style)

    ax.set_yscale("log")
    ax.set_xlabel("Rozmiar kontekstu treningowego")
    ax.set_ylabel("Średni czas fit + predict [s] (skala log)")
    ax.set_title("Porównanie czasu działania modeli", fontsize=13, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    fig.tight_layout()
    return _save_fig(fig, output_path)


def generate_all_figures(input_path: Path, figures_dir: Path) -> list[Path]:
    df = pd.read_csv(input_path)
    if df.empty:
        raise ValueError(f"Plik {input_path} nie zawiera wyników.")

    agg_df = _aggregate(df)
    paths = [
        plot_learning_curves(
            agg_df, "nmae", "Znormalizowane MAE (MAE / średni koszt)",
            "Krzywe uczenia: Znormalizowane MAE w funkcji rozmiaru kontekstu",
            figures_dir / "learning_curves_nmae.png",
        ),
        plot_learning_curves(
            agg_df, "r2", "Współczynnik determinacji R²",
            "Krzywe uczenia: R² w funkcji rozmiaru kontekstu",
            figures_dir / "learning_curves_r2.png", y_limits=(-0.25, 1.05),
        ),
    ]
    for extra in (
        plot_scaling_by_cities(agg_df, figures_dir / "scaling_by_cities.png"),
        plot_tabpfn_heatmap(agg_df, figures_dir / "tabpfn_heatmap.png"),
    ):
        if extra is not None:
            paths.append(extra)
    paths.append(plot_runtime_comparison(agg_df, figures_dir / "runtime_comparison.png"))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generuje wykresy z wyników benchmarku.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(resolve_path(args.config).read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]
    input_path = resolve_path(args.input) if args.input else resolve_path(exp_cfg["output_csv"])
    figures_dir = resolve_path(exp_cfg.get("figures_dir", "reports/figures"))

    paths = generate_all_figures(input_path, figures_dir)
    print("Wygenerowano wykresy:")
    for path in paths:
        print(f" - {path}")


if __name__ == "__main__":
    main()
