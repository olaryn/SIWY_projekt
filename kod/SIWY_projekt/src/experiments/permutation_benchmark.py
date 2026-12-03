"""Benchmark TabPFN i modeli baseline na TSP z konfiguracją YAML i TensorBoard."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.tsp_dataset import (  # noqa: E402
    generate_tsp_split,
    get_or_create_raw_tsp_split,
    resolve_grid,
)

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "benchmark.yaml"


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_models(
    n_cities: int,
    random_state: int,
    models_cfg: dict[str, Any],
) -> dict[str, Any]:
    ridge_cfg = models_cfg.get("ridge", {})
    rf_cfg = models_cfg.get("random_forest", {})
    lgbm_cfg = models_cfg.get("lightgbm", {})
    tabpfn_cfg = models_cfg.get("tabpfn", {})

    models: dict[str, Any] = {
        "LinearRegression": make_pipeline(
            OneHotEncoder(handle_unknown="ignore"),
            LinearRegression(),
        ),
        "Ridge": make_pipeline(
            OneHotEncoder(handle_unknown="ignore"),
            Ridge(alpha=float(ridge_cfg.get("alpha", 1.0))),
        ),
        "DecisionTree": make_pipeline(
            OneHotEncoder(handle_unknown="ignore"),
            DecisionTreeRegressor(random_state=random_state),
        ),
        "RandomForest": make_pipeline(
            OneHotEncoder(handle_unknown="ignore"),
            RandomForestRegressor(
                n_estimators=int(rf_cfg.get("n_estimators", 100)),
                random_state=random_state,
                n_jobs=int(rf_cfg.get("n_jobs", 1)),
            ),
        ),
        "LightGBM": make_pipeline(
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            LGBMRegressor(
                n_estimators=int(lgbm_cfg.get("n_estimators", 100)),
                min_child_samples=int(lgbm_cfg.get("min_child_samples", 5)),
                random_state=random_state,
                verbose=-1,
                n_jobs=int(lgbm_cfg.get("n_jobs", 1)),
            ),
        ),
    }

    if models_cfg.get("include_tabpfn", True):
        from tabpfn import TabPFNRegressor

        tabpfn_kwargs: dict[str, Any] = {
            "categorical_features_indices": list(range(n_cities)),
            "random_state": random_state,
        }
        if tabpfn_cfg.get("n_estimators") is not None:
            tabpfn_kwargs["n_estimators"] = int(tabpfn_cfg["n_estimators"])
        models["TabPFN"] = TabPFNRegressor(**tabpfn_kwargs)

    selected = models_cfg.get("selected")
    if selected is not None:
        unknown = set(selected) - set(models)
        if unknown:
            raise ValueError(f"Nieznane modele: {sorted(unknown)}.")
        models = {name: models[name] for name in selected}

    return models


def evaluate_model(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds = np.asarray(model.predict(X_test), dtype=float)
    predict_time = time.perf_counter() - t1

    mae = float(mean_absolute_error(y_test, preds))
    mean_cost = float(np.mean(y_test))
    return {
        "mae": mae,
        "nmae": mae / mean_cost if mean_cost > 0 else float("nan"),
        "rmse": float(root_mean_squared_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
        "fit_time_s": fit_time,
        "predict_time_s": predict_time,
    }


def summarize_results(results_df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["mae", "nmae", "rmse", "r2", "fit_time_s", "predict_time_s"]
    return (
        results_df.groupby(["n_cities", "context_size", "model"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            **{
                f"{m}_{stat}": (m, stat)
                for m in metrics
                for stat in ("mean", "std")
            },
        )
        .sort_values(["n_cities", "context_size", "mae_mean"])
        .reset_index(drop=True)
    )


def save_outputs(results_df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    summary_name = output_path.stem.replace("results", "summary")
    if summary_name == output_path.stem:
        summary_name = f"{output_path.stem}_summary"
    summary_path = output_path.with_name(f"{summary_name}{output_path.suffix}")
    summarize_results(results_df).to_csv(summary_path, index=False)
    return summary_path


def log_to_tensorboard(
    results_df: pd.DataFrame,
    tb_log_dir: Path,
    cfg: dict[str, Any],
) -> Path | None:
    if results_df.empty:
        return None

    from torch.utils.tensorboard import SummaryWriter

    run_name = cfg["experiment"]["name"]
    run_root = tb_log_dir / f"{run_name}_{datetime.now():%Y%m%d_%H%M%S}"
    summary_df = summarize_results(results_df)

    with SummaryWriter(log_dir=str(run_root / "_config")) as cfg_writer:
        cfg_text = "```yaml\n" + yaml.safe_dump(cfg, sort_keys=False) + "```"
        cfg_writer.add_text("experiment/config", cfg_text, global_step=0)

    for (n_cities, model_name), group in summary_df.groupby(
        ["n_cities", "model"], sort=True
    ):
        series_dir = run_root / f"n{int(n_cities):02d}_{model_name}"
        tag = f"n{int(n_cities):02d}_cities"
        with SummaryWriter(log_dir=str(series_dir)) as writer:
            for _, row in group.sort_values("context_size").iterrows():
                step = int(row["context_size"])
                writer.add_scalar(f"{tag}/mae_mean", float(row["mae_mean"]), step)
                writer.add_scalar(f"{tag}/nmae_mean", float(row["nmae_mean"]), step)
                writer.add_scalar(f"{tag}/rmse_mean", float(row["rmse_mean"]), step)
                writer.add_scalar(f"{tag}/r2_mean", float(row["r2_mean"]), step)
                total_t = float(row["fit_time_s_mean"]) + float(
                    row["predict_time_s_mean"]
                )
                writer.add_scalar(f"{tag}/total_time_s", total_t, step)

    return run_root


def run_benchmark(cfg: dict[str, Any], resume: bool = False) -> pd.DataFrame:
    exp_cfg = cfg["experiment"]
    data_cfg = cfg["data"]
    models_cfg = cfg.get("models", {})

    output_path = resolve_path(exp_cfg["output_csv"])
    raw_dir = resolve_path(exp_cfg["raw_data_dir"])
    tb_log_dir = resolve_path(exp_cfg["tensorboard_log_dir"])
    use_raw = bool(exp_cfg.get("use_raw_data", True))
    use_tb = bool(exp_cfg.get("use_tensorboard", True))

    rows: list[dict[str, Any]] = []
    completed: set[tuple[int, int, int, str]] = set()
    if resume and output_path.exists():
        rows = pd.read_csv(output_path).to_dict(orient="records")
        completed = {
            (int(r["n_cities"]), int(r["seed"]), int(r["context_size"]), str(r["model"]))
            for r in rows
        }
        print(f"Wznowiono z {output_path}: {len(rows)} zapisanych wierszy.")

    cities_list = [int(c) for c in data_cfg["cities"]]
    context_sizes = [int(c) for c in data_cfg["context_sizes"]]
    seeds = [int(s) for s in data_cfg["seeds"]]
    test_size = int(data_cfg["test_size"])

    try:
        for n_cities in cities_list:
            population_size, effective_test, valid_contexts = resolve_grid(
                n_cities, context_sizes, test_size
            )
            if not valid_contexts:
                continue

            max_ctx = max(valid_contexts)
            for seed in seeds:
                if use_raw:
                    split = get_or_create_raw_tsp_split(
                        raw_dir, n_cities, max_ctx, effective_test, seed
                    )
                else:
                    split = generate_tsp_split(n_cities, max_ctx, effective_test, seed)

                for ctx in valid_contexts:
                    X_train = split.X_train_pool[:ctx]
                    y_train = split.y_train_pool[:ctx]
                    models = build_models(n_cities, seed, models_cfg)

                    updated = False
                    for model_name, model in models.items():
                        key = (n_cities, seed, ctx, model_name)
                        if key in completed:
                            continue

                        metrics = evaluate_model(
                            model, X_train, y_train, split.X_test, split.y_test
                        )
                        rows.append(
                            {
                                "n_cities": n_cities,
                                "population_size": population_size,
                                "seed": seed,
                                "context_size": ctx,
                                "test_size": len(split.y_test),
                                "model": model_name,
                                **metrics,
                            }
                        )
                        completed.add(key)
                        updated = True
                        total_t = metrics["fit_time_s"] + metrics["predict_time_s"]
                        print(
                            f"n={n_cities:2d} | seed={seed} | ctx={ctx:4d} | "
                            f"{model_name:16s} | MAE={metrics['mae']:.4f} | "
                            f"NMAE={metrics['nmae']:.4f} | R²={metrics['r2']:.4f} | "
                            f"t={total_t:.2f}s"
                        )

                    if updated:
                        save_outputs(pd.DataFrame(rows), output_path)
    finally:
        results_df = pd.DataFrame(rows)
        if not results_df.empty:
            summary_path = save_outputs(results_df, output_path)
            print(f"\nWyniki surowe: {output_path}")
            print(f"Podsumowanie:  {summary_path}")
            if use_tb:
                tb_dir = log_to_tensorboard(results_df, tb_log_dir, cfg)
                if tb_dir is not None:
                    print(f"TensorBoard:   {tb_dir}")

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark TabPFN i modeli baseline na TSP."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config_path = resolve_path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Brak pliku konfiguracyjnego: {config_path}")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_benchmark(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
