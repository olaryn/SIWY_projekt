"""Benchmark TabPFN and baseline models on Euclidean TSP with YAML config and TensorBoard."""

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

from src.config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    BenchmarkConfig,
    ModelsConfig,
)
from src.data.tsp_dataset import (  # noqa: E402
    TSPSplit,
    generate_tsp_split,
    get_or_create_raw_tsp_split,
    resolve_grid,
)
from src.enums import (  # noqa: E402
    MetricName,
    ModelName,
    ResultColumn,
    StatSuffix,
    stat_column,
)

LIGHTGBM_SILENT_VERBOSITY = -1
ONE_HOT_UNKNOWN_POLICY = "ignore"
RESULTS_STEM_TOKEN = "results"
SUMMARY_STEM_TOKEN = "summary"
TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"
TB_CONFIG_SUBDIR = "_config"
TB_CONFIG_TAG = "experiment/config"
TB_CONFIG_STEP = 0

LOGGED_METRICS: tuple[MetricName, ...] = (
    MetricName.MAE,
    MetricName.NMAE,
    MetricName.RMSE,
    MetricName.R2,
    MetricName.FIT_TIME_S,
    MetricName.PREDICT_TIME_S,
)

RunKey = tuple[int, int, int, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark TabPFN and baseline regressors on Euclidean TSP."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip configurations already saved in the output CSV.",
    )
    return parser.parse_args()


def build_models(
    n_cities: int,
    random_state: int,
    models_cfg: ModelsConfig,
) -> dict[ModelName, Any]:
    models: dict[ModelName, Any] = {
        ModelName.LINEAR_REGRESSION: make_pipeline(
            OneHotEncoder(handle_unknown=ONE_HOT_UNKNOWN_POLICY),
            LinearRegression(),
        ),
        ModelName.RIDGE: make_pipeline(
            OneHotEncoder(handle_unknown=ONE_HOT_UNKNOWN_POLICY),
            Ridge(alpha=models_cfg.ridge.alpha),
        ),
        ModelName.DECISION_TREE: make_pipeline(
            OneHotEncoder(handle_unknown=ONE_HOT_UNKNOWN_POLICY),
            DecisionTreeRegressor(random_state=random_state),
        ),
        ModelName.RANDOM_FOREST: make_pipeline(
            OneHotEncoder(handle_unknown=ONE_HOT_UNKNOWN_POLICY),
            RandomForestRegressor(
                n_estimators=models_cfg.random_forest.n_estimators,
                random_state=random_state,
                n_jobs=models_cfg.random_forest.n_jobs,
            ),
        ),
        ModelName.LIGHTGBM: make_pipeline(
            OneHotEncoder(
                handle_unknown=ONE_HOT_UNKNOWN_POLICY, sparse_output=False
            ),
            LGBMRegressor(
                n_estimators=models_cfg.lightgbm.n_estimators,
                min_child_samples=models_cfg.lightgbm.min_child_samples,
                random_state=random_state,
                verbose=LIGHTGBM_SILENT_VERBOSITY,
                n_jobs=models_cfg.lightgbm.n_jobs,
            ),
        ),
    }

    if models_cfg.include_tabpfn:
        from tabpfn import TabPFNRegressor

        tabpfn_kwargs: dict[str, Any] = {
            "categorical_features_indices": list(range(n_cities)),
            "random_state": random_state,
        }
        if models_cfg.tabpfn.n_estimators is not None:
            tabpfn_kwargs["n_estimators"] = models_cfg.tabpfn.n_estimators
        models[ModelName.TABPFN] = TabPFNRegressor(**tabpfn_kwargs)

    if models_cfg.selected is not None:
        missing = [m for m in models_cfg.selected if m not in models]
        if missing:
            raise ValueError(f"Requested model(s) unavailable: {missing}.")
        models = {name: models[name] for name in models_cfg.selected}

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
        MetricName.MAE: mae,
        MetricName.NMAE: mae / mean_cost if mean_cost > 0 else float("nan"),
        MetricName.RMSE: float(root_mean_squared_error(y_test, preds)),
        MetricName.R2: float(r2_score(y_test, preds)),
        MetricName.FIT_TIME_S: fit_time,
        MetricName.PREDICT_TIME_S: predict_time,
    }


def summarize_results(results_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        ResultColumn.N_CITIES,
        ResultColumn.CONTEXT_SIZE,
        ResultColumn.MODEL,
    ]
    return (
        results_df.groupby(group_cols, as_index=False)
        .agg(
            **{ResultColumn.N_SEEDS: (ResultColumn.SEED, "nunique")},
            **{
                stat_column(metric, stat): (metric, stat)
                for metric in LOGGED_METRICS
                for stat in (StatSuffix.MEAN, StatSuffix.STD)
            },
        )
        .sort_values(
            [
                ResultColumn.N_CITIES,
                ResultColumn.CONTEXT_SIZE,
                stat_column(MetricName.MAE, StatSuffix.MEAN),
            ]
        )
        .reset_index(drop=True)
    )


def derive_summary_path(output_path: Path) -> Path:
    summary_stem = output_path.stem.replace(RESULTS_STEM_TOKEN, SUMMARY_STEM_TOKEN)
    if summary_stem == output_path.stem:
        summary_stem = f"{output_path.stem}_{SUMMARY_STEM_TOKEN}"
    return output_path.with_name(f"{summary_stem}{output_path.suffix}")


def save_outputs(results_df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    summary_path = derive_summary_path(output_path)
    summarize_results(results_df).to_csv(summary_path, index=False)
    return summary_path


def load_existing_checkpoint(
    output_path: Path,
) -> tuple[list[dict[str, Any]], set[RunKey]]:
    if not output_path.exists():
        return [], set()

    rows = pd.read_csv(output_path).to_dict(orient="records")
    completed = {
        (
            int(row[ResultColumn.N_CITIES]),
            int(row[ResultColumn.SEED]),
            int(row[ResultColumn.CONTEXT_SIZE]),
            str(row[ResultColumn.MODEL]),
        )
        for row in rows
    }
    print(f"Resumed from {output_path}: loaded {len(rows)} saved row(s).")
    return rows, completed


def load_split(
    config: BenchmarkConfig,
    n_cities: int,
    max_ctx: int,
    effective_test: int,
    seed: int,
) -> TSPSplit:
    if config.experiment.use_raw_data:
        return get_or_create_raw_tsp_split(
            config.experiment.raw_data_dir,
            n_cities,
            max_ctx,
            effective_test,
            seed,
        )
    return generate_tsp_split(n_cities, max_ctx, effective_test, seed)


def log_to_tensorboard(
    results_df: pd.DataFrame,
    config: BenchmarkConfig,
) -> Path | None:
    if results_df.empty:
        return None

    from torch.utils.tensorboard import SummaryWriter

    timestamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    run_root = (
        config.experiment.tensorboard_log_dir
        / f"{config.experiment.name}_{timestamp}"
    )
    summary_df = summarize_results(results_df)

    with SummaryWriter(log_dir=str(run_root / TB_CONFIG_SUBDIR)) as cfg_writer:
        cfg_text = (
            "```yaml\n" + yaml.safe_dump(config.raw_dict, sort_keys=False) + "```"
        )
        cfg_writer.add_text(TB_CONFIG_TAG, cfg_text, global_step=TB_CONFIG_STEP)

    mae_col = stat_column(MetricName.MAE, StatSuffix.MEAN)
    nmae_col = stat_column(MetricName.NMAE, StatSuffix.MEAN)
    rmse_col = stat_column(MetricName.RMSE, StatSuffix.MEAN)
    r2_col = stat_column(MetricName.R2, StatSuffix.MEAN)
    fit_col = stat_column(MetricName.FIT_TIME_S, StatSuffix.MEAN)
    pred_col = stat_column(MetricName.PREDICT_TIME_S, StatSuffix.MEAN)

    for (n_cities, model_name), group in summary_df.groupby(
        [ResultColumn.N_CITIES, ResultColumn.MODEL], sort=True
    ):
        series_dir = run_root / f"n{int(n_cities):02d}_{model_name}"
        tag = f"n{int(n_cities):02d}_cities"
        with SummaryWriter(log_dir=str(series_dir)) as writer:
            for _, row in group.sort_values(ResultColumn.CONTEXT_SIZE).iterrows():
                step = int(row[ResultColumn.CONTEXT_SIZE])
                writer.add_scalar(f"{tag}/{mae_col}", float(row[mae_col]), step)
                writer.add_scalar(f"{tag}/{nmae_col}", float(row[nmae_col]), step)
                writer.add_scalar(f"{tag}/{rmse_col}", float(row[rmse_col]), step)
                writer.add_scalar(f"{tag}/{r2_col}", float(row[r2_col]), step)
                total_t = float(row[fit_col]) + float(row[pred_col])
                writer.add_scalar(
                    f"{tag}/{MetricName.TOTAL_TIME_S}", total_t, step
                )

    return run_root


def run_benchmark(config: BenchmarkConfig, resume: bool = False) -> pd.DataFrame:
    output_path = config.experiment.output_csv
    rows, completed = (
        load_existing_checkpoint(output_path) if resume else ([], set())
    )

    try:
        for n_cities in config.data.cities:
            population_size, effective_test, valid_contexts = resolve_grid(
                n_cities, config.data.context_sizes, config.data.test_size
            )
            if not valid_contexts:
                continue

            max_ctx = max(valid_contexts)
            for seed in config.data.seeds:
                split = load_split(config, n_cities, max_ctx, effective_test, seed)

                for ctx in valid_contexts:
                    X_train = split.X_train_pool[:ctx]
                    y_train = split.y_train_pool[:ctx]
                    models = build_models(n_cities, seed, config.models)

                    updated = False
                    for model_name, model in models.items():
                        key: RunKey = (n_cities, seed, ctx, str(model_name))
                        if key in completed:
                            continue

                        metrics = evaluate_model(
                            model, X_train, y_train, split.X_test, split.y_test
                        )
                        rows.append(
                            {
                                ResultColumn.N_CITIES: n_cities,
                                ResultColumn.POPULATION_SIZE: population_size,
                                ResultColumn.SEED: seed,
                                ResultColumn.CONTEXT_SIZE: ctx,
                                ResultColumn.TEST_SIZE: len(split.y_test),
                                ResultColumn.MODEL: str(model_name),
                                **metrics,
                            }
                        )
                        completed.add(key)
                        updated = True
                        total_t = (
                            metrics[MetricName.FIT_TIME_S]
                            + metrics[MetricName.PREDICT_TIME_S]
                        )
                        print(
                            f"n={n_cities:2d} | seed={seed} | ctx={ctx:4d} | "
                            f"{model_name:16s} | MAE={metrics[MetricName.MAE]:.4f} | "
                            f"NMAE={metrics[MetricName.NMAE]:.4f} | "
                            f"R2={metrics[MetricName.R2]:.4f} | t={total_t:.2f}s"
                        )

                    if updated:
                        save_outputs(pd.DataFrame(rows), output_path)
    finally:
        results_df = pd.DataFrame(rows)
        if not results_df.empty:
            summary_path = save_outputs(results_df, output_path)
            print(f"\nRaw results:  {output_path}")
            print(f"Summary CSV:  {summary_path}")
            if config.experiment.use_tensorboard:
                tb_dir = log_to_tensorboard(results_df, config)
                if tb_dir is not None:
                    print(f"TensorBoard:  {tb_dir}")

    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    config = BenchmarkConfig.from_yaml(args.config)
    run_benchmark(config, resume=args.resume)


if __name__ == "__main__":
    main()
