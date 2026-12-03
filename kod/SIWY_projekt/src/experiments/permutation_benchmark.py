"""Systematic benchmark of TabPFN and baselines across permutation lengths
and context sizes on Euclidean TSP.

Supports YAML configuration (configs/benchmark.yaml), immutable raw datasets
in data/raw/, incremental CSV checkpointing (--resume), and TensorBoard logging.

Usage examples:
    python src/experiments/permutation_benchmark.py --config configs/benchmark_quick.yaml
    python src/experiments/permutation_benchmark.py --config configs/benchmark.yaml --resume
    tensorboard --logdir reports/runs
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from math import factorial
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
)

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "benchmark.yaml"
QUICK_CONFIG = PROJECT_ROOT / "configs" / "benchmark_quick.yaml"

DEFAULT_CITIES = [7, 9, 12, 15]
DEFAULT_CONTEXT_SIZES = [30, 75, 150, 270, 500]
DEFAULT_SEEDS = [0, 1, 2, 3, 4]
DEFAULT_TEST_SIZE = 90
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "benchmark_results.csv"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_TB_LOG_DIR = PROJECT_ROOT / "reports" / "runs"

QUICK_CITIES = [7]
QUICK_CONTEXT_SIZES = [30, 75, 150]
QUICK_SEEDS = [0, 1]
QUICK_TEST_SIZE = 50


def _resolve_project_path(raw_value: str | Path) -> Path:
    path = Path(raw_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load benchmark configuration from a YAML file."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def build_models(
    n_cities: int,
    random_state: int,
    include_tabpfn: bool = True,
    selected_models: list[str] | None = None,
    tabpfn_n_estimators: int | None = None,
    model_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Instantiate baseline models and (optionally) TabPFNRegressor."""
    params = model_params or {}
    ridge_cfg = params.get("ridge", {})
    rf_cfg = params.get("random_forest", {})
    lgbm_cfg = params.get("lightgbm", {})
    tabpfn_cfg = params.get("tabpfn", {})

    effective_tabpfn_n_est = (
        tabpfn_n_estimators
        if tabpfn_n_estimators is not None
        else tabpfn_cfg.get("n_estimators")
    )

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

    if include_tabpfn:
        from tabpfn import TabPFNRegressor

        tabpfn_kwargs: dict[str, Any] = {
            "categorical_features_indices": list(range(n_cities)),
            "random_state": random_state,
        }
        if effective_tabpfn_n_est is not None:
            tabpfn_kwargs["n_estimators"] = int(effective_tabpfn_n_est)
        models["TabPFN"] = TabPFNRegressor(**tabpfn_kwargs)

    if selected_models is not None:
        unknown = set(selected_models) - set(models)
        if unknown:
            raise ValueError(
                f"Unknown model(s): {sorted(unknown)}. "
                f"Available: {sorted(models)}."
            )
        models = {name: models[name] for name in selected_models}

    return models


def evaluate_model(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Fit model, predict on test set, and return quality and timing metrics."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    predictions = np.asarray(model.predict(X_test), dtype=float)
    predict_time = time.perf_counter() - t1

    mae = float(mean_absolute_error(y_test, predictions))
    rmse = float(root_mean_squared_error(y_test, predictions))
    r2 = float(r2_score(y_test, predictions))
    mean_cost = float(np.mean(y_test))
    nmae = mae / mean_cost if mean_cost > 0 else float("nan")

    return {
        "mae": mae,
        "nmae": nmae,
        "rmse": rmse,
        "r2": r2,
        "fit_time_s": fit_time,
        "predict_time_s": predict_time,
    }


def summarize_results(results_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed benchmark results into mean and std per configuration."""
    metrics = ["mae", "nmae", "rmse", "r2", "fit_time_s", "predict_time_s"]
    agg_spec: dict[str, list[str]] = {m: ["mean", "std"] for m in metrics}
    summary = (
        results_df.groupby(
            ["n_cities", "context_size", "model"], as_index=False
        )
        .agg(
            n_seeds=("seed", "nunique"),
            **{
                f"{metric}_{stat}": (metric, stat)
                for metric, stats in agg_spec.items()
                for stat in stats
            },
        )
        .sort_values(["n_cities", "context_size", "mae_mean"])
        .reset_index(drop=True)
    )
    return summary


def save_outputs(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Save raw per-run CSV and aggregated summary CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    summary_path = output_path.with_name(
        output_path.stem.replace("results", "summary") + output_path.suffix
    )
    if summary_path == output_path:
        summary_path = output_path.with_name(
            f"{output_path.stem}_summary{output_path.suffix}"
        )
    summary_df = summarize_results(results_df)
    summary_df.to_csv(summary_path, index=False)
    return summary_path


def log_to_tensorboard(
    results_df: pd.DataFrame,
    tb_log_dir: Path,
    run_name: str,
    run_config: dict[str, Any],
) -> Path | None:
    """Log aggregated metrics and config metadata to TensorBoard."""
    if results_df.empty:
        return None

    from torch.utils.tensorboard import SummaryWriter

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = tb_log_dir / f"{run_name}_{timestamp}"
    summary_df = summarize_results(results_df)

    with SummaryWriter(log_dir=str(run_root / "_config")) as cfg_writer:
        cfg_text = "```yaml\n" + yaml.safe_dump(run_config, sort_keys=False) + "```"
        cfg_writer.add_text("experiment/config", cfg_text, global_step=0)

    for (n_cities, model_name), group in summary_df.groupby(
        ["n_cities", "model"], sort=True
    ):
        series_dir = run_root / f"n{int(n_cities):02d}_{model_name}"
        group_sorted = group.sort_values("context_size")
        with SummaryWriter(log_dir=str(series_dir)) as writer:
            for _, row in group_sorted.iterrows():
                step = int(row["context_size"])
                tag_prefix = f"n{int(n_cities):02d}_cities"
                writer.add_scalar(
                    f"{tag_prefix}/mae_mean", float(row["mae_mean"]), step
                )
                writer.add_scalar(
                    f"{tag_prefix}/nmae_mean", float(row["nmae_mean"]), step
                )
                writer.add_scalar(
                    f"{tag_prefix}/rmse_mean", float(row["rmse_mean"]), step
                )
                writer.add_scalar(
                    f"{tag_prefix}/r2_mean", float(row["r2_mean"]), step
                )
                total_time = float(row["fit_time_s_mean"]) + float(
                    row["predict_time_s_mean"]
                )
                writer.add_scalar(f"{tag_prefix}/total_time_s", total_time, step)

    return run_root


def run_benchmark(
    cities_list: list[int],
    context_sizes: list[int],
    seeds: list[int],
    test_size: int,
    output_path: Path,
    include_tabpfn: bool = True,
    selected_models: list[str] | None = None,
    tabpfn_n_estimators: int | None = None,
    model_params: dict[str, Any] | None = None,
    use_raw_data: bool = True,
    raw_dir: Path = DEFAULT_RAW_DIR,
    use_tensorboard: bool = True,
    tb_log_dir: Path = DEFAULT_TB_LOG_DIR,
    experiment_name: str = "tsp_permutation_benchmark",
    resume: bool = False,
) -> pd.DataFrame:
    """Execute the full grid of (n_cities, seed, context_size, model)."""
    rows: list[dict[str, Any]] = []
    completed_keys: set[tuple[int, int, int, str]] = set()

    if resume and output_path.exists():
        existing_df = pd.read_csv(output_path)
        rows = existing_df.to_dict(orient="records")
        completed_keys = {
            (
                int(r["n_cities"]),
                int(r["seed"]),
                int(r["context_size"]),
                str(r["model"]),
            )
            for r in rows
        }
        print(
            f"Wznowiono z {output_path}: załadowano {len(rows)} zapisanych wierszy."
        )

    sorted_contexts = sorted(set(context_sizes))
    max_requested_context = max(sorted_contexts)

    try:
        for n_cities in cities_list:
            population_size = factorial(n_cities - 1) // 2
            effective_test_size = min(test_size, max(10, population_size // 4))
            valid_contexts = [
                c
                for c in sorted_contexts
                if c <= population_size - effective_test_size
            ]
            if not valid_contexts:
                print(
                    f"[Pominięto] n_cities={n_cities} (populacja={population_size}) "
                    f"— brak prawidłowych rozmiarów kontekstu."
                )
                continue

            skipped_contexts = [
                c for c in sorted_contexts if c not in valid_contexts
            ]
            if skipped_contexts:
                print(
                    f"[Info] n_cities={n_cities} (populacja={population_size}, "
                    f"test={effective_test_size}): pominięto zbyt duże konteksty "
                    f"{skipped_contexts}."
                )

            max_valid_context = min(max_requested_context, max(valid_contexts))

            for seed in seeds:
                if use_raw_data:
                    split = get_or_create_raw_tsp_split(
                        raw_dir=raw_dir,
                        n_cities=n_cities,
                        max_context_size=max_valid_context,
                        test_size=effective_test_size,
                        random_state=seed,
                    )
                else:
                    split = generate_tsp_split(
                        n_cities=n_cities,
                        max_context_size=max_valid_context,
                        test_size=effective_test_size,
                        random_state=seed,
                    )

                for context_size in valid_contexts:
                    X_train = split.X_train_pool[:context_size]
                    y_train = split.y_train_pool[:context_size]

                    models = build_models(
                        n_cities=n_cities,
                        random_state=seed,
                        include_tabpfn=include_tabpfn,
                        selected_models=selected_models,
                        tabpfn_n_estimators=tabpfn_n_estimators,
                        model_params=model_params,
                    )

                    updated = False
                    for model_name, model in models.items():
                        key = (n_cities, seed, context_size, model_name)
                        if key in completed_keys:
                            continue

                        metrics = evaluate_model(
                            model, X_train, y_train, split.X_test, split.y_test
                        )
                        row = {
                            "n_cities": n_cities,
                            "population_size": split.population_size,
                            "seed": seed,
                            "context_size": context_size,
                            "test_size": len(split.y_test),
                            "model": model_name,
                            **metrics,
                        }
                        rows.append(row)
                        completed_keys.add(key)
                        updated = True
                        print(
                            f"n={n_cities:2d} | seed={seed} | ctx={context_size:4d} | "
                            f"{model_name:16s} | MAE={metrics['mae']:.4f} | "
                            f"NMAE={metrics['nmae']:.4f} | R²={metrics['r2']:.4f} | "
                            f"t={metrics['fit_time_s'] + metrics['predict_time_s']:.2f}s"
                        )

                    if updated:
                        save_outputs(pd.DataFrame(rows), output_path)
    finally:
        results_df = pd.DataFrame(rows)
        if not results_df.empty:
            summary_path = save_outputs(results_df, output_path)
            print(f"\nZapisano wyniki surowe: {output_path}")
            print(f"Zapisano podsumowanie:  {summary_path}")

            if use_tensorboard:
                run_config = {
                    "experiment": experiment_name,
                    "cities": cities_list,
                    "context_sizes": context_sizes,
                    "seeds": seeds,
                    "test_size": test_size,
                    "use_raw_data": use_raw_data,
                    "raw_dir": str(raw_dir),
                    "include_tabpfn": include_tabpfn,
                    "selected_models": selected_models,
                    "tabpfn_n_estimators": tabpfn_n_estimators,
                    "model_params": model_params or {},
                }
                tb_run_dir = log_to_tensorboard(
                    results_df=results_df,
                    tb_log_dir=tb_log_dir,
                    run_name=experiment_name,
                    run_config=run_config,
                )
                if tb_run_dir is not None:
                    print(f"Zapisano logi TensorBoard: {tb_run_dir}")

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark TabPFN i modeli baseline na TSP dla różnych długości "
            "permutacji i rozmiarów kontekstu."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Ścieżka do pliku konfiguracyjnego YAML (np. configs/benchmark.yaml).",
    )
    parser.add_argument(
        "--cities",
        type=int,
        nargs="+",
        default=None,
        help=f"Lista liczb miast (domyślnie z YAML lub {DEFAULT_CITIES}).",
    )
    parser.add_argument(
        "--context-sizes",
        type=int,
        nargs="+",
        default=None,
        help=f"Lista rozmiarów kontekstu treningowego (domyślnie z YAML lub {DEFAULT_CONTEXT_SIZES}).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help=f"Lista ziaren losowych (domyślnie z YAML lub {DEFAULT_SEEDS}).",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=None,
        help=f"Liczba stałych tras testowych na instancję (domyślnie z YAML lub {DEFAULT_TEST_SIZE}).",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        help="Opcjonalny podzbiór modeli do uruchomienia.",
    )
    parser.add_argument(
        "--skip-tabpfn",
        action="store_true",
        help="Uruchom wyłącznie modele baseline (bez TabPFN).",
    )
    parser.add_argument(
        "--tabpfn-n-estimators",
        type=int,
        default=None,
        help="Opcjonalna liczba estymatorów dla TabPFNRegressor (np. 1 lub 4).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Ścieżka wyjściowa CSV z wynikami (domyślnie z YAML lub {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help=f"Katalog z niemutowalnymi danymi (domyślnie z YAML lub {DEFAULT_RAW_DIR}).",
    )
    parser.add_argument(
        "--no-raw-data",
        action="store_true",
        help="Generuj dane w locie zamiast wczytywać/zapisywać w data/raw/.",
    )
    parser.add_argument(
        "--tb-log-dir",
        type=Path,
        default=None,
        help=f"Katalog logów TensorBoard (domyślnie z YAML lub {DEFAULT_TB_LOG_DIR}).",
    )
    parser.add_argument(
        "--no-tensorboard",
        action="store_true",
        help="Wyłącz zapis logów do TensorBoard.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Wznów przerwany przebieg, pomijając konfiguracje zapisane w --output.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Użyj szybkiej konfiguracji (configs/benchmark_quick.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.config is not None:
        config_path = _resolve_project_path(args.config)
    elif args.quick and QUICK_CONFIG.exists():
        config_path = QUICK_CONFIG
    elif DEFAULT_CONFIG.exists():
        config_path = DEFAULT_CONFIG
    else:
        config_path = None

    cfg = load_yaml_config(config_path) if config_path is not None else {}
    exp_cfg = cfg.get("experiment", {})
    data_cfg = cfg.get("data", {})
    models_cfg = cfg.get("models", {})

    fallback_cities = QUICK_CITIES if args.quick else DEFAULT_CITIES
    fallback_contexts = QUICK_CONTEXT_SIZES if args.quick else DEFAULT_CONTEXT_SIZES
    fallback_seeds = QUICK_SEEDS if args.quick else DEFAULT_SEEDS
    fallback_test_size = QUICK_TEST_SIZE if args.quick else DEFAULT_TEST_SIZE

    cities = args.cities or [int(c) for c in data_cfg.get("cities", fallback_cities)]
    context_sizes = args.context_sizes or [
        int(c) for c in data_cfg.get("context_sizes", fallback_contexts)
    ]
    seeds = args.seeds or [int(s) for s in data_cfg.get("seeds", fallback_seeds)]
    test_size = args.test_size or int(data_cfg.get("test_size", fallback_test_size))

    output_path = (
        args.output
        if args.output is not None
        else _resolve_project_path(exp_cfg.get("output_csv", DEFAULT_OUTPUT))
    )
    raw_dir = (
        args.raw_dir
        if args.raw_dir is not None
        else _resolve_project_path(exp_cfg.get("raw_data_dir", DEFAULT_RAW_DIR))
    )
    tb_log_dir = (
        args.tb_log_dir
        if args.tb_log_dir is not None
        else _resolve_project_path(
            exp_cfg.get("tensorboard_log_dir", DEFAULT_TB_LOG_DIR)
        )
    )

    use_raw_data = (
        False if args.no_raw_data else bool(exp_cfg.get("use_raw_data", True))
    )
    use_tensorboard = not args.no_tensorboard
    experiment_name = str(exp_cfg.get("name", "tsp_permutation_benchmark"))

    include_tabpfn = (
        False if args.skip_tabpfn else bool(models_cfg.get("include_tabpfn", True))
    )
    selected_models = (
        args.models if args.models is not None else models_cfg.get("selected")
    )

    run_benchmark(
        cities_list=cities,
        context_sizes=context_sizes,
        seeds=seeds,
        test_size=test_size,
        output_path=output_path,
        include_tabpfn=include_tabpfn,
        selected_models=selected_models,
        tabpfn_n_estimators=args.tabpfn_n_estimators,
        model_params=models_cfg,
        use_raw_data=use_raw_data,
        raw_dir=raw_dir,
        use_tensorboard=use_tensorboard,
        tb_log_dir=tb_log_dir,
        experiment_name=experiment_name,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
