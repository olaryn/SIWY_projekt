"""Typed YAML configuration loader and path helpers for the TSP pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.enums import (
    ConfigSection,
    DataKey,
    ExperimentKey,
    ModelName,
    ModelParamKey,
    ModelsKey,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "benchmark.yaml"
DEFAULT_FIGURES_SUBDIR = "reports/figures"
UTF8_ENCODING = "utf-8"


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    use_raw_data: bool
    use_tensorboard: bool
    raw_data_dir: Path
    output_csv: Path
    figures_dir: Path
    tensorboard_log_dir: Path


@dataclass(frozen=True)
class DataConfig:
    cities: tuple[int, ...]
    context_sizes: tuple[int, ...]
    seeds: tuple[int, ...]
    test_size: int


@dataclass(frozen=True)
class TabPFNConfig:
    n_estimators: int | None = None


@dataclass(frozen=True)
class RidgeConfig:
    alpha: float = 1.0


@dataclass(frozen=True)
class RandomForestConfig:
    n_estimators: int = 100
    n_jobs: int = 1


@dataclass(frozen=True)
class LightGBMConfig:
    n_estimators: int = 100
    min_child_samples: int = 5
    n_jobs: int = 1


@dataclass(frozen=True)
class ModelsConfig:
    include_tabpfn: bool
    selected: tuple[ModelName, ...] | None
    tabpfn: TabPFNConfig
    ridge: RidgeConfig
    random_forest: RandomForestConfig
    lightgbm: LightGBMConfig


@dataclass(frozen=True)
class BenchmarkConfig:
    experiment: ExperimentConfig
    data: DataConfig
    models: ModelsConfig
    raw_dict: dict[str, Any]

    @classmethod
    def from_yaml(cls, config_path: Path = DEFAULT_CONFIG_PATH) -> BenchmarkConfig:
        resolved = resolve_path(config_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Config file not found: {resolved}")

        raw = yaml.safe_load(resolved.read_text(encoding=UTF8_ENCODING)) or {}
        exp_raw = raw[ConfigSection.EXPERIMENT]
        data_raw = raw[ConfigSection.DATA]
        models_raw = raw.get(ConfigSection.MODELS, {})

        selected_raw = models_raw.get(ModelsKey.SELECTED)
        selected = (
            tuple(ModelName(name) for name in selected_raw)
            if selected_raw is not None
            else None
        )

        tabpfn_raw = models_raw.get(ModelsKey.TABPFN, {})
        ridge_raw = models_raw.get(ModelsKey.RIDGE, {})
        rf_raw = models_raw.get(ModelsKey.RANDOM_FOREST, {})
        lgbm_raw = models_raw.get(ModelsKey.LIGHTGBM, {})
        n_est_raw = tabpfn_raw.get(ModelParamKey.N_ESTIMATORS)

        return cls(
            experiment=ExperimentConfig(
                name=str(exp_raw[ExperimentKey.NAME]),
                use_raw_data=bool(exp_raw.get(ExperimentKey.USE_RAW_DATA, True)),
                use_tensorboard=bool(
                    exp_raw.get(ExperimentKey.USE_TENSORBOARD, True)
                ),
                raw_data_dir=resolve_path(exp_raw[ExperimentKey.RAW_DATA_DIR]),
                output_csv=resolve_path(exp_raw[ExperimentKey.OUTPUT_CSV]),
                figures_dir=resolve_path(
                    exp_raw.get(ExperimentKey.FIGURES_DIR, DEFAULT_FIGURES_SUBDIR)
                ),
                tensorboard_log_dir=resolve_path(
                    exp_raw[ExperimentKey.TENSORBOARD_LOG_DIR]
                ),
            ),
            data=DataConfig(
                cities=tuple(int(c) for c in data_raw[DataKey.CITIES]),
                context_sizes=tuple(
                    int(c) for c in data_raw[DataKey.CONTEXT_SIZES]
                ),
                seeds=tuple(int(s) for s in data_raw[DataKey.SEEDS]),
                test_size=int(data_raw[DataKey.TEST_SIZE]),
            ),
            models=ModelsConfig(
                include_tabpfn=bool(
                    models_raw.get(ModelsKey.INCLUDE_TABPFN, True)
                ),
                selected=selected,
                tabpfn=TabPFNConfig(
                    n_estimators=int(n_est_raw) if n_est_raw is not None else None
                ),
                ridge=RidgeConfig(
                    alpha=float(ridge_raw.get(ModelParamKey.ALPHA, RidgeConfig.alpha))
                ),
                random_forest=RandomForestConfig(
                    n_estimators=int(
                        rf_raw.get(
                            ModelParamKey.N_ESTIMATORS,
                            RandomForestConfig.n_estimators,
                        )
                    ),
                    n_jobs=int(
                        rf_raw.get(ModelParamKey.N_JOBS, RandomForestConfig.n_jobs)
                    ),
                ),
                lightgbm=LightGBMConfig(
                    n_estimators=int(
                        lgbm_raw.get(
                            ModelParamKey.N_ESTIMATORS,
                            LightGBMConfig.n_estimators,
                        )
                    ),
                    min_child_samples=int(
                        lgbm_raw.get(
                            ModelParamKey.MIN_CHILD_SAMPLES,
                            LightGBMConfig.min_child_samples,
                        )
                    ),
                    n_jobs=int(
                        lgbm_raw.get(ModelParamKey.N_JOBS, LightGBMConfig.n_jobs)
                    ),
                ),
            ),
            raw_dict=raw,
        )
