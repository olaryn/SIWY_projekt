"""Shared domain StrEnums for the TSP benchmark pipeline."""

from __future__ import annotations

from enum import StrEnum


class ConfigSection(StrEnum):
    EXPERIMENT = "experiment"
    DATA = "data"
    MODELS = "models"


class ExperimentKey(StrEnum):
    NAME = "name"
    USE_RAW_DATA = "use_raw_data"
    USE_TENSORBOARD = "use_tensorboard"
    RAW_DATA_DIR = "raw_data_dir"
    OUTPUT_CSV = "output_csv"
    FIGURES_DIR = "figures_dir"
    TENSORBOARD_LOG_DIR = "tensorboard_log_dir"


class DataKey(StrEnum):
    CITIES = "cities"
    CONTEXT_SIZES = "context_sizes"
    SEEDS = "seeds"
    TEST_SIZE = "test_size"


class ModelsKey(StrEnum):
    INCLUDE_TABPFN = "include_tabpfn"
    SELECTED = "selected"
    TABPFN = "tabpfn"
    RIDGE = "ridge"
    RANDOM_FOREST = "random_forest"
    LIGHTGBM = "lightgbm"


class ModelParamKey(StrEnum):
    N_ESTIMATORS = "n_estimators"
    ALPHA = "alpha"
    N_JOBS = "n_jobs"
    MIN_CHILD_SAMPLES = "min_child_samples"


class ModelName(StrEnum):
    LINEAR_REGRESSION = "LinearRegression"
    RIDGE = "Ridge"
    DECISION_TREE = "DecisionTree"
    RANDOM_FOREST = "RandomForest"
    LIGHTGBM = "LightGBM"
    TABPFN = "TabPFN"


class MetricName(StrEnum):
    MAE = "mae"
    NMAE = "nmae"
    RMSE = "rmse"
    R2 = "r2"
    FIT_TIME_S = "fit_time_s"
    PREDICT_TIME_S = "predict_time_s"
    TOTAL_TIME_S = "total_time_s"


class ResultColumn(StrEnum):
    N_CITIES = "n_cities"
    POPULATION_SIZE = "population_size"
    SEED = "seed"
    CONTEXT_SIZE = "context_size"
    TEST_SIZE = "test_size"
    MODEL = "model"
    N_SEEDS = "n_seeds"


class StatSuffix(StrEnum):
    MEAN = "mean"
    STD = "std"


class ArchiveKey(StrEnum):
    N_CITIES = "n_cities"
    RANDOM_STATE = "random_state"
    POPULATION_SIZE = "population_size"
    COORDINATES = "coordinates"
    DISTANCES = "distances"
    X_TRAIN_POOL = "X_train_pool"
    Y_TRAIN_POOL = "y_train_pool"
    X_TEST = "X_test"
    Y_TEST = "y_test"
    ROUTES_TEST = "routes_test"


class ManifestKey(StrEnum):
    FILES = "files"
    SHA256 = "sha256"
    N_CITIES = "n_cities"
    RANDOM_STATE = "random_state"
    POPULATION_SIZE = "population_size"
    TRAIN_POOL_SIZE = "train_pool_size"
    TEST_SIZE = "test_size"


class DatasetStatus(StrEnum):
    CREATED = "CREATED"
    VERIFIED = "VERIFIED"


class PlotFilename(StrEnum):
    LEARNING_CURVES_NMAE = "learning_curves_nmae.png"
    LEARNING_CURVES_R2 = "learning_curves_r2.png"
    SCALING_BY_CITIES = "scaling_by_cities.png"
    TABPFN_HEATMAP = "tabpfn_heatmap.png"
    RUNTIME_COMPARISON = "runtime_comparison.png"


def stat_column(metric: MetricName, stat: StatSuffix) -> str:
    return f"{metric}_{stat}"
