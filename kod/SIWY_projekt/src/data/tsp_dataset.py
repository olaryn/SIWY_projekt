"""Scalable Euclidean TSP dataset generator and immutable data/raw/ storage."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations
from math import factorial
from pathlib import Path
from typing import Any

import numpy as np

from src.config import UTF8_ENCODING
from src.enums import ArchiveKey, ManifestKey

START_CITY = 0
COORDINATE_DIMS = 2
SYMMETRY_DIVISOR = 2
MIN_CITIES = 4
MIN_TEST_SIZE = 10
MAX_TEST_FRACTION_DIVISOR = 4
EXACT_ENUMERATION_LIMIT = 50_000
HASH_CHUNK_BYTES = 65_536
READ_ONLY_MODE = 0o444
WRITABLE_MODE = 0o644
JSON_INDENT = 2
MANIFEST_FILENAME = "manifest.json"


@dataclass(frozen=True)
class TSPSplit:
    n_cities: int
    random_state: int
    population_size: int
    X_train_pool: np.ndarray
    y_train_pool: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    routes_test: np.ndarray


def _lock_arrays(split: TSPSplit) -> TSPSplit:
    for arr in (
        split.X_train_pool,
        split.y_train_pool,
        split.X_test,
        split.y_test,
        split.routes_test,
    ):
        arr.setflags(write=False)
    return split


def compute_population_size(n_cities: int) -> int:
    return factorial(n_cities - 1) // SYMMETRY_DIVISOR


def resolve_grid(
    n_cities: int,
    context_sizes: Sequence[int],
    test_size: int,
) -> tuple[int, int, list[int]]:
    """Return (population_size, effective_test_size, valid_contexts)."""
    population_size = compute_population_size(n_cities)
    max_auto_test = max(MIN_TEST_SIZE, population_size // MAX_TEST_FRACTION_DIVISOR)
    effective_test_size = min(test_size, max_auto_test)
    valid_contexts = [
        c
        for c in sorted(set(context_sizes))
        if c <= population_size - effective_test_size
    ]
    return population_size, effective_test_size, valid_contexts


def compute_distance_matrix(coordinates: np.ndarray) -> np.ndarray:
    diff = coordinates[:, np.newaxis, :] - coordinates[np.newaxis, :, :]
    return np.sqrt(np.sum(diff**2, axis=-1))


def canonical_tour(remaining_cities: tuple[int, ...]) -> tuple[int, ...]:
    if remaining_cities[0] < remaining_cities[-1]:
        return remaining_cities
    return remaining_cities[::-1]


def sample_unique_tours(
    n_cities: int,
    n_samples: int,
    rng: np.random.Generator,
) -> list[tuple[int, ...]]:
    population_size = compute_population_size(n_cities)
    if n_cities < MIN_CITIES or not (0 < n_samples <= population_size):
        raise ValueError(
            f"Invalid parameters: n_cities={n_cities} (min={MIN_CITIES}), "
            f"n_samples={n_samples} (max={population_size})."
        )

    if population_size <= EXACT_ENUMERATION_LIMIT:
        all_routes = [
            route
            for route in permutations(range(START_CITY + 1, n_cities))
            if route[0] < route[-1]
        ]
        indices = rng.choice(len(all_routes), size=n_samples, replace=False)
        return [all_routes[int(idx)] for idx in indices]

    base_cities = np.arange(START_CITY + 1, n_cities, dtype=int)
    seen: set[tuple[int, ...]] = set()
    sampled: list[tuple[int, ...]] = []
    while len(sampled) < n_samples:
        tour = canonical_tour(tuple(int(c) for c in rng.permutation(base_cities)))
        if tour not in seen:
            seen.add(tour)
            sampled.append(tour)
    return sampled


def encode_successor_tours(
    sampled_tours: list[tuple[int, ...]],
    distances: np.ndarray,
    n_cities: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_samples = len(sampled_tours)
    features = np.empty((n_samples, n_cities), dtype=int)
    costs = np.empty(n_samples, dtype=float)
    routes = np.empty((n_samples, n_cities), dtype=int)

    for row_idx, remaining_cities in enumerate(sampled_tours):
        route = (START_CITY, *remaining_cities)
        routes[row_idx] = route
        route_cost = 0.0
        for city, next_city in zip(route, route[1:] + route[:1]):
            features[row_idx, city] = next_city
            route_cost += distances[city, next_city]
        costs[row_idx] = route_cost

    return features, costs, routes


def _build_split(
    n_cities: int,
    max_context_size: int,
    test_size: int,
    random_state: int,
) -> tuple[TSPSplit, np.ndarray, np.ndarray]:
    population_size = compute_population_size(n_cities)
    if test_size >= population_size:
        raise ValueError(
            f"test_size={test_size} must be smaller than population_size={population_size}."
        )

    train_pool = min(max_context_size, population_size - test_size)
    rng = np.random.default_rng(random_state)
    coordinates = rng.random((n_cities, COORDINATE_DIMS))
    distances = compute_distance_matrix(coordinates)

    tours = sample_unique_tours(n_cities, train_pool + test_size, rng)
    features, costs, routes = encode_successor_tours(tours, distances, n_cities)

    split = TSPSplit(
        n_cities=n_cities,
        random_state=random_state,
        population_size=population_size,
        X_train_pool=features[:train_pool],
        y_train_pool=costs[:train_pool],
        X_test=features[train_pool:],
        y_test=costs[train_pool:],
        routes_test=routes[train_pool:],
    )
    return _lock_arrays(split), coordinates, distances


def generate_tsp_split(
    n_cities: int,
    max_context_size: int,
    test_size: int,
    random_state: int,
) -> TSPSplit:
    split, _, _ = _build_split(n_cities, max_context_size, test_size, random_state)
    return split


def compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {ManifestKey.FILES: {}}
    data = json.loads(manifest_path.read_text(encoding=UTF8_ENCODING))
    if isinstance(data.get(ManifestKey.FILES), dict):
        return data
    return {ManifestKey.FILES: {}}


def raw_split_path(
    raw_dir: Path,
    n_cities: int,
    max_context_size: int,
    test_size: int,
    random_state: int,
) -> Path:
    population_size = compute_population_size(n_cities)
    train_pool = min(max_context_size, population_size - test_size)
    return (
        raw_dir
        / f"tsp_n{n_cities:02d}_seed{random_state}_pool{train_pool}_test{test_size}.npz"
    )


def verify_raw_split(file_path: Path, manifest_path: Path | None = None) -> str:
    actual_sha = compute_sha256(file_path)
    manifest = _read_manifest(manifest_path or file_path.parent / MANIFEST_FILENAME)
    entry = manifest[ManifestKey.FILES].get(file_path.name)
    if entry is not None and entry.get(ManifestKey.SHA256) != actual_sha:
        raise ValueError(
            f"Integrity check failed for {file_path}: "
            f"expected {entry.get(ManifestKey.SHA256)}, got {actual_sha}."
        )
    return actual_sha


def load_raw_tsp_split(file_path: Path) -> TSPSplit:
    verify_raw_split(file_path)
    with np.load(file_path, allow_pickle=False) as archive:
        split = TSPSplit(
            n_cities=int(archive[ArchiveKey.N_CITIES]),
            random_state=int(archive[ArchiveKey.RANDOM_STATE]),
            population_size=int(archive[ArchiveKey.POPULATION_SIZE]),
            X_train_pool=np.array(archive[ArchiveKey.X_TRAIN_POOL], copy=True),
            y_train_pool=np.array(archive[ArchiveKey.Y_TRAIN_POOL], copy=True),
            X_test=np.array(archive[ArchiveKey.X_TEST], copy=True),
            y_test=np.array(archive[ArchiveKey.Y_TEST], copy=True),
            routes_test=np.array(archive[ArchiveKey.ROUTES_TEST], copy=True),
        )
    return _lock_arrays(split)


def save_raw_tsp_split(
    raw_dir: Path,
    n_cities: int,
    max_context_size: int,
    test_size: int,
    random_state: int,
    force: bool = False,
) -> tuple[Path, bool]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    file_path = raw_split_path(
        raw_dir, n_cities, max_context_size, test_size, random_state
    )

    if file_path.exists():
        if not force:
            verify_raw_split(file_path)
            return file_path, False
        os.chmod(file_path, WRITABLE_MODE)

    split, coordinates, distances = _build_split(
        n_cities, max_context_size, test_size, random_state
    )
    np.savez_compressed(
        file_path,
        **{
            ArchiveKey.N_CITIES: np.asarray(split.n_cities, dtype=int),
            ArchiveKey.RANDOM_STATE: np.asarray(split.random_state, dtype=int),
            ArchiveKey.POPULATION_SIZE: np.asarray(split.population_size, dtype=int),
            ArchiveKey.COORDINATES: coordinates,
            ArchiveKey.DISTANCES: distances,
            ArchiveKey.X_TRAIN_POOL: split.X_train_pool,
            ArchiveKey.Y_TRAIN_POOL: split.y_train_pool,
            ArchiveKey.X_TEST: split.X_test,
            ArchiveKey.Y_TEST: split.y_test,
            ArchiveKey.ROUTES_TEST: split.routes_test,
        },
    )
    os.chmod(file_path, READ_ONLY_MODE)

    manifest_path = raw_dir / MANIFEST_FILENAME
    manifest = _read_manifest(manifest_path)
    manifest[ManifestKey.FILES][file_path.name] = {
        ManifestKey.SHA256: compute_sha256(file_path),
        ManifestKey.N_CITIES: split.n_cities,
        ManifestKey.RANDOM_STATE: split.random_state,
        ManifestKey.POPULATION_SIZE: split.population_size,
        ManifestKey.TRAIN_POOL_SIZE: int(len(split.y_train_pool)),
        ManifestKey.TEST_SIZE: int(len(split.y_test)),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=JSON_INDENT, sort_keys=True),
        encoding=UTF8_ENCODING,
    )
    return file_path, True


def get_or_create_raw_tsp_split(
    raw_dir: Path,
    n_cities: int,
    max_context_size: int,
    test_size: int,
    random_state: int,
) -> TSPSplit:
    file_path = raw_split_path(
        raw_dir, n_cities, max_context_size, test_size, random_state
    )
    if not file_path.exists():
        save_raw_tsp_split(
            raw_dir, n_cities, max_context_size, test_size, random_state
        )
    return load_raw_tsp_split(file_path)
