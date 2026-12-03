"""Generator i odczyt niemutowalnych zbiorów TSP (data/raw/)."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from itertools import permutations
from math import factorial
from pathlib import Path
from typing import Any

import numpy as np

EXACT_ENUMERATION_LIMIT = 50_000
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


def resolve_grid(
    n_cities: int,
    context_sizes: list[int],
    test_size: int,
) -> tuple[int, int, list[int]]:
    """Zwraca (population_size, effective_test_size, valid_contexts)."""
    population_size = factorial(n_cities - 1) // 2
    effective_test_size = min(test_size, max(10, population_size // 4))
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
    population_size = factorial(n_cities - 1) // 2
    if n_cities < 4 or not (0 < n_samples <= population_size):
        raise ValueError(
            f"Nieprawidłowe parametry: n_cities={n_cities}, "
            f"n_samples={n_samples} (max={population_size})."
        )

    if population_size <= EXACT_ENUMERATION_LIMIT:
        all_routes = [
            route
            for route in permutations(range(1, n_cities))
            if route[0] < route[-1]
        ]
        indices = rng.choice(len(all_routes), size=n_samples, replace=False)
        return [all_routes[int(idx)] for idx in indices]

    base_cities = np.arange(1, n_cities, dtype=int)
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
        route = (0, *remaining_cities)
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
    population_size = factorial(n_cities - 1) // 2
    if test_size >= population_size:
        raise ValueError(
            f"test_size={test_size} musi być mniejsze niż {population_size}."
        )

    train_pool = min(max_context_size, population_size - test_size)
    rng = np.random.default_rng(random_state)
    coordinates = rng.random((n_cities, 2))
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
        for chunk in iter(lambda: fh.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {"files": {}}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return data if isinstance(data.get("files"), dict) else {"files": {}}


def raw_split_path(
    raw_dir: Path,
    n_cities: int,
    max_context_size: int,
    test_size: int,
    random_state: int,
) -> Path:
    population_size = factorial(n_cities - 1) // 2
    train_pool = min(max_context_size, population_size - test_size)
    return (
        raw_dir
        / f"tsp_n{n_cities:02d}_seed{random_state}_pool{train_pool}_test{test_size}.npz"
    )


def verify_raw_split(file_path: Path, manifest_path: Path | None = None) -> str:
    actual_sha = compute_sha256(file_path)
    manifest = _read_manifest(manifest_path or file_path.parent / MANIFEST_FILENAME)
    entry = manifest["files"].get(file_path.name)
    if entry is not None and entry.get("sha256") != actual_sha:
        raise ValueError(
            f"Naruszenie integralności {file_path}: "
            f"oczekiwano {entry.get('sha256')}, otrzymano {actual_sha}."
        )
    return actual_sha


def load_raw_tsp_split(file_path: Path) -> TSPSplit:
    verify_raw_split(file_path)
    with np.load(file_path, allow_pickle=False) as archive:
        split = TSPSplit(
            n_cities=int(archive["n_cities"]),
            random_state=int(archive["random_state"]),
            population_size=int(archive["population_size"]),
            X_train_pool=np.array(archive["X_train_pool"], copy=True),
            y_train_pool=np.array(archive["y_train_pool"], copy=True),
            X_test=np.array(archive["X_test"], copy=True),
            y_test=np.array(archive["y_test"], copy=True),
            routes_test=np.array(archive["routes_test"], copy=True),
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
        os.chmod(file_path, 0o644)

    split, coordinates, distances = _build_split(
        n_cities, max_context_size, test_size, random_state
    )
    np.savez_compressed(
        file_path,
        n_cities=np.asarray(split.n_cities, dtype=int),
        random_state=np.asarray(split.random_state, dtype=int),
        population_size=np.asarray(split.population_size, dtype=int),
        coordinates=coordinates,
        distances=distances,
        X_train_pool=split.X_train_pool,
        y_train_pool=split.y_train_pool,
        X_test=split.X_test,
        y_test=split.y_test,
        routes_test=split.routes_test,
    )
    os.chmod(file_path, 0o444)

    manifest_path = raw_dir / MANIFEST_FILENAME
    manifest = _read_manifest(manifest_path)
    manifest["files"][file_path.name] = {
        "sha256": compute_sha256(file_path),
        "n_cities": split.n_cities,
        "random_state": split.random_state,
        "population_size": split.population_size,
        "train_pool_size": int(len(split.y_train_pool)),
        "test_size": int(len(split.y_test)),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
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
