"""Scalable, immutable Euclidean TSP dataset generator and loader.

For small instances (n_cities <= 9), all canonical tours are enumerated before
sampling without replacement. For larger instances (n_cities >= 10), unique
canonical tours are sampled directly so memory and runtime stay O(n_samples).

When persisted to data/raw/, splits are stored as read-only .npz files with a
SHA-256 manifest (manifest.json) and loaded with write=False arrays so original
data cannot be mutated during experiments.
"""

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
    """Fixed train-pool / test split for a single Euclidean TSP instance."""

    n_cities: int
    random_state: int
    population_size: int
    X_train_pool: np.ndarray
    y_train_pool: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    routes_test: np.ndarray


def _lock_arrays(split: TSPSplit) -> TSPSplit:
    """Mark all NumPy arrays in a TSPSplit as read-only in memory."""
    for arr in (
        split.X_train_pool,
        split.y_train_pool,
        split.X_test,
        split.y_test,
        split.routes_test,
    ):
        arr.setflags(write=False)
    return split


def compute_distance_matrix(coordinates: np.ndarray) -> np.ndarray:
    """Compute the pairwise Euclidean distance matrix for 2D city coordinates."""
    diff = coordinates[:, np.newaxis, :] - coordinates[np.newaxis, :, :]
    return np.sqrt(np.sum(diff**2, axis=-1))


def canonical_tour(remaining_cities: tuple[int, ...]) -> tuple[int, ...]:
    """Return the canonical orientation of a tour starting at city 0.

    Reversing a symmetric TSP tour yields the same cost, so we keep the
    orientation where the first city after 0 has a smaller index than the last.
    """
    if remaining_cities[0] < remaining_cities[-1]:
        return remaining_cities
    return remaining_cities[::-1]


def sample_unique_tours(
    n_cities: int,
    n_samples: int,
    rng: np.random.Generator,
) -> list[tuple[int, ...]]:
    """Sample unique canonical tours (excluding fixed starting city 0)."""
    if n_cities < 4:
        raise ValueError(f"n_cities must be at least 4, got {n_cities}.")

    population_size = factorial(n_cities - 1) // 2
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")
    if n_samples > population_size:
        raise ValueError(
            f"Requested {n_samples} tours, but n_cities={n_cities} has only "
            f"{population_size} unique canonical tours."
        )

    if population_size <= EXACT_ENUMERATION_LIMIT:
        all_routes = [
            route
            for route in permutations(range(1, n_cities))
            if route[0] < route[-1]
        ]
        selected_indices = rng.choice(
            len(all_routes), size=n_samples, replace=False
        )
        return [all_routes[int(idx)] for idx in selected_indices]

    base_cities = np.arange(1, n_cities, dtype=int)
    seen: set[tuple[int, ...]] = set()
    sampled: list[tuple[int, ...]] = []
    while len(sampled) < n_samples:
        perm = tuple(int(c) for c in rng.permutation(base_cities))
        tour = canonical_tour(perm)
        if tour not in seen:
            seen.add(tour)
            sampled.append(tour)
    return sampled


def encode_successor_tours(
    sampled_tours: list[tuple[int, ...]],
    distances: np.ndarray,
    n_cities: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode tours into successor features, total tour costs, and city routes."""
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


def _generate_split_with_geometry(
    n_cities: int,
    max_context_size: int,
    test_size: int,
    random_state: int,
) -> tuple[TSPSplit, np.ndarray, np.ndarray]:
    """Generate a TSPSplit along with city coordinates and distance matrix."""
    population_size = factorial(n_cities - 1) // 2
    if test_size >= population_size:
        raise ValueError(
            f"test_size={test_size} must be smaller than population_size="
            f"{population_size} for n_cities={n_cities}."
        )

    actual_train_pool = min(max_context_size, population_size - test_size)
    total_samples = actual_train_pool + test_size

    rng = np.random.default_rng(random_state)
    coordinates = rng.random((n_cities, 2))
    distances = compute_distance_matrix(coordinates)

    sampled_tours = sample_unique_tours(n_cities, total_samples, rng)
    features, costs, routes = encode_successor_tours(
        sampled_tours, distances, n_cities
    )

    split = TSPSplit(
        n_cities=n_cities,
        random_state=random_state,
        population_size=population_size,
        X_train_pool=features[:actual_train_pool],
        y_train_pool=costs[:actual_train_pool],
        X_test=features[actual_train_pool:],
        y_test=costs[actual_train_pool:],
        routes_test=routes[actual_train_pool:],
    )
    return _lock_arrays(split), coordinates, distances


def generate_tsp_split(
    n_cities: int,
    max_context_size: int,
    test_size: int,
    random_state: int,
) -> TSPSplit:
    """Create a fixed test set and a nested training pool for one TSP instance.

    Using a fixed test set across increasing context sizes ensures fair,
    low-variance learning curves within each (n_cities, random_state) trial.
    """
    split, _, _ = _generate_split_with_geometry(
        n_cities=n_cities,
        max_context_size=max_context_size,
        test_size=test_size,
        random_state=random_state,
    )
    return split


def compute_sha256(file_path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {"files": {}}
    with manifest_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if "files" not in data or not isinstance(data["files"], dict):
        return {"files": {}}
    return data


def _write_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)


def raw_split_path(
    raw_dir: Path,
    n_cities: int,
    max_context_size: int,
    test_size: int,
    random_state: int,
) -> Path:
    """Build the canonical immutable filename in data/raw/ for a TSP split."""
    population_size = factorial(n_cities - 1) // 2
    actual_train_pool = min(max_context_size, population_size - test_size)
    filename = (
        f"tsp_n{n_cities:02d}_seed{random_state}"
        f"_pool{actual_train_pool}_test{test_size}.npz"
    )
    return raw_dir / filename


def verify_raw_split(file_path: Path, manifest_path: Path | None = None) -> str:
    """Verify SHA-256 integrity of a raw dataset file against manifest.json."""
    actual_sha = compute_sha256(file_path)
    m_path = manifest_path or (file_path.parent / MANIFEST_FILENAME)
    manifest = _load_manifest(m_path)
    entry = manifest["files"].get(file_path.name)
    if entry is not None and entry.get("sha256") != actual_sha:
        raise ValueError(
            f"Naruszenie integralności pliku {file_path}: "
            f"oczekiwano SHA-256 {entry.get('sha256')}, otrzymano {actual_sha}."
        )
    return actual_sha


def load_raw_tsp_split(file_path: Path) -> TSPSplit:
    """Load an immutable TSPSplit from data/raw/*.npz and verify its SHA-256."""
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
    """Generate and persist a read-only TSP split + SHA-256 manifest entry.

    Returns (file_path, created) where created=False means an existing verified
    raw file was reused without modification.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    file_path = raw_split_path(
        raw_dir=raw_dir,
        n_cities=n_cities,
        max_context_size=max_context_size,
        test_size=test_size,
        random_state=random_state,
    )

    if file_path.exists():
        if not force:
            verify_raw_split(file_path)
            return file_path, False
        os.chmod(file_path, 0o644)

    split, coordinates, distances = _generate_split_with_geometry(
        n_cities=n_cities,
        max_context_size=max_context_size,
        test_size=test_size,
        random_state=random_state,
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

    sha256 = compute_sha256(file_path)
    manifest_path = raw_dir / MANIFEST_FILENAME
    manifest = _load_manifest(manifest_path)
    manifest["files"][file_path.name] = {
        "sha256": sha256,
        "n_cities": split.n_cities,
        "random_state": split.random_state,
        "population_size": split.population_size,
        "train_pool_size": int(len(split.y_train_pool)),
        "test_size": int(len(split.y_test)),
    }
    _write_manifest(manifest_path, manifest)
    return file_path, True


def get_or_create_raw_tsp_split(
    raw_dir: Path,
    n_cities: int,
    max_context_size: int,
    test_size: int,
    random_state: int,
) -> TSPSplit:
    """Load an immutable split from data/raw/, creating it once if absent."""
    file_path = raw_split_path(
        raw_dir=raw_dir,
        n_cities=n_cities,
        max_context_size=max_context_size,
        test_size=test_size,
        random_state=random_state,
    )
    if not file_path.exists():
        save_raw_tsp_split(
            raw_dir=raw_dir,
            n_cities=n_cities,
            max_context_size=max_context_size,
            test_size=test_size,
            random_state=random_state,
            force=False,
        )
    return load_raw_tsp_split(file_path)
