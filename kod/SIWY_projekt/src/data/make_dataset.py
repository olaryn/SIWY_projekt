-"""Generate and verify immutable raw TSP datasets in data/raw/.

Usage examples:
    python src/data/make_dataset.py --config configs/benchmark.yaml
    python src/data/make_dataset.py --config configs/benchmark_quick.yaml
    python src/data/make_dataset.py --verify-only --raw-dir data/raw
"""

from __future__ import annotations

import argparse
import json
import sys
from math import factorial
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.tsp_dataset import (  # noqa: E402
    MANIFEST_FILENAME,
    save_raw_tsp_split,
    verify_raw_split,
)

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "benchmark.yaml"


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load experiment configuration from a YAML file."""
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def verify_all_in_manifest(raw_dir: Path) -> int:
    """Verify every dataset listed in data/raw/manifest.json."""
    manifest_path = raw_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        print(f"Brak manifestu: {manifest_path}")
        return 0

    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    files = manifest.get("files", {})
    for filename in sorted(files):
        file_path = raw_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(
                f"Plik zapisany w manifeście nie istnieje: {file_path}"
            )
        digest = verify_raw_split(file_path, manifest_path)
        print(f"[OK] {filename} (sha256={digest[:12]}...)")
    return len(files)


def generate_raw_datasets(
    cities_list: list[int],
    context_sizes: list[int],
    seeds: list[int],
    test_size: int,
    raw_dir: Path,
    force: bool = False,
) -> None:
    """Generate immutable .npz splits in data/raw/ for the requested grid."""
    sorted_contexts = sorted(set(context_sizes))
    max_requested_context = max(sorted_contexts)

    created_count = 0
    reused_count = 0

    for n_cities in cities_list:
        population_size = factorial(n_cities - 1) // 2
        effective_test_size = min(test_size, max(10, population_size // 4))
        valid_contexts = [
            c for c in sorted_contexts if c <= population_size - effective_test_size
        ]
        if not valid_contexts:
            print(
                f"[Pominięto] n_cities={n_cities} (populacja={population_size}) "
                f"— brak prawidłowych rozmiarów kontekstu."
            )
            continue

        max_valid_context = min(max_requested_context, max(valid_contexts))
        for seed in seeds:
            file_path, created = save_raw_tsp_split(
                raw_dir=raw_dir,
                n_cities=n_cities,
                max_context_size=max_valid_context,
                test_size=effective_test_size,
                random_state=seed,
                force=force,
            )
            status = "UTWORZONO (tylko do odczytu)" if created else "ZWERYFIKOWANO"
            if created:
                created_count += 1
            else:
                reused_count += 1
            try:
                displayed_path = file_path.relative_to(PROJECT_ROOT)
            except ValueError:
                displayed_path = file_path
            print(f"[{status}] {displayed_path}")

    print(
        f"\nPodsumowanie data/raw: utworzono={created_count}, "
        f"istniejących zweryfikowano={reused_count}."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tworzy i weryfikuje niemutowalne zbiory TSP w data/raw/."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Ścieżka do pliku konfiguracyjnego YAML (domyślnie: {DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Docelowy katalog na surowe dane (nadpisuje YAML).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Nadpisz istniejące pliki w data/raw/ (domyślnie niemutowalne).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Wyłącznie sprawdź sumy kontrolne SHA-256 w manifest.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config) if args.config.exists() else {}
    exp_cfg = config.get("experiment", {})
    data_cfg = config.get("data", {})

    raw_dir_cfg = exp_cfg.get("raw_data_dir", "data/raw")
    raw_dir = args.raw_dir or (
        Path(raw_dir_cfg)
        if Path(raw_dir_cfg).is_absolute()
        else PROJECT_ROOT / raw_dir_cfg
    )

    if args.verify_only:
        count = verify_all_in_manifest(raw_dir)
        print(f"Zweryfikowano {count} plików w {raw_dir}.")
        return

    cities = [int(c) for c in data_cfg.get("cities", [7, 9, 12, 15])]
    context_sizes = [
        int(c) for c in data_cfg.get("context_sizes", [30, 75, 150, 270, 500])
    ]
    seeds = [int(s) for s in data_cfg.get("seeds", [0, 1, 2, 3, 4])]
    test_size = int(data_cfg.get("test_size", 90))

    generate_raw_datasets(
        cities_list=cities,
        context_sizes=context_sizes,
        seeds=seeds,
        test_size=test_size,
        raw_dir=raw_dir,
        force=args.force,
    )


if __name__ == "__main__":
    main()
