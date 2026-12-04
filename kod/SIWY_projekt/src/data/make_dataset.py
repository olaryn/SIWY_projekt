"""Generate and verify immutable raw TSP datasets in data/raw/ from YAML config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    UTF8_ENCODING,
    BenchmarkConfig,
)
from src.data.tsp_dataset import (  # noqa: E402
    MANIFEST_FILENAME,
    resolve_grid,
    save_raw_tsp_split,
    verify_raw_split,
)
from src.enums import DatasetStatus, ManifestKey  # noqa: E402

SHA256_PREVIEW_LENGTH = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and verify immutable TSP datasets in data/raw/."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing read-only .npz files in data/raw/.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify SHA-256 checksums in manifest.json without generating files.",
    )
    return parser.parse_args()


def verify_manifest(raw_dir: Path) -> int:
    manifest_path = raw_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        print(f"Manifest not found: {manifest_path}")
        return 0

    manifest = json.loads(manifest_path.read_text(encoding=UTF8_ENCODING))
    files = manifest.get(ManifestKey.FILES, {})
    for filename in sorted(files):
        file_path = raw_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Missing file listed in manifest: {file_path}")
        digest = verify_raw_split(file_path, manifest_path)
        print(f"[OK] {filename} (sha256={digest[:SHA256_PREVIEW_LENGTH]}...)")
    return len(files)


def generate_datasets(
    config: BenchmarkConfig,
    force: bool = False,
) -> tuple[int, int]:
    created, verified = 0, 0
    for n_cities in config.data.cities:
        _, effective_test, valid_contexts = resolve_grid(
            n_cities, config.data.context_sizes, config.data.test_size
        )
        if not valid_contexts:
            continue

        for seed in config.data.seeds:
            file_path, is_new = save_raw_tsp_split(
                config.experiment.raw_data_dir,
                n_cities,
                max(valid_contexts),
                effective_test,
                seed,
                force=force,
            )
            created += int(is_new)
            verified += int(not is_new)
            status = DatasetStatus.CREATED if is_new else DatasetStatus.VERIFIED
            print(f"[{status}] {file_path}")

    return created, verified


def main() -> None:
    args = parse_args()
    config = BenchmarkConfig.from_yaml(args.config)

    if args.verify_only:
        count = verify_manifest(config.experiment.raw_data_dir)
        print(f"Verified {count} file(s) in {config.experiment.raw_data_dir}.")
        return

    created, verified = generate_datasets(config, force=args.force)
    print(f"\nSummary for data/raw: created={created}, verified={verified}.")


if __name__ == "__main__":
    main()
