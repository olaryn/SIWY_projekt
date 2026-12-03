"""Tworzy i weryfikuje niemutowalne zbiory TSP w data/raw/ na podstawie YAML."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.tsp_dataset import (  # noqa: E402
    MANIFEST_FILENAME,
    resolve_grid,
    save_raw_tsp_split,
    verify_raw_split,
)

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "benchmark.yaml"


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def verify_manifest(raw_dir: Path) -> int:
    manifest_path = raw_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        print(f"Brak manifestu: {manifest_path}")
        return 0

    files = json.loads(manifest_path.read_text(encoding="utf-8")).get("files", {})
    for filename in sorted(files):
        file_path = raw_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Brak pliku z manifestu: {file_path}")
        digest = verify_raw_split(file_path, manifest_path)
        print(f"[OK] {filename} (sha256={digest[:12]}...)")
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tworzy i weryfikuje niemutowalne zbiory TSP w data/raw/."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    config_path = resolve_path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Brak pliku konfiguracyjnego: {config_path}")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw_dir = resolve_path(cfg["experiment"]["raw_data_dir"])

    if args.verify_only:
        print(f"Zweryfikowano {verify_manifest(raw_dir)} plików w {raw_dir}.")
        return

    data_cfg = cfg["data"]
    created, reused = 0, 0
    for n_cities in [int(c) for c in data_cfg["cities"]]:
        _, effective_test, valid_contexts = resolve_grid(
            n_cities,
            [int(c) for c in data_cfg["context_sizes"]],
            int(data_cfg["test_size"]),
        )
        if not valid_contexts:
            continue

        for seed in [int(s) for s in data_cfg["seeds"]]:
            file_path, is_new = save_raw_tsp_split(
                raw_dir,
                n_cities,
                max(valid_contexts),
                effective_test,
                seed,
                force=args.force,
            )
            created += int(is_new)
            reused += int(not is_new)
            status = "UTWORZONO" if is_new else "ZWERYFIKOWANO"
            print(f"[{status}] {file_path}")

    print(f"\nPodsumowanie data/raw: utworzono={created}, zweryfikowano={reused}.")


if __name__ == "__main__":
    main()
