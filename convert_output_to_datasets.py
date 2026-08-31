#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from tools.config_loader import load_conversion_config
from tools.dataset_converter import DatasetConverter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert bop_data-style output into datasets/rgb, datasets/mask, and datasets/mask_visib with aligned sequential filenames."
    )
    parser.add_argument(
        "--config",
        default="configs/convert_output_to_datasets.json",
        help="Path to the JSON config file.",
    )
    parser.add_argument("--source-root", help="Override the source root from config.")
    parser.add_argument("--output-root", help="Override the output root from config.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite files when the target already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path

    overrides = {
        key: value
        for key, value in {
            "source_root": args.source_root,
            "output_root": args.output_root,
            "overwrite": True if args.overwrite else None,
        }.items()
        if value is not None
    }

    config = load_conversion_config(config_path, project_root, overrides=overrides)
    summary = DatasetConverter(config).run()

    for category, stats in summary.items():
        print(
            f"{category}: discovered={stats.discovered}, copied={stats.copied}, skipped={stats.skipped}"
        )
    print(f"output_root: {config.output_root}")


if __name__ == "__main__":
    main()
