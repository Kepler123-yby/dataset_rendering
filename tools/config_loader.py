from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ConversionConfig:
    source_root: Path
    output_root: Path
    categories: tuple[str, ...]
    filename_template: str = "{index:06d}{suffix}"
    scene_id_index: int = 0
    overwrite: bool = False


def _resolve_path(base_dir: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else base_dir / path


def load_conversion_config(
    config_path: Path,
    project_root: Path,
    overrides: dict[str, Any] | None = None,
) -> ConversionConfig:
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    merged: dict[str, Any] = dict(raw)
    if overrides:
        merged.update(overrides)

    source_root = _resolve_path(project_root, merged["source_root"])
    output_root = _resolve_path(project_root, merged.get("output_root", "datasets"))
    categories = tuple(merged.get("categories", ("rgb", "mask", "mask_visib")))
    filename_template = str(merged.get("filename_template", "{index:06d}{suffix}"))
    scene_id_index = int(merged.get("scene_id_index", 0))
    overwrite = bool(merged.get("overwrite", False))

    return ConversionConfig(
        source_root=source_root,
        output_root=output_root,
        categories=categories,
        filename_template=filename_template,
        scene_id_index=scene_id_index,
        overwrite=overwrite,
    )
