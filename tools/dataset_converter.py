from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from tools.config_loader import ConversionConfig


@dataclass
class CategoryStats:
    discovered: int = 0
    copied: int = 0
    skipped: int = 0


@dataclass(frozen=True)
class AlignedSample:
    scene_id: str
    sample_id: str
    sources: dict[str, Path]


class DatasetConverter:
    def __init__(self, config: ConversionConfig) -> None:
        self.config = config
        self.reference_category = "rgb" if "rgb" in self.config.categories else self.config.categories[0]

    @staticmethod
    def _sort_key(value: str) -> tuple[object, ...]:
        return tuple(int(piece) if piece.isdigit() else piece for piece in re.split(r"(\d+)", value))

    def _iter_scene_dirs(self):
        scene_dirs = [candidate for candidate in self.config.source_root.iterdir() if candidate.is_dir()]
        for candidate in sorted(scene_dirs, key=lambda path: self._sort_key(path.name)):
            yield candidate

    def _iter_reference_files(self, scene_dir: Path):
        reference_dir = scene_dir / self.reference_category
        if not reference_dir.is_dir():
            raise FileNotFoundError(f"missing reference category dir: {reference_dir}")

        files_by_stem: dict[str, Path] = {}
        for candidate in reference_dir.iterdir():
            if not candidate.is_file():
                continue
            if candidate.stem in files_by_stem:
                raise ValueError(
                    f"duplicate reference file stem in {reference_dir}: {candidate.stem}"
                )
            files_by_stem[candidate.stem] = candidate

        for sample_id in sorted(files_by_stem, key=self._sort_key):
            yield sample_id, files_by_stem[sample_id]

    def _build_category_index(self, scene_dir: Path, category: str) -> dict[str, Path]:
        category_dir = scene_dir / category
        if not category_dir.is_dir():
            raise FileNotFoundError(f"missing category dir: {category_dir}")

        indexed_files: dict[str, Path] = {}
        for candidate in category_dir.iterdir():
            if not candidate.is_file():
                continue

            if category == self.reference_category:
                sample_key = candidate.stem
            else:
                # BOP masks use `<frame_id>_<instance_id>`; the frame id is the alignment key.
                sample_key = candidate.stem.split("_", 1)[0]

            if sample_key in indexed_files:
                raise ValueError(
                    f"duplicate {category} file key in {category_dir}: {sample_key}"
                )
            indexed_files[sample_key] = candidate
        return indexed_files

    def _collect_samples(self) -> list[AlignedSample]:
        samples: list[AlignedSample] = []
        for scene_dir in self._iter_scene_dirs():
            category_indexes = {
                category: self._build_category_index(scene_dir, category)
                for category in self.config.categories
            }

            reference_index = category_indexes[self.reference_category]
            for sample_id in sorted(reference_index, key=self._sort_key):
                sources: dict[str, Path] = {self.reference_category: reference_index[sample_id]}
                for category in self.config.categories:
                    if category == self.reference_category:
                        continue
                    try:
                        sources[category] = category_indexes[category][sample_id]
                    except KeyError as exc:
                        raise FileNotFoundError(
                            f"missing {category} file for {scene_dir.name}/{sample_id}"
                        ) from exc
                samples.append(AlignedSample(scene_id=scene_dir.name, sample_id=sample_id, sources=sources))
        return samples

    def _build_target_path(self, source_file: Path, category: str, index: int, scene_id: str) -> Path:
        target_name = self.config.filename_template.format(
            index=index,
            scene_id=scene_id,
            scene_name=scene_id,
            category=category,
            basename=source_file.name,
            stem=source_file.stem,
            suffix=source_file.suffix.lower(),
        )
        return self.config.output_root / category / target_name

    def _copy_sample(self, sample: AlignedSample, index: int, summary: dict[str, CategoryStats]) -> None:
        target_files = {
            category: self._build_target_path(source_file, category, index, sample.scene_id)
            for category, source_file in sample.sources.items()
        }

        if not self.config.overwrite:
            existing = {category: target_file.exists() for category, target_file in target_files.items()}
            if any(existing.values()):
                if not all(existing.values()):
                    missing = ", ".join(
                        f"{category}={target_files[category].name}"
                        for category, exists in existing.items()
                        if not exists
                    )
                    present = ", ".join(
                        f"{category}={target_files[category].name}"
                        for category, exists in existing.items()
                        if exists
                    )
                    raise ValueError(
                        f"partial output exists for {sample.scene_id}/{sample.sample_id}: "
                        f"present [{present}] missing [{missing}]"
                    )
                for category in self.config.categories:
                    summary[category].discovered += 1
                    summary[category].skipped += 1
                return

        for category in self.config.categories:
            summary[category].discovered += 1
            target_file = target_files[category]
            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sample.sources[category], target_file)
            summary[category].copied += 1

    def run(self) -> dict[str, CategoryStats]:
        summary: dict[str, CategoryStats] = {category: CategoryStats() for category in self.config.categories}
        samples = self._collect_samples()
        for index, sample in enumerate(samples):
            self._copy_sample(sample, index, summary)
        return summary
