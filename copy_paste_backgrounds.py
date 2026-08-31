#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class OutputJob:
    rgb_path: Path
    mask_path: Path
    background_path: Path | None
    output_path: Path


def _sort_key(value: str) -> tuple[object, ...]:
    return tuple(int(piece) if piece.isdigit() else piece for piece in re.split(r"(\d+)", value))


def _init_worker() -> None:
    cv2.setNumThreads(1)


def _resolve_dir(project_root: Path, explicit: str | None, candidates: list[Path], label: str) -> Path:
    if explicit:
        resolved = Path(explicit)
        if not resolved.is_absolute():
            resolved = project_root / resolved
        if not resolved.is_dir():
            raise FileNotFoundError(f"missing {label} directory: {resolved}")
        return resolved

    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    candidate_str = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"unable to locate {label} directory from: {candidate_str}")


def _list_image_files(directory: Path) -> list[Path]:
    files = [candidate for candidate in directory.iterdir() if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES]
    return sorted(files, key=lambda path: _sort_key(path.name))


def _load_color_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"failed to load image: {path}")
    return image


def _load_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"failed to load mask: {path}")
    return mask


def _clear_output_dir(output_dir: Path) -> None:
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
        return

    for child in output_dir.iterdir():
        if child.is_file() or child.is_symlink():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)


def _process_sample(job: OutputJob) -> str:
    if job.background_path is None:
        shutil.copy2(job.rgb_path, job.output_path)
        return "copy"

    rgb = _load_color_image(job.rgb_path)
    mask = _load_mask(job.mask_path)
    background = _load_color_image(job.background_path)

    height, width = rgb.shape[:2]
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    if background.shape[:2] != (height, width):
        background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)

    foreground = mask > 0
    composite = np.where(foreground[..., None], rgb, background)

    if not cv2.imwrite(str(job.output_path), composite):
        raise OSError(f"failed to write image: {job.output_path}")
    return "paste"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy-paste a requested number of RGB samples onto random background images using mask_visib."
    )
    parser.add_argument("--rgb-dir", help="Path to datasets/rgb.")
    parser.add_argument("--mask-dir", help="Path to datasets/mask_visib.")
    parser.add_argument(
        "--background-dir",
        help="Path to the background image directory.",
    )
    parser.add_argument(
        "--num-copy-paste",
        type=int,
        required=True,
        help="Number of RGB images to copy-paste. Must not exceed the RGB dataset size.",
    )
    parser.add_argument(
        "--output-dir",
        help="Path to the destination directory. Defaults to datasets/rgb_copy.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling and pairing.")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes. Defaults to a small CPU-bound parallel pool.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    rgb_dir = _resolve_dir(
        project_root,
        args.rgb_dir,
        [project_root / "datasets" / "rgb"],
        "rgb",
    )
    mask_dir = _resolve_dir(
        project_root,
        args.mask_dir,
        [project_root / "datasets" / "mask_visib"],
        "mask_visib",
    )
    background_dir = _resolve_dir(
        project_root,
        args.background_dir,
        [
            project_root / "backgrounds" / "images",
            project_root / "backgrouds" / "images",
            project_root / "backgrounds",
            project_root / "backgrouds",
        ],
        "background",
    )
    output_dir = Path(args.output_dir) if args.output_dir else project_root / "datasets" / "rgb_copy"
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    rgb_files = _list_image_files(rgb_dir)
    background_files = _list_image_files(background_dir)
    if not rgb_files:
        raise FileNotFoundError(f"no rgb images found in {rgb_dir}")
    if not background_files:
        raise FileNotFoundError(f"no background images found in {background_dir}")
    if args.num_copy_paste < 0:
        raise ValueError(f"num-copy-paste must be non-negative, got {args.num_copy_paste}")
    if args.num_copy_paste > len(rgb_files):
        raise ValueError(
            f"num-copy-paste={args.num_copy_paste} exceeds rgb dataset size {len(rgb_files)}"
        )

    mask_index = {candidate.stem: candidate for candidate in mask_dir.iterdir() if candidate.is_file()}
    rng = random.Random(args.seed)
    selected_rgb = rng.sample(rgb_files, args.num_copy_paste)
    missing_masks = [candidate.name for candidate in selected_rgb if candidate.stem not in mask_index]
    if missing_masks:
        raise FileNotFoundError(
            f"missing mask_visib files for rgb stems: {', '.join(missing_masks[:10])}"
            + (" ..." if len(missing_masks) > 10 else "")
        )

    _clear_output_dir(output_dir)

    selected_background_by_stem = {
        rgb_path.stem: background_path
        for rgb_path, background_path in (
            (rgb_path, background_files[rng.randrange(len(background_files))])
            for rgb_path in selected_rgb
        )
    }

    jobs = [
        OutputJob(
            rgb_path=rgb_path,
            mask_path=mask_index[rgb_path.stem],
            background_path=selected_background_by_stem.get(rgb_path.stem),
            output_path=output_dir / rgb_path.name,
        )
        for rgb_path in rgb_files
    ]

    worker_count = args.workers if args.workers and args.workers > 0 else min(8, os.cpu_count() or 1)
    total = len(jobs)
    paste_total = len(selected_background_by_stem)
    copy_total = total - paste_total
    print(f"rgb={len(rgb_files)}, masks={len(mask_index)}, backgrounds={len(background_files)}")
    print(
        f"requested_copy_paste={args.num_copy_paste}, selected_for_copy_paste={paste_total}, originals_copied={copy_total}, "
        f"output={output_dir}, workers={worker_count}, seed={args.seed}"
    )

    if worker_count == 1 or total == 1:
        for index, job in enumerate(jobs, start=1):
            _process_sample(job)
            if index % 100 == 0 or index == total:
                print(f"processed {index}/{total}")
    else:
        with ProcessPoolExecutor(max_workers=worker_count, initializer=_init_worker) as executor:
            for index, _ in enumerate(executor.map(_process_sample, jobs, chunksize=16), start=1):
                if index % 100 == 0 or index == total:
                    print(f"processed {index}/{total}")

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "requested_copy_paste": args.num_copy_paste,
                "copy_paste_written": paste_total,
                "originals_copied": copy_total,
                "total_files": total,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
