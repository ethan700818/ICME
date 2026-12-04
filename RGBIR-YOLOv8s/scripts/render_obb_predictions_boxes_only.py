#!/usr/bin/env python3
"""Render saved YOLO OBB predictions as coloured boxes without text labels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from ultralytics.utils.plotting import Annotator, colors


IMAGE_EXTENSIONS = {'.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff'}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Source RGB image file or directory.')
    parser.add_argument('--labels', type=Path, required=True, help='Directory containing saved prediction label files.')
    parser.add_argument('--output', type=Path, required=True, help='New output directory (must not already contain images).')
    parser.add_argument('--line-width', type=int, default=None, help='Optional OBB line width; default matches Ultralytics.')
    return parser.parse_args()


def collect_images(source: Path) -> list[Path]:
    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f'unsupported image type: {source}')
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f'image source does not exist: {source}')
    return sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def read_predictions(path: Path) -> list[tuple[int, np.ndarray]]:
    """Read class id and normalized four-point OBB coordinates from one prediction file."""
    if not path.exists():
        raise FileNotFoundError(f'prediction label is missing: {path}')

    predictions = []
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not line:
            continue
        fields = line.split()
        if len(fields) not in (9, 10):
            raise ValueError(f'{path}:{line_number}: expected 9 or 10 fields, got {len(fields)}')
        try:
            class_id = int(fields[0])
            points = np.asarray(fields[1:9], dtype=np.float32).reshape(4, 2)
        except ValueError as error:
            raise ValueError(f'{path}:{line_number}: invalid prediction values') from error
        predictions.append((class_id, points))
    return predictions


def render_image(image_path: Path, label_path: Path, output_path: Path, line_width: int | None) -> int:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f'image is unreadable: {image_path}')

    height, width = image.shape[:2]
    annotator = Annotator(np.ascontiguousarray(image.copy()), line_width=line_width, example='abc')
    predictions = read_predictions(label_path)
    for class_id, normalized_points in predictions:
        points = normalized_points.copy()
        points[:, 0] *= width
        points[:, 1] *= height
        # Passing None deliberately draws only the OBB outline: no class or confidence text/background is rendered.
        annotator.box_label(points, None, color=colors(class_id, True))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), annotator.result()):
        raise OSError(f'failed to write {output_path}')
    return len(predictions)


def main() -> None:
    args = parse_args()
    images = collect_images(args.source)
    if not images:
        raise FileNotFoundError(f'no supported images found in {args.source}')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'output directory is not empty: {args.output}')

    rendered = 0
    detections = 0
    for image_path in images:
        detections += render_image(image_path, args.labels / f'{image_path.stem}.txt', args.output / image_path.name,
                                   args.line_width)
        rendered += 1

    print('BOXES_ONLY_SOURCE:', args.source)
    print('BOXES_ONLY_LABELS:', args.labels)
    print('BOXES_ONLY_RENDERED:', rendered)
    print('BOXES_ONLY_DETECTIONS:', detections)
    print('BOXES_ONLY_OUTPUT:', args.output)


if __name__ == '__main__':
    main()
