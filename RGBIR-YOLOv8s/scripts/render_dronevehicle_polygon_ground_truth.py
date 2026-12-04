#!/usr/bin/env python3
"""Export clipped DroneVehicle polygons and render selected original test scenes.

The exported text files deliberately use a visualization-only format:
``class_id vertex_count x1 y1 ... xN yN``.  Coordinates are normalized to the
corresponding raw RGB or IR image and polygons may have any number of vertices.
They are not compatible with Ultralytics YOLO-OBB training labels.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.convert_dronevehicle_xml_to_yolo_obb import (  # noqa: E402
    CLASS_NAMES,
    SPLIT_MAP,
    clean_class_name,
    find_annotation,
    find_images,
    parse_annotation_objects,
    read_image_size,
)
from ultralytics.utils.plotting import colors  # noqa: E402


Point = Tuple[float, float]
EPSILON = 1e-9


def _deduplicate_polygon(points: Iterable[Point]) -> List[Point]:
    """Remove only numerically identical consecutive points, never short edges."""
    unique: List[Point] = []
    for x, y in points:
        point = (float(x), float(y))
        if not unique or math.dist(point, unique[-1]) > EPSILON:
            unique.append(point)
    if len(unique) > 1 and math.dist(unique[0], unique[-1]) <= EPSILON:
        unique.pop()
    return unique


def _clip_edge(points: Sequence[Point], inside, intersect) -> List[Point]:
    if not points:
        return []
    output: List[Point] = []
    previous = points[-1]
    previous_inside = inside(previous)
    for current in points:
        current_inside = inside(current)
        if current_inside:
            if not previous_inside:
                output.append(intersect(previous, current))
            output.append(current)
        elif previous_inside:
            output.append(intersect(previous, current))
        previous = current
        previous_inside = current_inside
    return _deduplicate_polygon(output)


def clip_polygon_to_rect(
    points: Sequence[Point], xmin: float, ymin: float, xmax: float, ymax: float
) -> List[Point]:
    """Clip an ordered polygon to an axis-aligned rectangle (Sutherland-Hodgman)."""
    polygon = _deduplicate_polygon(points)

    def vertical_intersection(a: Point, b: Point, x: float) -> Point:
        dx = b[0] - a[0]
        if abs(dx) <= EPSILON:
            return (x, a[1])
        ratio = (x - a[0]) / dx
        return (x, a[1] + ratio * (b[1] - a[1]))

    def horizontal_intersection(a: Point, b: Point, y: float) -> Point:
        dy = b[1] - a[1]
        if abs(dy) <= EPSILON:
            return (a[0], y)
        ratio = (y - a[1]) / dy
        return (a[0] + ratio * (b[0] - a[0]), y)

    polygon = _clip_edge(polygon, lambda p: p[0] >= xmin - EPSILON,
                         lambda a, b: vertical_intersection(a, b, xmin))
    polygon = _clip_edge(polygon, lambda p: p[0] <= xmax + EPSILON,
                         lambda a, b: vertical_intersection(a, b, xmax))
    polygon = _clip_edge(polygon, lambda p: p[1] >= ymin - EPSILON,
                         lambda a, b: horizontal_intersection(a, b, ymin))
    polygon = _clip_edge(polygon, lambda p: p[1] <= ymax + EPSILON,
                         lambda a, b: horizontal_intersection(a, b, ymax))
    return [(min(max(x, xmin), xmax), min(max(y, ymin), ymax)) for x, y in polygon]


def polygon_label_line(class_id: int, points: Sequence[Point], width: int, height: int) -> str:
    """Build a visualization-only variable-vertex normalized polygon label line."""
    values = [str(class_id), str(len(points))]
    for x, y in points:
        values.extend((f'{min(max(x / width, 0.0), 1.0):.10g}', f'{min(max(y / height, 0.0), 1.0):.10g}'))
    return ' '.join(values)


def _write_text(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')


def _image_label_lines(objects: Sequence[dict], width: int, height: int, stats: Counter) -> Tuple[List[str], List[dict]]:
    lines: List[str] = []
    records: List[dict] = []
    for obj in objects:
        raw_name = obj['raw_class_name']
        normalized_name = obj['normalized_class_name']
        record = {
            'object_index': obj['object_index'],
            'raw_class_name': raw_name,
            'normalized_class_name': normalized_name,
            'coordinate_format': obj['coord_format'],
            'coordinate_message': obj['coord_message'],
            'original_points': obj['points'],
            'clipped_points': [],
            'class_id': None,
        }
        if normalized_name is None or obj['points'] is None:
            stats['unrenderable_or_unknown_objects'] += 1
            records.append(record)
            continue
        class_id = CLASS_NAMES[normalized_name]
        clipped = clip_polygon_to_rect(obj['points'], 0.0, 0.0, float(width - 1), float(height - 1))
        record['clipped_points'] = clipped
        record['class_id'] = class_id
        lines.append(polygon_label_line(class_id, clipped, width, height))
        records.append(record)
        stats['objects_written'] += 1
        stats[f'vertices_{len(clipped)}'] += 1
        if len(clipped) < 3:
            stats['degenerate_or_outside_polygons_retained'] += 1
    return lines, records


def export_polygon_labels(dataset_root: Path, output_root: Path, splits: Sequence[str]) -> dict:
    """Create labels for every paired raw RGB/IR image and a lossless JSONL manifest."""
    if output_root.exists():
        raise FileExistsError(f'Output path already exists; choose a new path: {output_root}')
    output_root.mkdir(parents=True)
    all_stats: dict = {'splits': {}, 'format': 'class_id vertex_count x1 y1 ... xN yN'}
    manifest_path = output_root / 'manifest.jsonl'
    with manifest_path.open('w', encoding='utf-8') as manifest:
        for split in splits:
            split_map = SPLIT_MAP[split]
            rgb_images = find_images(dataset_root / split_map['rgb'], ['jpg', 'jpeg', 'png', 'bmp', 'tif', 'tiff'])
            ir_images = find_images(dataset_root / split_map['ir'], ['jpg', 'jpeg', 'png', 'bmp', 'tif', 'tiff'])
            paired_stems = sorted(set(rgb_images) & set(ir_images))
            stats: Counter = Counter(rgb_images=len(rgb_images), ir_images=len(ir_images), paired_images=len(paired_stems))
            stats['rgb_only_images'] = len(set(rgb_images) - set(ir_images))
            stats['ir_only_images'] = len(set(ir_images) - set(rgb_images))
            annotation_dir = dataset_root / split_map['labelr']
            for stem in paired_stems:
                rgb_width, rgb_height = read_image_size(rgb_images[stem])
                ir_width, ir_height = read_image_size(ir_images[stem])
                annotation_path = find_annotation(annotation_dir, stem)
                if annotation_path.exists():
                    objects = parse_annotation_objects(annotation_path)
                    stats['xml_or_txt_annotations'] += 1
                else:
                    objects = []
                    stats['missing_annotations'] += 1
                rgb_lines, records = _image_label_lines(objects, rgb_width, rgb_height, stats)
                ir_lines, _ = _image_label_lines(objects, ir_width, ir_height, Counter())
                _write_text(output_root / 'labels_rgb' / split / f'{stem}.txt', rgb_lines)
                _write_text(output_root / 'labels_ir' / split / f'{stem}.txt', ir_lines)
                for record in records:
                    manifest.write(json.dumps({
                        'split': split,
                        'image_stem': stem,
                        'annotation_path': str(annotation_path),
                        'rgb_size': [rgb_width, rgb_height],
                        'ir_size': [ir_width, ir_height],
                        **record,
                    }, ensure_ascii=False) + '\n')
            all_stats['splits'][split] = dict(stats)
    (output_root / 'README.md').write_text(
        '# DroneVehicle true-polygon labels for visualization\n\n'
        'Format per line: `class_id vertex_count x1 y1 ... xN yN`. Coordinates are normalized to the paired raw '
        'RGB (`labels_rgb`) or IR (`labels_ir`) image. The polygon has been clipped using true polygon clipping to '
        'the original image rectangle; no `minAreaRect` conversion is applied. Lines with `vertex_count < 3` are '
        'retained intentionally. `manifest.jsonl` records every parsed object, including unrenderable or unknown '
        'objects. These files are for visualization only and are not valid Ultralytics YOLO-OBB training labels.\n',
        encoding='utf-8')
    (output_root / 'stats.json').write_text(json.dumps(all_stats, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return all_stats


def draw_polygon(image: np.ndarray, points: Sequence[Point], class_id: int) -> np.ndarray:
    """Draw a polygon, line, or point without text using Ultralytics class colors."""
    if not points:
        return image
    pixel_points = np.rint(np.asarray(points, dtype=np.float32)).astype(np.int32)
    line_width = max(round(sum(image.shape[:2]) / 2 * 0.003), 2)
    color = colors(class_id, True)
    if len(pixel_points) == 1:
        cv2.circle(image, tuple(pixel_points[0]), line_width, color, thickness=-1, lineType=cv2.LINE_AA)
    else:
        cv2.polylines(image, [pixel_points.reshape(-1, 1, 2)], True, color, line_width, lineType=cv2.LINE_AA)
    return image


def render_selected_test_ground_truth(dataset_root: Path, output_root: Path, stems: Sequence[str]) -> List[Path]:
    """Stage and atomically replace selected RGB/IR ground-truth images using raw test scenes."""
    split_map = SPLIT_MAP['test']
    rgb_images = find_images(dataset_root / split_map['rgb'], ['jpg', 'jpeg', 'png', 'bmp', 'tif', 'tiff'])
    ir_images = find_images(dataset_root / split_map['ir'], ['jpg', 'jpeg', 'png', 'bmp', 'tif', 'tiff'])
    annotation_dir = dataset_root / split_map['labelr']
    stage_root = output_root.parent / f'.{output_root.name}_polygon_stage'
    if stage_root.exists():
        raise FileExistsError(f'Staging path already exists; inspect it before reuse: {stage_root}')
    stage_root.mkdir(parents=True)
    written: List[Path] = []
    try:
        for stem in stems:
            if stem not in rgb_images or stem not in ir_images:
                raise FileNotFoundError(f'Missing paired raw test images for {stem}')
            annotation_path = find_annotation(annotation_dir, stem)
            if not annotation_path.exists():
                raise FileNotFoundError(f'Missing test annotation for {stem}: {annotation_path}')
            objects = parse_annotation_objects(annotation_path)
            for modality, image_path in (('rgb', rgb_images[stem]), ('ir', ir_images[stem])):
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f'Could not decode {image_path}')
                height, width = image.shape[:2]
                for obj in objects:
                    if obj['normalized_class_name'] is None or obj['points'] is None:
                        continue
                    clipped = clip_polygon_to_rect(obj['points'], 0.0, 0.0, float(width - 1), float(height - 1))
                    draw_polygon(image, clipped, CLASS_NAMES[obj['normalized_class_name']])
                staged_path = stage_root / f'{stem}_{modality}.png'
                if not cv2.imwrite(str(staged_path), image):
                    raise RuntimeError(f'Could not write staged image {staged_path}')
                decoded = cv2.imread(str(staged_path), cv2.IMREAD_UNCHANGED)
                if decoded is None or decoded.shape[:2] != (height, width):
                    raise RuntimeError(f'Staged image validation failed for {staged_path}')
        for staged_path in sorted(stage_root.glob('*.png')):
            target = output_root / f'{staged_path.stem}_ground_truth.png'
            if not target.exists():
                raise FileNotFoundError(f'Expected existing ground-truth output is absent: {target}')
            os.replace(staged_path, target)
            written.append(target)
    finally:
        # The stage directory is created by this invocation. On success it is
        # empty after the exact ten replacements; on failure retain it for
        # inspection instead of deleting potentially useful evidence.
        if stage_root.exists() and not any(stage_root.iterdir()):
            stage_root.rmdir()
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=Path('/root/autodl-tmp/DroneVehicle'))
    parser.add_argument('--output-root', type=Path,
                        default=Path('/root/autodl-tmp/DroneVehicle_polygon_clipped_labels_20260816'))
    parser.add_argument('--ground-truth-output', type=Path,
                        default=Path('/root/FBRT/runs/obb/dronevehicle_cmsscm_damkp_mosaic05_seed42_retry01_test_vis_20260814/ground_truth'))
    parser.add_argument('--render-stems', nargs='+', default=['01148', '05409', '05491', '05667', '05671'])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = export_polygon_labels(args.dataset_root, args.output_root, ('train', 'val', 'test'))
    written = render_selected_test_ground_truth(args.dataset_root, args.ground_truth_output, args.render_stems)
    print(json.dumps({'label_output': str(args.output_root), 'export_stats': stats, 'rendered': [str(p) for p in written]},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
