#!/usr/bin/env python3
"""Build isolated cyclic 8-train/1-val/1-test VEDAI RGB-IR OBB folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import yaml


TARGET_VAL_FOLDS = {
    f'fold{index:02d}': f'fold{index % 10 + 1:02d}'
    for index in range(1, 11)
}
CLASS_NAMES = {
    0: 'car',
    1: 'truck',
    2: 'tractor',
    3: 'camping',
    4: 'van',
    5: 'pickup',
    6: 'boat',
    7: 'plane',
    8: 'other',
}


def read_ids(path: Path) -> list[str]:
    """Read one official VEDAI partition and reject empty or repeated IDs."""
    ids = [line.strip() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not ids:
        raise ValueError(f'official partition is empty: {path}')
    if len(ids) != len(set(ids)):
        raise ValueError(f'official partition contains duplicate IDs: {path}')
    return ids


def _official_partitions(annotations_dir: Path) -> dict[str, set[str]]:
    partitions = {
        f'fold{index:02d}': set(read_ids(annotations_dir / f'fold{index:02d}test.txt'))
        for index in range(1, 11)
    }
    owners: dict[str, list[str]] = {}
    for fold, ids in partitions.items():
        for stem in ids:
            owners.setdefault(stem, []).append(fold)
    repeated = {stem: folds for stem, folds in owners.items() if len(folds) != 1}
    if repeated:
        raise ValueError(f'official test partitions are not disjoint: {dict(list(repeated.items())[:10])}')
    return partitions


def _validate_all_pool(all_pool: Path, stems: Iterable[str]) -> None:
    missing = []
    for stem in stems:
        for relative in (f'images/{stem}.png', f'images_ir/{stem}.png', f'labels/{stem}.txt'):
            if not (all_pool / relative).is_file():
                missing.append(str(all_pool / relative))
    if missing:
        raise FileNotFoundError(f'{len(missing)} VEDAI RGB/IR/label pool files are missing: {missing[:10]}')


def _symlink_split(fold_root: Path, split: str, stems: Iterable[str], all_pool: Path) -> None:
    destinations = {
        'images': all_pool / 'images',
        'images_ir': all_pool / 'images_ir',
        'labels': all_pool / 'labels',
    }
    for kind in destinations:
        (fold_root / kind / split).mkdir(parents=True, exist_ok=False)
    for stem in sorted(stems):
        for kind, source_dir in destinations.items():
            suffix = '.txt' if kind == 'labels' else '.png'
            (fold_root / kind / split / f'{stem}{suffix}').symlink_to(source_dir / f'{stem}{suffix}')


def _write_yaml(fold_root: Path, test_fold: str) -> Path:
    data = {
        'path': str(fold_root),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'train_ir': 'images_ir/train',
        'val_ir': 'images_ir/val',
        'test_ir': 'images_ir/test',
        'nc': len(CLASS_NAMES),
        'names': CLASS_NAMES,
    }
    path = fold_root / f'vedai512_rgbir_obb_{test_fold}.yaml'
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
    return path


def build_dataset(annotations_dir: Path, all_pool: Path, output_root: Path) -> dict:
    """Create all ten cyclic folds without changing the historical dataset."""
    annotations_dir = Path(annotations_dir)
    all_pool = Path(all_pool)
    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError(f'refusing to overwrite existing output root: {output_root}')

    partitions = _official_partitions(annotations_dir)
    official_union = set().union(*partitions.values())
    if len(official_union) != 1210:
        raise ValueError(f'expected 1210 official VEDAI IDs, found {len(official_union)}')
    _validate_all_pool(all_pool, official_union)

    plans = {}
    for test_fold, val_fold in TARGET_VAL_FOLDS.items():
        test_ids = partitions[test_fold]
        val_ids = partitions[val_fold]
        train_ids = official_union - test_ids - val_ids
        split_sets = {'train': train_ids, 'val': val_ids, 'test': test_ids}
        intersections_empty = not any(
            split_sets[left] & split_sets[right]
            for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test'))
        )
        if not intersections_empty or set().union(*split_sets.values()) != official_union:
            raise AssertionError(f'{test_fold}: invalid 8/1/1 split')
        counts = {split: len(stems) for split, stems in split_sets.items()}
        if counts != {'train': 968, 'val': 121, 'test': 121}:
            raise AssertionError(f'{test_fold}: unexpected split counts: {counts}')
        plans[test_fold] = {
            'val_partition': val_fold,
            'sets': split_sets,
            'counts': counts,
            'intersections_empty': intersections_empty,
            'union_count': len(set().union(*split_sets.values())),
        }

    output_root.mkdir(parents=True, exist_ok=False)
    report = {
        'protocol': 'official_cyclic_8train1val1test',
        'annotations_dir': str(annotations_dir),
        'all_pool': str(all_pool),
        'output_root': str(output_root),
        'official_partition_union_count': len(official_union),
        'folds': {},
    }
    for test_fold, plan in plans.items():
        fold_root = output_root / test_fold
        fold_root.mkdir(parents=True, exist_ok=False)
        for split, stems in plan['sets'].items():
            _symlink_split(fold_root, split, stems, all_pool)
        yaml_path = _write_yaml(fold_root, test_fold)
        report['folds'][test_fold] = {
            'val_partition': plan['val_partition'],
            'counts': plan['counts'],
            'intersections_empty': plan['intersections_empty'],
            'union_count': plan['union_count'],
            'yaml': str(yaml_path),
        }
    report_path = output_root / 'split_report.json'
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    report['report_path'] = str(report_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations-dir', type=Path, required=True)
    parser.add_argument('--all-pool', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_dataset(args.annotations_dir, args.all_pool, args.output_root)
    print('VEDAI_8TRAIN1VAL1TEST_READY: true')
    print('VEDAI_8TRAIN1VAL1TEST_REPORT:', report['report_path'])


if __name__ == '__main__':
    main()
