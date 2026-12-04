from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/prepare_vedai_official_8train1val1test.py'
OFFICIAL_ANNOTATIONS = Path('/root/autodl-tmp/VEDAI_official_512/Annotations512')
ALL_POOL = Path('/root/autodl-tmp/VEDAI_yolo_obb_512_official_10fold/all')


def load_builder():
    assert SCRIPT.is_file(), f'missing VEDAI 8/1/1 builder: {SCRIPT}'
    spec = importlib.util.spec_from_file_location('prepare_vedai_official_8train1val1test', SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_builds_ten_disjoint_cyclic_8train1val1test_splits(tmp_path: Path):
    builder = load_builder()
    output_root = tmp_path / 'vedai_8train1val1test'

    report = builder.build_dataset(
        annotations_dir=OFFICIAL_ANNOTATIONS,
        all_pool=ALL_POOL,
        output_root=output_root,
    )

    assert report['protocol'] == 'official_cyclic_8train1val1test'
    assert report['official_partition_union_count'] == 1210
    expected_val_folds = {
        'fold01': 'fold02',
        'fold02': 'fold03',
        'fold03': 'fold04',
        'fold04': 'fold05',
        'fold05': 'fold06',
        'fold06': 'fold07',
        'fold07': 'fold08',
        'fold08': 'fold09',
        'fold09': 'fold10',
        'fold10': 'fold01',
    }
    assert set(report['folds']) == set(expected_val_folds)
    for test_fold, val_fold in expected_val_folds.items():
        split = report['folds'][test_fold]
        assert split['val_partition'] == val_fold
        assert split['counts'] == {'train': 968, 'val': 121, 'test': 121}
        assert split['intersections_empty'] is True
        assert split['union_count'] == 1210

        yaml_path = output_root / test_fold / f'vedai512_rgbir_obb_{test_fold}.yaml'
        data = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
        assert data['train'] == 'images/train'
        assert data['val'] == 'images/val'
        assert data['test'] == 'images/test'
        assert data['train_ir'] == 'images_ir/train'
        assert data['val_ir'] == 'images_ir/val'
        assert data['test_ir'] == 'images_ir/test'

        test_ids = {path.stem for path in (yaml_path.parent / 'images/test').iterdir()}
        val_ids = {path.stem for path in (yaml_path.parent / 'images/val').iterdir()}
        official_test_ids = set(builder.read_ids(OFFICIAL_ANNOTATIONS / f'{test_fold}test.txt'))
        official_val_ids = set(builder.read_ids(OFFICIAL_ANNOTATIONS / f'{val_fold}test.txt'))
        assert test_ids == official_test_ids
        assert val_ids == official_val_ids

    with pytest.raises(FileExistsError, match='refusing to overwrite'):
        builder.build_dataset(
            annotations_dir=OFFICIAL_ANNOTATIONS,
            all_pool=ALL_POOL,
            output_root=output_root,
        )
