# CMDP-Net
This repository contains the official implementation of the CMDP model used in the accompanying work. CMDP-Net uses paired visible-spectrum RGB and thermal-infrared images for oriented bounding-box detection. CM-SSCM fuses RGB and infrared features at P3, P4, and P5; DMKP refines the fused P5 feature before the OBB neck and head.

## Installation

```bash
git clone <repository-url>
cd CMDP-Net
conda create -n cmdpnet python=3.10 -y
conda activate cmdpnet
# Install the PyTorch build appropriate for your OS and CUDA version first.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The PyTorch command above is only an example for CUDA 12.1. Use the selector at [pytorch.org](https://pytorch.org/get-started/locally/) for a different CUDA version or CPU-only environment. The code was validated with Python 3.10 and a recent PyTorch 2.x release.

## Dataset preparation

Datasets are not redistributed. Each training sample must provide one RGB image and one infrared image with the same filename stem. OBB labels use the Ultralytics polygon format:

```text
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> <x4> <y4>
```

All coordinates are normalized to `[0, 1]`. The RGB image determines the label path; the infrared image is paired by its relative path or unique filename stem. The loader rejects missing, duplicate, or mismatched pairs.

### DroneVehicle

The included [DroneVehicle configuration](ultralytics/cfg/datasets/dronevehicle-rgbir-obb.yaml) preserves the filtered paired manifests used by this project. Place the converted dataset at `datasets/DroneVehicle/` so that the manifest entries resolve, for example:

```text
datasets/DroneVehicle/
├── train/
│   ├── image_vi/    # RGB images and same-stem YOLO-OBB labels
│   └── image_ir/    # thermal images
├── val/
│   ├── image_vi/
│   └── image_ir/
└── test/
    ├── image_vi/
    └── image_ir/
```

The supplied manifests contain 17,962 train, 1,469 validation, and 8,980 test pairs.

### VEDAI

Prepare each VEDAI fold as a paired RGB-IR YOLO-OBB dataset, then create one YAML from [the RGB-IR template](ultralytics/cfg/datasets/rgbir-obb-dataset.template.yaml). Set `train`, `val`, `test`, `ir_train`, `ir_val`, and `ir_test` to the actual split paths, and set `nc` and `names` to the official class mapping. The dataset YAML, not the model YAML's placeholder `nc`, is authoritative during training and evaluation.

## Project structure

```text
CMDP-Net/
├── ultralytics/
│   ├── cfg/models/v8/yolov8n-obb-rgbir-cmsscm-dmkp.yaml
│   ├── cfg/datasets/
│   ├── data/                         # paired RGB-IR loader
│   └── nn/modules/block.py            # CM-SSCM and DMKP
├── scripts/
│   ├── train_rgbir_obb.py
│   ├── val_rgbir_obb.py
│   └── predict_rgbir_obb.py
├── tests/test_cm_sscm_dmkp.py
├── requirements.txt
└── README.md
```

## Training

DroneVehicle training with the final protocol:

```bash
python scripts/train_rgbir_obb.py   --model ultralytics/cfg/models/v8/yolov8n-obb-rgbir-cmsscm-dmkp.yaml   --data ultralytics/cfg/datasets/dronevehicle-rgbir-obb.yaml   --epochs 100 --imgsz 640 --batch 4 --device 0 --seed 42 --val
```

For VEDAI, replace `--data` with the prepared fold YAML and set the paper-specific epoch count and batch size explicitly, for example:

```bash
python scripts/train_rgbir_obb.py   --model ultralytics/cfg/models/v8/yolov8n-obb-rgbir-cmsscm-dmkp.yaml   --data /path/to/vedai/fold01.yaml   --epochs 200 --imgsz 896 --batch 8 --device 0 --seed 42 --val
```

The training entry point uses SGD (`lr0=0.01`, momentum `0.937`) with a three-epoch warm-up. It synchronizes RGB and infrared geometry through the paired dataset pipeline; mixup and copy-paste are disabled for RGB-IR data.

## Evaluation and test

Use a trained checkpoint or a run directory containing `weights/best.pt`:

```bash
python scripts/val_rgbir_obb.py   --model runs/obb/<run_name>/weights/best.pt   --data ultralytics/cfg/datasets/dronevehicle-rgbir-obb.yaml   --split test --imgsz 640 --batch 4 --device 0
```

The OBB validator reports the project’s Ultralytics-compatible ProbIoU metrics. A JSON summary is written to the requested run directory.

## Inference

```bash
python scripts/predict_rgbir_obb.py   --model /path/to/best.pt   --source /path/to/rgb_images   --source-ir /path/to/infrared_images   --imgsz 640 --device 0
```

Both sources must contain the same image stems. Visualizations and optional OBB labels are written under `runs/obb/` by default.
