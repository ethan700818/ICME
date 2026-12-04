# RGBIR-YOLOv8s Baseline

Clean Dual-Stream YOLOv8s RGB-IR baseline supporting both **OBB (oriented bounding boxes)** and **HBB (horizontal bounding boxes)** without any extra improvement modules. Paired RGB and infrared streams are processed by two YOLOv8s backbones and fused via simple `Concat + 1×1 Conv` (or `Add`) at P3, P4, and P5 before the standard PANet neck and detection head.

## Installation

```bash
conda create -n rgbir-yolov8s python=3.10 -y
conda activate rgbir-yolov8s
# Install PyTorch matching your CUDA version first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Project Structure

```text
RGBIR-YOLOv8s/
├── ultralytics/
│   ├── cfg/models/v8/
│   │   ├── yolov8s-obb-rgbir-baseline.yaml   # Dual-Stream YOLOv8s OBB baseline (DroneVehicle / VEDAI)
│   │   └── yolov8s-rgbir-baseline.yaml       # Dual-Stream YOLOv8s HBB baseline (M3FD)
│   ├── cfg/datasets/                         # Paired RGB-IR dataset YAMLs & DroneVehicle manifests
│   ├── data/                                 # Synchronized geometric augmentation RGB-IR loader
│   └── nn/modules/block.py                   # RGBIRDualBackbone & RGBIRDualBackboneBaseline
├── scripts/
│   ├── train_rgbir_obb.py
│   ├── val_rgbir_obb.py
│   ├── predict_rgbir_obb.py
│   ├── benchmark_rgbir_latency.py
│   └── prepare_vedai_official_8train1val1test.py
├── tests/
│   └── test_yolov8s_rgbir_baseline.py
├── requirements.txt
└── README.md
```

## Training & Evaluation (OBB Baseline)

```bash
# Train Dual-Stream YOLOv8s OBB baseline on DroneVehicle
python scripts/train_rgbir_obb.py \
  --model ultralytics/cfg/models/v8/yolov8s-obb-rgbir-baseline.yaml \
  --data ultralytics/cfg/datasets/dronevehicle-rgbir-obb.yaml \
  --epochs 120 --imgsz 640 --batch 16 --amp True --device 0 --seed 42 --val

# Evaluate on test split
python scripts/val_rgbir_obb.py \
  --model runs/obb/<run_name>/weights/best.pt \
  --data ultralytics/cfg/datasets/dronevehicle-rgbir-obb.yaml \
  --split test --imgsz 640 --batch 16 --device 0
```

## Inference

```bash
python scripts/predict_rgbir_obb.py \
  --model /path/to/best.pt \
  --source /path/to/rgb_images \
  --source-ir /path/to/infrared_images \
  --imgsz 640 --device 0
```
