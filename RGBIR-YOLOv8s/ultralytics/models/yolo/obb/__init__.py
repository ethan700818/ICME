# Ultralytics YOLO OBB task

from .predict import OBBPredictor, predict
from .train import OBBTrainer, train
from .val import OBBValidator, val

__all__ = 'OBBPredictor', 'predict', 'OBBTrainer', 'train', 'OBBValidator', 'val'
