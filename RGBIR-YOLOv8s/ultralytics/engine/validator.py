# Ultralytics YOLO ??, AGPL-3.0 license
"""
Check a model's accuracy on a test or val split of a dataset

Usage:
    $ yolo mode=val model=yolov8n.pt data=coco128.yaml imgsz=640

Usage - formats:
    $ yolo mode=val model=yolov8n.pt                 # PyTorch
                          yolov8n.torchscript        # TorchScript
                          yolov8n.onnx               # ONNX Runtime or OpenCV DNN with dnn=True
                          yolov8n_openvino_model     # OpenVINO
                          yolov8n.engine             # TensorRT
                          yolov8n.mlmodel            # CoreML (macOS-only)
                          yolov8n_saved_model        # TensorFlow SavedModel
                          yolov8n.pb                 # TensorFlow GraphDef
                          yolov8n.tflite             # TensorFlow Lite
                          yolov8n_edgetpu.tflite     # TensorFlow Edge TPU
                          yolov8n_paddle_model       # PaddlePaddle
"""
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import torch
from tqdm import tqdm

from ultralytics.cfg import get_cfg
from ultralytics.data.utils import check_cls_dataset, check_det_dataset
from ultralytics.nn.modules import RGBIRDualBackbone
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK, SETTINGS, TQDM_BAR_FORMAT, callbacks, colorstr, emojis
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.files import increment_path
from ultralytics.utils.ops import Profile
from ultralytics.utils.torch_utils import de_parallel, select_device, smart_inference_mode


class ValidationIncompleteError(RuntimeError):
    """Raised when standalone validation cannot produce complete, trustworthy metrics."""


@dataclass
class ValidationStatus:
    """Aggregate image, batch, and NMS completeness for one validation run."""

    expected_images: int
    expected_batches: int
    processed_images: int = 0
    processed_batches: int = 0
    nms_timeout_count: int = 0
    nms_timed_out: bool = False
    result_count_mismatch_count: int = 0
    nms_time_limit_seconds: float = 0.0
    evaluation_complete: bool = False
    metrics_valid: bool = False

    def record_batch(
            self,
            expected_images: int,
            processed_images: int,
            timed_out: bool = False,
            timeout_count: int = 0,
            result_count: Optional[int] = None,
            time_limit_seconds: float = 0.0,
    ) -> None:
        """Accumulate one postprocessed batch and retain partial-batch evidence."""
        result_count = expected_images if result_count is None else result_count
        batch_complete = (
            processed_images == expected_images and result_count == expected_images and not timed_out
        )
        self.processed_images += min(max(processed_images, 0), expected_images)
        self.processed_batches += int(batch_complete)
        self.nms_timeout_count += max(timeout_count, int(timed_out))
        self.nms_timed_out |= timed_out
        self.result_count_mismatch_count += int(result_count != expected_images)
        self.nms_time_limit_seconds = max(self.nms_time_limit_seconds, float(time_limit_seconds))

    def finalize(self) -> None:
        """Mark metrics valid only when every expected image and batch completed exactly once."""
        self.evaluation_complete = (
            self.processed_images == self.expected_images and
            self.processed_batches == self.expected_batches and
            not self.nms_timed_out and
            self.result_count_mismatch_count == 0
        )
        self.metrics_valid = self.evaluation_complete

    def to_dict(self) -> dict:
        """Return a JSON-serializable validation status."""
        return asdict(self)


class BaseValidator:
    """
    BaseValidator

    A base class for creating validators.

    Attributes:
        dataloader (DataLoader): Dataloader to use for validation.
        pbar (tqdm): Progress bar to update during validation.
        args (SimpleNamespace): Configuration for the validator.
        model (nn.Module): Model to validate.
        data (dict): Data dictionary.
        device (torch.device): Device to use for validation.
        batch_i (int): Current batch index.
        training (bool): Whether the model is in training mode.
        speed (float): Batch processing speed in seconds.
        jdict (dict): Dictionary to store validation results.
        save_dir (Path): Directory to save results.
    """

    def __init__(self, dataloader=None, save_dir=None, pbar=None, args=None, _callbacks=None):
        """
        Initializes a BaseValidator instance.

        Args:
            dataloader (torch.utils.data.DataLoader): Dataloader to be used for validation.
            save_dir (Path): Directory to save results.
            pbar (tqdm.tqdm): Progress bar for displaying progress.
            args (SimpleNamespace): Configuration for the validator.
        """
        self.dataloader = dataloader
        self.pbar = pbar
        self.args = args or get_cfg(DEFAULT_CFG)
        self.model = None
        self.data = None
        self.device = None
        self.batch_i = None
        self.training = True
        self.speed = {'preprocess': 0.000, 'inference': 0.0, 'loss': 0.0, 'postprocess': 0.0000}
        self.jdict = None
        self.validation_status = None
        self.last_nms_status = None

        project = self.args.project or Path(SETTINGS['runs_dir']) / self.args.task
        name = self.args.name or f'{self.args.mode}'
        self.save_dir = save_dir or increment_path(Path(project) / name,
                                                   exist_ok=self.args.exist_ok if RANK in (-1, 0) else True)
        (self.save_dir / 'labels' if self.args.save_txt else self.save_dir).mkdir(parents=True, exist_ok=True)

        if self.args.conf is None:
            self.args.conf = 0.001  # default conf=0.001

        self.plots = {}
        self.callbacks = _callbacks or callbacks.get_default_callbacks()

    @smart_inference_mode()
    def __call__(self, trainer=None, model=None):
        """
        Supports validation of a pre-trained model if passed or a model being trained
        if trainer is passed (trainer gets priority).
        """
        self.training = trainer is not None
        if self.training:
            self.device = trainer.device
            self.data = trainer.data
            model = trainer.ema.ema or trainer.model
            self.args.half = self.device.type != 'cpu'  # force FP16 val during training
            model = model.half() if self.args.half else model.float()
            self.model = model
            self.loss = torch.zeros_like(trainer.loss_items, device=trainer.device)
            self.args.plots = trainer.stopper.possible_stop or (trainer.epoch == trainer.epochs - 1)
            model.eval()
        else:
            callbacks.add_integration_callbacks(self)
            self.run_callbacks('on_val_start')
            assert model is not None, 'Either trainer or model is needed for validation'
            model = AutoBackend(model,
                                device=select_device(self.args.device, self.args.batch),
                                dnn=self.args.dnn,
                                data=self.args.data,
                                fp16=self.args.half)
            self.model = model
            self.device = model.device  # update device
            self.args.half = model.fp16  # update half
            stride, pt, jit, engine = model.stride, model.pt, model.jit, model.engine
            imgsz = check_imgsz(self.args.imgsz, stride=stride)
            if engine:
                self.args.batch = model.batch_size
            elif not pt and not jit:
                self.args.batch = 1  # export.py models default to batch-size 1
                LOGGER.info(f'Forcing batch=1 square inference (1,3,{imgsz},{imgsz}) for non-PyTorch models')

            if isinstance(self.args.data, str) and self.args.data.endswith('.yaml'):
                self.data = check_det_dataset(self.args.data)
            elif self.args.task == 'classify':
                self.data = check_cls_dataset(self.args.data, split=self.args.split)
            else:
                raise FileNotFoundError(emojis(f"Dataset '{self.args.data}' for task={self.args.task} not found ?"))

            if self.device.type == 'cpu':
                self.args.workers = 0  # faster CPU val as time dominated by inference, not dataloading
            if not pt:
                self.args.rect = False
            self.dataloader = self.dataloader or self.get_dataloader(self.data.get(self.args.split), self.args.batch)

            model.eval()
            model.warmup(imgsz=(1 if pt else self.args.batch, 3, imgsz, imgsz))  # warmup

        dt = Profile(), Profile(), Profile(), Profile()
        n_batches = len(self.dataloader)
        self.validation_status = ValidationStatus(
            expected_images=len(self.dataloader.dataset),
            expected_batches=n_batches,
        )
        desc = self.get_desc()
        # NOTE: keeping `not self.training` in tqdm will eliminate pbar after segmentation evaluation during training,
        # which may affect classification task since this arg is in yolov5/classify/val.py.
        # bar = tqdm(self.dataloader, desc, n_batches, not self.training, bar_format=TQDM_BAR_FORMAT)
        bar = tqdm(self.dataloader, desc, n_batches, bar_format=TQDM_BAR_FORMAT)
        self.init_metrics(de_parallel(model))
        self.jdict = []  # empty before each val
        for batch_i, batch in enumerate(bar):
            self.run_callbacks('on_val_batch_start')
            self.batch_i = batch_i
            # Preprocess
            with dt[0]:
                batch = self.preprocess(batch)

            # Inference
            with dt[1]:
                raw_model = getattr(model, 'model', model)
                seq = getattr(raw_model, 'model', raw_model)
                use_rgbir = 'img_ir' in batch and len(seq) and isinstance(seq[0], RGBIRDualBackbone)
                x = (batch['img'], batch['img_ir']) if use_rgbir else batch['img']
                preds = model(x, augment=self.args.augment)

            # Loss
            with dt[2]:
                if self.training:
                    self.loss += model.loss(batch, preds)[1]

            # Postprocess
            with dt[3]:
                self.last_nms_status = None
                preds = self.postprocess(preds)

            batch_images = len(batch['img']) if 'img' in batch else len(preds)
            result_count = len(preds) if isinstance(preds, (list, tuple)) else batch_images
            if self.last_nms_status is None:
                self.validation_status.record_batch(
                    expected_images=batch_images,
                    processed_images=batch_images,
                    result_count=result_count,
                )
            else:
                self.validation_status.record_batch(
                    expected_images=batch_images,
                    processed_images=self.last_nms_status.processed_images,
                    timed_out=self.last_nms_status.timed_out,
                    timeout_count=self.last_nms_status.timeout_count,
                    result_count=result_count,
                    time_limit_seconds=self.last_nms_status.time_limit_seconds,
                )
            self.update_metrics(preds, batch)
            if self.args.plots and batch_i < 3:
                self.plot_val_samples(batch, batch_i)
                self.plot_predictions(batch, preds, batch_i)

            self.run_callbacks('on_val_batch_end')
        self.validation_status.finalize()
        stats = self.get_stats()
        self.check_stats(stats)
        self.speed = dict(zip(self.speed.keys(), (x.t / len(self.dataloader.dataset) * 1E3 for x in dt)))
        self.finalize_metrics()
        if hasattr(self, 'metrics'):
            self.metrics.evaluation_status = self.validation_status.to_dict()
        self.print_results()
        status_path = self._write_evaluation_status(trainer)
        if not self.validation_status.metrics_valid:
            LOGGER.error(
                'VALIDATION_INVALID: processed %d/%d images and %d/%d batches; '
                'NMS timeouts=%d, result-count mismatches=%d. Status: %s',
                self.validation_status.processed_images,
                self.validation_status.expected_images,
                self.validation_status.processed_batches,
                self.validation_status.expected_batches,
                self.validation_status.nms_timeout_count,
                self.validation_status.result_count_mismatch_count,
                status_path,
            )
        self.run_callbacks('on_val_end')
        if self.training:
            model.float()
            results = {**stats, **trainer.label_loss_items(self.loss.cpu() / len(self.dataloader), prefix='val')}
            return {k: round(float(v), 5) for k, v in results.items()}  # return results as 5 decimal place floats
        else:
            self._ensure_standalone_complete(status_path)
            LOGGER.info('Speed: %.1fms preprocess, %.3fms inference, %.1fms loss, %.1fms postprocess per image' %
                        tuple(self.speed.values()))

            if self.args.save_json and self.jdict:
                with open(str(self.save_dir / 'predictions.json'), 'w') as f:
                    LOGGER.info(f'Saving {f.name}...')
                    json.dump(self.jdict, f)  # flatten and save
                stats = self.eval_json(stats)  # update stats
            if self.args.plots or self.args.save_json:
                LOGGER.info(f"Results saved to {colorstr('bold', self.save_dir)}")
            return stats

    def _write_evaluation_status(self, trainer=None) -> Path:
        """Persist completeness status before metrics can be consumed by callers."""
        if trainer is None:
            path = self.save_dir / 'evaluation_status.json'
        else:
            path = self.save_dir / f'evaluation_status_epoch{trainer.epoch + 1:04d}.json'
        payload = {
            **self.validation_status.to_dict(),
            'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            'training_validation': trainer is not None,
            'save_dir': str(self.save_dir),
        }
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(payload, file, indent=2)
            file.write('\n')
        return path

    def _ensure_standalone_complete(self, status_path: Path) -> None:
        """Raise a process-failing error instead of returning incomplete standalone metrics."""
        if not self.validation_status.metrics_valid:
            raise ValidationIncompleteError(
                f'Standalone validation incomplete; invalid metrics were not returned as success. '
                f'See {status_path}')

    def add_callback(self, event: str, callback):
        """Appends the given callback."""
        self.callbacks[event].append(callback)

    def run_callbacks(self, event: str):
        """Runs all callbacks associated with a specified event."""
        for callback in self.callbacks.get(event, []):
            callback(self)

    def get_dataloader(self, dataset_path, batch_size):
        """Get data loader from dataset path and batch size."""
        raise NotImplementedError('get_dataloader function not implemented for this validator')

    def build_dataset(self, img_path):
        """Build dataset"""
        raise NotImplementedError('build_dataset function not implemented in validator')

    def preprocess(self, batch):
        """Preprocesses an input batch."""
        return batch

    def postprocess(self, preds):
        """Describes and summarizes the purpose of 'postprocess()' but no details mentioned."""
        return preds

    def init_metrics(self, model):
        """Initialize performance metrics for the YOLO model."""
        pass

    def update_metrics(self, preds, batch):
        """Updates metrics based on predictions and batch."""
        pass

    def finalize_metrics(self, *args, **kwargs):
        """Finalizes and returns all metrics."""
        pass

    def get_stats(self):
        """Returns statistics about the model's performance."""
        return {}

    def check_stats(self, stats):
        """Checks statistics."""
        pass

    def print_results(self):
        """Prints the results of the model's predictions."""
        pass

    def get_desc(self):
        """Get description of the YOLO model."""
        pass

    @property
    def metric_keys(self):
        """Returns the metric keys used in YOLO training/validation."""
        return []

    def on_plot(self, name, data=None):
        """Registers plots (e.g. to be consumed in callbacks)"""
        self.plots[name] = {'data': data, 'timestamp': time.time()}

    # TODO: may need to put these following functions into callback
    def plot_val_samples(self, batch, ni):
        """Plots validation samples during training."""
        pass

    def plot_predictions(self, batch, preds, ni):
        """Plots YOLO model predictions on batch images."""
        pass

    def pred_to_json(self, preds, batch):
        """Convert predictions to JSON format."""
        pass

    def eval_json(self, stats):
        """Evaluate and return JSON format of prediction statistics."""
        pass
