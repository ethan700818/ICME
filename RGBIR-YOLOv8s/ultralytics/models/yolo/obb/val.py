# Ultralytics YOLO OBB validation
import time
from pathlib import Path

import numpy as np
import torch

from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import DEFAULT_CFG, LOGGER, ops
from ultralytics.utils.metrics import OBBMetrics, batch_probiou, rotated_box_iou
from ultralytics.utils.plotting import output_to_target, plot_images


class OBBValidator(DetectionValidator):

    def __init__(self, dataloader=None, save_dir=None, pbar=None, args=None, _callbacks=None):
        super().__init__(dataloader, save_dir, pbar, args, _callbacks)
        self.args.task = 'obb'
        self.metrics = OBBMetrics(
            save_dir=self.save_dir,
            on_plot=self.on_plot,
            mode=getattr(self.args, 'obb_eval_mode', 'ultralytics_official'),
            checkpoint_metric_source=getattr(self.args, 'checkpoint_metric_source', 'ultralytics_obb'),
        )
        self.strict_stats = []
        self.ultralytics_stats = []
        self.rotated_iou_time = 0.0
        self.ultralytics_probiou_time = 0.0

    def postprocess(self, preds):
        detections, self.last_nms_status = ops.non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            labels=self.lb,
            multi_label=True,
            agnostic=self.args.single_cls,
            max_det=self.args.max_det,
            nc=self.nc,
            rotated=True,
            time_limit=getattr(self.args, 'nms_time_limit', None),
            return_status=True,
        )
        return detections

    def update_metrics(self, preds, batch):
        """Accumulate compatible HBB-envelope and/or strict rotated-IoU matches from one forward pass."""
        if self.metrics.computes_legacy:
            hpreds = []
            for pred in preds:
                if pred.shape[0]:
                    xyxy = ops.xywhr2xyxy(pred[:, :5])
                    hpreds.append(torch.cat((xyxy, pred[:, 5:]), dim=1))
                else:
                    hpreds.append(pred.new_zeros((0, 6)))
            hbboxes = ops.xywhr2xyxy(batch['bboxes'])
            old_bboxes = batch['bboxes']
            batch['bboxes'] = ops.xyxy2xywh(hbboxes)
            super().update_metrics(hpreds, batch)
            batch['bboxes'] = old_bboxes

        if self.metrics.computes_strict or self.metrics.computes_ultralytics:
            self._update_rotated_metrics(preds, batch, increment_seen=not self.metrics.computes_legacy)

    def _update_rotated_metrics(self, preds, batch, increment_seen: bool) -> None:
        """Accumulate strict and/or ProbIoU matches without another model forward."""
        height, width = batch['img'].shape[2:]
        scale = torch.tensor((width, height, width, height, 1), device=self.device)
        for image_index, pred in enumerate(preds):
            image_mask = batch['batch_idx'] == image_index
            cls = batch['cls'][image_mask]
            target_rboxes = batch['bboxes'][image_mask] * scale
            number_labels, number_predictions = cls.shape[0], pred.shape[0]
            empty_correct = torch.zeros(number_predictions, self.niou, dtype=torch.bool, device=self.device)
            if increment_seen:
                self.seen += 1

            if number_predictions == 0:
                if number_labels:
                    empty_values = (empty_correct, *torch.zeros((2, 0), device=self.device), cls.squeeze(-1))
                    if self.metrics.computes_strict:
                        self.strict_stats.append(empty_values)
                    if self.metrics.computes_ultralytics:
                        self.ultralytics_stats.append(empty_values)
                continue

            if self.args.single_cls:
                pred[:, 6] = 0
            strict_correct = empty_correct
            ultralytics_correct = empty_correct
            if number_labels:
                labels = torch.cat((cls, target_rboxes), dim=1)
                if self.metrics.computes_strict:
                    started = time.perf_counter()
                    strict_correct = self._process_batch_rotated(pred, labels)
                    self.rotated_iou_time += time.perf_counter() - started
                if self.metrics.computes_ultralytics:
                    started = time.perf_counter()
                    ultralytics_correct = self._process_batch_ultralytics(pred, labels)
                    self.ultralytics_probiou_time += time.perf_counter() - started
            values = (pred[:, 5], pred[:, 6], cls.squeeze(-1))
            if self.metrics.computes_strict:
                self.strict_stats.append((strict_correct, *values))
            if self.metrics.computes_ultralytics:
                self.ultralytics_stats.append((ultralytics_correct, *values))

    def _process_batch_rotated(self, detections: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return strict rotated-IoU correctness for all configured IoU thresholds."""
        iou = rotated_box_iou(labels[:, 1:6], detections[:, :5])
        return self._match_predictions(iou, labels[:, 0], detections[:, 6])

    def _process_batch_ultralytics(self, detections: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return upstream Ultralytics ProbIoU correctness for all configured thresholds."""
        iou = batch_probiou(labels[:, 1:6], detections[:, :5])
        return self._match_predictions(iou, labels[:, 0], detections[:, 6])

    def init_metrics(self, model):
        """Reset all metric accumulators for a fresh validation run."""
        super().init_metrics(model)
        self.strict_stats = []
        self.ultralytics_stats = []
        self.rotated_iou_time = 0.0
        self.ultralytics_probiou_time = 0.0

    @staticmethod
    def _stats_to_numpy(stats):
        """Concatenate one metric stream and move it to NumPy."""
        return [torch.cat(values, 0).cpu().numpy() for values in zip(*stats)] if stats else []

    def get_stats(self):
        """Process all active AP streams and return stable, non-overlapping keys."""
        legacy_stats = self._stats_to_numpy(self.stats) if self.metrics.computes_legacy else []
        strict_stats = self._stats_to_numpy(self.strict_stats) if self.metrics.computes_strict else []
        ultralytics_stats = (
            self._stats_to_numpy(self.ultralytics_stats) if self.metrics.computes_ultralytics else [])
        if legacy_stats and legacy_stats[0].any():
            self.metrics.process_legacy(*legacy_stats)
        if strict_stats and strict_stats[0].any():
            self.metrics.process_strict(*strict_stats)
        if ultralytics_stats and ultralytics_stats[0].any():
            self.metrics.process_ultralytics(*ultralytics_stats)
        target_stats = legacy_stats or strict_stats or ultralytics_stats
        target_classes = target_stats[-1].astype(int) if target_stats else np.array([], dtype=int)
        self.nt_per_class = np.bincount(target_classes, minlength=self.nc)
        self.metrics.rotated_iou_time_ms = self.rotated_iou_time * 1000
        self.metrics.ultralytics_probiou_time_ms = self.ultralytics_probiou_time * 1000
        return self.metrics.results_dict

    def print_results(self):
        """Print aggregate dual metrics and each available metric stream per class."""
        LOGGER.info(
            'OBB evaluation mode=%s, checkpoint_metric_source=%s',
            self.metrics.mode,
            self.metrics.checkpoint_metric_source,
        )
        if self.metrics.computes_legacy:
            LOGGER.info(
                'Legacy HBB-envelope: P %.5f R %.5f mAP50 %.5f mAP50-95 %.5f',
                *self.metrics.legacy.mean_results(),
            )
        if self.metrics.computes_strict:
            LOGGER.info(
                'Strict rotated-IoU: P %.5f R %.5f mAP50 %.5f mAP50-95 %.5f (IoU %.1f ms)',
                *self.metrics.strict_obb.mean_results(),
                self.metrics.rotated_iou_time_ms,
            )
        if self.metrics.computes_ultralytics:
            LOGGER.info(
                'Ultralytics official ProbIoU: P %.5f R %.5f mAP50 %.5f mAP50-95 %.5f (ProbIoU %.1f ms)',
                *self.metrics.ultralytics_obb.mean_results(),
                self.metrics.ultralytics_probiou_time_ms,
            )
        if self.nt_per_class.sum() == 0:
            LOGGER.warning('WARNING ⚠️ no labels found in OBB set, cannot compute metrics without labels')
        if self.args.verbose and not self.training and self.nc > 1:
            for class_id in sorted(set(list(self.metrics.ap_class_index))):
                values = []
                if self.metrics.computes_legacy and class_id in self.metrics.legacy.ap_class_index:
                    index = list(self.metrics.legacy.ap_class_index).index(class_id)
                    values.append(f'legacy={self.metrics.legacy.class_result(index)}')
                if self.metrics.computes_strict and class_id in self.metrics.strict_obb.ap_class_index:
                    index = list(self.metrics.strict_obb.ap_class_index).index(class_id)
                    values.append(f'strict={self.metrics.strict_obb.class_result(index)}')
                if (
                        self.metrics.computes_ultralytics and
                        class_id in self.metrics.ultralytics_obb.ap_class_index
                ):
                    index = list(self.metrics.ultralytics_obb.ap_class_index).index(class_id)
                    values.append(f'ultralytics={self.metrics.ultralytics_obb.class_result(index)}')
                LOGGER.info('%s: %s', self.names[class_id], ' '.join(values))
    def plot_val_samples(self, batch, ni):
        plot_images(batch['img'],
                    batch['batch_idx'],
                    batch['cls'].squeeze(-1),
                    batch['bboxes'],
                    paths=batch['im_file'],
                    fname=self.save_dir / f'val_batch{ni}_labels.jpg',
                    names=self.names,
                    on_plot=self.on_plot)

    def plot_predictions(self, batch, preds, ni):
        plot_images(batch['img'],
                    *output_to_target(preds, max_det=self.args.max_det),
                    paths=batch['im_file'],
                    fname=self.save_dir / f'val_batch{ni}_pred.jpg',
                    names=self.names,
                    on_plot=self.on_plot)

    def save_one_txt(self, predn, save_conf, shape, file):
        gn = torch.tensor(shape, device=predn.device)[[1, 0, 1, 0]]
        for *xywhr, conf, cls in predn.tolist():
            rbox = torch.tensor(xywhr, device=predn.device).view(1, 5)
            pts = ops.xywhr2xyxyxyxy(rbox).view(-1, 2)
            pts[:, 0] /= gn[0]
            pts[:, 1] /= gn[1]
            line = (cls, *pts.reshape(-1).tolist(), conf) if save_conf else (cls, *pts.reshape(-1).tolist())
            with open(file, 'a') as f:
                f.write(('%g ' * len(line)).rstrip() % line + '\n')


def val(cfg=DEFAULT_CFG, use_python=False):
    model = cfg.model or 'yolov8n-obb.pt'
    args = dict(model=model, task='obb')
    if use_python:
        from ultralytics import YOLO
        YOLO(model, task='obb').val(**args)
    else:
        validator = OBBValidator(args=args)
        validator(model=model)


if __name__ == '__main__':
    val()
