# Ultralytics YOLO OBB prediction

import torch

from ultralytics.engine.results import Results
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from ultralytics.utils import DEFAULT_CFG, ROOT, ops


class OBBPredictor(DetectionPredictor):

    def postprocess(self, preds, img, orig_imgs):
        """Postprocess OBB predictions and return Results objects."""
        preds = ops.non_max_suppression(preds,
                                        self.args.conf,
                                        self.args.iou,
                                        agnostic=self.args.agnostic_nms,
                                        max_det=self.args.max_det,
                                        classes=self.args.classes,
                                        nc=len(self.model.names),
                                        rotated=True)

        results = []
        for i, pred in enumerate(preds):
            orig_img = orig_imgs[i] if isinstance(orig_imgs, list) else orig_imgs
            if pred.shape[0] and not isinstance(orig_imgs, torch.Tensor):
                pred[:, :5] = ops.scale_rboxes(img.shape[2:], pred[:, :5], orig_img.shape)
            path = self.batch[0]
            img_path = path[i] if isinstance(path, list) else path
            results.append(Results(orig_img=orig_img, path=img_path, names=self.model.names, obb=pred))
        return results


def predict(cfg=DEFAULT_CFG, use_python=False):
    """Run YOLO OBB inference."""
    model = cfg.model or 'yolov8n-obb.pt'
    source = cfg.source if cfg.source is not None else ROOT / 'assets' if (ROOT / 'assets').exists() else 'https://ultralytics.com/images/bus.jpg'
    args = dict(model=model, source=source, task='obb')
    if use_python:
        from ultralytics import YOLO
        YOLO(model, task='obb')(**args)
    else:
        predictor = OBBPredictor(overrides=args)
        predictor.predict_cli()


if __name__ == '__main__':
    predict()
