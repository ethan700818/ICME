# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
Monkey patches to update/extend functionality of existing functions
"""

from pathlib import Path

import cv2
import numpy as np
import torch

# OpenCV Multilanguage-friendly functions ------------------------------------------------------------------------------
_imshow = getattr(cv2, 'imshow', lambda *args, **kwargs: None)  # copy to avoid recursion errors


def imread(filename, flags=getattr(cv2, 'IMREAD_COLOR', 1)):
    if hasattr(cv2, 'imdecode'):
        return cv2.imdecode(np.fromfile(filename, np.uint8), flags)
    from PIL import Image
    try:
        im = Image.open(filename).convert('RGB')
        return np.asarray(im)[:, :, ::-1].copy()
    except Exception:
        return None


def imwrite(filename, img):
    try:
        if hasattr(cv2, 'imencode'):
            cv2.imencode(Path(filename).suffix, img)[1].tofile(filename)
        else:
            from PIL import Image
            arr = np.asarray(img)
            if arr.ndim == 3 and arr.shape[2] >= 3:
                arr = arr[:, :, ::-1]
            Image.fromarray(arr.astype(np.uint8)).save(filename)
        return True
    except Exception:
        return False


def imshow(path, im):
    _imshow(path.encode('unicode_escape').decode(), im)


# PyTorch functions ----------------------------------------------------------------------------------------------------
_torch_save = torch.save  # copy to avoid recursion errors


def torch_save(*args, **kwargs):
    """Use dill (if exists) to serialize the lambda functions where pickle does not do this."""
    try:
        import dill as pickle
    except ImportError:
        import pickle

    if 'pickle_module' not in kwargs:
        kwargs['pickle_module'] = pickle
    return _torch_save(*args, **kwargs)
