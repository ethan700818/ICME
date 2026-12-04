# Ultralytics YOLO 🚀, AGPL-3.0 license

__version__ = '8.0.137'

from ultralytics.engine.model import YOLO
from ultralytics.utils.checks import check_yolo as checks
from ultralytics.utils.downloads import download

__all__ = '__version__', 'YOLO', 'checks', 'download'
