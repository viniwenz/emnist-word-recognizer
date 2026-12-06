"""Keras -> ONNX export. Training only: never import from inference modules."""

from pathlib import Path

import keras
import numpy as np

from emnist_ocr.config import IMG_SIZE


def export_onnx(model: keras.Model, path: Path) -> Path:
    """Export with Keras 3 native ONNX export (uses tf2onnx under the hood on TF backend)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keras refuses to export a model that was never called, even if it is already built.
    model(np.zeros((1, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32))
    model.export(str(path), format="onnx", verbose=False)
    return path
