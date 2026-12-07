"""Keras -> ONNX export. Training only: never import from inference modules.

Usage:
  uv run python -m emnist_ocr.export --model improved
"""

import argparse
import json
from pathlib import Path

import keras
import numpy as np

from emnist_ocr.config import CLASSES, CLASSES_PATH, IMG_SIZE, MODELS_DIR, ONNX_MODEL_PATH


def export_onnx(model: keras.Model, path: Path) -> Path:
    """Export with Keras 3 native ONNX export (uses tf2onnx under the hood on TF backend)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keras refuses to export a model that was never called, even if it is already built.
    model(np.zeros((1, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32))
    model.export(str(path), format="onnx", verbose=False)
    return path


def write_classes(path: Path) -> Path:
    """Write the index -> character mapping the inference side reads (no Python import needed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(CLASSES), ensure_ascii=False) + "\n")
    return path


def export_final(
    name: str = "improved",
    models_dir: Path = MODELS_DIR,
    onnx_path: Path = ONNX_MODEL_PATH,
    classes_path: Path = CLASSES_PATH,
) -> tuple[Path, Path]:
    """Load `<models_dir>/<name>.keras` and write the deploy artifacts (ONNX + classes.json)."""
    model = keras.models.load_model(models_dir / f"{name}.keras")
    return export_onnx(model, onnx_path), write_classes(classes_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained model to ONNX for the app.")
    parser.add_argument("--model", default="improved", help="name of models/<name>.keras")
    args = parser.parse_args()
    onnx_path, classes_path = export_final(args.model)
    print(f"wrote {onnx_path} and {classes_path}")


if __name__ == "__main__":
    main()
