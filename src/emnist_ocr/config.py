"""Paths and constants shared by training and inference. Stdlib only."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

ONNX_MODEL_PATH = MODELS_DIR / "model.onnx"
CLASSES_PATH = MODELS_DIR / "classes.json"

SEED = 42
IMG_SIZE = 28
NUM_CLASSES = 47
