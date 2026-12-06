"""Load EMNIST Balanced as numpy arrays in human-readable orientation. Training only."""

import numpy as np
import tensorflow_datasets as tfds
from sklearn.model_selection import train_test_split

from emnist_ocr.config import DATA_DIR, SEED

TFDS_DIR = DATA_DIR / "tfds"
DATASET_NAME = "emnist/balanced"


def fix_orientation(images: np.ndarray) -> np.ndarray:
    """Swap rows and columns. EMNIST stores each image transposed (shape (N, H, W, C))."""
    return np.transpose(images, (0, 2, 1, 3))


def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (images, labels) for 'train' or 'test'.

    Images are float32 in [0, 1], shape (N, 28, 28, 1), upright, white stroke on black.
    Labels are int64 indices into config.CLASSES.
    """
    ds = tfds.load(DATASET_NAME, split=split, data_dir=TFDS_DIR, batch_size=-1, as_supervised=True)
    images, labels = tfds.as_numpy(ds)
    images = fix_orientation(images).astype(np.float32) / 255.0
    return images, labels.astype(np.int64)


def train_val_split(
    images: np.ndarray, labels: np.ndarray, val_size: float = 0.1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified split of the training set: (x_train, x_val, y_train, y_val)."""
    return train_test_split(images, labels, test_size=val_size, stratify=labels, random_state=SEED)
