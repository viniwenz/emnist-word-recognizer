"""Train a Keras model on EMNIST Balanced. Training only.

Usage:
  uv run python -m emnist_ocr.train --model baseline
  uv run python -m emnist_ocr.train --model improved --augment --reduce-lr --patience 5
"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers

from emnist_ocr import data
from emnist_ocr.config import MODELS_DIR, REPORTS_DIR, SEED
from emnist_ocr.model import build_baseline, build_improved

ARCHITECTURES: dict[str, Callable[[], keras.Model]] = {
    "baseline": build_baseline,
    "improved": build_improved,
}


def build_augmenter(thicken_prob: float = 0.3) -> Callable[[tf.Tensor], tf.Tensor]:
    """Light augmentation for a batch of (N, 28, 28, 1) images in [0, 1].

    Small rotation, shift and zoom (handwriting in the canvas is never perfectly centered or
    upright) plus random stroke thickening, because the canvas stroke is thicker than most
    EMNIST strokes. No thinning: eroding a thin EMNIST stroke can erase the character.
    No flips: they turn characters into other characters (b/d, p/q).
    """
    geometric = keras.Sequential(
        [
            layers.RandomRotation(0.03, fill_mode="constant"),  # about +-11 degrees
            layers.RandomTranslation(0.1, 0.1, fill_mode="constant"),
            layers.RandomZoom(0.1, fill_mode="constant"),
        ],
        name="augment",
    )

    def augment(images: tf.Tensor) -> tf.Tensor:
        images = geometric(images, training=True)
        thick = tf.nn.max_pool2d(images, ksize=2, strides=1, padding="SAME")  # 2x2 dilation
        pick = tf.random.uniform((tf.shape(images)[0], 1, 1, 1)) < thicken_prob
        return tf.clip_by_value(tf.where(pick, thick, images), 0.0, 1.0)

    return augment


def make_dataset(x: np.ndarray, y: np.ndarray, batch_size: int, augment: bool) -> tf.data.Dataset:
    """Shuffled, batched training dataset, augmented on the fly when `augment` is True."""
    ds = tf.data.Dataset.from_tensor_slices((x, y)).shuffle(len(x), seed=SEED).batch(batch_size)
    if augment:
        augmenter = build_augmenter()
        ds = ds.map(lambda xb, yb: (augmenter(xb), yb), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def train_model(
    name: str = "baseline",
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    patience: int = 3,
    augment: bool = False,
    reduce_lr: bool = False,
    limit: int | None = None,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Train, evaluate on the test set and save model, history and metrics.

    `augment` applies `build_augmenter` to training batches (never to validation or test).
    `reduce_lr` halves the learning rate when `val_loss` stalls for 2 epochs.
    Both default to off so the baseline keeps the exact setup it was trained with.
    `limit` keeps only the first N training/test samples (for quick smoke runs).
    Returns the metrics dict that is also written to `<reports_dir>/<name>_metrics.json`.
    """
    keras.utils.set_random_seed(SEED)

    x_train, y_train = data.load_split("train")
    x_test, y_test = data.load_split("test")
    if limit is not None:
        x_train, y_train, x_test, y_test = (
            x_train[:limit],
            y_train[:limit],
            x_test[:limit],
            y_test[:limit],
        )
    x_tr, x_val, y_tr, y_val = data.train_val_split(x_train, y_train)

    model = ARCHITECTURES[name]()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        )
    ]
    if reduce_lr:
        callbacks.append(
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)
        )
    fit_data = (
        {"x": make_dataset(x_tr, y_tr, batch_size, augment=True)}
        if augment
        else {"x": x_tr, "y": y_tr, "batch_size": batch_size}
    )

    start = time.perf_counter()
    history = model.fit(
        **fit_data,
        validation_data=(x_val, y_val),
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
    )
    train_seconds = time.perf_counter() - start

    test_loss, test_accuracy = model.evaluate(x_test, y_test, batch_size=512, verbose=0)
    val_losses = history.history["val_loss"]
    metrics = {
        "model": name,
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "epochs_run": len(val_losses),
        "best_epoch": int(np.argmin(val_losses)) + 1,
        "train_seconds": round(train_seconds, 1),
        "params": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "patience": patience,
            "augment": augment,
            "reduce_lr": reduce_lr,
            "seed": SEED,
            "n_train": len(y_tr),
            "n_val": len(y_val),
            "n_test": len(y_test),
        },
        "versions": {"keras": keras.__version__},
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    model.save(models_dir / f"{name}.keras")
    history_dict = {k: [float(v) for v in vs] for k, vs in history.history.items()}
    (reports_dir / f"{name}_history.json").write_text(json.dumps(history_dict, indent=2))
    (reports_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CNN on EMNIST Balanced.")
    parser.add_argument("--model", choices=sorted(ARCHITECTURES), default="baseline")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--augment", action="store_true", help="augment training batches")
    parser.add_argument("--reduce-lr", action="store_true", help="halve LR on val_loss plateau")
    args = parser.parse_args()

    metrics = train_model(
        args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        augment=args.augment,
        reduce_lr=args.reduce_lr,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
