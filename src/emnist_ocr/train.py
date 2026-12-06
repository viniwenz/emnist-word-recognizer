"""Train a Keras model on EMNIST Balanced. Training only.

Usage: uv run python -m emnist_ocr.train --model baseline
"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import keras
import numpy as np

from emnist_ocr import data
from emnist_ocr.config import MODELS_DIR, REPORTS_DIR, SEED
from emnist_ocr.model import build_baseline

ARCHITECTURES: dict[str, Callable[[], keras.Model]] = {"baseline": build_baseline}


def train_model(
    name: str = "baseline",
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    patience: int = 3,
    limit: int | None = None,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Train, evaluate on the test set and save model, history and metrics.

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
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True
    )

    start = time.perf_counter()
    history = model.fit(
        x_tr,
        y_tr,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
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
    args = parser.parse_args()

    metrics = train_model(
        args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
