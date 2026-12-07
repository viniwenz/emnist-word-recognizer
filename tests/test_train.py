import json

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from emnist_ocr.data import TFDS_DIR  # noqa: E402
from emnist_ocr.train import train_model  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (TFDS_DIR / "emnist" / "balanced").exists(), reason="EMNIST not downloaded"
)


def test_train_model_smoke(tmp_path) -> None:
    metrics = train_model(
        epochs=1, limit=940, models_dir=tmp_path / "models", reports_dir=tmp_path / "reports"
    )

    assert (tmp_path / "models" / "baseline.keras").exists()
    history = json.loads((tmp_path / "reports" / "baseline_history.json").read_text())
    assert set(history) >= {"loss", "accuracy", "val_loss", "val_accuracy"}
    assert metrics["epochs_run"] == 1
    assert 0.0 <= metrics["test_accuracy"] <= 1.0


def test_augmenter_keeps_shape_and_range() -> None:
    from emnist_ocr.train import build_augmenter

    x = np.zeros((16, 28, 28, 1), dtype=np.float32)
    x[:, 10:18, 13:15, 0] = 1.0  # a thin vertical stroke

    out = build_augmenter(thicken_prob=1.0)(x).numpy()

    assert out.shape == x.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out.sum() > x.sum()  # thickening always on: strokes get more ink
