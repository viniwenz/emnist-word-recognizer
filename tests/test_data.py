import numpy as np
import pytest

pytest.importorskip("tensorflow_datasets")

from emnist_ocr.data import fix_orientation, train_val_split  # noqa: E402


def test_fix_orientation_transposes_each_image() -> None:
    # An "L" shape stored transposed (as EMNIST does) must come back upright.
    upright = np.zeros((1, 4, 4, 1), dtype=np.uint8)
    upright[0, :, 0, 0] = 255  # vertical stroke on the left
    upright[0, -1, :, 0] = 255  # horizontal stroke at the bottom
    stored = upright.transpose(0, 2, 1, 3)

    np.testing.assert_array_equal(fix_orientation(stored), upright)


def test_train_val_split_is_stratified() -> None:
    labels = np.repeat(np.arange(4), 50)
    images = np.zeros((labels.size, 28, 28, 1), dtype=np.float32)

    _, x_val, _, y_val = train_val_split(images, labels, val_size=0.1)

    assert x_val.shape[0] == 20
    assert np.bincount(y_val).tolist() == [5, 5, 5, 5]
