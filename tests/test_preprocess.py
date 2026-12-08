import cv2
import numpy as np
import pytest

from emnist_ocr import preprocess


def canvas_with(draw) -> np.ndarray:
    """800x800 opaque white RGBA canvas like the Gradio Sketchpad, black ink drawn by `draw`."""
    gray = np.full((800, 800), 255, dtype=np.uint8)
    draw(gray)
    return np.dstack([gray, gray, gray, np.full_like(gray, 255)])


def test_ink_mask_ignores_alpha_and_finds_dark_ink() -> None:
    image = canvas_with(lambda g: cv2.rectangle(g, (100, 100), (200, 300), 0, -1))
    mask = preprocess.ink_mask(image)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 255}
    assert mask[150, 150] == 255
    assert mask[50, 50] == 0


@pytest.mark.parametrize("width", [3, 7])
def test_stroke_width_of_a_line(width: int) -> None:
    mask = np.zeros((100, 400), dtype=np.uint8)
    mask[40 : 40 + width, 20:380] = 255
    assert preprocess.stroke_width(mask) == pytest.approx(width, rel=0.1)


def test_to_emnist_shape_range_and_size() -> None:
    mask = preprocess.ink_mask(canvas_with(lambda g: cv2.circle(g, (400, 400), 150, 0, 25)))
    out = preprocess.to_emnist(mask)
    assert out.shape == (28, 28, 1)
    assert out.dtype == np.float32
    assert out.min() >= 0.0
    assert out.max() == pytest.approx(1.0)
    ys, xs = np.nonzero(out[..., 0] > 0.5)
    assert np.ptp(ys) + 1 == pytest.approx(preprocess.FIT_SIZE, abs=2)
    assert np.ptp(xs) + 1 == pytest.approx(preprocess.FIT_SIZE, abs=2)


def test_to_emnist_keeps_aspect_ratio_of_thin_letters() -> None:
    """A vertical bar (l, I, 1) must stay thin, not be stretched into a square."""
    mask = preprocess.ink_mask(canvas_with(lambda g: cv2.line(g, (400, 200), (400, 600), 0, 20)))
    out = preprocess.to_emnist(mask)[..., 0] > 0.5
    ys, xs = np.nonzero(out)
    assert np.ptp(ys) + 1 >= preprocess.FIT_SIZE - 2
    assert np.ptp(xs) + 1 <= 6


def test_to_emnist_centers_the_character() -> None:
    mask = preprocess.ink_mask(canvas_with(lambda g: cv2.circle(g, (120, 650), 80, 0, 20)))
    out = preprocess.to_emnist(mask)[..., 0]
    ys, xs = np.nonzero(out)
    weights = out[ys, xs]
    assert np.average(ys, weights=weights) == pytest.approx(13.5, abs=1)
    assert np.average(xs, weights=weights) == pytest.approx(13.5, abs=1)


@pytest.mark.parametrize("brush", [8, 25, 60])
def test_to_emnist_normalizes_stroke_width(brush: int) -> None:
    """Thin and thick brushes end up close to the EMNIST stroke width."""
    mask = preprocess.ink_mask(canvas_with(lambda g: cv2.circle(g, (400, 400), 200, 0, brush)))
    out = preprocess.to_emnist(mask)[..., 0]
    binary = (out > 0.5).astype(np.uint8) * 255
    assert preprocess.stroke_width(binary) == pytest.approx(preprocess.TARGET_STROKE, abs=1.2)


def test_to_emnist_empty_mask() -> None:
    out = preprocess.to_emnist(np.zeros((50, 50), dtype=np.uint8))
    assert out.shape == (28, 28, 1)
    assert not out.any()
