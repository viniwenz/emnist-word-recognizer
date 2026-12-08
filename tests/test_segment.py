import cv2
import numpy as np

from emnist_ocr import segment


def blank() -> np.ndarray:
    return np.zeros((400, 1000), dtype=np.uint8)


def test_boxes_sorted_left_to_right() -> None:
    mask = blank()
    for x in (700, 100, 400):  # drawn out of order
        cv2.rectangle(mask, (x, 100), (x + 80, 300), 255, 15)
    boxes = segment.segment(mask)
    assert [b[0] for b in boxes] == sorted(b[0] for b in boxes)
    assert len(boxes) == 3


def test_dot_of_i_is_merged_with_its_stem() -> None:
    mask = blank()
    cv2.line(mask, (200, 150), (200, 300), 255, 15)  # stem
    cv2.circle(mask, (204, 100), 10, 255, -1)  # dot, slightly to the right
    cv2.circle(mask, (500, 230), 60, 255, 15)  # next letter
    boxes = segment.segment(mask)
    assert len(boxes) == 2
    x, y, w, h = boxes[0]
    assert y <= 90 and y + h >= 300


def test_small_noise_is_dropped() -> None:
    mask = blank()
    cv2.circle(mask, (300, 200), 80, 255, 15)
    cv2.circle(mask, (700, 350), 3, 255, -1)  # stray dot far from any letter
    assert len(segment.segment(mask)) == 1


def test_empty_mask_has_no_boxes() -> None:
    assert segment.segment(blank()) == []


def test_x_overlap_relative_to_narrower_box() -> None:
    assert segment.x_overlap((0, 0, 100, 10), (90, 0, 20, 10)) == 0.5
    assert segment.x_overlap((0, 0, 10, 10), (20, 0, 10, 10)) == 0.0
