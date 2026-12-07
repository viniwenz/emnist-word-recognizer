"""Split a word mask into one box per character. Inference: numpy, cv2 and stdlib only.

Characters are found as external contours. Contours that overlap on the x axis are merged
(the dot of `i` and `j`, a `t` bar drawn apart), noise is dropped, and boxes are sorted
left to right. Cursive or touching letters are one contour and stay one box: the app asks
for separate letters.
"""

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x, y, w, h

MERGE_OVERLAP = 0.5  # merge when the x overlap covers this share of the narrower box
MIN_HEIGHT_RATIO = 0.2  # drop boxes shorter than this share of the tallest box
MIN_AREA = 20  # drop boxes with fewer ink pixels than this


def find_boxes(mask: np.ndarray) -> list[Box]:
    """Bounding boxes of the external contours of a binary mask (255 = ink)."""
    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [tuple(int(v) for v in cv2.boundingRect(c)) for c in contours]


def x_overlap(a: Box, b: Box) -> float:
    """Overlap of the x ranges of two boxes, as a share of the narrower width."""
    overlap = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    return max(0, overlap) / min(a[2], b[2])


def union(a: Box, b: Box) -> Box:
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return x0, y0, x1 - x0, y1 - y0


def merge_boxes(boxes: list[Box], min_overlap: float = MERGE_OVERLAP) -> list[Box]:
    """Merge boxes whose x ranges overlap enough, until no pair qualifies. Sorted by x."""
    boxes = sorted(boxes)
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if x_overlap(boxes[i], boxes[j]) >= min_overlap:
                    boxes[i] = union(boxes[i], boxes.pop(j))
                    merged = True
                    break
            if merged:
                break
    return sorted(boxes)


def drop_noise(
    mask: np.ndarray,
    boxes: list[Box],
    min_area: int = MIN_AREA,
    min_height_ratio: float = MIN_HEIGHT_RATIO,
) -> list[Box]:
    """Drop boxes with too little ink or much shorter than the tallest box (stray marks)."""
    if not boxes:
        return []
    tallest = max(h for _, _, _, h in boxes)
    return [
        (x, y, w, h)
        for x, y, w, h in boxes
        if np.count_nonzero(mask[y : y + h, x : x + w]) >= min_area
        and h >= min_height_ratio * tallest
    ]


def segment(mask: np.ndarray) -> list[Box]:
    """Character boxes of a word mask, left to right."""
    return drop_noise(mask, merge_boxes(find_boxes(mask)))


def crop(mask: np.ndarray, box: Box) -> np.ndarray:
    x, y, w, h = box
    return mask[y : y + h, x : x + w]
