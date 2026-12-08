"""Canvas image -> ink mask -> 28x28 EMNIST-style input. Inference: numpy, cv2 and stdlib only.

Targets were measured on the EMNIST Balanced test set (binarized at 50%):
the character's longest side is ~22 px, the stroke is ~2.7 px wide, and edges are soft
(EMNIST was Gaussian-blurred before downsampling). Background is black and ink is white.
"""

import cv2
import numpy as np

from emnist_ocr.config import IMG_SIZE

INK_THRESHOLD = 128  # gray level below which a canvas pixel counts as ink (dark ink on white)
FIT_SIZE = 22  # longest side of the character inside the 28x28 frame
TARGET_STROKE = 2.7  # stroke width in pixels at 28x28 scale
BLUR_SIGMA = 0.6  # soft edges like EMNIST


def to_gray(image: np.ndarray) -> np.ndarray:
    """Return a uint8 grayscale image. Alpha is ignored: the Gradio canvas is fully opaque."""
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[..., :3]
    if image.ndim == 3:
        image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return image.astype(np.uint8)


def ink_mask(image: np.ndarray, threshold: int = INK_THRESHOLD) -> np.ndarray:
    """Binary mask (uint8, 255 = ink) of dark strokes on a light background."""
    gray = to_gray(image)
    return np.where(gray < threshold, 255, 0).astype(np.uint8)


def stroke_width(mask: np.ndarray) -> float:
    """Mean stroke width of a binary mask: 2 * area / perimeter (exact for a long thin stroke)."""
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, closed=True) for c in contours)
    return 2.0 * float(binary.sum()) / perimeter if perimeter else 0.0


def normalize_stroke(mask: np.ndarray, target: float) -> np.ndarray:
    """Dilate or erode a binary mask so its stroke width gets close to `target` pixels.

    Erosion is capped so the stroke keeps at least half the target width: thinning too much
    breaks the character apart.
    """
    width = stroke_width(mask)
    if width == 0:
        return mask
    radius = round((target - width) / 2)
    if radius < 0:
        radius = -min(-radius, max(0, round((width - target / 2) / 2)))
    if radius == 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(radius) + 1,) * 2)
    op = cv2.dilate if radius > 0 else cv2.erode
    return op(mask, kernel)


def crop_to_ink(mask: np.ndarray) -> np.ndarray:
    """Crop a binary mask to the bounding box of its ink. Empty mask returns as is."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return mask
    return mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def to_emnist(mask: np.ndarray, stroke: bool = True) -> np.ndarray:
    """Turn the binary mask of one character into a model input.

    Crop to the ink, normalize stroke width for the final scale, resize keeping the aspect
    ratio so the longest side is FIT_SIZE, center the bounding box in a 28x28 black frame
    (as EMNIST does) and soften the edges. Returns float32 (28, 28, 1) in [0, 1].
    `stroke=False` skips the stroke width normalization (for ablation only).
    """
    crop = crop_to_ink(mask)
    frame = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    if not crop.any():
        return frame[..., None]

    scale = FIT_SIZE / max(crop.shape)
    pad = int(np.ceil(TARGET_STROKE / scale))  # room for dilation
    crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    if stroke:
        crop = crop_to_ink(normalize_stroke(crop, TARGET_STROKE / scale))

    scale = FIT_SIZE / max(crop.shape)
    h = max(1, round(crop.shape[0] * scale))
    w = max(1, round(crop.shape[1] * scale))
    small = cv2.resize(crop.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_AREA)

    top, left = (IMG_SIZE - h) // 2, (IMG_SIZE - w) // 2
    frame[top : top + h, left : left + w] = small
    frame = cv2.GaussianBlur(frame, (0, 0), BLUR_SIGMA)
    peak = frame.max()
    if peak > 0:
        frame /= peak
    return frame[..., None]
