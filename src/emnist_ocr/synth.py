"""Synthetic canvas images of words built from EMNIST letters, to test the inference pipeline
end to end. numpy and cv2 only; the caller supplies the letter images.
"""

import cv2
import numpy as np

UPSCALE = 10  # 28 px EMNIST letter -> ~220 px tall, about the size of a letter on the canvas
MARGIN = 60


def class_of(char: str, classes: list[str]) -> int:
    """Class index of a character. Lowercase letters merged in EMNIST Balanced map to uppercase."""
    return classes.index(char) if char in classes else classes.index(char.upper())


def pick_letters(
    word: str,
    images: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """One random EMNIST image per character of `word`."""
    return [images[rng.choice(np.flatnonzero(labels == class_of(c, classes)))] for c in word]


def letter_ink(image: np.ndarray, scale: float) -> np.ndarray:
    """Upscale a (28, 28[, 1]) EMNIST image and return its binary ink crop (255 = ink)."""
    big = cv2.resize(np.squeeze(image), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    mask = (big > 0.5).astype(np.uint8) * 255
    ys, xs = np.nonzero(mask)
    return mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def restroke(mask: np.ndarray, radius: int) -> np.ndarray:
    """Thicken (radius > 0) or thin (radius < 0) a binary mask, to simulate other brush sizes."""
    if radius == 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(radius) + 1,) * 2)
    if radius < 0:
        return cv2.erode(mask, kernel)
    # Pad first: dilation cannot grow past the image border, and the mask is a tight crop.
    padded = cv2.copyMakeBorder(mask, *(radius,) * 4, cv2.BORDER_CONSTANT, value=0)
    return cv2.dilate(padded, kernel)


def render_word(
    letters: list[np.ndarray],
    rng: np.random.Generator,
    gap: tuple[int, int] = (30, 70),
    size_jitter: float = 0.15,
    y_jitter: int = 20,
) -> np.ndarray:
    """Place letters left to right on a white canvas, like a user writing on the app.

    Each letter gets a random size, vertical offset and gap to the previous one.
    Returns an RGBA uint8 image with black ink on an opaque white background (the format
    the Gradio Sketchpad sends).
    """
    crops = [
        letter_ink(img, UPSCALE * rng.uniform(1 - size_jitter, 1 + size_jitter)) for img in letters
    ]
    gaps = rng.integers(gap[0], gap[1], size=len(crops))
    height = max(c.shape[0] for c in crops) + 2 * (MARGIN + y_jitter)
    width = sum(c.shape[1] for c in crops) + int(gaps.sum()) + 2 * MARGIN
    ink = np.zeros((height, width), dtype=np.uint8)

    x = MARGIN
    for c, g in zip(crops, gaps, strict=True):
        y = (height - c.shape[0]) // 2 + int(rng.integers(-y_jitter, y_jitter + 1))
        ink[y : y + c.shape[0], x : x + c.shape[1]] |= c
        x += c.shape[1] + int(g)

    gray = 255 - ink
    return np.dstack([gray, gray, gray, np.full_like(gray, 255)])
