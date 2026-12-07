"""Run the ONNX model on a canvas image and rebuild the word. Inference: numpy, cv2,
onnxruntime and stdlib only.

Usage:
  session, classes = load_model()
  result = recognize(canvas_rgba, session, classes)
  result.word  # 'hello'
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from emnist_ocr import preprocess, segment
from emnist_ocr.config import CLASSES_PATH, ONNX_MODEL_PATH


@dataclass(frozen=True)
class Letter:
    box: segment.Box
    image: np.ndarray  # (28, 28, 1) float32, the exact model input
    top: list[tuple[str, float]]  # top-k (character, probability), best first


@dataclass(frozen=True)
class Recognition:
    word: str
    letters: list[Letter]


def load_model(
    model_path: Path = ONNX_MODEL_PATH, classes_path: Path = CLASSES_PATH
) -> tuple[ort.InferenceSession, list[str]]:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    classes = json.loads(Path(classes_path).read_text())
    return session, classes


def predict_proba(session: ort.InferenceSession, images: np.ndarray) -> np.ndarray:
    """Class probabilities for a (N, 28, 28, 1) float32 batch."""
    name = session.get_inputs()[0].name
    return session.run(None, {name: images.astype(np.float32)})[0]


def restrict_to_letters(probs: np.ndarray, classes: list[str]) -> np.ndarray:
    """Zero the digit classes and renormalize, so `0`/`O`, `1`/`I`/`L`, `9`/`q` resolve to letters.

    A word is made of letters only, and the model cannot tell these pairs apart from the image
    (devlog entry 19).
    """
    letters = np.array([c.isalpha() for c in classes])
    probs = np.where(letters, probs, 0.0)
    return probs / probs.sum(axis=-1, keepdims=True).clip(min=1e-12)


def top_k(probs: np.ndarray, classes: list[str], k: int = 3) -> list[tuple[str, float]]:
    """The k most likely characters of one probability vector, best first."""
    order = np.argsort(probs)[::-1][:k]
    return [(classes[i], float(probs[i])) for i in order]


def to_word(chars: list[str]) -> str:
    """Join characters in lowercase. EMNIST Balanced merges 15 lower/upper pairs (c/C, o/O, ...),
    so the predicted case is not meaningful."""
    return "".join(chars).lower()


def recognize(
    image: np.ndarray,
    session: ort.InferenceSession,
    classes: list[str],
    letters_only: bool = True,
    k: int = 3,
) -> Recognition:
    """Segment a canvas image (dark ink on light background) and classify each character."""
    mask = preprocess.ink_mask(image)
    boxes = segment.segment(mask)
    if not boxes:
        return Recognition(word="", letters=[])

    images = np.stack([preprocess.to_emnist(segment.crop(mask, b)) for b in boxes])
    probs = predict_proba(session, images)
    if letters_only:
        probs = restrict_to_letters(probs, classes)

    letters = [
        Letter(box=b, image=img, top=top_k(p, classes, k))
        for b, img, p in zip(boxes, images, probs, strict=True)
    ]
    return Recognition(word=to_word([lt.top[0][0] for lt in letters]), letters=letters)
