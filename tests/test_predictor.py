import subprocess
import sys

import numpy as np
import pytest

from emnist_ocr import config, predictor


def test_inference_modules_do_not_import_tensorflow() -> None:
    code = (
        "import sys; import emnist_ocr.predictor, emnist_ocr.synth; "
        "bad = {m for m in sys.modules if m.split('.')[0] in {'tensorflow', 'keras'}}; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_restrict_to_letters_resolves_lookalike_digits() -> None:
    classes = list(config.CLASSES)
    probs = np.zeros((1, len(classes)), dtype=np.float32)
    probs[0, classes.index("0")] = 0.7
    probs[0, classes.index("O")] = 0.2
    probs[0, classes.index("Q")] = 0.1
    out = predictor.restrict_to_letters(probs, classes)
    assert out[0, classes.index("0")] == 0
    assert out.sum() == pytest.approx(1.0)
    assert predictor.top_k(out[0], classes, k=2) == [
        ("O", pytest.approx(2 / 3)),
        ("Q", pytest.approx(1 / 3)),
    ]


def test_to_word_is_lowercase() -> None:
    assert predictor.to_word(["O", "L", "d"]) == "old"


@pytest.fixture(scope="module")
def model():
    if not config.ONNX_MODEL_PATH.exists():
        pytest.skip("models/model.onnx missing: run `make export`")
    return predictor.load_model()


def test_classes_json_matches_config(model) -> None:
    _, classes = model
    assert classes == list(config.CLASSES)


def test_recognize_blank_canvas(model) -> None:
    session, classes = model
    canvas = np.full((800, 800, 4), 255, dtype=np.uint8)
    result = predictor.recognize(canvas, session, classes)
    assert result.word == ""
    assert result.letters == []


def test_recognize_returns_one_letter_per_box(model) -> None:
    import cv2

    session, classes = model
    gray = np.full((800, 800), 255, dtype=np.uint8)
    cv2.circle(gray, (200, 400), 100, 0, 25)
    cv2.line(gray, (500, 250), (500, 550), 0, 25)
    canvas = np.dstack([gray, gray, gray, np.full_like(gray, 255)])
    result = predictor.recognize(canvas, session, classes, k=3)
    assert len(result.letters) == 2
    assert result.word.isalpha() and result.word == result.word.lower()
    for letter in result.letters:
        assert letter.image.shape == (28, 28, 1)
        assert len(letter.top) == 3
        assert all(c.isalpha() for c, _ in letter.top)
    assert result.word[0] == "o"
