"""End to end: synthetic words built from EMNIST test letters must be read back.

Needs the EMNIST dataset (training extra) and models/model.onnx.
"""

import numpy as np
import pytest

pytest.importorskip("tensorflow_datasets")

from emnist_ocr import config, data, predictor, synth  # noqa: E402

WORDS = ["casa", "rede", "neural", "zebra", "kiwi", "python", "janela", "xadrez", "fuga", "jovem"]
N_WORDS = 100


@pytest.fixture(scope="module")
def test_set():
    if not (data.TFDS_DIR / "emnist").exists():
        pytest.skip("EMNIST not downloaded")
    if not config.ONNX_MODEL_PATH.exists():
        pytest.skip("models/model.onnx missing: run `make export`")
    return data.load_split("test")


def test_synthetic_words_are_recognized(test_set) -> None:
    x, y = test_set
    session, classes = predictor.load_model()
    rng = np.random.default_rng(config.SEED)
    segmented = chars_ok = chars = words_ok = 0
    for i in range(N_WORDS):
        word = WORDS[i % len(WORDS)]
        canvas = synth.render_word(synth.pick_letters(word, x, y, classes, rng), rng)
        got = predictor.recognize(canvas, session, classes).word
        words_ok += got == word
        if len(got) == len(word):
            segmented += 1
            chars_ok += sum(a == b for a, b in zip(got, word, strict=True))
            chars += len(word)
    char_acc, word_acc = chars_ok / chars, words_ok / N_WORDS
    print(f"segmented {segmented}/{N_WORDS}, chars {char_acc:.1%}, words {word_acc:.0%}")
    assert segmented / N_WORDS >= 0.95
    assert char_acc >= 0.88
    assert word_acc >= 0.55
