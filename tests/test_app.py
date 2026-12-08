"""The Gradio callback, called directly with a Sketchpad-like value."""

import importlib.util
import subprocess
import sys

import cv2
import numpy as np
import pytest

from emnist_ocr import config

pytest.importorskip("gradio")
APP_PATH = config.ROOT_DIR / "app" / "app.py"


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location("app", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def editor_with(draw) -> dict:
    gray = np.full((400, 1200), 255, dtype=np.uint8)
    draw(gray)
    rgba = np.dstack([gray, gray, gray, np.full_like(gray, 255)])
    return {"background": None, "layers": [], "composite": rgba}


def test_app_does_not_import_tensorflow() -> None:
    code = (
        "import runpy, sys; runpy.run_path(sys.argv[1]); "
        "bad = {m for m in sys.modules if m.split('.')[0] in {'tensorflow', 'keras'}}; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code, str(APP_PATH)], check=True)


def test_empty_inputs(app) -> None:
    assert app.recognize_canvas(None) == ("", None, [], [])
    assert app.recognize_canvas(editor_with(lambda g: None))[0] == "(nenhuma letra encontrada)"


def test_two_letters(app) -> None:
    def draw(g):
        cv2.circle(g, (300, 200), 100, 0, 20)
        cv2.line(g, (700, 80), (700, 320), 0, 20)

    word, boxes, gallery, table = app.recognize_canvas(editor_with(draw))
    assert len(word) == 2 and word.isalpha() and word.islower()
    assert boxes.shape == (400, 1200, 3)
    assert len(gallery) == 2
    assert gallery[0][0].shape == (app.CROP_PREVIEW, app.CROP_PREVIEW)
    assert [row[0] for row in table] == ["1", "2"]
    assert all(len(row) == 4 for row in table)
