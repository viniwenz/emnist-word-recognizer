"""The staged Space has only inference code and runs on its own."""

import importlib.util
import subprocess
import sys

import pytest

from emnist_ocr import config

spec = importlib.util.spec_from_file_location(
    "build_space", config.ROOT_DIR / "scripts" / "build_space.py"
)
build_space = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_space)


@pytest.fixture(scope="module")
def space(tmp_path_factory):
    out = tmp_path_factory.mktemp("space")
    return out, build_space.build(out)


def test_space_files(space) -> None:
    _, files = space
    assert files == [
        ".gitattributes",
        "README.md",
        "app.py",
        "emnist_ocr/__init__.py",
        "emnist_ocr/config.py",
        "emnist_ocr/predictor.py",
        "emnist_ocr/preprocess.py",
        "emnist_ocr/segment.py",
        "models/classes.json",
        "models/model.onnx",
        "requirements.txt",
    ]


def test_space_readme_frontmatter(space) -> None:
    out, _ = space
    readme = (out / "README.md").read_text()
    assert readme.startswith("---\n")
    assert "sdk: gradio\n" in readme and "app_file: app.py\n" in readme
    # default is 3.10, too old for the pinned onnxruntime
    assert 'python_version: "3.12"\n' in readme


def test_space_app_runs_from_staged_copy(space) -> None:
    """Import the staged app with the staged package first on sys.path: it must load the model,
    use the copied `emnist_ocr` (not the installed one) and never touch TensorFlow."""
    pytest.importorskip("gradio")
    out, _ = space
    code = (
        "import runpy, sys; ns = runpy.run_path('app.py'); "
        "import emnist_ocr; "
        "assert emnist_ocr.__file__.startswith(sys.argv[1]), emnist_ocr.__file__; "
        "assert ns['MODELS_DIR'].as_posix().startswith(sys.argv[1]), ns['MODELS_DIR']; "
        "bad = {m for m in sys.modules if m.split('.')[0] in {'tensorflow', 'keras'}}; "
        "assert not bad, bad"
    )
    real = str(out.resolve())
    subprocess.run([sys.executable, "-c", code, real], cwd=real, check=True)
