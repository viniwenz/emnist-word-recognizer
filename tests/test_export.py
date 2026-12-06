"""Smoke test: untrained baseline exported to ONNX must match Keras outputs."""

import numpy as np
import pytest

pytest.importorskip("tensorflow")

import keras  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402

from emnist_ocr import config  # noqa: E402
from emnist_ocr.export import export_onnx  # noqa: E402
from emnist_ocr.model import build_baseline, build_improved  # noqa: E402

STANDARD_DOMAINS = {"", "ai.onnx", "ai.onnx.ml"}


@pytest.mark.parametrize("builder", [build_baseline, build_improved])
def test_onnx_matches_keras(tmp_path, builder) -> None:
    keras.utils.set_random_seed(config.SEED)
    model = builder()
    path = export_onnx(model, tmp_path / "model.onnx")

    proto = onnx.load(str(path))
    assert {n.domain for n in proto.graph.node} <= STANDARD_DOMAINS

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    assert inp.shape[1:] == [config.IMG_SIZE, config.IMG_SIZE, 1]

    x = np.random.default_rng(config.SEED).random((8, 28, 28, 1), dtype=np.float32)
    expected = model.predict(x, verbose=0)
    actual = session.run(None, {inp.name: x})[0]

    diff = float(np.abs(expected - actual).max())
    opset = {o.domain or "ai.onnx": o.version for o in proto.opset_import}
    print(f"max |keras - onnx| = {diff:.2e}, opset = {opset}")

    assert actual.shape == (8, config.NUM_CLASSES)
    np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-5)
    assert diff < 1e-5
