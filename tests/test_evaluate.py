import numpy as np
import pytest

pytest.importorskip("sklearn")

from emnist_ocr.evaluate import (  # noqa: E402
    classification_metrics,
    confusion,
    errors_within_groups,
    top_confused_pairs,
)

CLASSES = ("a", "b", "c")


def test_classification_metrics_known_values() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 2, 0])

    m = classification_metrics(y_true, y_pred, CLASSES)

    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["per_class"]["a"]["recall"] == pytest.approx(3 / 4)
    assert m["per_class"]["a"]["precision"] == pytest.approx(3 / 4)  # one c predicted as a
    assert m["per_class"]["b"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["c"]["support"] == 2
    assert m["macro"]["recall"] == pytest.approx((3 / 4 + 1 + 1 / 2) / 3)


def test_confusion_rows_are_true_class() -> None:
    cm = confusion(np.array([0, 0, 1]), np.array([1, 0, 1]), num_classes=3)

    assert cm.shape == (3, 3)
    assert cm[0, 1] == 1  # true a predicted as b
    assert cm[1, 0] == 0


def test_top_confused_pairs_directed_and_symmetric() -> None:
    cm = np.array(
        [
            [90, 6, 4],
            [5, 95, 0],
            [1, 0, 99],
        ]
    )

    directed = top_confused_pairs(cm, n=2, classes=CLASSES)
    assert [(p["true"], p["pred"], p["count"]) for p in directed] == [("a", "b", 6), ("b", "a", 5)]
    assert directed[0]["rate"] == pytest.approx(6 / 100)

    symmetric = top_confused_pairs(cm, n=5, classes=CLASSES, symmetric=True)
    assert [(p["true"], p["pred"], p["count"]) for p in symmetric] == [
        ("a", "b", 11),
        ("a", "c", 5),
    ]  # b<->c has no errors and is dropped
    assert symmetric[0]["rate"] == pytest.approx(11 / 200)


def test_errors_within_groups_ignores_errors_leaving_the_group() -> None:
    cm = np.array(
        [
            [90, 6, 4],
            [5, 95, 0],
            [1, 0, 99],
        ]
    )

    assert errors_within_groups(cm, [["a", "b"], ["c"]], CLASSES) == {"a/b": 11, "c": 0}
