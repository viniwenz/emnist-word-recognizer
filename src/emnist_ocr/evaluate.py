"""Evaluate a trained Keras model on the EMNIST Balanced test set. Training only.

Usage: uv run python -m emnist_ocr.evaluate --model baseline

Writes to reports/:
  <name>_eval.json         accuracy, macro and per-class precision/recall/F1, top confused pairs
  <name>_confusion.npy     47x47 confusion matrix (rows = true class, columns = predicted)
  <name>_predictions.npz   y_pred and confidence (max softmax) for every test image
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from emnist_ocr.config import CLASSES, MODELS_DIR, NUM_CLASSES, REPORTS_DIR


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, classes: tuple[str, ...] = CLASSES
) -> dict:
    """Accuracy, macro precision/recall/F1 and the same metrics per class."""
    labels = np.arange(len(classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro": {
            "precision": float(precision.mean()),
            "recall": float(recall.mean()),
            "f1": float(f1.mean()),
        },
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(classes)
        },
    }


def confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Confusion matrix with rows = true class and columns = predicted class."""
    return confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))


def top_confused_pairs(
    cm: np.ndarray, n: int = 10, classes: tuple[str, ...] = CLASSES, symmetric: bool = False
) -> list[dict]:
    """The n largest off-diagonal cells of the confusion matrix.

    Directed (default): "true `a` predicted as `b`", with `rate` = count / support of `a`.
    Symmetric: errors in both directions summed (a->b plus b->a), with `rate` = count / the
    combined support of `a` and `b`. Useful to rank look-alike pairs regardless of direction.
    """
    support = cm.sum(axis=1)
    errors = cm.astype(np.int64).copy()
    np.fill_diagonal(errors, 0)
    if symmetric:
        errors = np.triu(errors + errors.T)

    order = np.argsort(errors, axis=None)[::-1][:n]
    pairs = []
    for flat in order:
        i, j = np.unravel_index(flat, errors.shape)
        count = int(errors[i, j])
        if count == 0:
            break
        denom = support[i] + support[j] if symmetric else support[i]
        pairs.append(
            {
                "true": classes[i],
                "pred": classes[j],
                "count": count,
                "rate": float(count / denom) if denom else 0.0,
            }
        )
    return pairs


def errors_within_groups(
    cm: np.ndarray, groups: list[list[str]], classes: tuple[str, ...] = CLASSES
) -> dict[str, int]:
    """Errors that stay inside each group of look-alike classes, keyed by 'a/b/c'.

    Counts every off-diagonal cell whose true and predicted classes are both in the group.
    """
    result = {}
    for group in groups:
        idx = [classes.index(c) for c in group]
        sub = cm[np.ix_(idx, idx)]
        result["/".join(group)] = int(sub.sum() - np.trace(sub))
    return result


def evaluate_model(
    name: str = "baseline",
    top_n: int = 15,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    limit: int | None = None,
) -> dict:
    """Run the saved model on the test set and write metrics, matrix and predictions."""
    import keras  # heavy import kept local so the metric helpers stay cheap to test

    from emnist_ocr import data

    x_test, y_test = data.load_split("test")
    if limit is not None:
        x_test, y_test = x_test[:limit], y_test[:limit]

    model = keras.models.load_model(models_dir / f"{name}.keras")
    probs = model.predict(x_test, batch_size=512, verbose=0)
    y_pred = probs.argmax(axis=1)

    cm = confusion(y_test, y_pred)
    report = {
        "model": name,
        "n_test": int(len(y_test)),
        **classification_metrics(y_test, y_pred),
        "top_pairs": top_confused_pairs(cm, top_n),
        "top_pairs_symmetric": top_confused_pairs(cm, top_n, symmetric=True),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{name}_eval.json").write_text(json.dumps(report, indent=2))
    np.save(reports_dir / f"{name}_confusion.npy", cm)
    np.savez_compressed(
        reports_dir / f"{name}_predictions.npz",
        y_pred=y_pred.astype(np.int16),
        confidence=probs.max(axis=1).astype(np.float32),
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model on EMNIST test.")
    parser.add_argument("--model", default="baseline")
    parser.add_argument("--top-n", type=int, default=15)
    args = parser.parse_args()

    report = evaluate_model(args.model, top_n=args.top_n)
    print(f"accuracy: {report['accuracy']:.4f}")
    print("macro:", {k: round(v, 4) for k, v in report["macro"].items()})
    print("top confused pairs (true -> pred):")
    for p in report["top_pairs"]:
        print(f"  {p['true']} -> {p['pred']}: {p['count']} ({p['rate']:.1%})")


if __name__ == "__main__":
    main()
