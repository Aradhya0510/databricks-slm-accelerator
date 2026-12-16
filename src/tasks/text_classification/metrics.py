"""Classification metrics, shared by the Trainer's eval loop and the evaluate stage."""

from __future__ import annotations

from typing import Dict

import numpy as np


def classification_metrics(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Accuracy plus macro precision, recall and F1 over every class the model predicts."""
    preds = np.argmax(logits, axis=-1)
    total = len(labels)
    correct = (preds == labels).sum()
    metrics = {"accuracy": float(correct / max(total, 1))}

    precisions, recalls, f1s = [], [], []
    for c in range(logits.shape[-1]):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        fn = ((preds != c) & (labels == c)).sum()

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    metrics["precision_macro"] = float(np.mean(precisions))
    metrics["recall_macro"] = float(np.mean(recalls))
    metrics["f1_macro"] = float(np.mean(f1s))
    return metrics
