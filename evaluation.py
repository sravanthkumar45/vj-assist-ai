from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

REPORTS_DIR = Path("reports")


def evaluate_predictions(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Sequence[str] | None = None,
    probabilities: np.ndarray | list[list[float]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    y_true_list = [str(x) for x in y_true]
    y_pred_list = [str(x) for x in y_pred]

    if labels is None:
        ordered_labels = sorted(set(y_true_list) | set(y_pred_list))
    else:
        ordered_labels = [str(x) for x in labels]

    acc = float(accuracy_score(y_true_list, y_pred_list))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_list,
        y_pred_list,
        labels=ordered_labels,
        average="macro",
        zero_division=0,
    )

    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true_list,
        y_pred_list,
        labels=ordered_labels,
        average=None,
        zero_division=0,
    )

    per_class: dict[str, dict[str, Any]] = {}
    for idx, label in enumerate(ordered_labels):
        per_class[label] = {
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1_score": round(float(per_f1[idx]), 4),
            "support": int(per_support[idx]),
        }

    cm = confusion_matrix(y_true_list, y_pred_list, labels=ordered_labels)

    class_distribution: dict[str, int] = {}
    for label in ordered_labels:
        class_distribution[label] = int(sum(1 for val in y_true_list if val == label))

    avg_max_confidence: float | None = None
    if probabilities is not None:
        probs_arr = np.asarray(probabilities, dtype=float)
        if probs_arr.ndim == 2 and probs_arr.shape[0] > 0:
            avg_max_confidence = round(float(np.max(probs_arr, axis=1).mean()), 4)

    overall = {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "sample_count": len(y_true_list),
        "avg_max_confidence": avg_max_confidence,
    }

    confusion_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "labels": ordered_labels,
        "matrix": cm.tolist(),
    }

    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata or {},
        "class_distribution": class_distribution,
        "overall": overall,
        "per_class": per_class,
        "confusion_matrix": confusion_payload,
    }

    return {
        "overall": overall,
        "per_class": per_class,
        "class_distribution": class_distribution,
        "confusion_matrix": confusion_payload,
        "metrics_report": metrics_payload,
    }


def save_evaluation_artifacts(
    eval_result: dict[str, Any],
    reports_dir: Path = REPORTS_DIR,
) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / "metrics_latest.json"
    cm_path = reports_dir / "confusion_matrix.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(eval_result["metrics_report"], f, indent=2)

    with open(cm_path, "w", encoding="utf-8") as f:
        json.dump(eval_result["confusion_matrix"], f, indent=2)

    return metrics_path, cm_path