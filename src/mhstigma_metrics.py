"""Canonical classification metrics for classifier, CGA, and route outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


GOLD_LABEL_KEYS = ("gold_label", "ground_truth", "label_text")
PREDICTION_KEYS = (
    "prediction",
    "predicted_label",
    "final_label",
    "route_prediction",
    "small_prediction",
    "srw_prediction",
    "mas_prediction",
)


def _safe_divide(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _first_present(row: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            return value
    return None


def _cohen_kappa(confusion_matrix: Sequence[Sequence[int]]) -> float:
    total = sum(sum(row) for row in confusion_matrix)
    if total == 0:
        return 0.0
    observed = _safe_divide(
        sum(confusion_matrix[index][index] for index in range(len(confusion_matrix))),
        total,
    )
    true_totals = [sum(row) for row in confusion_matrix]
    predicted_totals = [
        sum(confusion_matrix[row_index][column_index] for row_index in range(len(confusion_matrix)))
        for column_index in range(len(confusion_matrix))
    ]
    expected = _safe_divide(
        sum(
            true_totals[index] * predicted_totals[index]
            for index in range(len(confusion_matrix))
        ),
        total * total,
    )
    return _safe_divide(observed - expected, 1.0 - expected) if expected != 1.0 else 0.0


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true and y_pred must have equal length, got {len(y_true)} and {len(y_pred)}."
        )

    label_order = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    if len(label_order) != len(set(label_order)):
        raise ValueError("Declared label order contains duplicates.")
    label_to_index = {label: index for index, label in enumerate(label_order)}

    unknown = sorted((set(y_true) | set(y_pred)) - set(label_order))
    if unknown:
        raise ValueError(f"Observed labels outside declared label order: {unknown}")

    confusion = [[0 for _ in label_order] for _ in label_order]
    for true_label, predicted_label in zip(y_true, y_pred):
        confusion[label_to_index[true_label]][label_to_index[predicted_label]] += 1

    total = len(y_true)
    per_class: dict[str, dict[str, Any]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_values: list[float] = []
    supports: list[int] = []

    for label, index in label_to_index.items():
        true_positive = confusion[index][index]
        false_positive = sum(confusion[row][index] for row in range(len(label_order))) - true_positive
        false_negative = sum(confusion[index]) - true_positive
        support = sum(confusion[index])
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        f1 = _safe_divide(2 * precision * recall, precision + recall)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_values.append(f1)
        supports.append(support)

    accuracy = _safe_divide(
        sum(confusion[index][index] for index in range(len(label_order))),
        total,
    )
    label_count = len(label_order)
    support_total = sum(supports)
    macro_precision = _safe_divide(sum(precisions), label_count)
    macro_recall = _safe_divide(sum(recalls), label_count)
    macro_f1 = _safe_divide(sum(f1_values), label_count)
    weighted_precision = _safe_divide(
        sum(value * support for value, support in zip(precisions, supports)),
        support_total,
    )
    weighted_recall = _safe_divide(
        sum(value * support for value, support in zip(recalls, supports)),
        support_total,
    )
    weighted_f1 = _safe_divide(
        sum(value * support for value, support in zip(f1_values, supports)),
        support_total,
    )

    return {
        "samples": total,
        "labels": label_order,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "cohen_kappa": _cohen_kappa(confusion),
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            payload = json.loads(text)
            if not isinstance(payload, dict):
                raise ValueError(f"JSONL row {line_number} is not an object.")
            rows.append(payload)
    return rows


def metrics_from_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    labels: Sequence[str] | None = None,
    gold_keys: Sequence[str] = GOLD_LABEL_KEYS,
    prediction_keys: Sequence[str] = PREDICTION_KEYS,
) -> dict[str, Any]:
    y_true = []
    y_pred = []
    for position, row in enumerate(rows):
        gold_label = _first_present(row, gold_keys)
        predicted_label = _first_present(row, prediction_keys)
        if gold_label is None:
            raise ValueError(f"Prediction row {position} has no gold label.")
        if predicted_label is None:
            raise ValueError(f"Prediction row {position} has no prediction.")
        y_true.append(str(gold_label))
        y_pred.append(str(predicted_label))
    return classification_metrics(y_true, y_pred, labels=labels)


def metrics_from_predictions(
    path: str | Path,
    *,
    labels: Sequence[str] | None = None,
    gold_keys: Sequence[str] = GOLD_LABEL_KEYS,
    prediction_keys: Sequence[str] = PREDICTION_KEYS,
) -> dict[str, Any]:
    return metrics_from_rows(
        read_jsonl(path),
        labels=labels,
        gold_keys=gold_keys,
        prediction_keys=prediction_keys,
    )
