import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mhstigma_metrics import (
    classification_metrics,
    metrics_from_predictions,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_classification_metrics_include_all_summary_outputs():
    metrics = classification_metrics(
        ["A", "A", "B", "B"],
        ["A", "B", "B", "B"],
        labels=["A", "B"],
    )

    assert metrics["samples"] == 4
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["macro_precision"] == pytest.approx((1.0 + 2 / 3) / 2)
    assert metrics["macro_recall"] == pytest.approx((0.5 + 1.0) / 2)
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert metrics["weighted_f1"] == pytest.approx(metrics["macro_f1"])
    assert metrics["cohen_kappa"] == pytest.approx(0.5)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["per_class"]["A"]["support"] == 2
    assert metrics["per_class"]["B"]["precision"] == pytest.approx(2 / 3)


def test_classification_metrics_keeps_absent_declared_class():
    metrics = classification_metrics(
        ["A", "A"],
        ["A", "A"],
        labels=["A", "B"],
    )

    assert metrics["labels"] == ["A", "B"]
    assert metrics["per_class"]["B"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "support": 0,
    }
    assert metrics["macro_f1"] == pytest.approx(0.5)


def test_metrics_from_predictions_accepts_classifier_cga_and_route_keys(tmp_path):
    path = tmp_path / "predictions.jsonl"
    rows = [
        {"sample_id": "1", "gold_label": "A", "predicted_label": "A"},
        {"sample_id": "2", "ground_truth": "B", "final_label": "B"},
        {"sample_id": "3", "label_text": "A", "route_prediction": "B"},
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    metrics = metrics_from_predictions(path, labels=["A", "B"])

    assert metrics["samples"] == 3
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] > 0


def test_classification_metrics_rejects_unknown_declared_label():
    with pytest.raises(ValueError, match="outside declared label order"):
        classification_metrics(["A"], ["C"], labels=["A", "B"])


def test_archival_route_sweep_uses_canonical_metric_payload():
    from scripts.sweep_mhstigma_offline_route_policy import (
        classification_metrics as sweep_metrics,
    )

    expected = classification_metrics(["A", "B"], ["A", "A"])

    assert sweep_metrics(["A", "B"], ["A", "A"]) == expected


def test_archival_route_sweep_help_runs_with_required_pythonpath():
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/sweep_mhstigma_offline_route_policy.py",
            "--help",
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
