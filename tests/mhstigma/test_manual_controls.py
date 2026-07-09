import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mhstigma_manual_controls import (
    ManualControlSelector,
    build_manual_control_context,
    load_frozen_default_predictions,
)
from scripts.run_stigmarouter_srw_debug import _prepare_manual_control


OFFICIAL_LABELS = (
    "Non-stigmatized",
    "Stigmatized (responsibility)",
    "Stigmatized (social distance)",
    "Stigmatized (fear/dangerousness)",
    "Stigmatized (anger)",
    "Stigmatized (coercion segregation)",
    "Stigmatized (helping)",
    "Stigmatized (pity)",
)


def _rules():
    labels = (
        ["anger"],
        ["anger", "Non-stigmatized"],
        ["responsibility"],
        ["social distance"],
        ["fear/dangerousness"],
        ["coercion segregation"],
        ["helping"],
        ["pity"],
    )
    return [
        {
            "id": f"rule-{index:03d}",
            "status": "active",
            "labels": rule_labels,
            "rule": f"Rule {index}",
            "use_when": f"Use condition {index}",
            "avoid_when": f"Avoid condition {index}",
        }
        for index, rule_labels in enumerate(labels)
    ]


def _write_jsonl(path: Path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_random_k_is_deterministic_unique_and_sample_specific():
    rules = _rules()
    first = build_manual_control_context(
        mode="random-k",
        rules=rules,
        top_k=4,
        seed=42,
        split="val",
        sample_index=7,
    )
    repeated = build_manual_control_context(
        mode="random-k",
        rules=list(reversed(rules)),
        top_k=4,
        seed=42,
        split="val",
        sample_index=7,
    )
    other_samples = {
        tuple(
            build_manual_control_context(
                mode="random-k",
                rules=rules,
                top_k=4,
                seed=42,
                split="val",
                sample_index=index,
            )["ids"]
        )
        for index in range(8, 14)
    }

    assert first["ids"] == repeated["ids"]
    assert len(first["ids"]) == len(set(first["ids"])) == 4
    assert any(ids != tuple(first["ids"]) for ids in other_samples)
    assert first["selection_trace"] == {
        "mode": "random-k",
        "seed": 42,
        "split": "val",
        "sample_index": 7,
        "top_k": 4,
        "selected_rule_ids": first["ids"],
        "matched_rule_count": 0,
        "fallback_rule_count": 4,
    }


def test_prediction_matched_random_prefers_matching_rules_then_fills():
    result = build_manual_control_context(
        mode="prediction-matched-random",
        rules=_rules(),
        top_k=4,
        seed=42,
        split="val",
        sample_index=3,
        default_prediction="Stigmatized (anger)",
    )

    selected = {rule["id"] for rule in result["rules"]}
    assert {"rule-000", "rule-001"} <= selected
    assert len(selected) == 4
    assert result["selection_trace"]["default_prediction"] == "Stigmatized (anger)"
    assert result["selection_trace"]["matched_rule_count"] == 2
    assert result["selection_trace"]["fallback_rule_count"] == 2
    assert not any(
        "gold" in key or "correct" in key
        for key in result["selection_trace"]
    )


def test_random_k_does_not_accept_a_default_prediction():
    with pytest.raises(ValueError, match="must not receive"):
        build_manual_control_context(
            mode="random-k",
            rules=_rules(),
            top_k=4,
            seed=42,
            split="val",
            sample_index=0,
            default_prediction="Stigmatized (anger)",
        )


def test_selector_records_manual_hash_in_trace_and_provenance():
    manual_hash = "a" * 64
    selector = ManualControlSelector(
        mode="random-k",
        rules=tuple(_rules()),
        top_k=4,
        seed=42,
        split="test",
        manual_sha256=manual_hash,
    )

    context = selector.context_for(0)

    assert context["selection_trace"]["manual_sha256"] == manual_hash
    assert selector.provenance()["manual_sha256"] == manual_hash


def test_load_frozen_predictions_projects_away_gold_fields(tmp_path):
    path = tmp_path / "small_predictions_val.jsonl"
    _write_jsonl(
        path,
        [
            {
                "split": "val",
                "sample_index": 0,
                "small_prediction": "Non-stigmatized",
                "ground_truth": "Stigmatized (anger)",
                "small_correct": False,
                "fused_state": [1.0, 2.0],
            },
            {
                "split": "val",
                "sample_index": 1,
                "small_prediction": "Stigmatized (anger)",
                "ground_truth": "Stigmatized (anger)",
                "small_correct": True,
            },
        ],
    )

    frozen = load_frozen_default_predictions(
        path,
        expected_split="val",
        expected_indices=[0, 1],
        valid_labels=OFFICIAL_LABELS,
    )

    assert dict(frozen.predictions) == {
        0: "Non-stigmatized",
        1: "Stigmatized (anger)",
    }
    assert frozen.path == str(path)
    assert len(frozen.sha256) == 64
    assert set(vars(frozen)) == {"path", "sha256", "predictions"}


@pytest.mark.parametrize(
    ("rows", "expected_indices", "message"),
    [
        (
            [
                {"split": "val", "sample_index": 0, "small_prediction": "Non-stigmatized"},
                {"split": "val", "sample_index": 0, "small_prediction": "Non-stigmatized"},
            ],
            [0],
            "duplicate",
        ),
        (
            [{"split": "val", "sample_index": 0, "small_prediction": "Non-stigmatized"}],
            [0, 1],
            "missing",
        ),
        (
            [{"split": "test", "sample_index": 0, "small_prediction": "Non-stigmatized"}],
            [0],
            "split",
        ),
        (
            [{"split": "val", "sample_index": 0, "small_prediction": "not-a-label"}],
            [0],
            "label",
        ),
    ],
)
def test_load_frozen_predictions_rejects_invalid_artifacts(
    tmp_path,
    rows,
    expected_indices,
    message,
):
    path = tmp_path / "invalid.jsonl"
    _write_jsonl(path, rows)

    with pytest.raises(ValueError, match=message):
        load_frozen_default_predictions(
            path,
            expected_split="val",
            expected_indices=expected_indices,
            valid_labels=OFFICIAL_LABELS,
        )


def _control_args(**overrides):
    values = {
        "playbook_selection_mode": "random-k",
        "playbook_selection_seed": 42,
        "playbook_top_k": 20,
        "default_predictions": "",
        "freeze_playbook": True,
        "playbook_path": "manual.txt",
        "split": "test",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_prepare_manual_control_rejects_nonfrozen_or_training_runs():
    with pytest.raises(ValueError, match="freeze"):
        _prepare_manual_control(
            _control_args(freeze_playbook=False),
            "manual",
            [0],
        )
    with pytest.raises(ValueError, match="evaluation-only"):
        _prepare_manual_control(
            _control_args(split="train"),
            "manual",
            [0],
        )


def test_prepare_m4_requires_default_predictions():
    with pytest.raises(ValueError, match="default-predictions"):
        _prepare_manual_control(
            _control_args(playbook_selection_mode="prediction-matched-random"),
            "manual",
            [0],
        )
