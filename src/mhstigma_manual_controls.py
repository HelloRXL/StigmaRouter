"""Leakage-safe deterministic Manual controls for M3 and M4."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from model.mhstigma_label_constraints import label_family
from model.mhstigma_mas_playbook import (
    estimate_playbook_context_tokens,
    format_playbook_rules_for_prompt,
)


CONTROL_MODES = {"random-k", "prediction-matched-random"}


@dataclass(frozen=True)
class FrozenDefaultPredictions:
    path: str
    sha256: str
    predictions: Mapping[int, str]


@dataclass(frozen=True)
class ManualControlSelector:
    mode: str
    rules: tuple[Mapping[str, Any], ...]
    top_k: int
    seed: int
    split: str
    manual_sha256: str = ""
    frozen_predictions: FrozenDefaultPredictions | None = None

    def context_for(self, sample_index: int) -> dict[str, Any]:
        default_prediction = None
        if self.frozen_predictions is not None:
            default_prediction = self.frozen_predictions.predictions[int(sample_index)]
        context = build_manual_control_context(
            mode=self.mode,
            rules=self.rules,
            top_k=self.top_k,
            seed=self.seed,
            split=self.split,
            sample_index=sample_index,
            default_prediction=default_prediction,
        )
        if self.frozen_predictions is not None:
            context["selection_trace"]["default_predictions_path"] = (
                self.frozen_predictions.path
            )
            context["selection_trace"]["default_predictions_sha256"] = (
                self.frozen_predictions.sha256
            )
        if self.manual_sha256:
            context["selection_trace"]["manual_sha256"] = self.manual_sha256
        return context

    def provenance(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mode": self.mode,
            "seed": self.seed,
            "split": self.split,
            "top_k": self.top_k,
        }
        if self.manual_sha256:
            payload["manual_sha256"] = self.manual_sha256
        if self.frozen_predictions is not None:
            payload["default_predictions_path"] = self.frozen_predictions.path
            payload["default_predictions_sha256"] = self.frozen_predictions.sha256
        return payload


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def stable_sample_seed(*, seed: int, split: str, sample_index: int, mode: str) -> int:
    payload = f"{int(seed)}\0{split}\0{int(sample_index)}\0{mode}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _active_rules(rules: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    active = []
    for rule in rules:
        normalized = dict(rule)
        if str(normalized.get("status", "active")).strip().lower() != "active":
            continue
        if not normalized.get("id") or not normalized.get("rule"):
            continue
        active.append(normalized)
    return sorted(active, key=lambda rule: str(rule["id"]))


def _sample_rules(
    rules: Sequence[dict[str, Any]],
    count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    return rng.sample(list(rules), min(count, len(rules)))


def _rule_matches_prediction(rule: Mapping[str, Any], prediction: str) -> bool:
    prediction_family = label_family(prediction)
    rule_families = {
        label_family(value)
        for value in rule.get("labels", [])
        if str(value or "").strip()
    }
    return prediction_family in rule_families


def build_manual_control_context(
    *,
    mode: str,
    rules: Iterable[Mapping[str, Any]],
    top_k: int,
    seed: int,
    split: str,
    sample_index: int,
    default_prediction: str | None = None,
) -> dict[str, Any]:
    if mode not in CONTROL_MODES:
        raise ValueError(f"Unsupported Manual control mode: {mode!r}")
    if top_k <= 0:
        raise ValueError("Manual control top_k must be positive.")
    if mode == "random-k" and default_prediction is not None:
        raise ValueError("random-k must not receive a default prediction.")
    if mode == "prediction-matched-random" and not default_prediction:
        raise ValueError("prediction-matched-random requires a default prediction.")

    active = _active_rules(rules)
    if not active:
        raise ValueError("Frozen Manual has no active rules.")
    rng = random.Random(
        stable_sample_seed(
            seed=seed,
            split=split,
            sample_index=sample_index,
            mode=mode,
        )
    )

    matched_selected: list[dict[str, Any]] = []
    if mode == "random-k":
        selected = _sample_rules(active, top_k, rng)
    else:
        matching = [
            rule for rule in active if _rule_matches_prediction(rule, default_prediction or "")
        ]
        nonmatching = [rule for rule in active if rule not in matching]
        matched_selected = _sample_rules(matching, top_k, rng)
        fallback = _sample_rules(nonmatching, top_k - len(matched_selected), rng)
        selected = matched_selected + fallback

    selected = sorted(selected, key=lambda rule: str(rule["id"]))
    selected_ids = [str(rule["id"]) for rule in selected]
    text = format_playbook_rules_for_prompt(selected)
    trace: dict[str, Any] = {
        "mode": mode,
        "seed": int(seed),
        "split": str(split),
        "sample_index": int(sample_index),
        "top_k": int(top_k),
        "selected_rule_ids": selected_ids,
        "matched_rule_count": len(matched_selected),
        "fallback_rule_count": len(selected) - len(matched_selected),
    }
    if mode == "prediction-matched-random":
        trace["default_prediction"] = str(default_prediction)

    return {
        "rules": selected,
        "text": text,
        "ids": selected_ids,
        "token_estimate": estimate_playbook_context_tokens(text),
        "selection_trace": trace,
    }


def load_frozen_default_predictions(
    path: str | Path,
    *,
    expected_split: str,
    expected_indices: Sequence[int],
    valid_labels: Sequence[str],
) -> FrozenDefaultPredictions:
    prediction_path = Path(path)
    valid = set(valid_labels)
    predictions: dict[int, str] = {}

    with prediction_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Prediction row {line_number} is not an object.")
            split = str(row.get("split") or "")
            if split != expected_split:
                raise ValueError(
                    f"Prediction row {line_number} has split {split!r}; "
                    f"expected split {expected_split!r}."
                )
            try:
                sample_index = int(row["sample_index"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Prediction row {line_number} has invalid sample_index."
                ) from exc
            if sample_index in predictions:
                raise ValueError(f"Prediction artifact has duplicate sample_index {sample_index}.")
            prediction = str(row.get("small_prediction") or "")
            if prediction not in valid:
                raise ValueError(
                    f"Prediction row {line_number} has invalid label {prediction!r}."
                )
            predictions[sample_index] = prediction

    expected = [int(index) for index in expected_indices]
    expected_set = set(expected)
    missing = [index for index in expected if index not in predictions]
    unexpected = sorted(set(predictions) - expected_set)
    if missing:
        raise ValueError(f"Prediction artifact is missing sample indices: {missing[:20]}")
    if unexpected:
        raise ValueError(f"Prediction artifact has unexpected sample indices: {unexpected[:20]}")

    ordered = {index: predictions[index] for index in expected}
    return FrozenDefaultPredictions(
        path=str(prediction_path),
        sha256=sha256_file(prediction_path),
        predictions=MappingProxyType(ordered),
    )
