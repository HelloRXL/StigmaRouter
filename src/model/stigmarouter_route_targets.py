"""Build supervised-router targets from cached small-model and SRW outputs."""

import json
import os
from collections import Counter


SMALL_LABEL_KEYS = ("small_prediction", "predicted_label", "final_label")
SRW_LABEL_KEYS = ("final_label", "predicted_label", "small_prediction")
GOLD_LABEL_KEYS = ("ground_truth", "gold_label", "label_text")
NON_STIGMATIZED = "Non-stigmatized"
ROUTE_TARGET_POLICIES = ("srw_only_correct", "safe_non_to_stigma")
SMALL_FEATURE_KEYS = (
    "max_prob",
    "margin",
    "entropy",
    "top3",
    "route_logit",
    "route_prob",
    "route_pred",
    "fused_state",
)
SRW_FEATURE_KEYS = (
    "evidence_strength",
    "counterevidence_risk",
    "mas_should_override_small",
    "mas_override_reason",
)


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    dirname = os.path.dirname(str(path))
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _first_present(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            return value
    return None


def _index_by_sample_index(rows, source_name):
    indexed = {}
    for position, row in enumerate(rows):
        sample_index = row.get("sample_index", position)
        if sample_index in indexed:
            raise ValueError(f"Duplicate sample_index {sample_index!r} in {source_name}.")
        indexed[sample_index] = row
    return indexed


def _route_bucket(small_correct, srw_correct):
    if srw_correct and small_correct:
        return "both_correct"
    if srw_correct and not small_correct:
        return "srw_only_correct"
    if small_correct and not srw_correct:
        return "small_only_correct"
    return "both_wrong"


def _is_stigma_label(label):
    return str(label or "").strip() not in {"", NON_STIGMATIZED}


def _compute_route_target(row, route_target_policy):
    if route_target_policy not in ROUTE_TARGET_POLICIES:
        raise ValueError(
            f"Unsupported route_target_policy {route_target_policy!r}; "
            f"expected one of {', '.join(ROUTE_TARGET_POLICIES)}."
        )

    if row.get("route_bucket") != "srw_only_correct":
        return 0
    if route_target_policy == "srw_only_correct":
        return 1
    return int(
        row.get("small_prediction") == NON_STIGMATIZED
        and _is_stigma_label(row.get("srw_prediction"))
    )


def apply_route_target_policy(rows, route_target_policy="srw_only_correct"):
    relabeled_rows = []
    for row in rows:
        relabeled = dict(row)
        if "route_target" in row and "original_route_target" not in relabeled:
            relabeled["original_route_target"] = int(row.get("route_target", 0))
        route_target = _compute_route_target(relabeled, route_target_policy)
        relabeled["route_target"] = route_target
        relabeled["route_label"] = float(route_target)
        relabeled["route_target_policy"] = route_target_policy
        relabeled_rows.append(relabeled)
    return relabeled_rows


def _copy_srw_features(route_row, srw_row):
    if srw_row.get("mas_confidence") is not None:
        route_row["mas_confidence"] = srw_row["mas_confidence"]
    elif srw_row.get("confidence") is not None:
        route_row["mas_confidence"] = srw_row["confidence"]
    for key in SRW_FEATURE_KEYS:
        if key in srw_row:
            route_row[key] = srw_row[key]


def build_srw_route_target_rows(
    small_rows,
    srw_rows,
    split_name=None,
    allow_srw_subset=False,
    route_target_policy="srw_only_correct",
):
    small_by_index = _index_by_sample_index(small_rows, "small predictions")
    srw_by_index = _index_by_sample_index(srw_rows, "SRW predictions")
    small_indices = set(small_by_index)
    srw_indices = set(srw_by_index)
    if small_indices != srw_indices:
        if not allow_srw_subset or not srw_indices.issubset(small_indices):
            raise ValueError("small and SRW prediction files must contain the same sample_index values.")

    route_rows = []
    for sample_index in sorted(srw_indices if allow_srw_subset else small_indices):
        small_row = small_by_index[sample_index]
        srw_row = srw_by_index[sample_index]
        small_label = _first_present(small_row, SMALL_LABEL_KEYS)
        srw_label = _first_present(srw_row, SRW_LABEL_KEYS)
        small_gold = _first_present(small_row, GOLD_LABEL_KEYS)
        srw_gold = _first_present(srw_row, GOLD_LABEL_KEYS)
        gold_label = small_gold or srw_gold
        if small_gold and srw_gold and small_gold != srw_gold:
            raise ValueError(f"Gold label mismatch at sample_index {sample_index}: {small_gold!r} vs {srw_gold!r}.")
        if gold_label is None:
            raise ValueError(f"Missing gold label at sample_index {sample_index}.")

        small_correct = small_label == gold_label
        srw_correct = srw_label == gold_label
        bucket = _route_bucket(small_correct, srw_correct)

        route_row = {
            "sample_index": sample_index,
            "record_index": sample_index,
            "split": split_name or small_row.get("split") or srw_row.get("split"),
            "participant_id": small_row.get("participant_id") or srw_row.get("participant_id"),
            "question_type": small_row.get("question_type") or srw_row.get("question_type"),
            "gold_label": gold_label,
            "small_prediction": small_label,
            "srw_prediction": srw_label,
            "small_correct": bool(small_correct),
            "srw_correct": bool(srw_correct),
            "route_bucket": bucket,
            "used_rule_ids": srw_row.get("used_rule_ids", []),
            "srw_debug_output": srw_row.get("debug_output"),
        }
        for key in SMALL_FEATURE_KEYS:
            if key in small_row:
                route_row[key] = small_row[key]
        _copy_srw_features(route_row, srw_row)
        route_target = _compute_route_target(route_row, route_target_policy)
        route_row["route_target"] = route_target
        route_row["route_label"] = float(route_target)
        route_row["route_target_policy"] = route_target_policy
        route_rows.append(route_row)
    return route_rows


def summarize_route_targets(rows):
    buckets = Counter(row.get("route_bucket") for row in rows)
    positives = sum(int(row.get("route_target", 0)) for row in rows)
    total = len(rows)
    return {
        "samples": total,
        "route_positive": positives,
        "route_positive_ratio": positives / total if total else 0.0,
        "route_buckets": dict(sorted(buckets.items())),
    }
