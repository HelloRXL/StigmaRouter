#!/usr/bin/env python
"""Offline MHStigma route policy sweep from cached small/MAS predictions."""

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mhstigma_metrics import (
    classification_metrics as canonical_classification_metrics,
)


NON_STIGMA_LABEL = "Non-stigmatized"
EVIDENCE_ORDER = {"": 0, "weak": 1, "medium": 2, "strong": 3}


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _first(row, *keys):
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            return value
    return None


def _sample_index(row, fallback):
    return int(row.get("sample_index", fallback))


def _index_by_sample_index(rows):
    return {_sample_index(row, position): row for position, row in enumerate(rows)}


def _small_confidence(row):
    support = row.get("small_support") if isinstance(row.get("small_support"), dict) else {}
    value = _first(row, "max_prob", "small_confidence") or support.get("max_prob")
    return float(value) if value is not None else None


def _mas_confidence(row):
    value = _first(row, "mas_confidence", "confidence")
    if value is None and isinstance(row.get("mas_result"), dict):
        value = row["mas_result"].get("confidence")
    return float(value) if value is not None else None


def _evidence_strength(row):
    value = _first(row, "evidence_strength")
    if value is None and isinstance(row.get("mas_result"), dict):
        value = row["mas_result"].get("evidence_strength")
    return str(value or "").strip().lower()


def _mas_label(row):
    value = _first(row, "srw_prediction", "mas_prediction", "mas_label")
    if value is None and isinstance(row.get("mas_result"), dict):
        value = row["mas_result"].get("final_label")
    return value or _first(row, "final_label", "predicted_label", "final_pred")


def _small_label(*rows):
    for row in rows:
        support = row.get("small_support") if isinstance(row.get("small_support"), dict) else {}
        value = _first(row, "small_prediction", "small_pred", "small_label") or support.get("label")
        if value:
            return value
    return None


def _gold_label(*rows):
    for row in rows:
        value = _first(row, "gold_label", "ground_truth", "label_text")
        if value:
            return value
    return None


def join_prediction_rows(small_prediction_rows, route_rows):
    small_by_index = _index_by_sample_index(small_prediction_rows)
    joined = []
    for position, route_row in enumerate(route_rows):
        sample_index = _sample_index(route_row, position)
        small_row = small_by_index.get(sample_index)
        if small_row is None:
            continue
        route_prob = _first(small_row, "route_prob")
        if route_prob is None:
            route_prob = _first(route_row, "route_prob")
        if route_prob is None:
            continue
        gold = _gold_label(route_row, small_row)
        small = _small_label(route_row, small_row)
        mas = _mas_label(route_row)
        if not gold or not small or not mas:
            continue
        small_confidence = _small_confidence(small_row)
        joined.append(
            {
                "sample_index": sample_index,
                "participant_id": _first(route_row, "participant_id") or _first(small_row, "participant_id") or "",
                "question_type": _first(route_row, "question_type") or _first(small_row, "question_type") or "",
                "route_prob": float(route_prob),
                "small_confidence": small_confidence,
                "gold_label": gold,
                "small_prediction": small,
                "mas_prediction": mas,
                "small_correct": small == gold,
                "mas_correct": mas == gold,
                "mas_confidence": _mas_confidence(route_row),
                "evidence_strength": _evidence_strength(route_row),
            }
        )
    return joined


def classification_metrics(y_true, y_pred):
    return canonical_classification_metrics(y_true, y_pred)


def _passes_candidate_gate(row, candidate_max_prob):
    if candidate_max_prob is None:
        return True
    confidence = row.get("small_confidence")
    return (
        row["small_prediction"] == NON_STIGMA_LABEL
        and confidence is not None
        and float(confidence) < float(candidate_max_prob)
    )


def _passes_mas_quality_gate(row, mas_confidence_min, evidence_strength_min):
    mas_confidence = row.get("mas_confidence")
    if mas_confidence is not None and float(mas_confidence) < float(mas_confidence_min):
        return False
    required_strength = EVIDENCE_ORDER.get(str(evidence_strength_min or "weak").strip().lower(), 1)
    if not row.get("evidence_strength"):
        return True
    actual_strength = EVIDENCE_ORDER.get(str(row.get("evidence_strength") or "").strip().lower(), 0)
    return actual_strength >= required_strength


def evaluate_policy(
    rows,
    route_threshold,
    candidate_max_prob=None,
    mas_confidence_min=0.0,
    evidence_strength_min="weak",
):
    y_true = []
    y_pred = []
    routed = recover = harm = candidate_blocked = quality_blocked = 0
    for row in rows:
        wants_route = float(row["route_prob"]) >= float(route_threshold)
        candidate_ok = _passes_candidate_gate(row, candidate_max_prob)
        quality_ok = _passes_mas_quality_gate(row, mas_confidence_min, evidence_strength_min)
        use_mas = wants_route and candidate_ok and quality_ok
        candidate_blocked += int(wants_route and not candidate_ok)
        quality_blocked += int(wants_route and candidate_ok and not quality_ok)
        routed += int(use_mas)
        recover += int(use_mas and not row["small_correct"] and row["mas_correct"])
        harm += int(use_mas and row["small_correct"] and not row["mas_correct"])
        y_true.append(row["gold_label"])
        y_pred.append(row["mas_prediction"] if use_mas else row["small_prediction"])

    metrics = classification_metrics(y_true, y_pred)
    metrics.update(
        {
            "route_threshold": float(route_threshold),
            "candidate_max_prob": candidate_max_prob,
            "mas_confidence_min": float(mas_confidence_min),
            "evidence_strength_min": evidence_strength_min,
            "samples": len(rows),
            "routed": routed,
            "routed_ratio": routed / len(rows) if rows else 0.0,
            "recover": recover,
            "harm": harm,
            "net_gain": recover - harm,
            "candidate_blocked": candidate_blocked,
            "quality_blocked": quality_blocked,
        }
    )
    return metrics


def route_threshold_candidates(rows):
    values = {0.5}
    values.update(round(float(row["route_prob"]), 6) for row in rows)
    if rows:
        values.add(round(min(1.0, max(float(row["route_prob"]) for row in rows) + 0.1), 6))
    return sorted(values)


def _candidate_sort_value(value):
    return -10.0 if value is None else -float(value)


def selection_key(metrics):
    return (
        metrics["macro_f1"],
        metrics["accuracy"],
        metrics["net_gain"],
        -metrics["harm"],
        -metrics["routed"],
        float(metrics["route_threshold"]),
        _candidate_sort_value(metrics.get("candidate_max_prob")),
        -float(metrics["mas_confidence_min"]),
        -EVIDENCE_ORDER.get(str(metrics["evidence_strength_min"]).lower(), 0),
    )


def _prefixed_metrics(prefix, metrics):
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def sweep_policies(
    val_rows,
    route_thresholds=None,
    candidate_max_probs=None,
    mas_confidence_mins=None,
    evidence_strength_mins=None,
):
    route_thresholds = route_thresholds or route_threshold_candidates(val_rows)
    candidate_max_probs = candidate_max_probs if candidate_max_probs is not None else [0.9, 0.95, 1.0]
    mas_confidence_mins = mas_confidence_mins if mas_confidence_mins is not None else [0.0, 0.85, 0.9, 0.95]
    evidence_strength_mins = evidence_strength_mins if evidence_strength_mins is not None else ["weak", "medium", "strong"]

    rows = []
    for route_threshold in route_thresholds:
        for candidate_max_prob in candidate_max_probs:
            for mas_confidence_min in mas_confidence_mins:
                for evidence_strength_min in evidence_strength_mins:
                    rows.append(
                        evaluate_policy(
                            val_rows,
                            route_threshold=route_threshold,
                            candidate_max_prob=candidate_max_prob,
                            mas_confidence_min=mas_confidence_min,
                            evidence_strength_min=evidence_strength_min,
                        )
                    )
    rows.sort(key=selection_key, reverse=True)
    return rows


def baseline_metrics(rows):
    small = classification_metrics(
        [row["gold_label"] for row in rows],
        [row["small_prediction"] for row in rows],
    )
    mas = classification_metrics(
        [row["gold_label"] for row in rows],
        [row["mas_prediction"] for row in rows],
    )
    oracle = classification_metrics(
        [row["gold_label"] for row in rows],
        [
            row["small_prediction"] if row["small_correct"] else row["mas_prediction"]
            for row in rows
        ],
    )
    return {"small_only": small, "mas_only": mas, "oracle_small_or_mas": oracle}


def run_sweep(
    small_predictions_val,
    route_rows_val,
    output_dir,
    small_predictions_test=None,
    route_rows_test=None,
    route_thresholds=None,
    candidate_max_probs=None,
    mas_confidence_mins=None,
    evidence_strength_mins=None,
):
    output_dir = Path(output_dir)
    val_rows = join_prediction_rows(read_jsonl(small_predictions_val), read_jsonl(route_rows_val))
    sweep_rows = sweep_policies(
        val_rows,
        route_thresholds=route_thresholds,
        candidate_max_probs=candidate_max_probs,
        mas_confidence_mins=mas_confidence_mins,
        evidence_strength_mins=evidence_strength_mins,
    )
    if not sweep_rows:
        raise ValueError("No evaluable validation rows were found.")

    best_val = sweep_rows[0]
    summary = {
        "scanned_parameters": {
            "route_thresholds": route_thresholds if route_thresholds is not None else "auto_unique_route_probs_plus_0.5",
            "candidate_max_probs": candidate_max_probs if candidate_max_probs is not None else [0.9, 0.95, 1.0],
            "mas_confidence_mins": mas_confidence_mins if mas_confidence_mins is not None else [0.0, 0.85, 0.9, 0.95],
            "evidence_strength_mins": evidence_strength_mins if evidence_strength_mins is not None else ["weak", "medium", "strong"],
        },
        "selection_rule": "max val macro_f1, then accuracy, net_gain, low harm, fewer routes",
        "validation_rows": len(val_rows),
        "validation_baselines": baseline_metrics(val_rows),
        "best_selection": _prefixed_metrics("val", best_val),
    }
    summary["best_selection"].update(
        {
            "route_threshold": best_val["route_threshold"],
            "candidate_max_prob": best_val["candidate_max_prob"],
            "mas_confidence_min": best_val["mas_confidence_min"],
            "evidence_strength_min": best_val["evidence_strength_min"],
        }
    )

    if small_predictions_test and route_rows_test:
        test_rows = join_prediction_rows(read_jsonl(small_predictions_test), read_jsonl(route_rows_test))
        test_metrics = evaluate_policy(
            test_rows,
            route_threshold=best_val["route_threshold"],
            candidate_max_prob=best_val["candidate_max_prob"],
            mas_confidence_min=best_val["mas_confidence_min"],
            evidence_strength_min=best_val["evidence_strength_min"],
        )
        summary["test_rows"] = len(test_rows)
        summary["test_baselines"] = baseline_metrics(test_rows)
        summary["test_metrics"] = test_metrics

    csv_rows = []
    for row in sweep_rows:
        output_row = dict(row)
        output_row["candidate_max_prob"] = "none" if row["candidate_max_prob"] is None else row["candidate_max_prob"]
        csv_rows.append(output_row)
    write_csv(
        output_dir / "offline_route_policy_sweep.csv",
        csv_rows,
        [
            "route_threshold",
            "candidate_max_prob",
            "mas_confidence_min",
            "evidence_strength_min",
            "samples",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "routed",
            "routed_ratio",
            "recover",
            "harm",
            "net_gain",
            "candidate_blocked",
            "quality_blocked",
        ],
    )
    write_json(output_dir / "offline_route_policy_sweep_summary.json", summary)
    return summary


def _parse_float_grid(text, *, allow_none=False):
    values = []
    for item in str(text or "").split(","):
        item = item.strip()
        if not item:
            continue
        if allow_none and item.lower() in {"none", "null", "off"}:
            values.append(None)
        else:
            values.append(float(item))
    return values


def _parse_str_grid(text):
    return [item.strip().lower() for item in str(text or "").split(",") if item.strip()]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--small-predictions-val", required=True)
    parser.add_argument("--route-rows-val", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--small-predictions-test", default="")
    parser.add_argument("--route-rows-test", default="")
    parser.add_argument("--route-thresholds", default="auto", help="'auto' or comma-separated floats.")
    parser.add_argument("--candidate-max-probs", default="0.9,0.95,1.0")
    parser.add_argument("--mas-confidence-mins", default="0.0,0.85,0.9,0.95")
    parser.add_argument("--evidence-strength-mins", default="weak,medium,strong")
    return parser.parse_args()


def main():
    args = parse_args()
    route_thresholds = None if args.route_thresholds.strip().lower() == "auto" else _parse_float_grid(args.route_thresholds)
    summary = run_sweep(
        small_predictions_val=args.small_predictions_val,
        route_rows_val=args.route_rows_val,
        output_dir=args.output_dir,
        small_predictions_test=args.small_predictions_test or None,
        route_rows_test=args.route_rows_test or None,
        route_thresholds=route_thresholds,
        candidate_max_probs=_parse_float_grid(args.candidate_max_probs, allow_none=True),
        mas_confidence_mins=_parse_float_grid(args.mas_confidence_mins),
        evidence_strength_mins=_parse_str_grid(args.evidence_strength_mins),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
