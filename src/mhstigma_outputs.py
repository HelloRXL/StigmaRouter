import csv
import json
import os
import re
from datetime import datetime


STAGE_OUTPUT_FILES = {
    "phase2": {
        "predictions": "predictions_phase2.jsonl",
        "metrics": "metrics_phase2.json",
    },
    "phase3": {
        "predictions": "predictions_phase3.jsonl",
        "metrics": "metrics_phase3.json",
        "route_stats": "route_stats_phase3.json",
    },
    "phase4": {
        "predictions": "predictions_phase4.jsonl",
        "metrics": "metrics_phase4.json",
        "mas_pool": "mas_pool_phase4.jsonl",
        "mas_traces": "mas_traces_phase4.jsonl",
        "mas_audit": "mas_audit_phase4.jsonl",
    },
}

STAGE_ORDER = {
    "phase2": 0,
    "phase3": 1,
    "phase4": 2,
}

STAGE_SUMMARY_COLUMNS = [
    "phase",
    "metric_scope",
    "input_mode",
    "split_mode",
    "seed",
    "train_examples",
    "val_examples",
    "test_examples",
    "total_samples",
    "evaluated_samples",
    "resolved_samples",
    "pending_samples",
    "route_refresh_rounds",
    "train_route_positive_ratio",
    "val_route_positive_ratio",
    "small_label_cache_hits",
    "small_label_cache_misses",
    "codebook_cache_hits",
    "codebook_cache_misses",
    "judge_cache_hits",
    "judge_cache_misses",
    "light_path_total",
    "light_path_direct",
    "light_path_judge",
    "mas_pending",
    "mas_pool_size",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
    "cohen_kappa",
    "accuracy",
    "metrics_artifact",
]

STAGE_SUMMARY_MD_COLUMNS = [
    "phase",
    "metric_scope",
    "route_refresh_rounds",
    "small_label_cache_hits",
    "small_label_cache_misses",
    "codebook_cache_hits",
    "codebook_cache_misses",
    "judge_cache_hits",
    "judge_cache_misses",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
    "cohen_kappa",
    "accuracy",
    "total_samples",
    "evaluated_samples",
    "pending_samples",
    "light_path_total",
    "light_path_direct",
    "light_path_judge",
    "mas_pending",
    "mas_pool_size",
]


def get_output_dir(args, create=True):
    prepare_mhstigma_out_dir(args)
    out_dir = os.path.join(args.out_dir, "mhstigma")
    if create:
        os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _is_default_out_dir(out_dir):
    normalized = os.path.normpath(str(out_dir or "out"))
    return normalized in {".", "out"}


def _slugify(value):
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "").strip())
    return text.strip("-._")


def _short_model_name(model_name_or_path):
    text = str(model_name_or_path or "").strip()
    if not text:
        return ""

    cache_match = re.search(r"models--([^/]+)", text)
    if cache_match:
        return cache_match.group(1)

    text = text.rstrip("/")
    if "/" in text:
        text = text.split("/")[-1]
    return text


def _default_run_name(args):
    phase_alias = {
        "phase2": "p2",
        "phase3": "p3",
        "phase4": "p4",
    }
    input_alias = {
        "qa_only": "qa",
        "answer_only": "ans",
        "conversations": "conv",
    }

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    parts = [
        timestamp,
        phase_alias.get(getattr(args, "mhstigma_phase", ""), getattr(args, "mhstigma_phase", "")),
        input_alias.get(getattr(args, "mhstigma_input_mode", ""), getattr(args, "mhstigma_input_mode", "")),
        getattr(args, "mhstigma_split_mode", ""),
    ]

    if getattr(args, "mhstigma_phase", "") == "phase2":
        parts.append(_short_model_name(getattr(args, "mhstigma_small_model_name_or_path", "")))
    else:
        reviewer_model = _short_model_name(getattr(args, "mhstigma_large_model", ""))
        if reviewer_model:
            parts.append(reviewer_model)
        if getattr(args, "mhstigma_phase", "") == "phase4":
            judge_model = _short_model_name(
                getattr(args, "mhstigma_judge_model", "") or getattr(args, "mhstigma_large_model", "")
            )
            if judge_model and judge_model != reviewer_model:
                parts.append(judge_model)

    parts = [_slugify(part) for part in parts if _slugify(part)]
    return "_".join(parts)


def prepare_mhstigma_out_dir(args):
    if getattr(args, "_mhstigma_out_dir_prepared", False):
        return args.out_dir

    run_name = _slugify(getattr(args, "mhstigma_run_name", ""))
    runs_root = str(getattr(args, "mhstigma_runs_dir", "") or "").strip()

    if getattr(args, "mhstigma_exact_out_dir", False):
        if run_name:
            args.out_dir = os.path.join(args.out_dir, run_name)
    elif runs_root:
        if not run_name:
            run_name = _default_run_name(args)
        args.out_dir = os.path.join(runs_root, run_name)
    elif _is_default_out_dir(getattr(args, "out_dir", "out")):
        if not run_name:
            run_name = _default_run_name(args)
        args.out_dir = os.path.join(args.out_dir, "mhstigma_runs", run_name)
    else:
        if not run_name:
            run_name = _default_run_name(args)
        args.out_dir = os.path.join(args.out_dir, run_name)

    args.out_dir = os.path.abspath(args.out_dir)
    args.mhstigma_resolved_run_name = os.path.basename(os.path.normpath(args.out_dir))
    args._mhstigma_out_dir_prepared = True
    return args.out_dir


def get_stage_output_paths(args, stage):
    if stage not in STAGE_OUTPUT_FILES:
        raise ValueError(f"Unsupported MHStigma stage: {stage}")

    output_dir = get_output_dir(args)
    return {
        key: os.path.join(output_dir, filename)
        for key, filename in STAGE_OUTPUT_FILES[stage].items()
    }


def write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _metric_fields(metrics):
    if metrics is None:
        return {
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "weighted_precision": None,
            "weighted_recall": None,
            "weighted_f1": None,
            "cohen_kappa": None,
            "accuracy": None,
        }

    return {
        "macro_precision": metrics["macro avg"]["precision"],
        "macro_recall": metrics["macro avg"]["recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted avg"]["precision"],
        "weighted_recall": metrics["weighted avg"]["recall"],
        "weighted_f1": metrics["weighted_f1"],
        "cohen_kappa": metrics["cohen_kappa"],
        "accuracy": metrics["accuracy"],
    }


def _base_summary_row(phase, metric_scope, metadata, metrics, metrics_artifact):
    row = {
        "phase": phase,
        "metric_scope": metric_scope,
        "input_mode": metadata.get("input_mode"),
        "split_mode": metadata.get("split_mode"),
        "seed": metadata.get("seed"),
        "train_examples": metadata.get("train_examples"),
        "val_examples": metadata.get("val_examples"),
        "test_examples": metadata.get("test_examples"),
        "total_samples": None,
        "evaluated_samples": None,
        "resolved_samples": None,
        "pending_samples": None,
        "route_refresh_rounds": metadata.get("route_refresh_rounds"),
        "train_route_positive_ratio": metadata.get("train_route_positive_ratio"),
        "val_route_positive_ratio": metadata.get("val_route_positive_ratio"),
        "small_label_cache_hits": metadata.get("small_label_cache_hits"),
        "small_label_cache_misses": metadata.get("small_label_cache_misses"),
        "codebook_cache_hits": metadata.get("codebook_cache_hits"),
        "codebook_cache_misses": metadata.get("codebook_cache_misses"),
        "judge_cache_hits": metadata.get("judge_cache_hits"),
        "judge_cache_misses": metadata.get("judge_cache_misses"),
        "light_path_total": None,
        "light_path_direct": None,
        "light_path_judge": None,
        "mas_pending": None,
        "mas_pool_size": None,
        "metrics_artifact": metrics_artifact,
    }
    row.update(_metric_fields(metrics))
    return row


def build_small_stage_summary_row(phase, metrics_payload, metrics_artifact):
    metadata = metrics_payload["metadata"]
    route_stats = metrics_payload.get("route_stats") or {}
    row = _base_summary_row(
        phase=phase,
        metric_scope="full_test",
        metadata=metadata,
        metrics=metrics_payload["metrics"],
        metrics_artifact=metrics_artifact,
    )
    if route_stats:
        row["total_samples"] = route_stats.get("total_samples")
        row["evaluated_samples"] = route_stats.get("resolved_samples")
        row["resolved_samples"] = route_stats.get("resolved_samples")
        row["pending_samples"] = route_stats.get("pending_samples")
        row["light_path_total"] = route_stats.get("light_path_total")
        row["mas_pending"] = route_stats.get("mas_pending")
    else:
        row["total_samples"] = metadata.get("test_examples")
        row["evaluated_samples"] = metadata.get("test_examples")
        row["resolved_samples"] = metadata.get("test_examples")
        row["pending_samples"] = 0
    return row


def build_phase2_summary_row(metrics_payload, metrics_artifact):
    row = build_small_stage_summary_row(
        phase="phase2",
        metrics_payload=metrics_payload,
        metrics_artifact=metrics_artifact,
    )
    row["metric_scope"] = "raw_small_full_test"
    return row


def build_phase3_summary_row(metrics_payload, metrics_artifact):
    metadata = metrics_payload["metadata"]
    route_stats = metrics_payload["route_stats"]
    row = _base_summary_row(
        phase="phase3",
        metric_scope="resolved_only",
        metadata=metadata,
        metrics=metrics_payload.get("resolved_metrics"),
        metrics_artifact=metrics_artifact,
    )
    row["total_samples"] = route_stats["total_samples"]
    row["evaluated_samples"] = route_stats["resolved_samples"]
    row["resolved_samples"] = route_stats["resolved_samples"]
    row["pending_samples"] = route_stats["pending_samples"]
    row["light_path_total"] = route_stats["light_path_total"]
    row["light_path_direct"] = route_stats["light_path_direct"]
    row["light_path_judge"] = route_stats["light_path_judge"]
    row["mas_pending"] = route_stats["mas_pending"]
    return row


def build_phase4_summary_row(metrics_payload, metrics_artifact):
    metadata = metrics_payload["metadata"]
    route_stats = metrics_payload["route_stats"]
    mas_pool_stats = metrics_payload.get("mas_pool_stats") or {}
    row = _base_summary_row(
        phase="phase4",
        metric_scope="full_after_mas",
        metadata=metadata,
        metrics=metrics_payload.get("resolved_metrics"),
        metrics_artifact=metrics_artifact,
    )
    row["total_samples"] = route_stats["total_samples"]
    row["evaluated_samples"] = route_stats["resolved_samples"]
    row["resolved_samples"] = route_stats["resolved_samples"]
    row["pending_samples"] = route_stats["pending_samples"]
    row["light_path_total"] = route_stats["light_path_total"]
    row["light_path_direct"] = route_stats["light_path_direct"]
    row["light_path_judge"] = route_stats["light_path_judge"]
    row["mas_pending"] = route_stats["mas_pending"]
    row["mas_pool_size"] = mas_pool_stats.get("mas_pool_size")
    return row


def _format_markdown_value(value):
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_stage_summary(args, rows):
    rows = sorted(rows, key=lambda item: STAGE_ORDER.get(item["phase"], 999))
    output_dir = get_output_dir(args)
    csv_path = os.path.join(output_dir, "stage_summary.csv")
    md_path = os.path.join(output_dir, "stage_summary.md")

    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=STAGE_SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in STAGE_SUMMARY_COLUMNS})

    md_lines = [
        "# MHStigma Stage Summary",
        "",
        "| " + " | ".join(STAGE_SUMMARY_MD_COLUMNS) + " |",
        "| " + " | ".join(["---"] * len(STAGE_SUMMARY_MD_COLUMNS)) + " |",
    ]
    for row in rows:
        md_lines.append(
            "| "
            + " | ".join(_format_markdown_value(row.get(column)) for column in STAGE_SUMMARY_MD_COLUMNS)
            + " |"
        )

    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(md_lines) + "\n")

    return {
        "csv": csv_path,
        "md": md_path,
    }
