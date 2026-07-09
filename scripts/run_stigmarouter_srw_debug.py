#!/usr/bin/env python
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import requests
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mhstigma_costs import (
    AgentCallResult,
    CallCostRecord,
    CostTracker,
    InstrumentedAgentClient,
    build_exact_token_counter,
)
from mhstigma_manual_controls import (
    ManualControlSelector,
    load_frozen_default_predictions,
    sha256_text,
)
from data.mhstigma import LABEL_TO_ID, load_paper_split
from model.stigmarouter_srw_flow import (
    build_srw_chat_payload,
    infer_next_playbook_id,
    run_stigmarouter_srw_flow,
)
from model.mhstigma_mas_executor import build_forward_mas_record
from model.mhstigma_mas_playbook import (
    build_structured_playbook_rules,
    initialize_empty_mas_playbook,
    read_playbook_rules_jsonl,
)
from model.mhstigma_mas_playbook_maintenance import format_rules_as_playbook_text


DEFAULT_REPO_DIR = "~/mhstigma-llm/Mental-Health-Stigma-Interview-Corpus-main"
DEFAULT_OUTPUT_DIR = "out/stigmarouter_srw_debug"
AGENT_MAX_TOKENS = {
    "EvidenceExtractor": 320,
    "StanceResolver": 320,
    "LabelSpecialist": 768,
    "CounterevidenceCritic": 768,
    "FinalEvaluator": 768,
    "ExperienceReflector": 1024,
    "PlaybookCurator": 1024,
    "PlaybookMerger": 512,
}


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run one MHStigma sample through the standalone SRW flow."
    )
    parser.add_argument("--repo-dir", default=DEFAULT_REPO_DIR)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Run this many consecutive samples starting at --sample-index.",
    )
    parser.add_argument(
        "--sample-indices",
        default="",
        help="Comma-separated sample indices or ranges, e.g. 0,2,5-7. Overrides --num-samples.",
    )
    parser.add_argument("--input-mode", default="conversations")
    parser.add_argument("--codebook-mode", choices=["official", "compact"], default="official")
    parser.add_argument("--stance-resolver-mode", choices=["always", "conditional"], default="always")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-fraction", type=float, default=1.0)
    parser.add_argument("--playbook-path", default="")
    parser.add_argument(
        "--use-latest-playbook",
        action="store_true",
        help="Load the newest run playbook. Default is an empty initialized playbook.",
    )
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="1")
    parser.add_argument("--model", default="mhstigma-vllm")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument(
        "--playbook-top-k",
        type=int,
        default=8,
        help="Maximum retrieved playbook rules sent to each SRW decision prompt.",
    )
    parser.add_argument(
        "--playbook-retrieval-mode",
        choices=["rule_score", "similarity", "minilm_embedding"],
        default="minilm_embedding",
        help="How retrieved playbook rules are ranked before prompting.",
    )
    parser.add_argument(
        "--playbook-embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model used by minilm_embedding retrieval.",
    )
    parser.add_argument(
        "--playbook-selection-mode",
        choices=["retrieved", "random-k", "prediction-matched-random"],
        default="retrieved",
        help="Manual selection strategy. Control modes are evaluation-only.",
    )
    parser.add_argument("--playbook-selection-seed", type=int, default=42)
    parser.add_argument(
        "--default-predictions",
        default="",
        help="Frozen default-classifier JSONL required by prediction-matched-random.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--retry-attempts", type=int, default=1)
    parser.add_argument("--retry-backoff", type=float, default=1.0)
    parser.add_argument("--output", default="")
    parser.add_argument(
        "--response-format",
        action="store_true",
        help="Enable guided JSON response_format for this debug run. Default is off for local vLLM stability.",
    )
    parser.add_argument(
        "--quiet-agents",
        action="store_true",
        help="Do not print full agent prompts/raw responses to terminal; they are still saved in debug JSON.",
    )
    parser.add_argument(
        "--freeze-playbook",
        action="store_true",
        help="Use the supplied playbook without gold-label reflection or curator updates.",
    )
    parser.add_argument(
        "--resume-completed",
        action="store_true",
        help="Reuse complete per-sample debug results. Requires --freeze-playbook.",
    )
    parser.add_argument(
        "--enable-playbook-merger",
        action="store_true",
        help="Ask a compact merger agent to compress candidate duplicate playbook rules.",
    )
    parser.add_argument(
        "--write-clean-playbook",
        action="store_true",
        help="Write clean_playbook.txt and playbook_quality_report.json after a batch run.",
    )
    parser.add_argument("--min-rule-helpful", type=int, default=1)
    parser.add_argument("--max-rule-harmful", type=int, default=0)
    parser.add_argument("--max-clean-field-chars", type=int, default=220)
    parser.add_argument("--max-clean-field-clauses", type=int, default=3)
    parser.add_argument(
        "--playbook-maintenance-similarity-mode",
        choices=["semantic_jaccard", "minilm_embedding"],
        default="minilm_embedding",
        help="Similarity function used when maintaining and merging playbook rules.",
    )
    parser.add_argument(
        "--playbook-maintenance-embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model used by minilm_embedding playbook maintenance.",
    )
    parser.add_argument(
        "--cost-output",
        default="",
        help="Optional directory for cost_calls.jsonl and cost_summary.json.",
    )
    parser.add_argument(
        "--tokenizer-path",
        default="",
        help="Exact deployed tokenizer path used when API usage is unavailable.",
    )
    return parser.parse_args()


def _load_split_records(args):
    train_records, val_records, test_records = load_paper_split(
        repo_dir=os.path.expanduser(args.repo_dir),
        input_mode=args.input_mode,
        seed=args.seed,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        data_fraction=args.data_fraction,
    )
    splits = {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }
    return splits[args.split]


def _resolve_sample_indices(args, split_size):
    if getattr(args, "sample_indices", ""):
        indices = []
        for part in str(args.sample_indices).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                start_text, end_text = part.split("-", 1)
                start = int(start_text.strip())
                end = int(end_text.strip())
                if end < start:
                    raise SystemExit(f"Invalid descending sample range: {part}")
                indices.extend(range(start, end + 1))
            else:
                indices.append(int(part))
    else:
        count = max(1, int(getattr(args, "num_samples", 1) or 1))
        indices = list(range(args.sample_index, args.sample_index + count))

    unique_indices = []
    for index in indices:
        if index < 0 or index >= split_size:
            raise SystemExit(
                f"sample index {index} is out of range for split {args.split} "
                f"with {split_size} records."
            )
        if index not in unique_indices:
            unique_indices.append(index)
    return unique_indices


def _progress_iterator(sample_indices, split):
    return tqdm(
        sample_indices,
        total=len(sample_indices),
        desc=f"SRW {split}",
        unit="sample",
        dynamic_ncols=True,
    )


def _latest_playbook_path():
    candidates = sorted(
        Path("out/mhstigma_runs").glob("*/mhstigma/stigma_playbook_rules_latest.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _load_playbook(args):
    if args.playbook_path:
        path = Path(os.path.expanduser(args.playbook_path))
        if not path.exists():
            raise SystemExit(
                f"Playbook path does not exist: {path}\n"
                "Use a real stigma_playbook_rules_latest.jsonl path, omit --playbook-path "
                "to start from an empty playbook, or pass --use-latest-playbook."
            )
    elif not getattr(args, "use_latest_playbook", False):
        return initialize_empty_mas_playbook(), ""
    else:
        path = _latest_playbook_path()
        if path is None:
            return initialize_empty_mas_playbook(), ""

    if path.suffix == ".jsonl":
        return format_rules_as_playbook_text(read_playbook_rules_jsonl(path)), str(path.resolve())
    return path.read_text(encoding="utf-8"), str(path.resolve())


def _runtime_args(args):
    return SimpleNamespace(
        mhstigma_large_api_base=args.api_base,
        mhstigma_large_api_key=args.api_key,
        mhstigma_large_model=args.model,
        mhstigma_mas_model=args.model,
        mhstigma_srw_model=args.model,
        mhstigma_large_temperature=args.temperature,
        mhstigma_large_max_tokens=args.max_tokens,
        mhstigma_large_timeout=args.timeout,
        mhstigma_large_retry_attempts=args.retry_attempts,
        mhstigma_large_retry_backoff=args.retry_backoff,
        mhstigma_large_request_interval=0.0,
        mhstigma_srw_response_format=args.response_format,
        mhstigma_enable_playbook_merger=args.enable_playbook_merger,
        mhstigma_mas_playbook_top_k=args.playbook_top_k,
        mhstigma_mas_playbook_retrieval_mode=args.playbook_retrieval_mode,
        mhstigma_mas_playbook_embedding_model=args.playbook_embedding_model,
        mhstigma_mas_playbook_maintenance_similarity_mode=args.playbook_maintenance_similarity_mode,
        mhstigma_mas_playbook_maintenance_embedding_model=args.playbook_maintenance_embedding_model,
        mhstigma_mas_codebook_mode=args.codebook_mode,
        mhstigma_srw_stance_resolver_mode=args.stance_resolver_mode,
    )


def _write_debug_payload(output_path, payload):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_existing_cost_records(path):
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(CallCostRecord(**json.loads(line)))
    return records


def _call_debug_agent(
    debug_payload,
    output_path,
    quiet=False,
    return_metadata=False,
):
    def call(agent_name, prompt_text, runtime_args):
        if not quiet:
            print("\n" + "=" * 100)
            print(f"{agent_name} PROMPT")
            print("=" * 100)
            print(prompt_text)
        payload = build_srw_chat_payload(runtime_args, prompt_text, runtime_args.mhstigma_srw_model)
        payload["max_tokens"] = min(
            int(payload.get("max_tokens", runtime_args.mhstigma_large_max_tokens)),
            AGENT_MAX_TOKENS.get(agent_name, runtime_args.mhstigma_large_max_tokens),
        )
        debug_payload["agents"][agent_name] = {
            "prompt": prompt_text,
            "prompt_chars": len(prompt_text),
            "request_payload": payload,
            "raw": "",
            "error": "",
        }
        _write_debug_payload(output_path, debug_payload)
        try:
            response = requests.post(
                f"{runtime_args.mhstigma_large_api_base.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {runtime_args.mhstigma_large_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=runtime_args.mhstigma_large_timeout,
            )
        except requests.RequestException as exc:
            debug_payload["agents"][agent_name]["error"] = f"{type(exc).__name__}: {exc}"
            _write_debug_payload(output_path, debug_payload)
            raise SystemExit(
                f"{agent_name} request failed: {type(exc).__name__}: {exc}\n"
                f"Partial debug payload saved to: {output_path}\n"
                "For the first SRW construction test, keep the default empty playbook. "
                "If this still times out, try --max-tokens 256 --timeout 180."
            ) from exc
        if response.status_code != 200:
            debug_payload["agents"][agent_name] = {
                "prompt": prompt_text,
                "prompt_chars": len(prompt_text),
                "request_payload": payload,
                "status_code": response.status_code,
                "raw": response.text,
                "error": f"HTTP {response.status_code}",
            }
            _write_debug_payload(output_path, debug_payload)
            response.raise_for_status()
        response_payload = response.json()
        raw = response_payload["choices"][0]["message"]["content"]
        if not quiet:
            print("\n" + "=" * 100)
            print(f"{agent_name} RAW RESPONSE")
            print("=" * 100)
            print(raw)
        debug_payload["agents"][agent_name] = {
            "prompt": prompt_text,
            "prompt_chars": len(prompt_text),
            "request_payload": payload,
            "raw": raw,
            "error": "",
            "usage": response_payload.get("usage"),
        }
        _write_debug_payload(output_path, debug_payload)
        if return_metadata:
            return AgentCallResult(
                text=raw,
                usage=response_payload.get("usage"),
                retry_count=0,
            )
        return raw

    return call


def _output_path(args, sample_index=None, multiple=False):
    sample_index = args.sample_index if sample_index is None else sample_index
    if args.output:
        path = Path(args.output)
        if multiple:
            if path.suffix:
                return path.with_name(f"{path.stem}_{args.split}_{sample_index}{path.suffix}")
            return path / f"srw_debug_{args.split}_{sample_index}.json"
        return path
    return Path(DEFAULT_OUTPUT_DIR) / f"srw_debug_{args.split}_{sample_index}.json"


def _load_completed_summary(args, record, sample_index):
    if not getattr(args, "resume_completed", False):
        return None
    output_path = _output_path(args, sample_index=sample_index, multiple=args._batch_multiple)
    if not output_path.exists():
        return None
    try:
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        saved_record = payload["record"]
        result = payload["result"]
        mas_trace = result["mas_trace"]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None

    expected = {
        "split": args.split,
        "sample_index": sample_index,
        "participant_id": record.get("participant_id"),
        "gold_label": record.get("label_text"),
        "question_type": record.get("question_type"),
    }
    if any(saved_record.get(key) != value for key, value in expected.items()):
        return None
    final_label = mas_trace.get("final_label")
    if final_label not in LABEL_TO_ID:
        return None

    return {
        "sample_index": sample_index,
        "participant_id": record.get("participant_id"),
        "question_type": record.get("question_type"),
        "gold_label": record.get("label_text"),
        "final_label": final_label,
        "correct": final_label == record.get("label_text"),
        "playbook_path": payload.get("playbook_path", ""),
        "provided_rule_count": len(mas_trace.get("playbook_bullet_ids_provided", [])),
        "used_rule_ids": mas_trace.get("playbook_bullet_ids_used", []),
        "curator_ops": result.get("curator_ops", []),
        "debug_output": str(output_path),
        "manual_selection": payload.get("manual_selection"),
    }


def _coerce_count(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _rule_helpful_harmful(rule):
    helpful = _coerce_count(rule.get("helpful"), _coerce_count(rule.get("support_count"), 0))
    if "harmful" in rule:
        harmful = _coerce_count(rule.get("harmful"), 0)
    else:
        validation = rule.get("validation_score")
        try:
            harmful = max(0, helpful - int(round(float(validation))))
        except (TypeError, ValueError):
            harmful = 0
    return helpful, harmful


def _clause_count(text):
    parts = [part.strip() for part in str(text or "").split(";") if part.strip()]
    return max(1, len(parts)) if str(text or "").strip() else 0


def _clean_rule_reasons(rule, min_helpful, max_harmful, max_field_chars, max_field_clauses):
    reasons = []
    helpful, harmful = _rule_helpful_harmful(rule)
    if str(rule.get("status", "active")).lower() == "inactive":
        reasons.append("inactive")
    if helpful < min_helpful:
        reasons.append("low_helpful")
    if harmful > max_harmful:
        reasons.append("high_harmful")
    for field in ("rule", "use_when", "avoid_when", "evidence_pattern"):
        value = str(rule.get(field) or "").strip()
        if max_field_chars and len(value) > max_field_chars:
            reasons.append(f"long_{field}")
        if field != "rule" and max_field_clauses and _clause_count(value) > max_field_clauses:
            reasons.append(f"too_many_{field}_clauses")
    return reasons


def _build_clean_playbook_artifacts(
    playbook_text,
    min_helpful=1,
    max_harmful=0,
    max_field_chars=220,
    max_field_clauses=3,
):
    rules = build_structured_playbook_rules(playbook_text)
    kept = []
    removed = {}
    for rule in rules:
        reasons = _clean_rule_reasons(
            rule,
            min_helpful=min_helpful,
            max_harmful=max_harmful,
            max_field_chars=max_field_chars,
            max_field_clauses=max_field_clauses,
        )
        rule_id = str(rule.get("id") or "").strip()
        if reasons:
            removed[rule_id] = reasons
        else:
            kept.append(rule)

    report = {
        "filters": {
            "min_rule_helpful": min_helpful,
            "max_rule_harmful": max_harmful,
            "max_clean_field_chars": max_field_chars,
            "max_clean_field_clauses": max_field_clauses,
        },
        "input_rule_count": len(rules),
        "kept_rule_count": len(kept),
        "removed_rule_count": len(removed),
        "kept_rule_ids": [rule.get("id") for rule in kept],
        "removed_rules": removed,
    }
    return format_rules_as_playbook_text(kept), report


def _write_batch_artifacts(
    summaries,
    batch_payload,
    final_playbook_text="",
    clean_playbook_text=None,
    playbook_quality_report=None,
):
    if not summaries:
        return
    output_dir = Path(summaries[0]["debug_output"]).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "batch_summary.json").write_text(
        json.dumps(batch_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for item in summaries:
            row = {
                "sample_index": item.get("sample_index"),
                "participant_id": item.get("participant_id"),
                "question_type": item.get("question_type"),
                "gold_label": item.get("gold_label"),
                "final_label": item.get("final_label"),
                "correct": item.get("correct"),
                "used_rule_ids": item.get("used_rule_ids", []),
                "curator_ops": item.get("curator_ops", []),
                "debug_output": item.get("debug_output"),
                "manual_selection": item.get("manual_selection"),
            }
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (output_dir / "final_playbook.txt").write_text(str(final_playbook_text or ""), encoding="utf-8")
    if clean_playbook_text is not None:
        (output_dir / "clean_playbook.txt").write_text(str(clean_playbook_text or ""), encoding="utf-8")
    if playbook_quality_report is not None:
        (output_dir / "playbook_quality_report.json").write_text(
            json.dumps(playbook_quality_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _flow_gold_label(args, record):
    if getattr(args, "freeze_playbook", False):
        return None
    return record.get("label_text")


def _prepare_manual_control(args, playbook_text, sample_indices):
    mode = str(getattr(args, "playbook_selection_mode", "retrieved"))
    default_predictions_path = str(getattr(args, "default_predictions", "") or "")
    if mode == "retrieved":
        if default_predictions_path:
            raise ValueError(
                "--default-predictions is valid only for prediction-matched-random."
            )
        return None
    split = str(getattr(args, "split", ""))
    if split not in {"val", "test"}:
        raise ValueError("Manual control modes are evaluation-only; train is forbidden.")
    if not bool(getattr(args, "freeze_playbook", False)):
        raise ValueError("Manual control modes require --freeze-playbook.")
    if not str(getattr(args, "playbook_path", "") or ""):
        raise ValueError("Manual control modes require --playbook-path.")
    if int(getattr(args, "playbook_top_k", 0)) != 20:
        raise ValueError("The approved M3/M4 control budget requires --playbook-top-k 20.")

    rules = build_structured_playbook_rules(playbook_text)
    frozen_predictions = None
    if mode == "prediction-matched-random":
        if not default_predictions_path:
            raise ValueError(
                "prediction-matched-random requires --default-predictions."
            )
        frozen_predictions = load_frozen_default_predictions(
            default_predictions_path,
            expected_split=split,
            expected_indices=sample_indices,
            valid_labels=tuple(LABEL_TO_ID),
        )
    elif default_predictions_path:
        raise ValueError("random-k must not receive --default-predictions.")

    return ManualControlSelector(
        mode=mode,
        rules=tuple(rules),
        top_k=20,
        seed=int(getattr(args, "playbook_selection_seed", 42)),
        split=split,
        manual_sha256=sha256_text(playbook_text),
        frozen_predictions=frozen_predictions,
    )


def _run_one(
    args,
    record,
    split_size,
    sample_index,
    playbook_text,
    playbook_path,
    next_id,
    cost_tracker=None,
    token_counter=None,
    manual_selection_trace=None,
):
    mas_record = build_forward_mas_record(record)
    runtime_args = _runtime_args(args)
    output_path = _output_path(args, sample_index=sample_index, multiple=args._batch_multiple)
    debug_payload = {
        "config": vars(args),
        "record": {
            "split": args.split,
            "split_size": split_size,
            "sample_index": sample_index,
            "sample_id": record.get("sample_id"),
            "participant_id": record.get("participant_id"),
            "gold_label": record.get("label_text"),
            "question_type": record.get("question_type"),
            "question_anchor": mas_record.get("question_anchor"),
            "qa_context": mas_record.get("qa_context", []),
            "raw_text": record.get("text", ""),
            "mas_text": mas_record.get("text", ""),
        },
        "playbook_path": playbook_path,
        "playbook_mode": "explicit_or_latest" if playbook_path else "empty_initialized",
        "manual_selection": manual_selection_trace,
        "agents": {},
    }
    _write_debug_payload(output_path, debug_payload)

    agent_client = _call_debug_agent(
        debug_payload,
        output_path,
        quiet=args.quiet_agents,
        return_metadata=cost_tracker is not None,
    )
    if cost_tracker is not None:
        agent_client = InstrumentedAgentClient(
            agent_client,
            tracker=cost_tracker,
            sample_id=record.get("sample_id") or f"{args.split}:{sample_index}",
            model_id=args.model,
            token_counter=token_counter,
        )

    result = run_stigmarouter_srw_flow(
        runtime_args,
        mas_record,
        playbook_text,
        gold_label=_flow_gold_label(args, record),
        agent_client=agent_client,
        next_id=next_id,
    )
    debug_payload["result"] = result
    _write_debug_payload(output_path, debug_payload)

    mas_trace = result["mas_trace"]
    print("\n" + "=" * 100)
    print("SRW DEBUG SUMMARY")
    print("=" * 100)
    summary = {
            "sample_index": sample_index,
            "participant_id": record.get("participant_id"),
            "question_type": record.get("question_type"),
            "gold_label": record.get("label_text"),
            "final_label": mas_trace.get("final_label"),
            "correct": mas_trace.get("final_label") == record.get("label_text"),
            "playbook_path": playbook_path,
            "provided_rule_count": len(mas_trace.get("playbook_bullet_ids_provided", [])),
            "used_rule_ids": mas_trace.get("playbook_bullet_ids_used", []),
            "curator_ops": result.get("curator_ops", []),
            "debug_output": str(output_path),
            "manual_selection": manual_selection_trace,
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary, result.get("updated_playbook_text", playbook_text), result.get("next_id", next_id)


def main():
    args = _parse_args()
    if args.resume_completed and not args.freeze_playbook:
        raise SystemExit("--resume-completed requires --freeze-playbook.")
    if args.tokenizer_path and not args.cost_output:
        raise SystemExit("--tokenizer-path requires --cost-output.")
    cost_tracker = (
        CostTracker(args.cost_output, reset=not args.resume_completed)
        if args.cost_output
        else None
    )
    if cost_tracker is not None and args.resume_completed:
        cost_tracker.records.extend(_load_existing_cost_records(cost_tracker.calls_path))
    token_counter = (
        build_exact_token_counter(os.path.expanduser(args.tokenizer_path))
        if args.tokenizer_path
        else None
    )
    records = _load_split_records(args)
    split_size = len(records)
    sample_indices = _resolve_sample_indices(args, split_size)
    args._batch_multiple = len(sample_indices) > 1
    playbook_text, playbook_path = _load_playbook(args)
    manual_control = _prepare_manual_control(args, playbook_text, sample_indices)

    summaries = []
    current_playbook_text = playbook_text
    current_next_id = infer_next_playbook_id(playbook_text)
    running_correct = 0
    progress = _progress_iterator(sample_indices, args.split)
    for sample_index in progress:
        summary = _load_completed_summary(args, records[sample_index], sample_index)
        if summary is not None:
            print(
                f"[srw] {args.split} sample {sample_index} resume=1",
                flush=True,
            )
            summaries.append(summary)
            running_correct += int(bool(summary.get("correct")))
            progress.set_postfix(
                correct=f"{running_correct}/{len(summaries)}",
                accuracy=f"{running_correct / len(summaries):.4f}",
            )
            continue
        sample_playbook_text = current_playbook_text
        manual_selection_trace = None
        if manual_control is not None:
            control_context = manual_control.context_for(sample_index)
            sample_playbook_text = control_context["text"]
            manual_selection_trace = control_context["selection_trace"]
        summary, updated_playbook_text, current_next_id = _run_one(
            args,
            records[sample_index],
            split_size,
            sample_index,
            sample_playbook_text,
            playbook_path,
            current_next_id,
            cost_tracker=cost_tracker,
            token_counter=token_counter,
            manual_selection_trace=manual_selection_trace,
        )
        if manual_control is None:
            current_playbook_text = updated_playbook_text
        summaries.append(summary)
        running_correct += int(bool(summary.get("correct")))
        progress.set_postfix(
            correct=f"{running_correct}/{len(summaries)}",
            accuracy=f"{running_correct / len(summaries):.4f}",
        )

    if len(summaries) > 1:
        correct = sum(1 for item in summaries if item.get("correct"))
        batch_payload = {
            "split": args.split,
            "sample_indices": sample_indices,
            "num_samples": len(summaries),
            "correct": correct,
            "accuracy": correct / len(summaries) if summaries else 0.0,
            "debug_outputs": [item["debug_output"] for item in summaries],
            "manual_control": (
                manual_control.provenance() if manual_control is not None else None
            ),
        }
        clean_playbook_text = None
        playbook_quality_report = None
        if args.write_clean_playbook:
            clean_playbook_text, playbook_quality_report = _build_clean_playbook_artifacts(
                current_playbook_text,
                min_helpful=args.min_rule_helpful,
                max_harmful=args.max_rule_harmful,
                max_field_chars=args.max_clean_field_chars,
                max_field_clauses=args.max_clean_field_clauses,
            )
        _write_batch_artifacts(
            summaries,
            batch_payload,
            final_playbook_text=current_playbook_text,
            clean_playbook_text=clean_playbook_text,
            playbook_quality_report=playbook_quality_report,
        )
        print("\n" + "=" * 100)
        print("SRW BATCH SUMMARY")
        print("=" * 100)
        print(json.dumps(batch_payload, ensure_ascii=False, indent=2))

    if cost_tracker is not None:
        cost_summary = cost_tracker.write_summary()
        print("\n" + "=" * 100)
        print("SRW COST SUMMARY")
        print("=" * 100)
        print(json.dumps(cost_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
