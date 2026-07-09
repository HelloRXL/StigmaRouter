import json
import os
from types import SimpleNamespace

import numpy as np
import torch
from datasets import Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModel,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from data.mhstigma import ID_TO_LABEL, LABEL_TO_ID, load_paper_split, load_train_test
from evaluator import compute_mhstigma_metrics, compute_mhstigma_training_metrics
from mhstigma_outputs import (
    build_phase2_summary_row,
    get_output_dir,
    get_stage_output_paths,
    write_json,
    write_jsonl,
    write_stage_summary,
)
from model.uncertainty import uncertainty_from_logits
from model.mhstigma_hierarchical_classifier import HierarchicalMHStigmaClassifier
from model.mhstigma_route_cache import (
    build_codebook_cache_key,
    build_judge_cache_key,
    build_small_label_cache_key,
    collect_route_cache_stats,
    get_route_cache,
    reset_route_cache_stats,
)
from model.mhstigma_supervised_router import (
    SupervisedRoutingMHStigmaModel,
    get_supervised_router_checkpoint_path,
    load_supervised_router_checkpoint,
    save_supervised_router_checkpoint,
)


HIERARCHICAL_CHECKPOINT_NAME = "mhstigma_hierarchical.pt"


def safe_model_name(model_name_or_path):
    return model_name_or_path.replace("/", "--")


def build_mhstigma_model_mode(args):
    model_mode = str(getattr(args, "mhstigma_model_mode", "hierarchical") or "hierarchical").strip().lower()
    if model_mode != "hierarchical":
        raise ValueError(f"Unsupported MHStigma model mode for this worktree: {model_mode}")
    return model_mode


def build_hierarchical_fusion_mode(args):
    fusion_mode = str(getattr(args, "mhstigma_hierarchical_fusion_mode", "gated") or "gated").strip().lower()
    if fusion_mode not in {"gated", "global_only"}:
        raise ValueError(f"Unsupported MHStigma hierarchical fusion mode: {fusion_mode}")
    return fusion_mode


def is_supervised_router_mode(args):
    route_mode = str(getattr(args, "mhstigma_route_mode", "supervised_router") or "supervised_router").strip().lower()
    if route_mode != "supervised_router":
        raise ValueError(f"Unsupported MHStigma route mode for this worktree: {route_mode}")
    return True


def configure_trainer_label_names(args, trainer, metric_mode="classification"):
    if is_supervised_router_mode(args):
        if metric_mode == "route":
            trainer.label_names = ["labels", "route_labels", "route_label_mask"]
        else:
            trainer.label_names = ["labels"]
    return trainer


def supervised_router_checkpoint_exists(args, checkpoint_dir):
    if not checkpoint_dir:
        return False
    return os.path.exists(resolve_supervised_router_checkpoint_path(args, checkpoint_dir))


def should_reset_supervised_router_head(args):
    return bool(getattr(args, "mhstigma_reset_supervised_router_head", False))


def should_train_small_classifier(args, load_checkpoint_dir):
    if getattr(args, "mhstigma_train_small", False):
        return True
    if load_checkpoint_dir is None:
        return True
    if should_reset_supervised_router_head(args):
        return False
    if is_supervised_router_mode(args):
        return not supervised_router_checkpoint_exists(args, load_checkpoint_dir)
    return False


def _normalize_tokenizer_batch(tokens):
    input_ids = tokens["input_ids"]
    attention_mask = tokens["attention_mask"]

    if input_ids and isinstance(input_ids[0], int):
        input_ids = [input_ids]
        attention_mask = [attention_mask]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }


def encode_hierarchical_record(record, tokenizer, max_global_length, max_local_length, max_local_turns):
    global_text = record.get("conversations_text") or record.get("text", "")
    participant_turn_texts = list(record.get("participant_turn_texts") or [])
    if not participant_turn_texts:
        fallback_text = record.get("answer_only_text") or record.get("text", "")
        participant_turn_texts = [fallback_text]

    participant_turn_texts = participant_turn_texts[:max_local_turns]
    local_turn_mask = [1] * len(participant_turn_texts)
    while len(participant_turn_texts) < max_local_turns:
        participant_turn_texts.append("")
        local_turn_mask.append(0)

    global_tokens = _normalize_tokenizer_batch(tokenizer(
        global_text,
        max_length=max_global_length,
        truncation=True,
        padding="max_length",
    ))
    local_tokens = _normalize_tokenizer_batch(tokenizer(
        participant_turn_texts,
        max_length=max_local_length,
        truncation=True,
        padding="max_length",
    ))

    encoded = {
        "global_input_ids": global_tokens["input_ids"][0],
        "global_attention_mask": global_tokens["attention_mask"][0],
        "local_input_ids": local_tokens["input_ids"],
        "local_attention_mask": local_tokens["attention_mask"],
        "local_turn_mask": local_turn_mask,
        "labels": record["label_id"],
    }
    route_label = record.get("route_label", record.get("route_labels", None))
    if route_label is not None:
        encoded["route_labels"] = float(route_label)
    route_sample_weight = record.get("route_sample_weight", record.get("route_sample_weights", None))
    if route_sample_weight is not None:
        encoded["route_sample_weights"] = float(route_sample_weight)
    return encoded


def tokenize_hierarchical_dataset(dataset, tokenizer, max_global_length, max_local_length, max_local_turns):
    def encode_record(record):
        return encode_hierarchical_record(
            record=record,
            tokenizer=tokenizer,
            max_global_length=max_global_length,
            max_local_length=max_local_length,
            max_local_turns=max_local_turns,
        )

    return dataset.map(encode_record)


class HierarchicalBatchCollator:
    def __call__(self, features):
        batch = {}
        feature_keys = set()
        for feature in features:
            feature_keys.update(feature.keys())

        for key in feature_keys:
            if key in {
                "route_labels",
                "route_label_mask",
                "route_sample_weights",
            }:
                continue
            if key == "labels":
                batch[key] = torch.tensor([feature[key] for feature in features], dtype=torch.long)
            elif key == "local_turn_mask":
                batch[key] = torch.tensor([feature[key] for feature in features], dtype=torch.bool)
            else:
                batch[key] = torch.tensor([feature[key] for feature in features], dtype=torch.long)

        route_label_values = []
        route_label_mask = []
        any_route_labels = False
        for feature in features:
            route_label = feature.get("route_labels")
            if route_label is None:
                route_label_values.append(0.0)
                route_label_mask.append(0.0)
            else:
                route_label_values.append(float(route_label))
                route_label_mask.append(1.0)
                any_route_labels = True
        if any_route_labels:
            batch["route_labels"] = torch.tensor(route_label_values, dtype=torch.float32)
            batch["route_label_mask"] = torch.tensor(route_label_mask, dtype=torch.float32)

        route_sample_weight_values = []
        any_route_sample_weights = False
        for feature in features:
            route_sample_weight = feature.get("route_sample_weights")
            if route_sample_weight is None:
                route_sample_weight_values.append(1.0)
            else:
                route_sample_weight_values.append(float(route_sample_weight))
                any_route_sample_weights = True
        if any_route_sample_weights:
            batch["route_sample_weights"] = torch.tensor(route_sample_weight_values, dtype=torch.float32)

        return batch


def unpack_prediction_output(predictions):
    if isinstance(predictions, tuple):
        unpacked = {"logits": predictions[0]}
        if len(predictions) > 3:
            unpacked["h_fused"] = predictions[3]
        if len(predictions) > 6:
            unpacked["route_logits"] = predictions[6]
        if len(predictions) > 7:
            unpacked["route_probs"] = predictions[7]
        return unpacked
    return {"logits": predictions}


def prediction_ids_from_trainer_predictions(predictions):
    unpacked = unpack_prediction_output(predictions)
    return np.argmax(unpacked["logits"], axis=-1)


def _unpack_trainer_label_ids(label_ids):
    if isinstance(label_ids, (tuple, list)):
        labels = label_ids[0] if len(label_ids) > 0 else None
        route_labels = label_ids[1] if len(label_ids) > 1 else None
        route_label_mask = label_ids[2] if len(label_ids) > 2 else None
        return labels, route_labels, route_label_mask
    return label_ids, None, None


def _route_probs_from_predictions(predictions):
    unpacked = unpack_prediction_output(predictions)
    route_probs = unpacked.get("route_probs")
    if route_probs is not None:
        return np.asarray(route_probs, dtype=float).reshape(-1)
    route_logits = unpacked.get("route_logits")
    if route_logits is None:
        return None
    route_logits = np.asarray(route_logits, dtype=float).reshape(-1)
    return 1.0 / (1.0 + np.exp(-route_logits))


def _binary_precision_recall_f1(y_true, y_pred):
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def _best_route_threshold_metrics(y_true, y_prob):
    best_threshold = 0.5
    best_pred = (y_prob >= best_threshold).astype(int)
    best_precision, best_recall, best_f1 = _binary_precision_recall_f1(y_true, best_pred)
    candidate_thresholds = [0.5]
    candidate_thresholds.extend(
        float(threshold)
        for threshold in sorted(np.unique(np.round(y_prob, 6)))
        if abs(float(threshold) - 0.5) > 1e-12
    )
    for threshold in candidate_thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        precision, recall, f1 = _binary_precision_recall_f1(y_true, y_pred)
        if f1 > best_f1:
            best_threshold = float(threshold)
            best_precision = precision
            best_recall = recall
            best_f1 = f1
    return best_threshold, best_precision, best_recall, best_f1


def _bool_from_route_row(row, key, bucket_values):
    if key in row and row[key] is not None:
        return bool(row[key])
    return row.get("route_bucket") in bucket_values


def _route_utility_at_threshold(route_rows, y_prob, threshold):
    routed = np.asarray(y_prob, dtype=float).reshape(-1) >= float(threshold)
    small_correct = np.asarray(
        [
            _bool_from_route_row(row, "small_correct", {"both_correct", "small_only_correct"})
            for row in route_rows
        ],
        dtype=bool,
    )
    srw_correct = np.asarray(
        [
            _bool_from_route_row(row, "srw_correct", {"both_correct", "srw_only_correct"})
            for row in route_rows
        ],
        dtype=bool,
    )
    final_correct = np.where(routed, srw_correct, small_correct)
    recover = int(np.sum(routed & ~small_correct & srw_correct))
    harm = int(np.sum(routed & small_correct & ~srw_correct))
    routed_count = int(np.sum(routed))
    total = len(route_rows)
    return {
        "accuracy": float(np.mean(final_correct)) if total else 0.0,
        "recover": recover,
        "harm": harm,
        "net_gain": recover - harm,
        "routed": routed_count,
        "routed_ratio": (routed_count / total) if total else 0.0,
    }


def compute_route_utility_threshold_metrics(route_rows, y_prob):
    if not route_rows:
        return {}
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    if len(route_rows) != len(y_prob):
        raise ValueError(
            f"Route utility rows/probs length mismatch: {len(route_rows)} rows vs {len(y_prob)} probs."
        )

    default_metrics = _route_utility_at_threshold(route_rows, y_prob, 0.5)
    best_threshold = 0.5
    best_metrics = dict(default_metrics)
    candidate_thresholds = [0.5]
    candidate_thresholds.extend(
        float(threshold)
        for threshold in sorted(np.unique(np.round(y_prob, 6)))
        if abs(float(threshold) - 0.5) > 1e-12
    )
    for threshold in candidate_thresholds:
        metrics = _route_utility_at_threshold(route_rows, y_prob, threshold)
        if (
            metrics["accuracy"],
            metrics["net_gain"],
            -metrics["routed"],
            threshold,
        ) > (
            best_metrics["accuracy"],
            best_metrics["net_gain"],
            -best_metrics["routed"],
            best_threshold,
        ):
            best_threshold = float(threshold)
            best_metrics = metrics

    output = {
        "route_utility_accuracy": default_metrics["accuracy"],
        "route_utility_recover": default_metrics["recover"],
        "route_utility_harm": default_metrics["harm"],
        "route_utility_net_gain": default_metrics["net_gain"],
        "route_utility_routed": default_metrics["routed"],
        "route_utility_routed_ratio": default_metrics["routed_ratio"],
        "route_best_utility_accuracy": best_metrics["accuracy"],
        "route_best_utility_threshold": float(best_threshold),
        "route_best_utility_recover": best_metrics["recover"],
        "route_best_utility_harm": best_metrics["harm"],
        "route_best_utility_net_gain": best_metrics["net_gain"],
        "route_best_utility_routed": best_metrics["routed"],
        "route_best_utility_routed_ratio": best_metrics["routed_ratio"],
    }
    return output


def compute_mhstigma_route_training_metrics(eval_pred, route_rows=None):
    labels, route_labels, route_label_mask = _unpack_trainer_label_ids(eval_pred.label_ids)
    metrics = compute_mhstigma_training_metrics(
        y_true=labels,
        y_pred=prediction_ids_from_trainer_predictions(eval_pred.predictions),
        id_to_label=ID_TO_LABEL,
    )

    route_probs = _route_probs_from_predictions(eval_pred.predictions)
    if route_probs is None or route_labels is None:
        metrics.update(
            {
                "route_accuracy": 0.0,
                "route_precision": 0.0,
                "route_recall": 0.0,
                "route_f1": 0.0,
                "route_best_precision": 0.0,
                "route_best_recall": 0.0,
                "route_best_f1": 0.0,
                "route_best_threshold": 0.5,
                "route_positive_ratio": 0.0,
                "route_pred_positive_ratio": 0.0,
                "route_bce": 0.0,
            }
        )
        return metrics

    route_labels = np.asarray(route_labels, dtype=float).reshape(-1)
    if route_label_mask is None:
        mask = np.ones_like(route_labels, dtype=bool)
    else:
        mask = np.asarray(route_label_mask, dtype=float).reshape(-1) > 0.5
    if not np.any(mask):
        metrics.update(
            {
                "route_accuracy": 0.0,
                "route_precision": 0.0,
                "route_recall": 0.0,
                "route_f1": 0.0,
                "route_best_precision": 0.0,
                "route_best_recall": 0.0,
                "route_best_f1": 0.0,
                "route_best_threshold": 0.5,
                "route_positive_ratio": 0.0,
                "route_pred_positive_ratio": 0.0,
                "route_bce": 0.0,
            }
        )
        return metrics

    y_true = route_labels[mask].astype(int)
    y_prob = route_probs[mask]
    y_pred = (y_prob >= 0.5).astype(int)
    precision, recall, f1 = _binary_precision_recall_f1(y_true, y_pred)
    best_threshold, best_precision, best_recall, best_f1 = _best_route_threshold_metrics(
        y_true,
        y_prob,
    )
    clipped = np.clip(y_prob, 1e-8, 1.0 - 1e-8)
    bce = -np.mean(y_true * np.log(clipped) + (1 - y_true) * np.log(1 - clipped))
    metrics.update(
        {
            "route_accuracy": float(np.mean(y_pred == y_true)),
            "route_precision": float(precision),
            "route_recall": float(recall),
            "route_f1": float(f1),
            "route_best_precision": float(best_precision),
            "route_best_recall": float(best_recall),
            "route_best_f1": float(best_f1),
            "route_best_threshold": float(best_threshold),
            "route_positive_ratio": float(np.mean(y_true)),
            "route_pred_positive_ratio": float(np.mean(y_pred)),
            "route_bce": float(bce),
        }
    )
    if route_rows is not None:
        metrics.update(compute_route_utility_threshold_metrics(route_rows, y_prob))
    return metrics


def _compose_checkpoint_dir(base_dir, args, include_model_mode):
    parts = [
        base_dir,
        "small_classifier",
        safe_model_name(args.mhstigma_small_model_name_or_path),
    ]
    if include_model_mode:
        parts.append(build_mhstigma_model_mode(args))
        parts.append(build_hierarchical_fusion_mode(args))
    parts.extend(
        [
            args.mhstigma_split_mode,
            args.mhstigma_input_mode,
        ]
    )
    return os.path.join(*parts)


def get_hierarchical_checkpoint_path(checkpoint_dir):
    return os.path.join(checkpoint_dir, HIERARCHICAL_CHECKPOINT_NAME)


def resolve_supervised_router_checkpoint_path(args, checkpoint_dir):
    explicit_path = str(getattr(args, "mhstigma_supervised_router_checkpoint_path", "") or "").strip()
    if explicit_path:
        return explicit_path
    return get_supervised_router_checkpoint_path(checkpoint_dir)


def get_checkpoint_dir(args):
    # 按 backbone 和输入视图拆开 checkpoint，方便后续路由/辩论阶段复用。
    return _compose_checkpoint_dir(get_output_dir(args, create=False), args, include_model_mode=True)


def build_tokenizer(args):
    return AutoTokenizer.from_pretrained(
        args.mhstigma_small_model_name_or_path,
        cache_dir=args.model_dir,
        use_fast=True,
    )


def build_hierarchical_model(
    args,
    checkpoint_dir=None,
    allow_missing_supervised_router_checkpoint=False,
):
    encoder = AutoModel.from_pretrained(
        args.mhstigma_small_model_name_or_path,
        cache_dir=args.model_dir,
    )
    hidden_size = getattr(getattr(encoder, "config", None), "hidden_size", None)
    if hidden_size is None and hasattr(encoder, "embeddings"):
        hidden_size = getattr(encoder.embeddings, "embedding_dim", None)
    if hidden_size is None:
        raise ValueError("Unable to infer hidden size for hierarchical MHStigma encoder.")
    base_model = HierarchicalMHStigmaClassifier(
        encoder=encoder,
        hidden_size=hidden_size,
        num_labels=len(LABEL_TO_ID),
        fusion_mode=build_hierarchical_fusion_mode(args),
    )
    use_supervised_router = is_supervised_router_mode(args)
    model = (
        SupervisedRoutingMHStigmaModel(base_model=base_model, args=args)
        if use_supervised_router
        else base_model
    )
    if checkpoint_dir:
        state_path = get_hierarchical_checkpoint_path(checkpoint_dir)
        if not os.path.exists(state_path):
            raise FileNotFoundError(
                f"Hierarchical MHStigma checkpoint not found: {state_path}"
            )
        state_dict = torch.load(state_path, map_location="cpu")
        if use_supervised_router:
            reset_route_head = should_reset_supervised_router_head(args)
            if any(key.startswith("base_model.") or key.startswith("route_head.") for key in state_dict.keys()):
                if reset_route_head:
                    base_state_dict = {
                        key.removeprefix("base_model."): value
                        for key, value in state_dict.items()
                        if key.startswith("base_model.")
                    }
                    model.base_model.load_state_dict(base_state_dict)
                else:
                    model.load_state_dict(state_dict, strict=False)
            else:
                model.base_model.load_state_dict(state_dict)
                route_checkpoint_path = resolve_supervised_router_checkpoint_path(args, checkpoint_dir)
                if reset_route_head:
                    pass
                elif os.path.exists(route_checkpoint_path):
                    load_supervised_router_checkpoint(model.route_head, route_checkpoint_path)
                elif not allow_missing_supervised_router_checkpoint:
                    raise FileNotFoundError(
                        "Supervised router checkpoint not found: "
                        f"{route_checkpoint_path}. "
                        "Use a complete supervised-router checkpoint for direct loading, "
                        "or allow warm-start loading when continuing training."
                    )
        else:
            if any(key.startswith("base_model.") for key in state_dict.keys()):
                state_dict = {
                    key.removeprefix("base_model."): value
                    for key, value in state_dict.items()
                    if key.startswith("base_model.")
                }
            model.load_state_dict(state_dict)
    return model


def build_model(args, checkpoint_dir=None, allow_missing_supervised_router_checkpoint=False):
    return build_hierarchical_model(
        args,
        checkpoint_dir=checkpoint_dir,
        allow_missing_supervised_router_checkpoint=allow_missing_supervised_router_checkpoint,
    )


def tokenize_dataset(dataset, tokenizer, max_length):
    def encode_batch(examples):
        return tokenizer(
            examples["text"],
            max_length=max_length,
            truncation=True,
        )

    return dataset.map(encode_batch, batched=True)


def tokenize_dataset_for_model_mode(dataset, tokenizer, args):
    return tokenize_hierarchical_dataset(
        dataset=dataset,
        tokenizer=tokenizer,
        max_global_length=args.mhstigma_max_length,
        max_local_length=args.mhstigma_local_max_length,
        max_local_turns=args.mhstigma_max_local_turns,
    )


def build_small_data_collator(args, tokenizer):
    return HierarchicalBatchCollator()


def build_small_trainer(
    args,
    model,
    training_args,
    tokenizer,
    data_collator,
    train_dataset,
    eval_dataset,
    metric_mode="classification",
    route_metric_rows=None,
):
    if metric_mode == "route":
        if route_metric_rows is None:
            compute_metrics = compute_mhstigma_route_training_metrics
        else:
            compute_metrics = lambda eval_pred: compute_mhstigma_route_training_metrics(
                eval_pred,
                route_rows=route_metric_rows,
            )
    else:
        compute_metrics = lambda eval_pred: compute_mhstigma_training_metrics(
            y_true=eval_pred.label_ids,
            y_pred=prediction_ids_from_trainer_predictions(eval_pred.predictions),
            id_to_label=ID_TO_LABEL,
        )
    trainer = Trainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    configure_trainer_label_names(args, trainer, metric_mode=metric_mode)
    return trainer


def build_datasets(args, tokenizer):
    # 官方基线直接复用发布版 train/test；
    # 论文复现模式则从全量数据重新做 60/20/20 分层切分，并单独保留验证集。
    if args.mhstigma_split_mode == "paper":
        train_records, val_records, test_records = load_paper_split(
            repo_dir=args.mhstigma_repo_dir,
            input_mode=args.mhstigma_input_mode,
            seed=args.seed,
            train_ratio=args.mhstigma_paper_train_ratio,
            val_ratio=args.mhstigma_paper_val_ratio,
            test_ratio=args.mhstigma_paper_test_ratio,
            data_fraction=args.mhstigma_data_fraction,
        )
    else:
        train_records, test_records = load_train_test(
            repo_dir=args.mhstigma_repo_dir,
            input_mode=args.mhstigma_input_mode,
            train_size=args.data_size if args.data_size > 0 else 0,
            test_size=args.data_size if args.data_size > 0 else 0,
        )
        val_records = list(test_records)

    print(
        "[MHStigma] split sizes: "
        f"train={len(train_records)} val={len(val_records)} test={len(test_records)} "
        f"(split_mode={args.mhstigma_split_mode}, data_fraction={getattr(args, 'mhstigma_data_fraction', 1.0)})"
    )

    train_dataset = Dataset.from_list(train_records)
    val_dataset = Dataset.from_list(val_records)
    test_dataset = Dataset.from_list(test_records)
    train_dataset = tokenize_dataset_for_model_mode(train_dataset, tokenizer, args)
    val_dataset = tokenize_dataset_for_model_mode(val_dataset, tokenizer, args)
    test_dataset = tokenize_dataset_for_model_mode(test_dataset, tokenizer, args)
    return train_records, val_records, test_records, train_dataset, val_dataset, test_dataset


def build_dataset_from_records(records, tokenizer, args):
    dataset = Dataset.from_list(records)
    return tokenize_dataset_for_model_mode(dataset, tokenizer, args)


def build_training_arguments(args, checkpoint_dir, num_train_epochs=None, metric_for_best_model="macro_f1"):
    # 训练超参默认对齐官方 RoBERTa baseline 的风格，
    # 但保留为 CLI 参数，后面切换小模型时不用重写脚本。
    training_args = TrainingArguments(
        output_dir=checkpoint_dir,
        logging_dir=os.path.join(get_output_dir(args), "logs"),
        overwrite_output_dir=args.mhstigma_overwrite_output_dir,
        num_train_epochs=(
            args.mhstigma_num_train_epochs if num_train_epochs is None else num_train_epochs
        ),
        learning_rate=args.mhstigma_learning_rate,
        per_device_train_batch_size=args.mhstigma_train_batch_size,
        per_device_eval_batch_size=args.mhstigma_eval_batch_size,
        gradient_accumulation_steps=args.mhstigma_gradient_accumulation_steps,
        weight_decay=args.mhstigma_weight_decay,
        warmup_ratio=args.mhstigma_warmup_ratio,
        # 当前环境里的 transformers 版本使用 eval_strategy 命名；
        # 这里显式兼容该版本，避免训练参数初始化时报错。
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.mhstigma_logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=True,
        save_total_limit=1,
        seed=args.seed,
        report_to=[],
    )

    # MHStigma 的小模型不需要多卡推理/训练。
    # 如果当前进程看到了多张 GPU，Transformers Trainer 会默认走 DataParallel，
    # 一旦其中某张卡状态异常，就可能在 NCCL 广播阶段把整次实验拖死。
    # 这里显式把 Trainer 限制在单卡模式，避免再去碰其它可见 GPU。
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        training_args._n_gpu = 1

    return training_args


def build_warm_start_training_arguments(args, checkpoint_dir):
    return build_training_arguments(
        args,
        checkpoint_dir,
        num_train_epochs=getattr(args, "mhstigma_warmstart_num_train_epochs", args.mhstigma_num_train_epochs),
        metric_for_best_model="macro_f1",
    )


def build_joint_training_arguments(args, checkpoint_dir, metric_for_best_model="route_best_f1"):
    return build_training_arguments(
        args,
        checkpoint_dir,
        num_train_epochs=getattr(args, "mhstigma_joint_num_train_epochs", args.mhstigma_num_train_epochs),
        metric_for_best_model=metric_for_best_model,
    )


def model_exists(checkpoint_dir):
    if not checkpoint_dir:
        return False

    return os.path.exists(get_hierarchical_checkpoint_path(checkpoint_dir))


def save_hierarchical_checkpoint(model, checkpoint_dir):
    os.makedirs(checkpoint_dir, exist_ok=True)
    if isinstance(model, SupervisedRoutingMHStigmaModel):
        torch.save(model.base_model.state_dict(), get_hierarchical_checkpoint_path(checkpoint_dir))
        save_supervised_router_checkpoint(
            model.route_head,
            resolve_supervised_router_checkpoint_path(model.args, checkpoint_dir),
        )
        return
    torch.save(model.state_dict(), get_hierarchical_checkpoint_path(checkpoint_dir))


def get_supervised_router_artifact_paths(args, create=False):
    artifact_dir = os.path.join(get_output_dir(args, create=create), "supervised_router")
    if create:
        os.makedirs(artifact_dir, exist_ok=True)
    return {
        "root": artifact_dir,
        "route_targets_train": os.path.join(artifact_dir, "route_targets_train.jsonl"),
        "route_targets_val": os.path.join(artifact_dir, "route_targets_val.jsonl"),
        "route_refresh_rounds": os.path.join(artifact_dir, "route_refresh_rounds.json"),
        "metrics": os.path.join(artifact_dir, "supervised_router_metrics.json"),
        "history": os.path.join(artifact_dir, "supervised_router_history.json"),
        "checkpoint": os.path.join(artifact_dir, "supervised_router.pt"),
        "small_label_cache": os.path.join(artifact_dir, "small_label_cache.jsonl"),
        "codebook_cache": os.path.join(artifact_dir, "codebook_cache.jsonl"),
        "judge_cache": os.path.join(artifact_dir, "judge_cache.jsonl"),
    }


def save_supervised_router_artifacts(args, payload):
    paths = get_supervised_router_artifact_paths(args, create=True)
    write_jsonl(paths["route_targets_train"], payload.get("route_rows_train", []))
    write_jsonl(paths["route_targets_val"], payload.get("route_rows_val", []))
    write_json(paths["route_refresh_rounds"], payload.get("route_refresh_rounds", []))
    write_json(paths["metrics"], payload.get("metrics", {}))
    write_json(paths["history"], payload.get("history", []))

    model = payload.get("model")
    if isinstance(model, SupervisedRoutingMHStigmaModel):
        save_supervised_router_checkpoint(model.route_head, paths["checkpoint"])
    return paths


def resolve_checkpoint_dirs(args):
    requested_checkpoint_dir = get_checkpoint_dir(args)

    # 1. 用户显式传入的 checkpoint 优先级最高。
    if args.mhstigma_small_checkpoint_dir:
        explicit_checkpoint_dir = os.path.abspath(args.mhstigma_small_checkpoint_dir)
        if not model_exists(explicit_checkpoint_dir):
            raise FileNotFoundError(
                f"Specified MHStigma checkpoint does not exist: {explicit_checkpoint_dir}"
            )
        return requested_checkpoint_dir, explicit_checkpoint_dir

    # 2. 当前 out_dir 下如果已经有 checkpoint，直接复用。
    if model_exists(requested_checkpoint_dir):
        return requested_checkpoint_dir, requested_checkpoint_dir

    # 3. 都没有时返回目标目录，后续由训练逻辑决定是否新训。
    return requested_checkpoint_dir, None


def predict_prediction_rows_for_dataset(trainer, dataset, records):
    prediction_output = trainer.predict(dataset)
    unpacked_predictions = unpack_prediction_output(prediction_output.predictions)
    logits = unpacked_predictions["logits"]
    probabilities, uncertainty = uncertainty_from_logits(logits)
    return build_prediction_rows(
        records,
        logits,
        probabilities,
        uncertainty,
        fused_states={
            "h_fused": unpacked_predictions.get("h_fused"),
            "route_logits": unpacked_predictions.get("route_logits"),
            "route_probs": unpacked_predictions.get("route_probs"),
        },
    )


def build_route_supervision_rows(args, prediction_rows, records, split_name=None):
    route_runner = globals().get("run_mhstigma_light_path")
    if route_runner is None:
        from model.mhstigma_light_path import run_mhstigma_light_path as route_runner

    if len(prediction_rows) != len(records):
        raise ValueError("Prediction rows and records must have the same length for route supervision refresh.")

    route_rows = []
    progress_desc = f"MHStigma route refresh [{split_name or 'split'}]"
    route_iterator = tqdm(
        zip(prediction_rows, records),
        total=len(records),
        desc=progress_desc,
        leave=False,
    )
    for idx, (prediction_row, record) in enumerate(route_iterator):
        route_result = dict(route_runner(args, record, prediction_row))
        route_result["route_target"] = int(route_result["route_target"])
        route_result["route_label"] = float(route_result["route_target"])
        route_result["record_index"] = idx
        route_result["participant_id"] = record.get("participant_id")
        route_result["question_type"] = record.get("question_type")
        route_result["input_mode"] = record.get("input_mode")
        route_result["text"] = record.get("text")
        route_result["gold_label"] = record.get("label_text", route_result.get("gold_label"))
        if split_name:
            route_result["split"] = split_name
        route_rows.append(route_result)
    return route_rows


def refresh_route_targets(args, prediction_rows, records, split_name=None):
    route_rows = build_route_supervision_rows(
        args,
        prediction_rows=prediction_rows,
        records=records,
        split_name=split_name,
    )
    refreshed_records = []
    for record, route_row in zip(records, route_rows):
        refreshed_record = dict(record)
        refreshed_record["route_label"] = float(route_row["route_target"])
        refreshed_record["route_labels"] = float(route_row["route_target"])
        refreshed_records.append(refreshed_record)
    return {
        "records": refreshed_records,
        "route_rows": route_rows,
    }


def attach_cached_route_targets_to_records(
    records,
    route_rows,
    split_name=None,
    harm_negative_loss_weight=1.0,
):
    refreshed_records = []
    seen_sample_indices = set()
    harm_negative_loss_weight = float(harm_negative_loss_weight or 1.0)
    for position, route_row in enumerate(route_rows):
        sample_index = int(route_row.get("sample_index", position))
        if sample_index < 0 or sample_index >= len(records):
            raise ValueError(f"Cached route sample_index mismatch at position {position}: {sample_index!r}.")
        if sample_index in seen_sample_indices:
            raise ValueError(f"Duplicate cached route sample_index: {sample_index!r}.")
        seen_sample_indices.add(sample_index)
        record = records[sample_index]
        route_participant_id = route_row.get("participant_id")
        if route_participant_id and record.get("participant_id") and route_participant_id != record.get("participant_id"):
            raise ValueError(
                f"Cached route participant_id mismatch at sample_index {sample_index}: "
                f"{route_participant_id!r} vs {record.get('participant_id')!r}."
            )

        route_target = float(route_row["route_target"])
        refreshed_record = dict(record)
        refreshed_record["route_label"] = route_target
        refreshed_record["route_labels"] = route_target
        route_sample_weight = (
            harm_negative_loss_weight
            if route_target <= 0.0 and route_row.get("route_bucket") == "small_only_correct"
            else 1.0
        )
        refreshed_record["route_sample_weight"] = route_sample_weight
        refreshed_record["route_sample_weights"] = route_sample_weight
        refreshed_record["cached_route_bucket"] = route_row.get("route_bucket")
        if split_name:
            refreshed_record["cached_route_split"] = split_name
        refreshed_records.append(refreshed_record)
    return refreshed_records


def _build_supervised_router_metrics(train_route_rows, val_route_rows, checkpoint_dir, cache_stats=None):
    def summarize(rows):
        total = len(rows)
        hard = sum(int(row.get("route_target", 0)) == 1 for row in rows)
        return {
            "samples": total,
            "route_positive": hard,
            "route_positive_ratio": (hard / total) if total else 0.0,
        }

    train_stats = summarize(train_route_rows)
    val_stats = summarize(val_route_rows)
    metrics = {
        "checkpoint_dir": checkpoint_dir,
        "train_samples": train_stats["samples"],
        "train_route_positive": train_stats["route_positive"],
        "train_route_positive_ratio": train_stats["route_positive_ratio"],
        "val_samples": val_stats["samples"],
        "val_route_positive": val_stats["route_positive"],
        "val_route_positive_ratio": val_stats["route_positive_ratio"],
    }
    if cache_stats:
        metrics.update(cache_stats)
    return metrics


def build_supervised_router_route_cache_args(args):
    route_cache_args = SimpleNamespace(**vars(args))
    if not hasattr(route_cache_args, "out_dir"):
        route_cache_args.out_dir = "out"
    artifact_paths = get_supervised_router_artifact_paths(route_cache_args)
    route_cache_args.mhstigma_small_label_cache_path = artifact_paths["small_label_cache"]
    route_cache_args.mhstigma_codebook_cache_path = artifact_paths["codebook_cache"]
    route_cache_args.mhstigma_judge_cache_path = artifact_paths["judge_cache"]
    return route_cache_args


def _load_jsonl_rows(path):
    if not path or not os.path.exists(path):
        return []

    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _cache_has_entries(route_cache):
    return bool(getattr(route_cache, "_entries", {}))


def _build_route_cache_record(route_row):
    return {
        "input_mode": route_row.get("input_mode", "unknown"),
        "text": route_row.get("text", ""),
    }


def _build_route_cache_prediction_row(route_row):
    return {
        "small_prediction": route_row.get("small_prediction") or route_row.get("small_pred"),
        "top3": route_row.get("top3") or [],
        "max_prob": route_row.get("max_prob"),
        "margin": route_row.get("margin"),
        "entropy": route_row.get("entropy"),
    }


def maybe_bootstrap_route_caches_from_saved_route_targets(args):
    if getattr(args, "mhstigma_force_route_cache_refresh", False):
        return {
            "bootstrapped": False,
            "small_label_entries": 0,
            "codebook_entries": 0,
            "judge_entries": 0,
            "source_rows": 0,
            "reason": "force_refresh",
        }

    artifact_paths = get_supervised_router_artifact_paths(args)
    history_paths = [
        artifact_paths["route_targets_train"],
        artifact_paths["route_targets_val"],
    ]
    history_rows = []
    for path in history_paths:
        history_rows.extend(_load_jsonl_rows(path))

    if not history_rows:
        return {
            "bootstrapped": False,
            "small_label_entries": 0,
            "codebook_entries": 0,
            "judge_entries": 0,
            "source_rows": 0,
            "reason": "no_history",
        }

    stage_caches = {
        "small_label": get_route_cache(args, stage="small_label"),
        "codebook": get_route_cache(args, stage="codebook"),
        "judge": get_route_cache(args, stage="judge"),
    }
    bootstrap_stages = {
        stage
        for stage, route_cache in stage_caches.items()
        if route_cache is not None and not _cache_has_entries(route_cache)
    }
    if not bootstrap_stages:
        return {
            "bootstrapped": False,
            "small_label_entries": 0,
            "codebook_entries": 0,
            "judge_entries": 0,
            "source_rows": len(history_rows),
            "reason": "cache_populated",
        }

    imported_counts = {
        "small_label_entries": 0,
        "codebook_entries": 0,
        "judge_entries": 0,
    }

    for route_row in history_rows:
        record = _build_route_cache_record(route_row)
        prediction_row = _build_route_cache_prediction_row(route_row)

        if "small_label" in bootstrap_stages:
            small_label_packet = route_row.get("small_label_packet") or route_row.get("small_support")
            if small_label_packet and prediction_row.get("small_prediction"):
                cache_key = build_small_label_cache_key(
                    record,
                    prediction_row,
                    model_name=(
                        getattr(args, "mhstigma_small_label_agent_model", None)
                        or getattr(args, "mhstigma_large_model", None)
                    ),
                )
                route_cache = stage_caches["small_label"]
                if route_cache.get(cache_key) is None:
                    route_cache.set(cache_key, small_label_packet)
                    imported_counts["small_label_entries"] += 1

        if "codebook" in bootstrap_stages:
            codebook_packet = route_row.get("codebook_support") or route_row.get("codebook_packet")
            if codebook_packet:
                cache_key = build_codebook_cache_key(
                    record,
                    model_name=(
                        getattr(args, "mhstigma_codebook_agent_model", None)
                        or getattr(args, "mhstigma_large_model", None)
                    ),
                )
                route_cache = stage_caches["codebook"]
                if route_cache.get(cache_key) is None:
                    route_cache.set(cache_key, codebook_packet)
                    imported_counts["codebook_entries"] += 1

        if "judge" in bootstrap_stages:
            small_label_packet = route_row.get("small_label_packet") or route_row.get("small_support")
            codebook_packet = route_row.get("codebook_support") or route_row.get("codebook_packet")
            judge_result = route_row.get("judge_result")
            if small_label_packet and codebook_packet and judge_result:
                cache_key = build_judge_cache_key(
                    record,
                    small_label_packet,
                    codebook_packet,
                    model_name=(
                        getattr(args, "mhstigma_judge_model", None)
                        or getattr(args, "mhstigma_large_model", None)
                    ),
                )
                route_cache = stage_caches["judge"]
                if route_cache.get(cache_key) is None:
                    route_cache.set(cache_key, judge_result)
                    imported_counts["judge_entries"] += 1

    return {
        "bootstrapped": any(value > 0 for value in imported_counts.values()),
        "source_rows": len(history_rows),
        **imported_counts,
    }


def resolve_route_refresh_rounds(args):
    # Compatibility knob is still accepted, but dynamic joint training follows
    # the configured joint epoch count rather than this older refresh knob.
    _refresh_rounds = int(getattr(args, "mhstigma_route_label_refresh", 1) or 1)
    default_epochs = getattr(args, "mhstigma_num_train_epochs", 0.0)
    joint_epochs = float(getattr(args, "mhstigma_joint_num_train_epochs", default_epochs) or 0.0)
    return max(int(joint_epochs), 0)


def build_route_refresh_round_checkpoint_dir(checkpoint_dir, refresh_round):
    return os.path.join(checkpoint_dir, f"route_refresh_round_{refresh_round}")


def freeze_supervised_router_base_for_route_training(model):
    if isinstance(model, SupervisedRoutingMHStigmaModel):
        model.enable_route_head_only_training()
    return model


def run_joint_mhstigma_supervised_router_training(args, artifacts):
    if not is_supervised_router_mode(args):
        return artifacts

    tokenizer = artifacts["tokenizer"]
    checkpoint_dir = artifacts["checkpoint_dir"]
    data_collator = build_small_data_collator(args, tokenizer)
    history = []
    trainer = artifacts["trainer"]

    if artifacts["load_checkpoint_dir"] is None:
        trainer.train()
        history.append(
            {
                "stage": "warm_start",
                "trained": True,
                "num_samples": len(artifacts["train_records"]),
            }
        )

    current_trainer = trainer
    refresh_rounds = resolve_route_refresh_rounds(args)
    route_cache_args = build_supervised_router_route_cache_args(args)
    bootstrap_summary = maybe_bootstrap_route_caches_from_saved_route_targets(route_cache_args)
    reset_route_cache_stats(route_cache_args, stages=("small_label", "codebook", "judge"))
    route_refresh_rounds = []
    refreshed_train = {"records": artifacts["train_records"], "route_rows": []}
    refreshed_val = {"records": artifacts["val_records"], "route_rows": []}
    cache_stats = {}

    for refresh_round in range(1, refresh_rounds + 1):
        train_prediction_rows = predict_prediction_rows_for_dataset(
            current_trainer,
            artifacts["train_dataset"],
            artifacts["train_records"],
        )
        val_prediction_rows = predict_prediction_rows_for_dataset(
            current_trainer,
            artifacts["val_dataset"],
            artifacts["val_records"],
        )

        refreshed_train = refresh_route_targets(
            route_cache_args,
            prediction_rows=train_prediction_rows,
            records=artifacts["train_records"],
            split_name="train",
        )
        refreshed_val = refresh_route_targets(
            route_cache_args,
            prediction_rows=val_prediction_rows,
            records=artifacts["val_records"],
            split_name="val",
        )
        cache_stats = collect_route_cache_stats(
            route_cache_args,
            stages=("small_label", "codebook", "judge"),
        )

        history.append(
            {
                "stage": "route_refresh",
                "refresh_round": refresh_round,
                "trained": False,
                "train_samples": len(refreshed_train["records"]),
                "val_samples": len(refreshed_val["records"]),
                "cache_bootstrap": bootstrap_summary if refresh_round == 1 else None,
            }
        )

        artifacts["train_records"] = refreshed_train["records"]
        artifacts["val_records"] = refreshed_val["records"]
        artifacts["train_dataset"] = build_dataset_from_records(artifacts["train_records"], tokenizer, args)
        artifacts["val_dataset"] = build_dataset_from_records(artifacts["val_records"], tokenizer, args)

        round_checkpoint_dir = build_route_refresh_round_checkpoint_dir(checkpoint_dir, refresh_round)
        route_refresh_rounds.append(
            {
                "refresh_round": refresh_round,
                "checkpoint_dir": round_checkpoint_dir,
                "route_rows_train": refreshed_train["route_rows"],
                "route_rows_val": refreshed_val["route_rows"],
                "metrics": _build_supervised_router_metrics(
                    train_route_rows=refreshed_train["route_rows"],
                    val_route_rows=refreshed_val["route_rows"],
                    checkpoint_dir=round_checkpoint_dir,
                    cache_stats=cache_stats,
                ),
            }
        )

        round_args = SimpleNamespace(**vars(args))
        round_args.mhstigma_joint_num_train_epochs = 1.0
        freeze_supervised_router_base_for_route_training(current_trainer.model)
        current_trainer = build_small_trainer(
            args=args,
            model=current_trainer.model,
            training_args=build_joint_training_arguments(round_args, round_checkpoint_dir),
            tokenizer=tokenizer,
            data_collator=data_collator,
            train_dataset=artifacts["train_dataset"],
            eval_dataset=artifacts["val_dataset"],
            metric_mode="route",
        )
        current_trainer.train()
        history.append(
            {
                "stage": "joint_finetune",
                "refresh_round": refresh_round,
                "trained": True,
                "num_samples": len(artifacts["train_records"]),
                "num_train_epochs": 1.0,
            }
        )

    save_hierarchical_checkpoint(current_trainer.model, checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    metrics = _build_supervised_router_metrics(
        train_route_rows=refreshed_train["route_rows"],
        val_route_rows=refreshed_val["route_rows"],
        checkpoint_dir=checkpoint_dir,
        cache_stats=cache_stats,
    )
    artifact_paths = save_supervised_router_artifacts(
        args,
        {
            "route_rows_train": refreshed_train["route_rows"],
            "route_rows_val": refreshed_val["route_rows"],
            "route_refresh_rounds": route_refresh_rounds,
            "history": history,
            "metrics": metrics,
            "model": current_trainer.model,
        },
    )

    artifacts["trainer"] = current_trainer
    artifacts["supervised_router_artifacts"] = {
        "route_rows_train": refreshed_train["route_rows"],
        "route_rows_val": refreshed_val["route_rows"],
        "route_refresh_rounds": route_refresh_rounds,
        "history": history,
        "metrics": metrics,
        "artifact_paths": artifact_paths,
    }
    return artifacts


def run_cached_mhstigma_supervised_router_training(args, artifacts, train_route_rows, val_route_rows):
    if not is_supervised_router_mode(args):
        return artifacts

    tokenizer = artifacts["tokenizer"]
    checkpoint_dir = artifacts["checkpoint_dir"]
    train_records = attach_cached_route_targets_to_records(
        artifacts["train_records"],
        train_route_rows,
        split_name="train",
        harm_negative_loss_weight=getattr(args, "mhstigma_route_harm_negative_loss_weight", 1.0),
    )
    val_records = attach_cached_route_targets_to_records(
        artifacts["val_records"],
        val_route_rows,
        split_name="val",
        harm_negative_loss_weight=getattr(args, "mhstigma_route_harm_negative_loss_weight", 1.0),
    )
    train_dataset = build_dataset_from_records(train_records, tokenizer, args)
    val_dataset = build_dataset_from_records(val_records, tokenizer, args)

    freeze_supervised_router_base_for_route_training(artifacts["trainer"].model)
    route_trainer = build_small_trainer(
        args=args,
        model=artifacts["trainer"].model,
        training_args=build_joint_training_arguments(
            args,
            checkpoint_dir,
            metric_for_best_model="route_best_utility_accuracy",
        ),
        tokenizer=tokenizer,
        data_collator=build_small_data_collator(args, tokenizer),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        metric_mode="route",
        route_metric_rows=val_route_rows,
    )
    joint_epochs = float(getattr(args, "mhstigma_joint_num_train_epochs", args.mhstigma_num_train_epochs) or 0.0)
    if joint_epochs > 0:
        route_trainer.train()
    eval_metrics = route_trainer.evaluate()

    save_hierarchical_checkpoint(route_trainer.model, checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    metrics = _build_supervised_router_metrics(
        train_route_rows=train_route_rows,
        val_route_rows=val_route_rows,
        checkpoint_dir=checkpoint_dir,
        cache_stats={
            "route_target_source": "cached_srw",
            "route_target_policy": getattr(args, "cached_route_target_policy", "srw_only_correct"),
            "route_head_type": getattr(args, "mhstigma_route_head_type", "mlp"),
            "route_candidate_max_prob": getattr(args, "mhstigma_route_candidate_max_prob", None),
            "metric_for_best_model": "route_best_utility_accuracy",
        },
    )
    metrics.update(
        {
            key.removeprefix("eval_"): value
            for key, value in eval_metrics.items()
            if key.startswith("eval_route_")
        }
    )
    history = [
        {
            "stage": "cached_route_finetune",
            "trained": joint_epochs > 0,
            "train_samples": len(train_records),
            "val_samples": len(val_records),
            "num_train_epochs": joint_epochs,
        }
    ]
    artifact_paths = save_supervised_router_artifacts(
        args,
        {
            "route_rows_train": train_route_rows,
            "route_rows_val": val_route_rows,
            "route_refresh_rounds": [],
            "history": history,
            "metrics": metrics,
            "model": route_trainer.model,
        },
    )

    artifacts.update(
        {
            "trainer": route_trainer,
            "train_records": train_records,
            "val_records": val_records,
            "train_dataset": train_dataset,
            "val_dataset": val_dataset,
            "supervised_router_artifacts": {
                "route_rows_train": train_route_rows,
                "route_rows_val": val_route_rows,
                "route_refresh_rounds": [],
                "history": history,
                "metrics": metrics,
                "artifact_paths": artifact_paths,
            },
        }
    )
    return artifacts


def train_or_load_small_classifier(args):
    checkpoint_dir, load_checkpoint_dir = resolve_checkpoint_dirs(args)
    tokenizer = build_tokenizer(args)
    train_records, val_records, test_records, train_dataset, val_dataset, test_dataset = build_datasets(args, tokenizer)

    data_collator = build_small_data_collator(args, tokenizer)
    training_args = (
        build_warm_start_training_arguments(args, checkpoint_dir)
        if str(getattr(args, "mhstigma_route_mode", "supervised_router") or "supervised_router").strip().lower()
        == "supervised_router"
        else build_training_arguments(args, checkpoint_dir)
    )
    # 有需要就训练；否则优先复用已有 checkpoint。
    # 这里把“加载目录”和“当前输出目录”解耦，避免换 out_dir 后误触发重新训练。
    should_train = should_train_small_classifier(args, load_checkpoint_dir)
    model = build_model(
        args,
        checkpoint_dir=load_checkpoint_dir,
        allow_missing_supervised_router_checkpoint=should_train,
    )

    if torch.cuda.is_available():
        visible_gpu_count = torch.cuda.device_count()
        if visible_gpu_count > 1:
            print(
                f"[MHStigma] small classifier forcing single-GPU Trainer mode "
                f"(visible_gpus={visible_gpu_count}, target_device={training_args.device})"
            )

    trainer = build_small_trainer(
        args=args,
        model=model,
        training_args=training_args,
        tokenizer=tokenizer,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    if should_train:
        if is_supervised_router_mode(args):
            artifacts = {
                "trainer": trainer,
                "tokenizer": tokenizer,
                "checkpoint_dir": checkpoint_dir,
                "load_checkpoint_dir": load_checkpoint_dir,
                "trained_this_run": should_train,
                "train_records": train_records,
                "val_records": val_records,
                "test_records": test_records,
                "train_dataset": train_dataset,
                "val_dataset": val_dataset,
                "test_dataset": test_dataset,
            }
            return run_joint_mhstigma_supervised_router_training(args, artifacts)

        trainer.train()
        if build_mhstigma_model_mode(args) == "hierarchical":
            save_hierarchical_checkpoint(trainer.model, checkpoint_dir)
        else:
            trainer.save_model(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)

    return {
        "trainer": trainer,
        "tokenizer": tokenizer,
        "checkpoint_dir": checkpoint_dir,
        "load_checkpoint_dir": load_checkpoint_dir,
        "trained_this_run": should_train,
        "train_records": train_records,
        "val_records": val_records,
        "test_records": test_records,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
    }


def build_prediction_rows(test_records, logits, probabilities, uncertainty, fused_states=None):
    predicted_ids = np.argmax(logits, axis=-1)
    prediction_rows = []
    if fused_states is None:
        fused_states = [None] * len(test_records)
    route_logits = None
    route_probs = None
    if isinstance(fused_states, dict):
        route_logits = fused_states.get("route_logits")
        route_probs = fused_states.get("route_probs")
        fused_h = fused_states.get("h_fused")
        fused_states = fused_h if fused_h is not None else [None] * len(test_records)
    if route_logits is None:
        route_logits = [None] * len(test_records)
    if route_probs is None:
        route_probs = [None] * len(test_records)

    for record, pred_id, probs, uncertainty_item, fused_state, route_logit, route_prob in zip(
        test_records,
        predicted_ids,
        probabilities,
        uncertainty,
        fused_states,
        route_logits,
        route_probs,
    ):
        ranked = np.argsort(probs)[::-1][:3]
        # 先把 top-3 分布导出，后面 reviewer/router 阶段就不用重复跑小模型。
        row = {
            "participant_id": record["participant_id"],
            "question_type": record["question_type"],
            "input_mode": record["input_mode"],
            "text": record["text"],
            "ground_truth": record["label_text"],
            "ground_truth_id": record["label_id"],
            "small_prediction": ID_TO_LABEL[int(pred_id)],
            "small_prediction_id": int(pred_id),
            "max_prob": uncertainty_item["max_prob"],
            "margin": uncertainty_item["margin"],
            "entropy": uncertainty_item["entropy"],
            "top3": [
                {"label": ID_TO_LABEL[int(label_id)], "prob": float(probs[int(label_id)])}
                for label_id in ranked
            ],
        }
        if fused_state is not None:
            row["fused_state"] = [float(value) for value in fused_state]
        if route_logit is not None:
            row["route_logit"] = float(route_logit)
        if route_prob is not None:
            row["route_prob"] = float(route_prob)
            row["route_pred"] = int(float(route_prob) >= 0.5)
        prediction_rows.append(row)
    return prediction_rows


def build_phase2_routed_prediction_rows(prediction_rows):
    routed_rows = []
    route_stats = {
        "total_samples": len(prediction_rows),
        "resolved_samples": 0,
        "pending_samples": 0,
        "light_path_total": 0,
        "mas_pending": 0,
    }

    for row in prediction_rows:
        routed_row = dict(row)
        route_pred = routed_row.get("route_pred")
        if route_pred is None and routed_row.get("route_prob") is not None:
            route_pred = int(float(routed_row["route_prob"]) >= 0.5)
            routed_row["route_pred"] = route_pred
        route_pred = int(route_pred or 0)

        if route_pred == 0:
            routed_row["predicted_label"] = routed_row.get("small_prediction")
            routed_row["predicted_label_id"] = routed_row.get("small_prediction_id")
            routed_row["decision_mode"] = "router_light_path"
            route_stats["resolved_samples"] += 1
            route_stats["light_path_total"] += 1
        else:
            routed_row["predicted_label"] = None
            routed_row["predicted_label_id"] = None
            routed_row["decision_mode"] = "router_hard_path_pending"
            route_stats["pending_samples"] += 1
            route_stats["mas_pending"] += 1

        routed_rows.append(routed_row)

    return routed_rows, route_stats


def build_phase2_metrics_payload(args, artifacts, prediction_rows):
    y_true = [record["label_id"] for record in artifacts["test_records"]]
    y_pred = [row["small_prediction_id"] for row in prediction_rows]
    metrics = compute_mhstigma_metrics(y_true=y_true, y_pred=y_pred, id_to_label=ID_TO_LABEL)
    supervised_router_artifacts = artifacts.get("supervised_router_artifacts") or {}
    supervised_router_metrics = supervised_router_artifacts.get("metrics") or {}
    route_refresh_rounds = supervised_router_artifacts.get("route_refresh_rounds") or []
    routed_prediction_rows, route_stats = build_phase2_routed_prediction_rows(prediction_rows)
    resolved_pairs = []
    for route_row, record in zip(routed_prediction_rows, artifacts["test_records"]):
        predicted_label_id = route_row.get("predicted_label_id")
        if predicted_label_id is None:
            continue
        resolved_pairs.append(
            (
                route_row.get("ground_truth_id", record.get("label_id")),
                predicted_label_id,
            )
        )
    resolved_metrics = None
    if resolved_pairs:
        resolved_metrics = compute_mhstigma_metrics(
            y_true=[item[0] for item in resolved_pairs],
            y_pred=[item[1] for item in resolved_pairs],
            id_to_label=ID_TO_LABEL,
        )
    checkpoint_dir = artifacts.get("checkpoint_dir") or artifacts.get("load_checkpoint_dir")

    return {
        "metadata": {
            "mhstigma_repo_dir": os.path.abspath(args.mhstigma_repo_dir),
            "input_mode": args.mhstigma_input_mode,
            "split_mode": args.mhstigma_split_mode,
            "small_model_name_or_path": args.mhstigma_small_model_name_or_path,
            "model_mode": "hierarchical",
            "hierarchical_fusion_mode": build_hierarchical_fusion_mode(args),
            "route_mode": "supervised_router",
            "checkpoint_dir": checkpoint_dir,
            "load_checkpoint_dir": artifacts["load_checkpoint_dir"],
            "supervised_router_checkpoint": (
                supervised_router_artifacts.get("artifact_paths", {}) or {}
            ).get("checkpoint"),
            "supervised_router_artifact_paths": supervised_router_artifacts.get("artifact_paths"),
            "small_label_agent_model": getattr(args, "mhstigma_small_label_agent_model", None),
            "codebook_agent_model": getattr(args, "mhstigma_codebook_agent_model", None),
            "judge_model": getattr(args, "mhstigma_judge_model", None) or getattr(args, "mhstigma_large_model", None),
            "small_direct_threshold": getattr(args, "mhstigma_small_direct_threshold", None),
            "train_examples": len(artifacts["train_records"]),
            "val_examples": len(artifacts["val_records"]),
            "test_examples": len(artifacts["test_records"]),
            "trained_this_run": artifacts["trained_this_run"],
            "route_refresh_rounds": len(route_refresh_rounds),
            "train_route_positive_ratio": supervised_router_metrics.get("train_route_positive_ratio"),
            "val_route_positive_ratio": supervised_router_metrics.get("val_route_positive_ratio"),
            "small_label_cache_hits": supervised_router_metrics.get("small_label_cache_hits"),
            "small_label_cache_misses": supervised_router_metrics.get("small_label_cache_misses"),
            "codebook_cache_hits": supervised_router_metrics.get("codebook_cache_hits"),
            "codebook_cache_misses": supervised_router_metrics.get("codebook_cache_misses"),
            "judge_cache_hits": supervised_router_metrics.get("judge_cache_hits"),
            "judge_cache_misses": supervised_router_metrics.get("judge_cache_misses"),
            "seed": args.seed,
        },
        "metrics": metrics,
        "route_stats": route_stats,
        "raw_metrics": metrics,
        "resolved_metrics": resolved_metrics,
        "routed_prediction_rows": routed_prediction_rows,
    }


def collect_mhstigma_phase2_results(args):
    artifacts = train_or_load_small_classifier(args)
    prediction_output = artifacts["trainer"].predict(artifacts["test_dataset"])

    unpacked_predictions = unpack_prediction_output(prediction_output.predictions)
    logits = unpacked_predictions["logits"]
    probabilities, uncertainty = uncertainty_from_logits(logits)
    prediction_rows = build_prediction_rows(
        artifacts["test_records"],
        logits,
        probabilities,
        uncertainty,
        fused_states={
            "h_fused": unpacked_predictions.get("h_fused"),
            "route_logits": unpacked_predictions.get("route_logits"),
            "route_probs": unpacked_predictions.get("route_probs"),
        },
    )
    metrics_payload = build_phase2_metrics_payload(args, artifacts, prediction_rows)
    routed_prediction_rows = metrics_payload.get("routed_prediction_rows", prediction_rows)

    return {
        "artifacts": artifacts,
        "prediction_rows": routed_prediction_rows,
        "metrics_payload": metrics_payload,
    }


def save_small_stage_outputs(args, prediction_rows, metrics_payload, stage="phase2"):
    paths = get_stage_output_paths(args, stage)
    write_jsonl(paths["predictions"], prediction_rows)
    write_json(paths["metrics"], metrics_payload)
    return paths


def save_phase2_outputs(args, prediction_rows, metrics_payload):
    return save_small_stage_outputs(args, prediction_rows, metrics_payload, stage="phase2")


def run_mhstigma_small_pipeline(args):
    phase2_results = collect_mhstigma_phase2_results(args)
    paths = save_small_stage_outputs(
        args,
        phase2_results["prediction_rows"],
        phase2_results["metrics_payload"],
        stage="phase2",
    )
    summary_row = build_phase2_summary_row(
        phase2_results["metrics_payload"],
        metrics_artifact=os.path.basename(paths["metrics"]),
    )
    write_stage_summary(
        args,
        [summary_row],
    )
    return phase2_results["metrics_payload"]
