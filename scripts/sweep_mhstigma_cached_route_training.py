#!/usr/bin/env python
"""Train and evaluate a small grid of cached MHStigma route heads."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


NO_VALUE_FLAGS_TO_STRIP = {"--mhstigma_reset_supervised_router_head"}
VALUE_FLAGS_TO_STRIP = {
    "--mhstigma_small_checkpoint_dir",
    "--mhstigma_supervised_router_checkpoint_path",
}


def parse_float_grid(text):
    return [float(item.strip()) for item in str(text or "").split(",") if item.strip()]


def parse_str_grid(text):
    return [item.strip() for item in str(text or "").split(",") if item.strip()]


def build_sweep_configs(
    route_head_types,
    candidate_max_probs,
    harm_negative_loss_weights,
    route_loss_types,
    focal_gamma_negs,
    calibration_loss_weights,
):
    configs = []
    for route_head_type in route_head_types:
        for candidate_max_prob in candidate_max_probs:
            for harm_weight in harm_negative_loss_weights:
                for loss_type in route_loss_types:
                    normalized_loss_type = str(loss_type).strip().lower()
                    gamma_values = [None] if normalized_loss_type == "bce" else focal_gamma_negs
                    for gamma_neg in gamma_values:
                        for calibration_weight in calibration_loss_weights:
                            configs.append(
                                {
                                    "route_head_type": str(route_head_type).strip().lower(),
                                    "candidate_max_prob": float(candidate_max_prob),
                                    "harm_negative_loss_weight": float(harm_weight),
                                    "route_loss_type": normalized_loss_type,
                                    "route_focal_gamma_neg": None if gamma_neg is None else float(gamma_neg),
                                    "route_calibration_loss_weight": float(calibration_weight),
                                }
                            )
    return configs


def _slug_float(value):
    text = f"{float(value):g}".replace(".", "p")
    return text.replace("-", "m")


def config_tag(config):
    parts = [
        config["route_head_type"],
        f"c{_slug_float(config['candidate_max_prob'])}",
        f"h{_slug_float(config['harm_negative_loss_weight'])}",
        config["route_loss_type"].replace("asymmetric_focal", "focal"),
    ]
    if config["route_focal_gamma_neg"] is not None:
        parts.append(f"g{_slug_float(config['route_focal_gamma_neg'])}")
    if config["route_calibration_loss_weight"]:
        parts.append(f"cal{_slug_float(config['route_calibration_loss_weight'])}")
    return "_".join(parts)


def strip_no_value_flags(args, flags):
    return [arg for arg in args if arg not in flags]


def strip_export_overrides(args):
    stripped = []
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg in NO_VALUE_FLAGS_TO_STRIP:
            continue
        if arg in VALUE_FLAGS_TO_STRIP:
            skip_next = True
            continue
        stripped.append(arg)
    return stripped


def _pythonpath_env(repo_root):
    env = os.environ.copy()
    src_path = str(Path(repo_root) / "src")
    current = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_path if not current else f"{src_path}{os.pathsep}{current}"
    return env


def _route_config_args(config, include_training_only=True):
    args = [
        "--mhstigma_route_head_type",
        config["route_head_type"],
        "--mhstigma_route_candidate_max_prob",
        str(config["candidate_max_prob"]),
        "--mhstigma_route_loss_type",
        config["route_loss_type"],
        "--mhstigma_route_calibration_loss_weight",
        str(config["route_calibration_loss_weight"]),
    ]
    if config["route_focal_gamma_neg"] is not None:
        args.extend(["--mhstigma_route_focal_gamma_neg", str(config["route_focal_gamma_neg"])])
    if include_training_only:
        args.extend(
            [
                "--mhstigma_route_harm_negative_loss_weight",
                str(config["harm_negative_loss_weight"]),
            ]
        )
    return args


def build_commands_for_config(
    config,
    repo_root,
    output_root,
    run_name,
    cached_route_targets_train,
    cached_route_targets_val,
    cached_route_target_policy,
    route_rows_test,
    remaining_args,
    policy_route_thresholds,
    policy_candidate_max_probs,
    policy_mas_confidence_mins,
    policy_evidence_strength_mins,
    splits,
    reset_router_head=True,
):
    repo_root = Path(repo_root)
    output_root = Path(output_root)
    prediction_dir = output_root / run_name / "split_predictions"
    policy_dir = output_root / run_name / "policy_sweep"
    export_remaining_args = strip_export_overrides(remaining_args)

    train_cmd = [
        sys.executable,
        str(repo_root / "scripts" / "train_stigmarouter_cached_router.py"),
        "--cached-route-targets-train",
        str(cached_route_targets_train),
        "--cached-route-targets-val",
        str(cached_route_targets_val),
        "--cached-route-target-policy",
        cached_route_target_policy,
        *remaining_args,
        "--mhstigma_run_name",
        run_name,
        *_route_config_args(config, include_training_only=True),
    ]
    if reset_router_head:
        train_cmd.append("--mhstigma_reset_supervised_router_head")

    export_cmd = [
        sys.executable,
        str(repo_root / "scripts" / "export_mhstigma_small_split_predictions.py"),
        "--output",
        str(prediction_dir),
        "--splits",
        splits,
        *export_remaining_args,
        "--mhstigma_run_name",
        run_name,
        *_route_config_args(config, include_training_only=False),
    ]

    policy_cmd = [
        sys.executable,
        str(repo_root / "scripts" / "sweep_mhstigma_offline_route_policy.py"),
        "--small-predictions-val",
        str(prediction_dir / "small_predictions_val.jsonl"),
        "--route-rows-val",
        str(cached_route_targets_val),
        "--output-dir",
        str(policy_dir),
        "--route-thresholds",
        policy_route_thresholds,
        "--candidate-max-probs",
        policy_candidate_max_probs,
        "--mas-confidence-mins",
        policy_mas_confidence_mins,
        "--evidence-strength-mins",
        policy_evidence_strength_mins,
    ]
    if route_rows_test:
        policy_cmd.extend(
            [
                "--small-predictions-test",
                str(prediction_dir / "small_predictions_test.jsonl"),
                "--route-rows-test",
                str(route_rows_test),
            ]
        )
    return {
        "train": train_cmd,
        "export": export_cmd,
        "policy": policy_cmd,
        "prediction_dir": str(prediction_dir),
        "policy_dir": str(policy_dir),
    }


def run_command(command, repo_root):
    subprocess.run(command, cwd=repo_root, env=_pythonpath_env(repo_root), check=True)


def _read_policy_summary(policy_dir):
    with (Path(policy_dir) / "offline_route_policy_sweep_summary.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def _summary_row(config, run_name, commands):
    summary = _read_policy_summary(commands["policy_dir"])
    best = summary.get("best_selection", {})
    test = summary.get("test_metrics", {})
    return {
        "run_name": run_name,
        "route_head_type": config["route_head_type"],
        "candidate_max_prob": config["candidate_max_prob"],
        "harm_negative_loss_weight": config["harm_negative_loss_weight"],
        "route_loss_type": config["route_loss_type"],
        "route_focal_gamma_neg": config["route_focal_gamma_neg"],
        "route_calibration_loss_weight": config["route_calibration_loss_weight"],
        "val_route_threshold": best.get("route_threshold"),
        "val_accuracy": best.get("val_accuracy"),
        "val_macro_f1": best.get("val_macro_f1"),
        "val_weighted_f1": best.get("val_weighted_f1"),
        "val_recover": best.get("val_recover"),
        "val_harm": best.get("val_harm"),
        "val_net_gain": best.get("val_net_gain"),
        "val_routed": best.get("val_routed"),
        "test_accuracy": test.get("accuracy"),
        "test_macro_f1": test.get("macro_f1"),
        "test_weighted_f1": test.get("weighted_f1"),
        "test_recover": test.get("recover"),
        "test_harm": test.get("harm"),
        "test_net_gain": test.get("net_gain"),
        "test_routed": test.get("routed"),
        "policy_dir": commands["policy_dir"],
        "prediction_dir": commands["prediction_dir"],
    }


def _metric_value(row, key):
    value = row.get(key)
    return float(value) if value is not None and value != "" else float("-inf")


def sort_summary_rows(rows):
    return sorted(
        rows,
        key=lambda row: (
            _metric_value(row, "val_macro_f1"),
            _metric_value(row, "val_accuracy"),
            _metric_value(row, "val_net_gain"),
            -_metric_value(row, "val_harm"),
            -_metric_value(row, "val_routed"),
        ),
        reverse=True,
    )


def write_summary(output_root, rows, dry_run_commands=None):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = sort_summary_rows(rows)
    fieldnames = [
        "run_name",
        "route_head_type",
        "candidate_max_prob",
        "harm_negative_loss_weight",
        "route_loss_type",
        "route_focal_gamma_neg",
        "route_calibration_loss_weight",
        "val_route_threshold",
        "val_accuracy",
        "val_macro_f1",
        "val_weighted_f1",
        "val_recover",
        "val_harm",
        "val_net_gain",
        "val_routed",
        "test_accuracy",
        "test_macro_f1",
        "test_weighted_f1",
        "test_recover",
        "test_harm",
        "test_net_gain",
        "test_routed",
        "policy_dir",
        "prediction_dir",
    ]
    with (output_root / "cached_route_training_sweep_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    payload = {"rows": rows, "best_by_validation": rows[0] if rows else None}
    if dry_run_commands is not None:
        payload["dry_run_commands"] = dry_run_commands
    with (output_root / "cached_route_training_sweep_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return payload


def run_sweep(args, remaining_args):
    repo_root = Path(__file__).resolve().parents[1]
    configs = build_sweep_configs(
        route_head_types=parse_str_grid(args.route_head_types),
        candidate_max_probs=parse_float_grid(args.candidate_max_probs),
        harm_negative_loss_weights=parse_float_grid(args.harm_negative_loss_weights),
        route_loss_types=parse_str_grid(args.route_loss_types),
        focal_gamma_negs=parse_float_grid(args.focal_gamma_negs),
        calibration_loss_weights=parse_float_grid(args.calibration_loss_weights),
    )
    output_root = Path(args.output_root)
    rows = []
    dry_run_commands = []
    for config in configs:
        run_name = f"{args.run_name_prefix}_{config_tag(config)}"
        commands = build_commands_for_config(
            config=config,
            repo_root=repo_root,
            output_root=output_root,
            run_name=run_name,
            cached_route_targets_train=args.cached_route_targets_train,
            cached_route_targets_val=args.cached_route_targets_val,
            cached_route_target_policy=args.cached_route_target_policy,
            route_rows_test=args.route_rows_test,
            remaining_args=remaining_args,
            policy_route_thresholds=args.policy_route_thresholds,
            policy_candidate_max_probs=args.policy_candidate_max_probs,
            policy_mas_confidence_mins=args.policy_mas_confidence_mins,
            policy_evidence_strength_mins=args.policy_evidence_strength_mins,
            splits=args.splits,
            reset_router_head=not args.no_reset_router_head,
        )
        if args.dry_run:
            dry_run_commands.append({"run_name": run_name, **{key: value for key, value in commands.items() if key in {"train", "export", "policy"}}})
            rows.append({"run_name": run_name, **config, "policy_dir": commands["policy_dir"], "prediction_dir": commands["prediction_dir"]})
            continue
        run_command(commands["train"], repo_root)
        run_command(commands["export"], repo_root)
        run_command(commands["policy"], repo_root)
        rows.append(_summary_row(config, run_name, commands))
    return write_summary(output_root, rows, dry_run_commands if args.dry_run else None)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached-route-targets-train", required=True)
    parser.add_argument("--cached-route-targets-val", required=True)
    parser.add_argument("--route-rows-test", default="")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--run-name-prefix", default="route_train_sweep")
    parser.add_argument("--cached-route-target-policy", default="safe_non_to_stigma")
    parser.add_argument("--route-head-types", default="confidence_linear_hfused")
    parser.add_argument("--candidate-max-probs", default="0.9,0.95,1.0")
    parser.add_argument("--harm-negative-loss-weights", default="1.0,4.0")
    parser.add_argument("--route-loss-types", default="bce,asymmetric_focal")
    parser.add_argument("--focal-gamma-negs", default="2.0,4.0")
    parser.add_argument("--calibration-loss-weights", default="0.0")
    parser.add_argument("--policy-route-thresholds", default="auto")
    parser.add_argument("--policy-candidate-max-probs", default="none")
    parser.add_argument("--policy-mas-confidence-mins", default="0.0")
    parser.add_argument("--policy-evidence-strength-mins", default="weak")
    parser.add_argument("--splits", default="val,test")
    parser.add_argument("--no-reset-router-head", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args, remaining = parser.parse_known_args()
    return args, remaining


def main():
    args, remaining = parse_args()
    summary = run_sweep(args, remaining)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
