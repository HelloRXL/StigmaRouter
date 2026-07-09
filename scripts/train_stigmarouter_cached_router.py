#!/usr/bin/env python
"""Train the supervised router head from cached SRW-vs-default route targets."""

import argparse
import json
import sys

from data.mhstigma import DEFAULT_REPO_DIR
from model.stigmarouter_route_targets import (
    ROUTE_TARGET_POLICIES,
    apply_route_target_policy,
    read_jsonl,
)
from model.small_classifier import (
    run_cached_mhstigma_supervised_router_training,
    train_or_load_small_classifier,
)


def train_cached_router(args):
    train_route_rows = apply_route_target_policy(
        read_jsonl(args.cached_route_targets_train),
        args.cached_route_target_policy,
    )
    val_route_rows = apply_route_target_policy(
        read_jsonl(args.cached_route_targets_val),
        args.cached_route_target_policy,
    )
    artifacts = train_or_load_small_classifier(args)
    artifacts = run_cached_mhstigma_supervised_router_training(
        args=args,
        artifacts=artifacts,
        train_route_rows=train_route_rows,
        val_route_rows=val_route_rows,
    )
    return artifacts["supervised_router_artifacts"]


def _parse_args():
    extra_parser = argparse.ArgumentParser(add_help=False)
    extra_parser.add_argument("--cached-route-targets-train", default="")
    extra_parser.add_argument("--cached-route-targets-val", default="")
    extra_parser.add_argument(
        "--cached-route-target-policy",
        default="srw_only_correct",
        choices=ROUTE_TARGET_POLICIES,
    )
    extra_args, remaining = extra_parser.parse_known_args()

    from main import get_args

    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *remaining]
        args = get_args()
    finally:
        sys.argv = original_argv

    if not extra_args.cached_route_targets_train or not extra_args.cached_route_targets_val:
        extra_parser.error("--cached-route-targets-train and --cached-route-targets-val are required.")

    args.cached_route_targets_train = extra_args.cached_route_targets_train
    args.cached_route_targets_val = extra_args.cached_route_targets_val
    args.cached_route_target_policy = extra_args.cached_route_target_policy
    if not getattr(args, "mhstigma_repo_dir", ""):
        args.mhstigma_repo_dir = DEFAULT_REPO_DIR
    return args


def main():
    artifacts = train_cached_router(_parse_args())
    print(json.dumps(artifacts["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
