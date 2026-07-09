#!/usr/bin/env python
"""Build cached route targets from small-model and SRW prediction files."""

import argparse
import json
from pathlib import Path

from model.stigmarouter_route_targets import (
    ROUTE_TARGET_POLICIES,
    build_srw_route_target_rows,
    read_jsonl,
    summarize_route_targets,
    write_jsonl,
)


def build_route_targets_from_files(
    small_predictions,
    srw_predictions,
    output,
    split_name=None,
    allow_srw_subset=False,
    route_target_policy="srw_only_correct",
):
    rows = build_srw_route_target_rows(
        read_jsonl(small_predictions),
        read_jsonl(srw_predictions),
        split_name=split_name,
        allow_srw_subset=allow_srw_subset,
        route_target_policy=route_target_policy,
    )
    output_path = Path(output)
    write_jsonl(str(output_path), rows)
    summary = summarize_route_targets(rows)
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"rows": rows, "summary": summary, "output": str(output_path), "summary_path": str(summary_path)}


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--small-predictions", required=True)
    parser.add_argument("--srw-predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="")
    parser.add_argument(
        "--allow-srw-subset",
        action="store_true",
        help="Allow the SRW file to contain a subset of the small prediction sample_index values.",
    )
    parser.add_argument(
        "--route-target-policy",
        default="srw_only_correct",
        choices=ROUTE_TARGET_POLICIES,
        help="How to convert cached small-vs-SRW correctness into supervised router labels.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    result = build_route_targets_from_files(
        small_predictions=args.small_predictions,
        srw_predictions=args.srw_predictions,
        output=args.output,
        split_name=args.split or None,
        allow_srw_subset=args.allow_srw_subset,
        route_target_policy=args.route_target_policy,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
