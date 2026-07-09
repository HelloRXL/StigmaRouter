#!/usr/bin/env python
"""Export frozen small-model predictions for MHStigma train/val/test splits."""

import argparse
import sys
from pathlib import Path

from data.mhstigma import DEFAULT_REPO_DIR
from mhstigma_outputs import write_json, write_jsonl
from model.small_classifier import (
    predict_prediction_rows_for_dataset,
    train_or_load_small_classifier,
)


def _with_split_fields(rows, split_name):
    indexed_rows = []
    for sample_index, row in enumerate(rows):
        item = dict(row)
        item["sample_index"] = sample_index
        item["split"] = split_name
        indexed_rows.append(item)
    return indexed_rows


def export_small_split_predictions(args):
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    artifacts = train_or_load_small_classifier(args)
    requested_splits = {
        split.strip()
        for split in str(getattr(args, "splits", "train,val,test")).split(",")
        if split.strip()
    }
    split_specs = [
        (split_name, artifacts[f"{split_name}_dataset"], artifacts[f"{split_name}_records"])
        for split_name in ("train", "val", "test")
        if split_name in requested_splits
    ]
    if not split_specs:
        raise ValueError("--splits must include at least one of: train,val,test")

    paths = {}
    splits = {}
    for split_name, dataset, records in split_specs:
        rows = predict_prediction_rows_for_dataset(artifacts["trainer"], dataset, records)
        rows = _with_split_fields(rows, split_name)
        path = output_dir / f"small_predictions_{split_name}.jsonl"
        write_jsonl(str(path), rows)
        paths[split_name] = str(path)
        splits[split_name] = {"samples": len(rows)}

    summary = {"paths": paths, "splits": splits}
    write_json(str(output_dir / "small_prediction_summary.json"), summary)
    return summary


def _parse_args():
    extra_parser = argparse.ArgumentParser(add_help=False)
    extra_parser.add_argument(
        "--output",
        default="out/mhstigma_small_split_predictions",
        help="Directory for small_predictions_{train,val,test}.jsonl.",
    )
    extra_parser.add_argument(
        "--splits",
        default="train,val,test",
        help="Comma-separated splits to export: train,val,test.",
    )
    extra_args, remaining = extra_parser.parse_known_args()

    from main import get_args

    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *remaining]
        args = get_args()
    finally:
        sys.argv = original_argv

    args.output = extra_args.output
    args.splits = extra_args.splits
    if not getattr(args, "mhstigma_repo_dir", ""):
        args.mhstigma_repo_dir = DEFAULT_REPO_DIR
    return args


def main():
    summary = export_small_split_predictions(_parse_args())
    print(f"Saved small split predictions to: {summary['paths']}")


if __name__ == "__main__":
    main()
