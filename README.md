# StigmaRouter

StigmaRouter is a research codebase for MHStigma classification with a
lightweight classifier, an SRW multi-agent system, a maintained Manual
playbook, and a supervised routing policy.

The main pipeline is:

```text
RoBERTa classifier
  -> SRW reviewer
  -> MiniLM Manual retrieval and maintenance
  -> route target construction
  -> supervised route head
  -> validation-only policy selection
  -> frozen test evaluation
```

## What is included

```text
src/                 Core MHStigma data, classifier, MAS, Manual, and router code
prompts/mhstigma/    SRW and baseline prompt templates
scripts/             Core training, export, route-target, and sweep utilities
configs/             Method and policy configuration snippets
experiments/         Experiment descriptors
tests/               Unit tests for routing, Manual retrieval, and core utilities
```

Large model checkpoints, corpora, experiment outputs, and paper drafts are not
tracked in this repository.

## Default Manual retrieval

The maintained Manual uses MiniLM semantic similarity by default:

- retrieval mode: `minilm_embedding`
- maintenance similarity mode: `minilm_embedding`
- default embedding model: `sentence-transformers/all-MiniLM-L6-v2`

You can override the embedding model with:

```bash
export MHSTIGMA_PLAYBOOK_EMBEDDING_MODEL=/path/to/all-MiniLM-L6-v2
```

If needed, force the embedding device with:

```bash
export MHSTIGMA_PLAYBOOK_EMBEDDING_DEVICE=cuda:1
```

Leaving `MHSTIGMA_PLAYBOOK_EMBEDDING_DEVICE` unset lets
`sentence-transformers` choose the device automatically.

## Installation

Create an environment with Python 3.10+ and install the project dependencies:

```bash
pip install -r requirements.txt
```

For local development, set:

```bash
export PYTHONPATH=src:.
```

## Running tests

```bash
PYTHONPATH=src:. pytest tests
```

For a quick smoke test of the MiniLM Manual path:

```bash
PYTHONPATH=src:. pytest \
  tests/mhstigma/test_mas_playbook_retrieval.py \
  tests/mhstigma/test_mas_playbook_maintenance_embedding.py \
  tests/mhstigma/test_srw_flow_maintenance.py \
  tests/mhstigma/test_manual_controls.py \
  tests/mhstigma/test_stigmarouter_srw_debug_resume.py
```

## Data

The code expects the Mental Health Stigma Interview Corpus to be available
locally. Pass the corpus path with `--repo-dir` / `--mhstigma_repo_dir` or set
the corresponding experiment configuration in your own environment.

## End-to-end StigmaRouter pipeline

The public workflow script follows the module names used in the paper:
default RoBERTa classifier, Stigma Reasoning Workflow (SRW), Stigma Experience
Manual, Confidence-Aware Router (CAR), and validation-selected routing policy.

Preview the commands without running them:

```bash
bash scripts/run_stigmarouter_core_pipeline.sh \
  --repo-dir /path/to/Mental-Health-Stigma-Interview-Corpus-main \
  --dry-run
```

Run the full workflow:

```bash
bash scripts/run_stigmarouter_core_pipeline.sh \
  --repo-dir /path/to/Mental-Health-Stigma-Interview-Corpus-main \
  --output-root out/stigmarouter_core_pipeline \
  --api-base http://127.0.0.1:8000/v1 \
  --api-key 1 \
  --model mhstigma-vllm \
  --embedding-model sentence-transformers/all-MiniLM-L6-v2
```

## Common utilities

Export frozen small-model predictions:

```bash
PYTHONPATH=src:. python scripts/export_mhstigma_small_split_predictions.py \
  --output out/mhstigma_small_split_predictions \
  --splits train,val,test \
  --mhstigma_repo_dir /path/to/Mental-Health-Stigma-Interview-Corpus-main
```

Build route targets from small-model and SRW predictions:

```bash
PYTHONPATH=src:. python scripts/build_stigmarouter_route_targets.py \
  --small-predictions out/small_predictions_test.jsonl \
  --srw-predictions out/srw_predictions_test.jsonl \
  --output out/route_targets_test.jsonl \
  --split test \
  --route-target-policy safe_non_to_stigma
```

Run an offline route policy sweep:

```bash
PYTHONPATH=src:. python scripts/sweep_mhstigma_offline_route_policy.py \
  --small-predictions-val out/small_predictions_val.jsonl \
  --route-rows-val out/route_targets_val.jsonl \
  --small-predictions-test out/small_predictions_test.jsonl \
  --route-rows-test out/route_targets_test.jsonl \
  --output-dir out/offline_route_policy_sweep
```

## Reproducibility note

Validation is used for policy selection. Test evaluation should use exactly one
frozen policy selected on validation data.
