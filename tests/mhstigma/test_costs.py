import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mhstigma_costs import (
    AgentCallResult,
    CostTracker,
    InstrumentedAgentClient,
    nvidia_smi_gpu_memory_reader,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_instrumented_client_records_reliable_api_usage(tmp_path):
    tracker = CostTracker(tmp_path)
    clock_values = iter([10.0, 10.25])
    client = InstrumentedAgentClient(
        lambda role, prompt, args: AgentCallResult(
            text='{"ok": true}',
            usage={"prompt_tokens": 11, "completion_tokens": 4},
            retry_count=2,
        ),
        tracker=tracker,
        sample_id="sample-1",
        model_id="Qwen3-27B",
        parse_success_fn=lambda role, text: json.loads(text)["ok"],
        gpu_memory_reader=lambda: 123456,
        clock=lambda: next(clock_values),
    )

    raw = client("FinalEvaluator", "prompt text", SimpleNamespace())
    record = tracker.records[0]

    assert raw == '{"ok": true}'
    assert record.role == "FinalEvaluator"
    assert record.sample_id == "sample-1"
    assert record.model_id == "Qwen3-27B"
    assert record.input_tokens == 11
    assert record.output_tokens == 4
    assert record.latency_seconds == pytest.approx(0.25)
    assert record.retry_count == 2
    assert record.parse_success is True
    assert record.gpu_memory_bytes == 123456
    assert record.estimated is False
    assert record.token_count_method == "api_usage"


def test_missing_usage_uses_exact_tokenizer_counter_and_marks_estimated(tmp_path):
    tracker = CostTracker(tmp_path)
    client = InstrumentedAgentClient(
        lambda role, prompt, args: "three four five",
        tracker=tracker,
        sample_id="sample-2",
        model_id="Qwen3-14B",
        token_counter=lambda text: len(text.split()),
        clock=iter([1.0, 1.5]).__next__,
    )

    client("EvidenceExtractor", "one two", SimpleNamespace())
    record = tracker.records[0]

    assert record.input_tokens == 2
    assert record.output_tokens == 3
    assert record.estimated is True
    assert record.token_count_method == "exact_tokenizer_offline"


def test_cost_tracker_writes_calls_and_summary(tmp_path):
    tracker = CostTracker(tmp_path)
    for index, latency in enumerate((0.1, 0.2, 0.4)):
        client = InstrumentedAgentClient(
            lambda role, prompt, args: AgentCallResult(
                text="{}",
                usage={"prompt_tokens": 2, "completion_tokens": 1},
            ),
            tracker=tracker,
            sample_id=f"sample-{index}",
            model_id="fixture",
            parse_success_fn=lambda role, text: True,
            clock=iter([0.0, latency]).__next__,
        )
        client("Role", "prompt", SimpleNamespace())

    summary = tracker.write_summary()

    assert summary["total_calls"] == 3
    assert summary["total_input_tokens"] == 6
    assert summary["total_output_tokens"] == 3
    assert summary["median_latency_seconds"] == pytest.approx(0.2)
    assert summary["p95_latency_seconds"] == pytest.approx(0.4)
    assert summary["parse_success_rate"] == 1.0
    assert (tmp_path / "cost_calls.jsonl").exists()
    assert (tmp_path / "cost_summary.json").exists()


def test_mas_debug_cli_exposes_opt_in_cost_arguments():
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"
    completed = subprocess.run(
        [sys.executable, "scripts/run_stigmarouter_srw_debug.py", "--help"],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--cost-output" in completed.stdout
    assert "--tokenizer-path" in completed.stdout


def test_nvidia_smi_reader_captures_external_vllm_process_memory(monkeypatch):
    completed = SimpleNamespace(stdout="1024\n2048\n")
    monkeypatch.setattr(
        "mhstigma_costs.subprocess.run",
        lambda *args, **kwargs: completed,
    )

    assert nvidia_smi_gpu_memory_reader() == 3 * 1024 * 1024 * 1024
