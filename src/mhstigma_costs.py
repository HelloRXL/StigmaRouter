"""Per-agent cost instrumentation for CGA inference."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class AgentCallResult:
    text: str
    usage: Mapping[str, Any] | None = None
    retry_count: int = 0


@dataclass(frozen=True)
class CallCostRecord:
    role: str
    sample_id: str
    model_id: str
    input_tokens: int | None
    output_tokens: int | None
    latency_seconds: float
    retry_count: int
    parse_success: bool
    gpu_memory_bytes: int | None
    estimated: bool
    token_count_method: str


def _usage_token_count(
    usage: Mapping[str, Any] | None,
    *keys: str,
) -> int | None:
    if not usage:
        return None
    for key in keys:
        value = usage.get(key)
        if value is not None:
            return int(value)
    return None


def _default_parse_success(role: str, text: str) -> bool:
    del role
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        json.loads(stripped)
        return True
    except (TypeError, ValueError, json.JSONDecodeError):
        return False


def nvidia_smi_gpu_memory_reader() -> int | None:
    commands = (
        [
            "nvidia-smi",
            "--query-compute-apps=used_memory",
            "--format=csv,noheader,nounits",
        ],
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
    )
    for command in commands:
        try:
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            continue
        values = []
        for line in completed.stdout.splitlines():
            text = line.strip()
            if not text:
                continue
            try:
                values.append(float(text))
            except ValueError:
                continue
        if values:
            return int(sum(values) * 1024 * 1024)
    return None


def default_gpu_memory_reader() -> int | None:
    try:
        import torch

        if torch.cuda.is_available():
            allocated = int(torch.cuda.max_memory_allocated())
            if allocated > 0:
                return allocated
    except ImportError:
        pass
    return nvidia_smi_gpu_memory_reader()


def _reset_gpu_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def build_exact_token_counter(
    tokenizer_path: str | Path,
) -> Callable[[str], int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), use_fast=True)

    def count(text: str) -> int:
        return len(
            tokenizer.encode(
                str(text or ""),
                add_special_tokens=False,
            )
        )

    return count


class CostTracker:
    def __init__(self, output_dir: str | Path, *, reset: bool = True):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.calls_path = self.output_dir / "cost_calls.jsonl"
        self.summary_path = self.output_dir / "cost_summary.json"
        self.records: list[CallCostRecord] = []
        if reset:
            self.calls_path.unlink(missing_ok=True)
            self.summary_path.unlink(missing_ok=True)

    def record(self, record: CallCostRecord) -> None:
        self.records.append(record)
        with self.calls_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record), ensure_ascii=False, sort_keys=True) + "\n")

    def summary(self) -> dict[str, Any]:
        latencies = [record.latency_seconds for record in self.records]
        sorted_latencies = sorted(latencies)
        p95_index = (
            max(0, math.ceil(0.95 * len(sorted_latencies)) - 1)
            if sorted_latencies
            else 0
        )
        parse_successes = sum(record.parse_success for record in self.records)
        input_tokens = [
            record.input_tokens
            for record in self.records
            if record.input_tokens is not None
        ]
        output_tokens = [
            record.output_tokens
            for record in self.records
            if record.output_tokens is not None
        ]
        gpu_memory = [
            record.gpu_memory_bytes
            for record in self.records
            if record.gpu_memory_bytes is not None
        ]
        return {
            "total_calls": len(self.records),
            "total_input_tokens": sum(input_tokens),
            "total_output_tokens": sum(output_tokens),
            "token_counted_calls": sum(
                record.input_tokens is not None and record.output_tokens is not None
                for record in self.records
            ),
            "estimated_token_calls": sum(record.estimated for record in self.records),
            "total_retries": sum(record.retry_count for record in self.records),
            "parse_success_rate": (
                parse_successes / len(self.records) if self.records else 0.0
            ),
            "median_latency_seconds": (
                statistics.median(latencies) if latencies else 0.0
            ),
            "p95_latency_seconds": (
                sorted_latencies[p95_index] if sorted_latencies else 0.0
            ),
            "peak_gpu_memory_bytes": max(gpu_memory) if gpu_memory else None,
        }

    def write_summary(self) -> dict[str, Any]:
        summary = self.summary()
        self.summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return summary


class InstrumentedAgentClient:
    def __init__(
        self,
        client: Callable[[str, str, Any], str | AgentCallResult],
        *,
        tracker: CostTracker,
        sample_id: str,
        model_id: str,
        token_counter: Callable[[str], int] | None = None,
        parse_success_fn: Callable[[str, str], bool] = _default_parse_success,
        gpu_memory_reader: Callable[[], int | None] = default_gpu_memory_reader,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.client = client
        self.tracker = tracker
        self.sample_id = str(sample_id)
        self.model_id = str(model_id)
        self.token_counter = token_counter
        self.parse_success_fn = parse_success_fn
        self.gpu_memory_reader = gpu_memory_reader
        self.clock = clock

    def __call__(self, role: str, prompt: str, args: Any) -> str:
        _reset_gpu_peak()
        started = self.clock()
        result = self.client(role, prompt, args)
        latency_seconds = self.clock() - started

        if isinstance(result, AgentCallResult):
            text = result.text
            usage = result.usage
            retry_count = int(result.retry_count)
        else:
            text = str(result)
            usage = None
            retry_count = 0

        input_tokens = _usage_token_count(
            usage,
            "prompt_tokens",
            "input_tokens",
        )
        output_tokens = _usage_token_count(
            usage,
            "completion_tokens",
            "output_tokens",
        )
        estimated = False
        token_count_method = "api_usage"
        if input_tokens is None or output_tokens is None:
            estimated = True
            if self.token_counter is not None:
                input_tokens = self.token_counter(prompt)
                output_tokens = self.token_counter(text)
                token_count_method = "exact_tokenizer_offline"
            else:
                token_count_method = "unavailable"

        record = CallCostRecord(
            role=str(role),
            sample_id=self.sample_id,
            model_id=self.model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_seconds=float(latency_seconds),
            retry_count=retry_count,
            parse_success=bool(self.parse_success_fn(role, text)),
            gpu_memory_bytes=self.gpu_memory_reader(),
            estimated=estimated,
            token_count_method=token_count_method,
        )
        self.tracker.record(record)
        return text
