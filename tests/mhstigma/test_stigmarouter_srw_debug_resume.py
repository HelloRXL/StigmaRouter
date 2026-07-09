import json
from argparse import Namespace

from scripts.run_stigmarouter_srw_debug import (
    AGENT_MAX_TOKENS,
    _load_completed_summary,
    _load_existing_cost_records,
)


def _args(tmp_path):
    return Namespace(
        output=str(tmp_path),
        sample_index=0,
        split="val",
        _batch_multiple=True,
        resume_completed=True,
        freeze_playbook=True,
    )


def _record():
    return {
        "participant_id": "p1",
        "question_type": "help",
        "label_text": "Non-stigmatized",
    }


def test_resume_loads_only_a_complete_matching_debug_result(tmp_path):
    path = tmp_path / "srw_debug_val_0.json"
    path.write_text(
        json.dumps(
            {
                "record": {
                    "split": "val",
                    "sample_index": 0,
                    "participant_id": "p1",
                    "gold_label": "Non-stigmatized",
                    "question_type": "help",
                },
                "manual_selection": None,
                "result": {
                    "mas_trace": {
                        "final_label": "Non-stigmatized",
                        "playbook_bullet_ids_provided": ["R1"],
                        "playbook_bullet_ids_used": ["R1"],
                    },
                    "curator_ops": [],
                },
            }
        ),
        encoding="utf-8",
    )

    summary = _load_completed_summary(_args(tmp_path), _record(), 0)

    assert summary["final_label"] == "Non-stigmatized"
    assert summary["correct"] is True
    assert summary["used_rule_ids"] == ["R1"]
    assert summary["debug_output"] == str(path)


def test_resume_rejects_truncated_debug_without_final_result(tmp_path):
    path = tmp_path / "srw_debug_val_0.json"
    path.write_text(
        json.dumps(
            {
                "record": {
                    "split": "val",
                    "sample_index": 0,
                    "participant_id": "p1",
                    "gold_label": "Non-stigmatized",
                    "question_type": "help",
                },
                "agents": {
                    "LabelSpecialist": {
                        "raw": '{"primary_label": "Non-stigmatized"',
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    assert _load_completed_summary(_args(tmp_path), _record(), 0) is None


def test_resume_loads_existing_cost_records(tmp_path):
    path = tmp_path / "cost_calls.jsonl"
    path.write_text(
        json.dumps(
            {
                "role": "LabelSpecialist",
                "sample_id": "p1",
                "model_id": "mhstigma-vllm",
                "input_tokens": 10,
                "output_tokens": 20,
                "latency_seconds": 1.5,
                "retry_count": 0,
                "parse_success": True,
                "gpu_memory_bytes": None,
                "estimated": False,
                "token_count_method": "api_usage",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    records = _load_existing_cost_records(path)

    assert len(records) == 1
    assert records[0].role == "LabelSpecialist"
    assert records[0].output_tokens == 20


def test_counterevidence_critic_has_enough_json_budget():
    assert AGENT_MAX_TOKENS["CounterevidenceCritic"] >= 768
