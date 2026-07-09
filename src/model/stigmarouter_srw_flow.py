import json
import os
import random
import re
import time

import requests
from data.mhstigma import ID_TO_LABEL, LABEL_TO_ID
from model.mhstigma_codebook_agent import (
    _coerce_label_name,
    _coerce_string_list,
    _extract_json_payload,
)
from model.mhstigma_label_constraints import (
    normalize_counterevidence_risk,
    normalize_evidence_strength,
)
from model.mhstigma_mas_agents import _format_codebook_context
from model.mhstigma_mas_playbook import (
    apply_curator_operations,
    build_retrieved_playbook_context,
    build_structured_playbook_rules,
    estimate_playbook_context_tokens,
    extract_bullet_ids,
    format_playbook_rules_for_prompt,
    is_formatted_playbook_context,
    resolve_playbook_embedding_model,
    resolve_playbook_retrieval_mode,
    resolve_playbook_top_k,
    sort_playbook_rules,
    update_bullet_counts,
)
from model.mhstigma_mas_playbook_maintenance import (
    DEFAULT_MAINTENANCE_SIMILARITY_MODE,
    find_playbook_merge_candidates,
    format_rules_as_playbook_text,
    maintain_playbook_rules,
)


PROMPT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "prompts", "mhstigma")
)

PROMPT_FILES = {
    "EvidenceExtractor": "srw_evidence_extractor.txt",
    "StanceResolver": "srw_stance_resolver.txt",
    "LabelSpecialist": "srw_candidate_label_reasoner.txt",
    "CounterevidenceCritic": "srw_counterevidence_checker.txt",
    "FinalEvaluator": "srw_final_evaluator.txt",
    "ExperienceReflector": "experience_explorer.txt",
    "PlaybookCurator": "manual_editor.txt",
    "PlaybookMerger": "manual_maintenance_merger.txt",
}

TEXT_ONLY_RECORD_KEYS = ("sample_id", "text", "question_type", "question_anchor", "qa_context")
NO_USED_RULES_TEXT = "(No playbook rules were used by the final annotation judge for this case)"
SRW_JSON_SYSTEM_PROMPT = (
    "You are a careful assistant. Always output valid JSON only, "
    "with no markdown fences or extra commentary."
)
MAX_STANCE_RESOLUTION_ANSWER_WORDS = 8
CONTEXT_DEPENDENT_RESPONSE_PREFIXES = (
    "yes",
    "yeah",
    "yep",
    "no",
    "nope",
    "not really",
    "not at all",
    "not necessarily",
    "maybe",
    "perhaps",
    "probably",
    "possibly",
    "sure",
    "certainly",
    "definitely",
    "absolutely",
    "of course",
    "for sure",
    "depends",
    "it depends",
    "i think so",
    "i believe so",
    "i guess",
    "i suppose",
    "i am not sure",
    "i'm not sure",
    "hard to say",
)
NON_RESPONSE_PREFIXES = ("no one", "no longer")

def _read_prompt(agent_name):
    path = os.path.join(PROMPT_DIR, PROMPT_FILES[agent_name])
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _format_label_list():
    return "\n".join(f"- {ID_TO_LABEL[label_id]}" for label_id in sorted(ID_TO_LABEL.keys()))


def _json_dumps(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _safe_record(record):
    return {
        key: record.get(key)
        for key in TEXT_ONLY_RECORD_KEYS
        if record.get(key) is not None
    }


PROMPT_PACKET_FIELDS = {
    "evidence": ("stigmatizing_evidence", "non_stigmatizing_evidence", "ignored_context"),
    "stance": ("resolved_stances", "unresolved_short_answers"),
    "label": ("primary_label", "alternative_labels", "reasoning", "boundary_notes"),
    "critic": ("counterevidence", "risk_flags", "recommendation"),
    "reflection": (
        "verdict",
        "first_failed_agent",
        "reasoning",
        "error_identification",
        "root_cause_analysis",
        "missed_gold_evidence",
        "misleading_evidence",
        "correct_approach",
        "key_insight",
        "evidence_pattern",
        "target_label",
        "label_priority",
        "bullet_tags",
    ),
}


def _prompt_packet(packet, kind):
    if not isinstance(packet, dict):
        return {}
    return {
        key: packet[key]
        for key in PROMPT_PACKET_FIELDS[kind]
        if key in packet
    }


def _format_items(items):
    values = [str(item).strip() for item in items or [] if str(item).strip()]
    if not values:
        return "(none)"
    return "\n".join(f"- {item}" for item in values)


def _format_record_text(record):
    safe = _safe_record(record)
    lines = []
    if safe.get("sample_id"):
        lines.append(f"Sample ID: {safe['sample_id']}")
    if safe.get("question_type"):
        lines.append(f"Question type: {safe['question_type']}")
    if safe.get("question_anchor"):
        lines.append(f"Question anchor: {safe['question_anchor']}")
    if safe.get("text"):
        lines.append(f"Participant text: {safe['text']}")

    qa_context = safe.get("qa_context") or []
    lines.append("QA context:")
    if isinstance(qa_context, list) and qa_context:
        for index, item in enumerate(qa_context, start=1):
            if not isinstance(item, dict):
                continue
            question = str(item.get("question") or "").strip()
            answer = str(item.get("participant_answer") or "").strip()
            if question:
                lines.append(f"{index}. Question: {question}")
            if answer:
                lines.append(f"   Participant answer: {answer}")
    else:
        lines.append("(none)")
    return "\n".join(lines)


def _format_evidence_text(packet):
    evidence = _prompt_packet(packet, "evidence")
    return "\n".join(
        [
            "Stigmatizing evidence:",
            _format_items(evidence.get("stigmatizing_evidence", [])),
            "Non-stigmatizing evidence:",
            _format_items(evidence.get("non_stigmatizing_evidence", [])),
            "Ignored context:",
            _format_items(evidence.get("ignored_context", [])),
        ]
    )


def _format_stance_text(packet):
    stance = _prompt_packet(packet, "stance")
    resolved = []
    for item in stance.get("resolved_stances", []) or []:
        if not isinstance(item, dict):
            continue
        parts = [
            f"Span: {str(item.get('participant_span') or '').strip()}",
            f"Focus: {str(item.get('question_focus') or '').strip()}",
            f"Polarity: {str(item.get('answer_polarity') or '').strip()}",
            f"Meaning: {str(item.get('resolved_meaning') or '').strip()}",
        ]
        resolved.append(" | ".join(part for part in parts if not part.endswith(": ")))
    return "\n".join(
        [
            "Resolved stances:",
            _format_items(resolved),
            "Unresolved short answers:",
            _format_items(stance.get("unresolved_short_answers", [])),
        ]
    )


def _format_label_text(packet):
    label = _prompt_packet(packet, "label")
    return "\n".join(
        [
            f"Candidate label: {label.get('primary_label') or '(none)'}",
            f"Alternative labels: {', '.join(label.get('alternative_labels') or []) or '(none)'}",
            f"Reasoning: {label.get('reasoning') or '(none)'}",
            f"Boundary notes: {label.get('boundary_notes') or '(none)'}",
        ]
    )


def _format_critic_text(packet):
    critic = _prompt_packet(packet, "critic")
    return "\n".join(
        [
            f"Counterevidence: {', '.join(critic.get('counterevidence') or []) or '(none)'}",
            f"Risk flags: {', '.join(critic.get('risk_flags') or []) or '(none)'}",
            f"Recommendation: {critic.get('recommendation') or '(none)'}",
        ]
    )


def _format_reflection_text(packet):
    reflection = _prompt_packet(packet, "reflection")
    fields = [
        ("Verdict", "verdict"),
        ("First failed agent", "first_failed_agent"),
        ("Reasoning", "reasoning"),
        ("Error", "error_identification"),
        ("Root cause", "root_cause_analysis"),
        ("Missed gold evidence", "missed_gold_evidence"),
        ("Misleading evidence", "misleading_evidence"),
        ("Correct approach", "correct_approach"),
        ("Key insight", "key_insight"),
        ("Evidence pattern", "evidence_pattern"),
        ("Target label", "target_label"),
        ("Label priority", "label_priority"),
        ("Bullet tags", "bullet_tags"),
    ]
    lines = []
    for title, key in fields:
        value = reflection.get(key)
        if isinstance(value, list):
            value = ", ".join(
                item.get("id", "") + ":" + item.get("tag", "") if isinstance(item, dict) else str(item)
                for item in value
            )
        lines.append(f"{title}: {str(value or '(none)').strip()}")
    return "\n".join(lines)


def _format_playbook_stats_text(playbook_context):
    return "\n".join(
        [
            f"Active rules: {len(playbook_context.get('ids', []))}",
            f"Active rule IDs: {', '.join(playbook_context.get('ids', [])) or '(none)'}",
            f"Token estimate: {playbook_context.get('token_estimate', 0)}",
        ]
    )


def _format_candidate_rules_text(rules):
    lines = []
    for index, rule in enumerate(rules or [], start=1):
        labels = ", ".join(rule.get("labels") or []) or "(none)"
        lines.extend(
            [
                f"Candidate {index}: [{rule.get('id')}]",
                f"Helpful: {rule.get('support_count', 0)}",
                f"Validation score: {rule.get('validation_score', 0)}",
                f"Labels: {labels}",
                f"Rule: {rule.get('rule') or '(none)'}",
                f"Use when: {rule.get('use_when') or '(none)'}",
                f"Avoid when: {rule.get('avoid_when') or '(none)'}",
                f"Evidence pattern: {rule.get('evidence_pattern') or '(none)'}",
                "",
            ]
        )
    return "\n".join(lines).strip()


def _payload_from_response(response_text):
    raw_text = str(response_text or "").strip()
    try:
        payload = _extract_json_payload(raw_text)
    except Exception:
        return raw_text, {}, False
    return raw_text, payload if isinstance(payload, dict) else {}, isinstance(payload, dict)


def _coerce_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def _coerce_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_label_list(values):
    labels = []
    for value in values or []:
        label = _coerce_label_name(value)
        if label in LABEL_TO_ID and label not in labels:
            labels.append(label)
    return labels


def _coerce_rule_ids(value):
    ids = []
    for item in _coerce_string_list(value):
        text = item.strip()
        if text and text not in ids:
            ids.append(text)
    return ids


def _filter_rule_ids(rule_ids, allowed_ids):
    allowed = set(allowed_ids or [])
    filtered = []
    for rule_id in rule_ids or []:
        if rule_id in allowed and rule_id not in filtered:
            filtered.append(rule_id)
    return filtered


def _active_rules(playbook_text):
    rules = build_structured_playbook_rules(playbook_text)
    return [
        rule
        for rule in sort_playbook_rules(rules)
        if rule.get("status") == "active" and rule.get("id") and rule.get("rule")
    ]


def build_srw_playbook_context(playbook_text):
    rules = _active_rules(playbook_text)
    text = format_playbook_rules_for_prompt(rules)
    return {
        "rules": rules,
        "text": text,
        "ids": [rule["id"] for rule in rules],
        "token_estimate": estimate_playbook_context_tokens(text),
    }


def build_srw_retrieved_playbook_context(args, record, playbook_text):
    text = str(playbook_text or "").strip()
    if is_formatted_playbook_context(text):
        return {
            "rules": [],
            "text": text,
            "ids": extract_bullet_ids(text),
            "token_estimate": estimate_playbook_context_tokens(text),
        }
    rules = build_structured_playbook_rules(playbook_text)
    return build_retrieved_playbook_context(
        record,
        rules,
        top_k=resolve_playbook_top_k(args),
        retrieval_mode=resolve_playbook_retrieval_mode(args),
        embedding_model=resolve_playbook_embedding_model(args),
    )


def _needs_stance_resolution(record):
    qa_context = record.get("qa_context")
    if not isinstance(qa_context, list):
        return True

    answers = [
        item.get("participant_answer")
        for item in qa_context
        if isinstance(item, dict) and item.get("participant_answer")
    ]
    if not answers:
        return True

    for answer in answers:
        words = re.findall(r"[a-z]+(?:'[a-z]+)?", str(answer).lower())
        normalized = " ".join(words)
        if any(normalized == prefix or normalized.startswith(f"{prefix} ") for prefix in NON_RESPONSE_PREFIXES):
            continue
        if len(words) <= MAX_STANCE_RESOLUTION_ANSWER_WORDS:
            return True
        if any(
            normalized == prefix or normalized.startswith(f"{prefix} ")
            for prefix in CONTEXT_DEPENDENT_RESPONSE_PREFIXES
        ):
            return True
    return False


def _should_run_stance_resolver(args, record):
    mode = str(getattr(args, "mhstigma_srw_stance_resolver_mode", "always") or "always").strip().lower()
    return mode != "conditional" or _needs_stance_resolution(record)


def _skipped_stance_packet():
    return {
        "resolved_stances": [],
        "unresolved_short_answers": [],
        "parse_ok": True,
        "raw_text": "",
        "source": "srw_stance_resolver_skipped",
    }


def infer_next_playbook_id(playbook_text):
    max_id = 0
    for bullet_id in extract_bullet_ids(playbook_text):
        suffix = str(bullet_id).rsplit("-", 1)[-1]
        if suffix.isdigit():
            max_id = max(max_id, int(suffix))
    return max_id + 1


def _rules_by_id(rules):
    return {rule["id"]: rule for rule in rules or [] if rule.get("id")}


def _format_used_playbook_rules(playbook_context, used_ids):
    selected = []
    rule_by_id = _rules_by_id(playbook_context.get("rules", []))
    for rule_id in used_ids or []:
        rule = rule_by_id.get(rule_id)
        if rule:
            selected.append(rule)
    if not selected:
        return NO_USED_RULES_TEXT
    return format_playbook_rules_for_prompt(selected)


def build_srw_chat_payload(args, prompt_text, target_model):
    payload = {
        "model": target_model,
        "messages": [
            {"role": "system", "content": SRW_JSON_SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ],
        "stream": False,
        "temperature": float(getattr(args, "mhstigma_large_temperature", 0.0) or 0.0),
        "max_tokens": int(getattr(args, "mhstigma_large_max_tokens", 1024) or 1024),
    }
    model_name = str(target_model or "").lower()
    base_url = str(getattr(args, "mhstigma_large_api_base", "") or "").lower()
    if "qwen3" in model_name or "vllm" in model_name or ":8000" in base_url:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if _coerce_bool(getattr(args, "mhstigma_srw_response_format", False)):
        payload["response_format"] = {"type": "json_object"}
    return payload


def _normalize_base_url(base_url):
    return str(base_url or "").rstrip("/")


def _resolve_srw_model(args):
    return (
        getattr(args, "mhstigma_srw_model", None)
        or getattr(args, "mhstigma_mas_model", None)
        or getattr(args, "mhstigma_large_model", None)
    )


def _call_srw_openai_compatible_api(args, prompt_text):
    base_url = getattr(args, "mhstigma_large_api_base", None)
    api_key = getattr(args, "mhstigma_large_api_key", None)
    target_model = _resolve_srw_model(args)
    if not base_url:
        raise ValueError("SRW requires mhstigma_large_api_base.")
    if not api_key:
        raise ValueError("SRW requires mhstigma_large_api_key.")
    if not target_model:
        raise ValueError("SRW requires mhstigma_srw_model, mhstigma_mas_model, or mhstigma_large_model.")

    attempts = int(getattr(args, "mhstigma_large_retry_attempts", 1) or 1)
    timeout = int(getattr(args, "mhstigma_large_timeout", 300) or 300)
    retry_backoff = float(getattr(args, "mhstigma_large_retry_backoff", 1.0) or 1.0)
    last_exception = None
    session = requests.Session()
    session.trust_env = False
    try:
        for attempt_idx in range(max(1, attempts)):
            try:
                response = session.post(
                    f"{_normalize_base_url(base_url)}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=build_srw_chat_payload(args, prompt_text, target_model),
                    timeout=timeout,
                )
                if response.status_code == 200:
                    payload = response.json()
                    return payload["choices"][0]["message"]["content"]
                if response.status_code in {429, 500, 502, 503, 504} and attempt_idx + 1 < attempts:
                    time.sleep((retry_backoff ** attempt_idx) + random.uniform(0.0, 0.5))
                    continue
                response.raise_for_status()
            except requests.RequestException as exc:
                last_exception = exc
                if attempt_idx + 1 >= attempts:
                    break
                time.sleep((retry_backoff ** attempt_idx) + random.uniform(0.0, 0.5))
    finally:
        session.close()
    if last_exception is not None:
        raise last_exception
    raise RuntimeError("SRW request failed without a captured exception.")


def _call_agent(args, agent_name, prompt_text, agent_client=None):
    if agent_client is not None:
        return agent_client(agent_name, prompt_text, args)
    return _call_srw_openai_compatible_api(args, prompt_text)


def build_srw_evidence_prompt(record, codebook_mode="official"):
    return _read_prompt("EvidenceExtractor").format(
        label_list=_format_label_list(),
        codebook_context=_format_codebook_context(codebook_mode),
        record_text=_format_record_text(record),
    )


def build_srw_stance_prompt(record, evidence_packet, codebook_mode="official"):
    return _read_prompt("StanceResolver").format(
        label_list=_format_label_list(),
        codebook_context=_format_codebook_context(codebook_mode),
        record_text=_format_record_text(record),
        evidence_text=_format_evidence_text(evidence_packet),
    )


def build_srw_label_prompt(record, evidence_packet, stance_packet=None, codebook_mode="official"):
    return _read_prompt("LabelSpecialist").format(
        label_list=_format_label_list(),
        codebook_context=_format_codebook_context(codebook_mode),
        record_text=_format_record_text(record),
        evidence_text=_format_evidence_text(evidence_packet),
        stance_text=_format_stance_text(stance_packet),
    )


def build_srw_critic_prompt(record, evidence_packet, label_packet, stance_packet=None, codebook_mode="official"):
    return _read_prompt("CounterevidenceCritic").format(
        label_list=_format_label_list(),
        codebook_context=_format_codebook_context(codebook_mode),
        record_text=_format_record_text(record),
        evidence_text=_format_evidence_text(evidence_packet),
        stance_text=_format_stance_text(stance_packet),
        label_text=_format_label_text(label_packet),
    )


def build_srw_final_prompt(
    record,
    evidence_packet,
    label_packet,
    critic_packet,
    playbook_context,
    stance_packet=None,
    codebook_mode="official",
):
    return _read_prompt("FinalEvaluator").format(
        label_list=_format_label_list(),
        codebook_context=_format_codebook_context(codebook_mode),
        record_text=_format_record_text(record),
        evidence_text=_format_evidence_text(evidence_packet),
        stance_text=_format_stance_text(stance_packet),
        label_text=_format_label_text(label_packet),
        critic_text=_format_critic_text(critic_packet),
        playbook_context=playbook_context.get("text") or "(no playbook bullets loaded)",
    )


def build_srw_reasoning_trace(mas_trace):
    return {
        "evidence": _prompt_packet(mas_trace.get("agent_packets", {}).get("evidence_extractor", {}), "evidence"),
        "stance_resolver": _prompt_packet(mas_trace.get("agent_packets", {}).get("stance_resolver", {}), "stance"),
        "label_specialist": _prompt_packet(mas_trace.get("agent_packets", {}).get("label_specialist", {}), "label"),
        "counterevidence_critic": _prompt_packet(
            mas_trace.get("agent_packets", {}).get("counterevidence_critic", {}),
            "critic",
        ),
        "final": {
            "final_label": mas_trace.get("final_label"),
            "confidence": mas_trace.get("confidence"),
            "evidence_strength": mas_trace.get("evidence_strength"),
            "counterevidence_risk": mas_trace.get("counterevidence_risk"),
            "evidence_spans": mas_trace.get("evidence_spans", []),
            "final_reasoning": mas_trace.get("final_reasoning"),
            "playbook_bullet_ids_used": mas_trace.get("playbook_bullet_ids_used", []),
        },
    }


def _format_reasoning_trace_text(mas_trace):
    final = {
        "final_label": mas_trace.get("final_label"),
        "confidence": mas_trace.get("confidence"),
        "evidence_strength": mas_trace.get("evidence_strength"),
        "counterevidence_risk": mas_trace.get("counterevidence_risk"),
        "evidence_spans": mas_trace.get("evidence_spans", []),
        "final_reasoning": mas_trace.get("final_reasoning"),
        "playbook_bullet_ids_used": mas_trace.get("playbook_bullet_ids_used", []),
    }
    final_text = "\n".join(
        [
            f"Final label: {final.get('final_label') or '(none)'}",
            f"Confidence: {final.get('confidence')}",
            f"Evidence strength: {final.get('evidence_strength') or '(none)'}",
            f"Counterevidence risk: {final.get('counterevidence_risk') or '(none)'}",
            "Evidence spans:",
            _format_items(final.get("evidence_spans", [])),
            f"Final reasoning: {final.get('final_reasoning') or '(none)'}",
            f"Playbook rule IDs used: {', '.join(final.get('playbook_bullet_ids_used') or []) or '(none)'}",
        ]
    )
    return "\n\n".join(
        [
            "Evidence\n" + _format_evidence_text(mas_trace.get("agent_packets", {}).get("evidence_extractor", {})),
            "Stance Resolution\n" + _format_stance_text(mas_trace.get("agent_packets", {}).get("stance_resolver", {})),
            "Candidate Label\n" + _format_label_text(mas_trace.get("agent_packets", {}).get("label_specialist", {})),
            "Counterevidence Review\n" + _format_critic_text(
                mas_trace.get("agent_packets", {}).get("counterevidence_critic", {})
            ),
            "Final Decision\n" + final_text,
        ]
    )


def _training_feedback(final_label, gold_label):
    if gold_label is None:
        return "Gold label unavailable. Reflect on evidence grounding and rule use only."
    verdict = "matches" if final_label == gold_label else "does not match"
    return f"Gold label: {gold_label}\nPrediction {verdict} the gold label."


def build_srw_reflector_prompt(record, mas_trace, playbook_context, gold_label=None):
    return _read_prompt("ExperienceReflector").format(
        record_text=_format_record_text(record),
        training_feedback=_training_feedback(mas_trace.get("final_label"), gold_label),
        reasoning_trace_text=_format_reasoning_trace_text(mas_trace),
        used_playbook_rules=_format_used_playbook_rules(
            playbook_context,
            mas_trace.get("playbook_bullet_ids_used", []),
        ),
    )


def build_srw_curator_prompt(record, reflection_packet, playbook_context):
    return _read_prompt("PlaybookCurator").format(
        record_text=_format_record_text(record),
        reflection_text=_format_reflection_text(reflection_packet),
        playbook_context=playbook_context.get("text") or "(no playbook bullets loaded)",
        playbook_stats_text=_format_playbook_stats_text(playbook_context),
    )


def build_srw_playbook_merger_prompt(candidate_rules):
    return _read_prompt("PlaybookMerger").format(
        label_list=_format_label_list(),
        candidate_rules_text=_format_candidate_rules_text(candidate_rules),
    )


def parse_srw_evidence_response(response_text):
    raw_text, payload, parse_ok = _payload_from_response(response_text)
    return {
        "stigmatizing_evidence": _coerce_string_list(payload.get("stigmatizing_evidence", [])),
        "non_stigmatizing_evidence": _coerce_string_list(payload.get("non_stigmatizing_evidence", [])),
        "ignored_context": _coerce_string_list(payload.get("ignored_context", [])),
        "parse_ok": parse_ok,
        "raw_text": raw_text,
        "source": "srw_evidence_extractor",
    }


def _coerce_stance_items(values):
    output = []
    if not isinstance(values, list):
        return output
    for item in values:
        if not isinstance(item, dict):
            continue
        polarity = str(item.get("answer_polarity") or "").strip().lower()
        if polarity not in {"accepts", "rejects", "conditional", "unclear"}:
            polarity = "unclear" if polarity else ""
        output.append(
            {
                "participant_span": str(item.get("participant_span") or "").strip(),
                "question_focus": str(item.get("question_focus") or "").strip(),
                "answer_polarity": polarity,
                "resolved_meaning": str(item.get("resolved_meaning") or "").strip(),
            }
        )
    return [
        item
        for item in output
        if item["participant_span"] or item["question_focus"] or item["resolved_meaning"]
    ]


def parse_srw_stance_response(response_text):
    raw_text, payload, parse_ok = _payload_from_response(response_text)
    return {
        "resolved_stances": _coerce_stance_items(payload.get("resolved_stances", [])),
        "unresolved_short_answers": _coerce_string_list(payload.get("unresolved_short_answers", [])),
        "parse_ok": parse_ok,
        "raw_text": raw_text,
        "source": "srw_stance_resolver",
    }


def parse_srw_label_response(response_text):
    raw_text, payload, parse_ok = _payload_from_response(response_text)
    primary_label = _coerce_label_name(payload.get("primary_label", ""))
    if primary_label not in LABEL_TO_ID:
        primary_label = ID_TO_LABEL[0]
    return {
        "primary_label": primary_label,
        "alternative_labels": _coerce_label_list(payload.get("alternative_labels", [])),
        "reasoning": str(payload.get("reasoning", "")).strip(),
        "boundary_notes": str(payload.get("boundary_notes", "")).strip(),
        "parse_ok": parse_ok,
        "raw_text": raw_text,
        "source": "srw_candidate_label_reasoner",
    }


def parse_srw_critic_response(response_text):
    raw_text, payload, parse_ok = _payload_from_response(response_text)
    return {
        "counterevidence": _coerce_string_list(payload.get("counterevidence", [])),
        "risk_flags": _coerce_string_list(payload.get("risk_flags", [])),
        "recommendation": str(payload.get("recommendation", "")).strip(),
        "parse_ok": parse_ok,
        "raw_text": raw_text,
        "source": "srw_counterevidence_checker",
    }


def parse_srw_final_response(response_text):
    raw_text, payload, parse_ok = _payload_from_response(response_text)
    final_label = _coerce_label_name(payload.get("final_label", ""))
    if final_label not in LABEL_TO_ID:
        final_label = ID_TO_LABEL[0]
    return {
        "final_label": final_label,
        "final_label_id": LABEL_TO_ID[final_label],
        "confidence": _coerce_float(payload.get("confidence")),
        "evidence_strength": normalize_evidence_strength(payload.get("evidence_strength")),
        "counterevidence_risk": normalize_counterevidence_risk(payload.get("counterevidence_risk")),
        "evidence_spans": _coerce_string_list(payload.get("evidence_spans", [])),
        "final_reasoning": str(payload.get("final_reasoning", "")).strip(),
        "playbook_bullet_ids_used": _coerce_rule_ids(payload.get("playbook_bullet_ids_used", [])),
        "parse_ok": parse_ok,
        "raw_text": raw_text,
        "source": "srw_final_evaluator",
    }


def parse_srw_reflector_response(response_text):
    raw_text, payload, parse_ok = _payload_from_response(response_text)
    bullet_tags = []
    for item in payload.get("bullet_tags", []) if isinstance(payload.get("bullet_tags", []), list) else []:
        if not isinstance(item, dict):
            continue
        rule_id = str(item.get("id") or item.get("bullet_id") or "").strip()
        tag = str(item.get("tag") or "neutral").strip().lower()
        if rule_id and tag in {"helpful", "harmful", "neutral"}:
            bullet_tags.append({"id": rule_id, "tag": tag})
    return {
        "verdict": str(payload.get("verdict", "")).strip().lower(),
        "first_failed_agent": str(payload.get("first_failed_agent", "")).strip(),
        "reasoning": str(payload.get("reasoning", "")).strip(),
        "error_identification": str(payload.get("error_identification", "")).strip(),
        "root_cause_analysis": str(payload.get("root_cause_analysis", "")).strip(),
        "missed_gold_evidence": _coerce_string_list(payload.get("missed_gold_evidence", [])),
        "misleading_evidence": _coerce_string_list(payload.get("misleading_evidence", [])),
        "correct_approach": str(payload.get("correct_approach", "")).strip(),
        "key_insight": str(payload.get("key_insight", "")).strip(),
        "evidence_pattern": str(payload.get("evidence_pattern", "")).strip(),
        "target_label": str(payload.get("target_label", "")).strip(),
        "label_priority": str(payload.get("label_priority", "")).strip(),
        "bullet_tags": bullet_tags,
        "parse_ok": parse_ok,
        "raw_text": raw_text,
        "source": "experience_explorer",
    }


def parse_srw_curator_response(response_text):
    raw_text, payload, parse_ok = _payload_from_response(response_text)
    operations = []
    raw_operations = payload.get("operations", [])
    if isinstance(raw_operations, list):
        for operation in raw_operations:
            if isinstance(operation, dict) and str(operation.get("type", "")).strip().upper() == "ADD":
                normalized = dict(operation)
                normalized["type"] = "ADD"
                operations.append(normalized)
    return {
        "curator_reasoning": str(payload.get("reasoning", "")).strip(),
        "playbook_operations": operations,
        "parse_ok": parse_ok,
        "raw_text": raw_text,
        "source": "manual_editor",
    }


def _clause_count(text):
    value = str(text or "").strip()
    if not value:
        return 0
    return max(1, len([part for part in value.split(";") if part.strip()]))


def _valid_compact_merged_rule(rule):
    if not isinstance(rule, dict):
        return False
    limits = {
        "rule": 180,
        "use_when": 180,
        "avoid_when": 180,
        "evidence_pattern": 140,
    }
    for field, max_chars in limits.items():
        value = str(rule.get(field) or "").strip()
        if not value or len(value) > max_chars:
            return False
        if field != "rule" and _clause_count(value) > 2:
            return False
    labels = _coerce_label_list(rule.get("labels", []))
    return bool(labels)


def parse_srw_playbook_merger_response(response_text):
    raw_text, payload, parse_ok = _payload_from_response(response_text)
    decision = str(payload.get("decision", "")).strip().upper()
    if decision not in {"MERGE", "KEEP_SEPARATE", "DROP_WEAK"}:
        decision = "KEEP_SEPARATE"
    merged_rule = payload.get("merged_rule", {})
    if isinstance(merged_rule, dict):
        merged_rule = dict(merged_rule)
        merged_rule["labels"] = _coerce_label_list(merged_rule.get("labels", []))
    else:
        merged_rule = {}
    if decision == "MERGE" and not _valid_compact_merged_rule(merged_rule):
        decision = "KEEP_SEPARATE"
        merged_rule = {}
    return {
        "decision": decision,
        "reasoning": str(payload.get("reasoning", "")).strip(),
        "merged_rule": merged_rule if decision == "MERGE" else {},
        "drop_rule_ids": _coerce_rule_ids(payload.get("drop_rule_ids", [])),
        "parse_ok": parse_ok,
        "raw_text": raw_text,
        "source": "manual_maintenance_merger",
    }


def _has_harmful_used_bullet(reflection):
    return any(
        item.get("tag") == "harmful"
        for item in reflection.get("bullet_tags", [])
        if isinstance(item, dict)
    )


def _should_run_curator(mas_trace, reflection, gold_label):
    if gold_label is None:
        return False
    if mas_trace.get("final_label") != gold_label:
        return True
    return _has_harmful_used_bullet(reflection)


def _is_specific_curator_add(operation):
    if not isinstance(operation, dict):
        return False
    if str(operation.get("type", "")).strip().upper() != "ADD":
        return False
    evidence_pattern = str(operation.get("evidence_pattern") or "").strip()
    rule = str(operation.get("rule") or "").strip()
    use_when = str(operation.get("use_when") or "").strip()
    raw_labels = [str(label or "").strip() for label in operation.get("labels") or []]
    labels = [label.lower() for label in raw_labels]
    canonical_labels = [_coerce_label_name(label) for label in raw_labels]
    if "stigmatized" in labels:
        return False
    if not canonical_labels or any(label not in LABEL_TO_ID for label in canonical_labels):
        return False
    if len(evidence_pattern) < 4:
        return False
    if len(rule) < 20 or len(use_when) < 12:
        return False
    generic_patterns = {
        "ambiguous case",
        "participant evidence",
        "stigma evidence",
        "short answer",
        "yes/no answer",
    }
    if evidence_pattern.lower() in generic_patterns:
        return False
    combined = f"{rule}\n{use_when}\n{operation.get('avoid_when') or ''}".lower()
    generic_phrases = (
        "consider both",
        "pay attention",
        "be careful",
        "look for",
        "think about",
        "cues in the text",
        "aspects",
        "text contains references",
        "contains references to",
        "clear references to",
        "prefer stigmatized over",
    )
    if any(phrase in combined for phrase in generic_phrases):
        return False
    return True


def _canonical_curator_labels(operation):
    labels = []
    for label in operation.get("labels") or []:
        canonical = _coerce_label_name(label)
        if canonical in LABEL_TO_ID and canonical not in labels:
            labels.append(canonical)
    return labels


def _filter_curator_operations(operations, max_adds=1, required_label=None):
    filtered = []
    add_count = 0
    required_label = _coerce_label_name(required_label)
    for operation in operations or []:
        if not _is_specific_curator_add(operation):
            continue
        labels = _canonical_curator_labels(operation)
        if required_label in LABEL_TO_ID and required_label not in labels:
            continue
        if add_count >= max_adds:
            continue
        normalized = dict(operation)
        normalized["type"] = "ADD"
        normalized["labels"] = labels
        filtered.append(normalized)
        add_count += 1
    return filtered


def _changed_rule_ids_from_curator_ops(operations):
    changed = []
    for operation in operations or []:
        if str(operation.get("type") or "").upper() not in {"ADD", "UPDATE"}:
            continue
        rule_id = str(operation.get("bullet_id") or "").strip()
        if rule_id and rule_id not in changed:
            changed.append(rule_id)
    return changed


def _merge_count(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _merge_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _apply_valid_merge_decision(cluster, decision):
    kept = dict(cluster[0])
    drop_ids = [
        rule_id
        for rule_id in decision.get("drop_rule_ids", [])
        if rule_id and rule_id != kept.get("id") and rule_id in {rule.get("id") for rule in cluster}
    ]
    if decision.get("decision") == "DROP_WEAK":
        return None, drop_ids
    if decision.get("decision") != "MERGE":
        return None, []

    if not drop_ids:
        drop_ids = [rule.get("id") for rule in cluster[1:] if rule.get("id")]
    merged_rule = decision.get("merged_rule", {})
    kept.update(
        {
            "rule": merged_rule["rule"],
            "use_when": merged_rule["use_when"],
            "avoid_when": merged_rule["avoid_when"],
            "evidence_pattern": merged_rule["evidence_pattern"],
            "labels": merged_rule["labels"],
            "support_count": sum(_merge_count(rule.get("support_count")) for rule in cluster),
            "validation_score": sum(_merge_float(rule.get("validation_score")) for rule in cluster),
            "merged_rule_ids": [
                rule.get("id")
                for rule in cluster
                if rule.get("id") and rule.get("id") != kept.get("id")
            ],
        }
    )
    return kept, drop_ids


def _apply_agent_playbook_merges(args, rules, agent_client=None):
    if not _coerce_bool(getattr(args, "mhstigma_enable_playbook_merger", False)):
        return rules, []

    current_rules = sort_playbook_rules(rules)
    clusters = find_playbook_merge_candidates(current_rules)
    reports = []
    replacements = {}
    dropped = set()
    for cluster in clusters:
        cluster = [rule for rule in cluster if rule.get("id") not in dropped]
        if len(cluster) < 2:
            continue
        prompt = build_srw_playbook_merger_prompt(cluster)
        decision = parse_srw_playbook_merger_response(
            _call_agent(args, "PlaybookMerger", prompt, agent_client=agent_client)
        )
        report = {
            "candidate_rule_ids": [rule.get("id") for rule in cluster],
            "decision": decision.get("decision"),
            "reasoning": decision.get("reasoning"),
            "drop_rule_ids": decision.get("drop_rule_ids", []),
        }
        if decision.get("parse_ok"):
            merged_rule, drop_ids = _apply_valid_merge_decision(cluster, decision)
            if merged_rule:
                replacements[merged_rule["id"]] = merged_rule
            dropped.update(drop_ids)
        else:
            report["decision"] = "KEEP_SEPARATE"
            report["reasoning"] = "Merger returned malformed JSON."
        reports.append(report)

    if not reports:
        return current_rules, []
    merged_rules = []
    for rule in current_rules:
        rule_id = rule.get("id")
        if rule_id in dropped:
            continue
        merged_rules.append(replacements.get(rule_id, rule))
    return sort_playbook_rules(merged_rules), reports


def _require_parse_ok(agent_name, packet):
    if packet.get("parse_ok", True):
        return
    raw_text = str(packet.get("raw_text") or "")
    preview = raw_text[:500].replace("\n", "\\n")
    raise ValueError(
        f"{agent_name} returned malformed or truncated JSON. "
        f"Increase max_tokens or simplify that agent prompt. Raw preview: {preview}"
    )


def _build_mas_trace(record, playbook_context, evidence_packet, stance_packet, label_packet, critic_packet, final_packet):
    used_ids = _filter_rule_ids(
        final_packet.get("playbook_bullet_ids_used", []),
        playbook_context.get("ids", []),
    )
    final_label = final_packet["final_label"]
    srw_packets = {
        "evidence_extractor": evidence_packet,
        "stance_resolver": stance_packet,
        "label_specialist": label_packet,
        "counterevidence_critic": critic_packet,
        "final_evaluator": final_packet,
    }
    return {
        "sample_id": record.get("sample_id"),
        "text": record.get("text", ""),
        "question_type": record.get("question_type"),
        "question_anchor": record.get("question_anchor"),
        "final_label": final_label,
        "final_label_id": LABEL_TO_ID[final_label],
        "confidence": final_packet.get("confidence", 0.0),
        "evidence_strength": final_packet.get("evidence_strength", "weak"),
        "counterevidence_risk": final_packet.get("counterevidence_risk", "high"),
        "evidence_spans": final_packet.get("evidence_spans", []),
        "final_reasoning": final_packet.get("final_reasoning", ""),
        "playbook_bullet_ids_provided": list(playbook_context.get("ids", [])),
        "playbook_context_token_estimate": playbook_context.get("token_estimate", 0),
        "playbook_bullet_ids_used": used_ids,
        "playbook": {
            "provided_rule_ids": list(playbook_context.get("ids", [])),
            "used_rule_ids": used_ids,
            "token_estimate": playbook_context.get("token_estimate", 0),
        },
        "srw_packets": srw_packets,
        "agent_packets": srw_packets,
        "decision_mode": "srw",
    }


def run_stigmarouter_srw_flow(
    args,
    record,
    playbook_text,
    gold_label=None,
    agent_client=None,
    next_id=None,
):
    playbook_context = build_srw_retrieved_playbook_context(args, record, playbook_text)
    codebook_mode = getattr(args, "mhstigma_mas_codebook_mode", "official")
    if next_id is None:
        next_id = infer_next_playbook_id(playbook_text)

    evidence_prompt = build_srw_evidence_prompt(record, codebook_mode=codebook_mode)
    evidence_packet = parse_srw_evidence_response(
        _call_agent(args, "EvidenceExtractor", evidence_prompt, agent_client=agent_client)
    )
    _require_parse_ok("EvidenceExtractor", evidence_packet)

    if _should_run_stance_resolver(args, record):
        stance_prompt = build_srw_stance_prompt(record, evidence_packet, codebook_mode=codebook_mode)
        stance_packet = parse_srw_stance_response(
            _call_agent(args, "StanceResolver", stance_prompt, agent_client=agent_client)
        )
        _require_parse_ok("StanceResolver", stance_packet)
    else:
        stance_packet = _skipped_stance_packet()

    label_prompt = build_srw_label_prompt(
        record,
        evidence_packet,
        stance_packet,
        codebook_mode=codebook_mode,
    )
    label_packet = parse_srw_label_response(
        _call_agent(args, "LabelSpecialist", label_prompt, agent_client=agent_client)
    )
    _require_parse_ok("LabelSpecialist", label_packet)

    critic_prompt = build_srw_critic_prompt(
        record,
        evidence_packet,
        label_packet,
        stance_packet,
        codebook_mode=codebook_mode,
    )
    critic_packet = parse_srw_critic_response(
        _call_agent(args, "CounterevidenceCritic", critic_prompt, agent_client=agent_client)
    )
    _require_parse_ok("CounterevidenceCritic", critic_packet)

    final_prompt = build_srw_final_prompt(
        record,
        evidence_packet,
        label_packet,
        critic_packet,
        playbook_context,
        stance_packet,
        codebook_mode=codebook_mode,
    )
    final_packet = parse_srw_final_response(
        _call_agent(args, "FinalEvaluator", final_prompt, agent_client=agent_client)
    )
    _require_parse_ok("FinalEvaluator", final_packet)

    mas_trace = _build_mas_trace(
        record,
        playbook_context,
        evidence_packet,
        stance_packet,
        label_packet,
        critic_packet,
        final_packet,
    )

    reflection = {
        "bullet_tags": [],
        "parse_ok": True,
        "source": "experience_explorer",
    }
    curator = {
        "curator_reasoning": "",
        "playbook_operations": [],
        "parse_ok": True,
        "source": "manual_editor",
    }
    counted_playbook = playbook_text
    updated_playbook = playbook_text
    curator_ops = []
    playbook_maintenance_report = None

    if gold_label is not None:
        reflector_prompt = build_srw_reflector_prompt(
            record,
            mas_trace,
            playbook_context,
            gold_label=gold_label,
        )
        reflection = parse_srw_reflector_response(
            _call_agent(args, "ExperienceReflector", reflector_prompt, agent_client=agent_client)
        )
        if not reflection.get("parse_ok", True):
            reflection["bullet_tags"] = []
            reflection["reasoning"] = "Malformed reflector JSON; skipped experience update."
            return {
                "mas_trace": mas_trace,
                "reflection": reflection,
                "curator": curator,
                "curator_ops": curator_ops,
                "playbook_maintenance_report": playbook_maintenance_report,
                "playbook_context": playbook_context,
                "updated_playbook_text": playbook_text,
                "next_id": next_id,
            }

        counted_playbook = update_bullet_counts(playbook_text, reflection.get("bullet_tags", []))
        if _should_run_curator(mas_trace, reflection, gold_label):
            curator_playbook_context = build_srw_retrieved_playbook_context(args, record, counted_playbook)
            curator_prompt = build_srw_curator_prompt(record, reflection, curator_playbook_context)
            curator = parse_srw_curator_response(
                _call_agent(args, "PlaybookCurator", curator_prompt, agent_client=agent_client)
            )
            if not curator.get("parse_ok", True):
                curator["playbook_operations"] = []
                curator["curator_reasoning"] = "Malformed curator JSON; skipped curator operations."
            allowed_operations = _filter_curator_operations(
                curator.get("playbook_operations", []),
                required_label=reflection.get("target_label"),
            )
            updated_playbook, next_id, curator_ops = apply_curator_operations(
                counted_playbook,
                allowed_operations,
                next_id=next_id,
            )
            if curator_ops:
                updated_rules = build_structured_playbook_rules(updated_playbook)
                if _coerce_bool(getattr(args, "mhstigma_enable_playbook_merger", False)):
                    merged_rules, merge_reports = _apply_agent_playbook_merges(
                        args,
                        updated_rules,
                        agent_client=agent_client,
                    )
                    updated_playbook = format_rules_as_playbook_text(merged_rules)
                    playbook_maintenance_report = {"agent_merge_reports": merge_reports}
                else:
                    maintenance_result = maintain_playbook_rules(
                        updated_rules,
                        usage_rows=[mas_trace],
                        mode="srw_online",
                        delete_mode="soft",
                        similarity_mode=getattr(
                            args,
                            "mhstigma_mas_playbook_maintenance_similarity_mode",
                            DEFAULT_MAINTENANCE_SIMILARITY_MODE,
                        ),
                        embedding_model=getattr(
                            args,
                            "mhstigma_mas_playbook_maintenance_embedding_model",
                            resolve_playbook_embedding_model(args),
                        ),
                        changed_rule_ids=_changed_rule_ids_from_curator_ops(curator_ops),
                    )
                    updated_playbook = format_rules_as_playbook_text(maintenance_result["rules"])
                    playbook_maintenance_report = maintenance_result["report"]
                next_id = max(next_id, infer_next_playbook_id(updated_playbook))
        else:
            updated_playbook = counted_playbook

    return {
        "mas_trace": mas_trace,
        "reflection": reflection,
        "curator": curator,
        "curator_ops": curator_ops,
        "playbook_maintenance_report": playbook_maintenance_report,
        "playbook_context": playbook_context,
        "updated_playbook_text": updated_playbook,
        "next_id": next_id,
    }
