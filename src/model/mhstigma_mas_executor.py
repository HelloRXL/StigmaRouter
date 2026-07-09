import re

from data.mhstigma import LABEL_TO_ID
from model.stigmarouter_srw_flow import run_stigmarouter_srw_flow
from model.mhstigma_mas_agents import (
    TEXT_ONLY_RECORD_KEYS,
    run_counterevidence_critic,
    run_evidence_extractor,
    run_final_evaluator,
    run_label_specialist,
    run_single_evaluator,
)
from model.mhstigma_mas_playbook import (
    build_retrieved_playbook_context,
    build_structured_playbook_rules,
    estimate_playbook_context_tokens,
    extract_bullet_ids,
    is_formatted_playbook_context,
    resolve_playbook_embedding_model,
    resolve_playbook_retrieval_mode,
    resolve_playbook_top_k,
)


FORBIDDEN_FORWARD_KEYS = {
    "small_pred",
    "small_prediction",
    "small_support",
    "small_label_packet",
    "top3",
    "entropy",
    "route_prob",
    "route_logit",
    "gold_label",
    "ground_truth",
    "label_text",
    "label_id",
}


MAX_MAS_QA_CONTEXT_ITEMS = 3
MAX_MAS_CONTEXT_FIELD_CHARS = 280
INLINE_ROLE_RE = re.compile(r"\b(chatbot|interviewer|assistant|participant)\s*:", re.IGNORECASE)


def _clean_context_text(value):
    return " ".join(str(value or "").split())


def _trim_context_text(value):
    text = _clean_context_text(value)
    if len(text) <= MAX_MAS_CONTEXT_FIELD_CHARS:
        return text
    return text[: MAX_MAS_CONTEXT_FIELD_CHARS - 3].rstrip() + "..."


def _extract_inline_participant_text(value):
    text = str(value or "")
    matches = list(INLINE_ROLE_RE.finditer(text))
    if not matches:
        return ""
    spans = []
    for index, match in enumerate(matches):
        if match.group(1).lower() != "participant":
            continue
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        span = _clean_context_text(text[start:end])
        if span:
            spans.append(span)
    return " ".join(spans)


def _normalize_qa_context(qa_context):
    normalized = []
    for item in qa_context or []:
        if not isinstance(item, dict):
            continue
        question = _trim_context_text(item.get("question"))
        answer = _trim_context_text(item.get("participant_answer"))
        if question and answer:
            normalized.append({"question": question, "participant_answer": answer})
        if len(normalized) >= MAX_MAS_QA_CONTEXT_ITEMS:
            break
    return normalized


def _build_qa_context(record):
    explicit_context = _normalize_qa_context(record.get("qa_context"))
    if explicit_context:
        return explicit_context

    conversations = record.get("conversations") or []
    if not isinstance(conversations, list):
        return []

    qa_context = []
    current_question = ""
    for message in conversations:
        if not isinstance(message, dict):
            continue
        role = _clean_context_text(message.get("role")).lower()
        content = _trim_context_text(message.get("content"))
        if not content:
            continue
        if role in {"chatbot", "interviewer", "assistant"} and "?" in content:
            current_question = content
        elif role == "participant" and current_question:
            qa_context.append({"question": current_question, "participant_answer": content})
            if len(qa_context) >= MAX_MAS_QA_CONTEXT_ITEMS:
                break
    return qa_context


def _build_question_anchor(record, qa_context):
    explicit_anchor = _trim_context_text(record.get("question_anchor"))
    if explicit_anchor:
        return explicit_anchor
    if qa_context:
        return qa_context[0]["question"]
    return ""


def build_forward_mas_record(record):
    mas_record = {
        key: record.get(key)
        for key in TEXT_ONLY_RECORD_KEYS
        if record.get(key) is not None
    }
    participant_text = record.get("answer_only_text")
    if not participant_text and record.get("participant_turn_texts"):
        participant_text = " ".join(str(text).strip() for text in record["participant_turn_texts"] if str(text).strip())
    if not participant_text:
        participant_text = _extract_inline_participant_text(record.get("text"))
    if participant_text:
        mas_record["text"] = participant_text
    qa_context = _build_qa_context(record)
    question_anchor = _build_question_anchor(record, qa_context)
    if question_anchor:
        mas_record["question_anchor"] = question_anchor
    if qa_context:
        mas_record["qa_context"] = qa_context
    return mas_record


def _collect_playbook_bullet_ids(*packets):
    bullet_ids = []
    for packet in packets:
        for bullet_id in packet.get("playbook_bullet_ids_used", []) if isinstance(packet, dict) else []:
            if bullet_id not in bullet_ids:
                bullet_ids.append(bullet_id)
    return bullet_ids


def _final_playbook_bullet_ids(final_packet, *fallback_packets):
    final_ids = final_packet.get("playbook_bullet_ids_used", []) if isinstance(final_packet, dict) else []
    if final_ids:
        return list(dict.fromkeys(final_ids))
    return _collect_playbook_bullet_ids(*fallback_packets, final_packet)


def _filter_playbook_dict(value, allowed_ids, used_ids=None):
    if not isinstance(value, dict):
        return {}
    allowed = set(allowed_ids or [])
    if used_ids is not None:
        allowed &= set(used_ids or [])
    return {
        rule_id: detail
        for rule_id, detail in value.items()
        if rule_id in allowed
    }


def _prepare_playbook_context(args, record, playbook_text):
    text = str(playbook_text or "").strip()
    if not text:
        return "", [], 0
    if is_formatted_playbook_context(text):
        return text, extract_bullet_ids(text), estimate_playbook_context_tokens(text)

    rules = build_structured_playbook_rules(text)
    context = build_retrieved_playbook_context(
        record,
        rules,
        top_k=resolve_playbook_top_k(args),
        retrieval_mode=resolve_playbook_retrieval_mode(args),
        embedding_model=resolve_playbook_embedding_model(args),
    )
    return context["text"], context["ids"], context["token_estimate"]


def _build_mas_result(
    record,
    mas_record,
    final_packet,
    playbook_ids_provided,
    playbook_token_estimate,
    playbook_bullet_ids_used,
    agent_packets,
    decision_mode,
):
    allowed_ids = set(playbook_ids_provided or [])
    playbook_bullet_ids_used = [
        rule_id
        for rule_id in dict.fromkeys(playbook_bullet_ids_used or [])
        if rule_id in allowed_ids
    ]
    final_label = final_packet["final_label"]
    return {
        "sample_id": record.get("sample_id"),
        "text": mas_record.get("text", ""),
        "question_anchor": mas_record.get("question_anchor", ""),
        "qa_context": mas_record.get("qa_context", []),
        "final_label": final_label,
        "final_label_id": LABEL_TO_ID[final_label],
        "decision_mode": decision_mode,
        "confidence": final_packet.get("confidence", 0.0),
        "mas_should_override_small": final_packet.get("mas_should_override_small", False),
        "mas_override_reason": final_packet.get("mas_override_reason", ""),
        "evidence_strength": final_packet.get("evidence_strength", "weak"),
        "counterevidence_risk": final_packet.get("counterevidence_risk", "high"),
        "evidence_spans": final_packet.get("evidence_spans", []),
        "counterevidence_handling": final_packet.get("counterevidence_handling", ""),
        "uncertainty_note": final_packet.get("uncertainty_note", ""),
        "final_reasoning": final_packet.get("final_reasoning", ""),
        "playbook_bullet_ids_provided": playbook_ids_provided,
        "playbook_context_token_estimate": playbook_token_estimate,
        "playbook_bullet_ids_used": playbook_bullet_ids_used,
        "playbook_usage_rationale": _filter_playbook_dict(
            final_packet.get("playbook_usage_rationale", {}),
            allowed_ids,
            used_ids=playbook_bullet_ids_used,
        ),
        "playbook_rule_applicability": _filter_playbook_dict(
            final_packet.get("playbook_rule_applicability", {}),
            allowed_ids,
        ),
        "agent_packets": agent_packets,
    }


def run_mhstigma_single_agent_mas(args, record, playbook_text=None):
    mas_record = build_forward_mas_record(record)
    playbook_context_text, playbook_ids_provided, playbook_token_estimate = _prepare_playbook_context(
        args,
        mas_record,
        playbook_text,
    )
    final_packet = run_single_evaluator(args, mas_record, playbook_text=playbook_context_text)

    return _build_mas_result(
        record,
        mas_record,
        final_packet,
        playbook_ids_provided,
        playbook_token_estimate,
        _final_playbook_bullet_ids(final_packet),
        {
            "single_evaluator": final_packet,
            "final_evaluator": final_packet,
        },
        "single_agent_mas",
    )


def run_mhstigma_multi_agent_mas(args, record, playbook_text=None):
    mas_record = build_forward_mas_record(record)
    playbook_context_text, playbook_ids_provided, playbook_token_estimate = _prepare_playbook_context(
        args,
        mas_record,
        playbook_text,
    )
    evidence_packet = run_evidence_extractor(args, mas_record, playbook_text="")
    label_packet = run_label_specialist(args, mas_record, evidence_packet, playbook_text=playbook_context_text)
    critic_packet = run_counterevidence_critic(
        args,
        mas_record,
        evidence_packet,
        label_packet,
        playbook_text=playbook_context_text,
    )
    final_packet = run_final_evaluator(
        args,
        mas_record,
        evidence_packet,
        label_packet,
        critic_packet,
        playbook_text=playbook_context_text,
    )

    return _build_mas_result(
        record,
        mas_record,
        final_packet,
        playbook_ids_provided,
        playbook_token_estimate,
        _final_playbook_bullet_ids(
            final_packet,
            evidence_packet,
            label_packet,
            critic_packet,
        ),
        {
            "evidence_extractor": evidence_packet,
            "label_specialist": label_packet,
            "counterevidence_critic": critic_packet,
            "final_evaluator": final_packet,
        },
        "mas_forward",
    )


def run_mhstigma_srw(args, record, playbook_text=None):
    mas_record = build_forward_mas_record(record)
    result = run_stigmarouter_srw_flow(
        args,
        mas_record,
        playbook_text or "",
        gold_label=None,
    )
    mas_trace = dict(result.get("mas_trace") or {})
    mas_trace["decision_mode"] = "srw"
    srw_packets = mas_trace.get("srw_packets") or mas_trace.get("agent_packets") or {}
    mas_trace["srw_packets"] = srw_packets
    mas_trace.setdefault("agent_packets", srw_packets)
    mas_trace.setdefault("playbook_bullet_ids_provided", [])
    mas_trace.setdefault("playbook_bullet_ids_used", [])
    mas_trace.setdefault("playbook_context_token_estimate", 0)
    mas_trace.setdefault(
        "playbook",
        {
            "provided_rule_ids": mas_trace.get("playbook_bullet_ids_provided", []),
            "used_rule_ids": mas_trace.get("playbook_bullet_ids_used", []),
            "token_estimate": mas_trace.get("playbook_context_token_estimate", 0),
        },
    )
    return mas_trace


def run_mhstigma_mas(args, record, playbook_text=None):
    mode = str(getattr(args, "mhstigma_mas_mode", "srw") or "srw").strip().lower()
    if mode in {"srw", "stigmarouter"}:
        return run_mhstigma_srw(args, record, playbook_text=playbook_text)
    if mode == "multi":
        return run_mhstigma_multi_agent_mas(args, record, playbook_text=playbook_text)
    return run_mhstigma_single_agent_mas(args, record, playbook_text=playbook_text)
