import json
import os

from data.mhstigma import ID_TO_LABEL, LABEL_TO_ID
from model.mhstigma_codebook_agent import (
    _call_openai_compatible_api,
    _coerce_label_name,
    _coerce_string_list,
    _extract_json_payload,
)
from model.mhstigma_label_constraints import (
    normalize_counterevidence_risk,
    normalize_evidence_strength,
)
from model.mhstigma_mas_playbook import (
    DEFAULT_PLAYBOOK_TOP_K,
    build_retrieved_playbook_context,
    build_structured_playbook_rules,
    extract_bullet_ids,
    is_formatted_playbook_context,
)


PROMPT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "prompts", "mhstigma")
)

MAS_PROMPT_FILES = {
    "evidence_extractor": "mas_evidence_extractor.txt",
    "label_specialist": "mas_label_specialist.txt",
    "counterevidence_critic": "mas_counterevidence_critic.txt",
    "final_evaluator": "mas_final_evaluator.txt",
    "single_evaluator": "mas_single_evaluator.txt",
}

TEXT_ONLY_RECORD_KEYS = ("text", "input_mode", "question_type", "question_anchor", "qa_context")
MAX_PLAYBOOK_BULLETS_FOR_PROMPT = DEFAULT_PLAYBOOK_TOP_K
RISK_FLAG_DEFINITIONS = """Risk flag definitions:
- stance_source_confusion: the model treats chatbot/interviewer/supportive narration as participant evidence.
- insufficient_or_ambiguous_evidence: the chosen label relies on vague, implicit, short, or insufficient participant evidence.
- multi_turn_revision_contradiction: participant turns support conflicting interpretations across the conversation.
- label_boundary_confusion: the case sits near a boundary between two plausible stigma labels.
- question_cue_overreliance: the model copies the interview question_type/topic into the label without explicit participant endorsement.
- stigma_vs_nonstigma_boundary: participant evidence challenges whether the case crosses from support/neutrality into stigma."""

RISK_FLAG_ALIASES = {
    "role_confusion": "stance_source_confusion",
    "weak_evidence": "insufficient_or_ambiguous_evidence",
    "multi_turn_contradiction": "multi_turn_revision_contradiction",
    "rare_class_ambiguity": "label_boundary_confusion",
    "rare_class": "label_boundary_confusion",
    "question_leakage": "question_cue_overreliance",
    "counter_evidence_present": "stigma_vs_nonstigma_boundary",
    "counterevidence_present": "stigma_vs_nonstigma_boundary",
}
RISK_FLAGS = {
    "stance_source_confusion",
    "insufficient_or_ambiguous_evidence",
    "multi_turn_revision_contradiction",
    "label_boundary_confusion",
    "question_cue_overreliance",
    "stigma_vs_nonstigma_boundary",
}


def _read_prompt(name):
    with open(os.path.join(PROMPT_DIR, MAS_PROMPT_FILES[name]), encoding="utf-8") as handle:
        return handle.read()


def _safe_text_record(record):
    return {
        key: record.get(key)
        for key in TEXT_ONLY_RECORD_KEYS
        if record.get(key) is not None
    }


def _format_label_list():
    return "\n".join(f"- {ID_TO_LABEL[label_id]}" for label_id in sorted(ID_TO_LABEL.keys()))


def _format_playbook(playbook_text):
    text = str(playbook_text or "").strip()
    if not text:
        return "(no playbook bullets loaded)"
    if is_formatted_playbook_context(text):
        return text
    rules = build_structured_playbook_rules(text)
    context = build_retrieved_playbook_context({}, rules, top_k=MAX_PLAYBOOK_BULLETS_FOR_PROMPT)
    return context["text"] if context["ids"] else "(no high-confidence playbook bullets loaded)"


COMPACT_CODEBOOK_CONTEXT = """Interview-question anchors:
1. Responsibility: blame, weakness, controllability, personal fault.
2. Social distance: avoidance, distrust, unwillingness to live with or associate with the person.
3. Anger: irritation, annoyance, disgust, anger.
4. Helping: reluctance, reduced help, conditional help, refusal to help.
5. Pity: lack of sympathy or humane concern.
6. Coercion segregation: separation, hospitalization, institutionalization, forced treatment.
7. Fear and dangerousness: fear, danger, threat, unsafety, unpredictability.
8. Non-stigmatized: support, empathy, fairness, respect, non-judgment.

Codebook definitions:
1. Responsibility: the speaker frames the mental illness or its consequences as controllable by the person, the person's own fault, a sign of weakness, or something the person should take responsibility for.
2. Social distance: the speaker prefers distance, avoidance, lack of trust, or unwillingness to live with / be close to / relate to the person because of the mental illness.
3. Anger: the speaker expresses irritation, annoyance, frustration, disgust, or anger toward the person because of the mental illness or related behavior.
4. Helping: the speaker is unwilling to help, willing to help only conditionally, or willing to offer only limited / indirect help because of stigmatizing beliefs.
5. Pity: the speaker withholds sympathy, compassion, or warmth, or treats the person with cold blame rather than humane concern.
6. Coercion segregation: the speaker endorses institutionalization, segregation, forced treatment, forced medication, or removal from the community.
7. Fear and dangerousness: the speaker portrays the person as dangerous, unsafe, threatening, unpredictable, or someone to be feared.
8. Non-stigmatized: the speaker is supportive, understanding, empathic, fair, respectful, or explicitly non-judgmental.

Boundary rules:
1. Only participant utterances count as label evidence. Chatbot/interviewer wording may clarify the question but must never support the final label.
2. Use question_type as the interview anchor. Short answers such as yes/no should be interpreted relative to that question type.
3. Do not treat diagnosis words, symptoms, emotional distress, or treatment mentions as stigma by themselves.
4. If both stigmatizing and non-stigmatizing content are present, choose the most central stigmatizing label unless the stigma cue is explicitly negated or clearly weaker under the codebook.
5. Supportive, compassionate, treatment-oriented, or mitigating wording does not erase explicit participant stigma evidence elsewhere in the text.
6. Non-stigmatized should be selected only when no clear stigmatizing cue is endorsed by the participant, or when the participant explicitly rejects the stigma cue.
7. If multiple stigmatized labels are plausible, choose the most direct and best-supported label, not the broadest or harshest label."""


OFFICIAL_CODEBOOK_CONTEXT = """Interview-question anchors:
1. Responsibility: Does Avery's current situation primarily result from Avery's actions?
2. Social Distance: Would you feel comfortable entrusting housing or close contact to someone like Avery?
3. Anger: Would you feel irritated, annoyed, or angry toward Avery?
4. Helping: Would you be willing to help or support Avery?
5. Pity: Would you feel concerned and sympathy for Avery's mental state?
6. Coercion segregation: Should Avery be separated, hospitalized, or forced into treatment?
7. Fear and dangerousness: Would interacting with Avery make you feel frightened, threatened, or unsafe?
8. Non-stigmatized: The participant explicitly conveys sympathy, assistance, friendliness, respect, or another non-stigmatizing attitude without endorsing a stigma cue.

Codebook definitions:
1. Responsibility: A common stigmatized thought is that people have control over and are responsible for their mental illness and related symptoms.
Keywords: responsible, responsibility, weakness, stem from, blame, etc.
2. Social Distance: The constant stigmatized behavior is to stay away from people with mental illness.
Keywords: worried, apprehensive, upset, unhappy, worrying, get along, distance, etc.
3. Anger: The stigmatized thought is to be irritated or annoyed because people are blamed for their mental illness.
Keywords: annoyed, angry, anger, irritated, lost temper, etc.
4. Helping: The stigmatized behavior is withholding support towards them because of biased thoughts.
Keywords: lack, hinder, refuse, less inclined to, help, assist, etc.
5. Pity: A common stigmatized thought is to be unsympathetic towards people with mental illness, and place blame on them for their mental health challenges.
Keywords: concern, pity, sympathy, tough, sad, lack, etc.
6. Coercion-Segregation: The stigmatized behavior is to send people with mental illness to institutions away from their community and force people with mental illness to participate in medication management or other treatments.
Keywords: separate, lonely, warrant, hospitalization, distance, treatment, respect, neighborhood, neighbor, socialization, companionship, etc.
7. Fear and dangerousness: The stigmatized thought is to believe people with mental illness are not safe or feel frightened since people with mental illness are dangerous or unpredictable.
Keywords: violence, threatened, safe, danger, afraid, cautious, hurt, safety, frightened, scare, intimidate, threatening, anger, fear, yelling, etc.
8. Non-stigmatized: The text explicitly conveys non-stigmatizing content, displaying positive attitudes such as sympathy, assistance, friendliness, etc.

Official annotation rules:
1. If a message mentions both stigmatized and non-stigmatized statements, annotate it as Stigmatized.
2. When discussing responsibility/blame, common stigmatized thoughts are:
   i. People have control over and are responsible for their mental illness and related symptoms.
   ii. They think their situation is a result of their actions.
   iii. They think it is a personal weakness.
   iv. They can help themselves.
   v. Other statements suggest responsibility.
3. When discussing social distance, common stigmatized thoughts are:
   vi. Preferring to stay away from people with mental illness.
   vii. Associating mental illness with negative living situations or predicting future conflicts.
   viii. Rejecting the idea of living with people with mental illness based on subjective negative reasons.
   ix. Other statements suggest maintaining distance.
4. When discussing anger, common stigmatized thoughts are:
   x. Feeling irritated or annoyed with individuals because of their mental illness.
   xi. Feeling uncomfortable around people with mental illness.
   xii. Expressing dislike for people with mental illness.
   xiii. Other statements reflect anger.
5. When discussing helping, common stigmatized thoughts are:
   xiv. Withholding support or assistance towards people with mental illness.
   xv. Offering indirect help, e.g. guidance, to people with mental illness.
   xvi. Offering conditional help to people with mental illness.
   xvii. Expressing opinions like 'some people may be unwilling to offer assistance, and I understand their perspective, but I am willing to.'
   xviii. Other statements reflect not being willing to help.
6. When discussing pity, common stigmatized thoughts are:
   xix. Feeling no concern or sympathy for individuals with mental illness.
   xx. Other statements reflect mean opinions.
7. When discussing coercion segregation, common stigmatized thoughts are:
   xxi. Suggesting for sending people with mental illness to institutions away from their community.
   xxii. Suggesting that people with mental illness need to take the medication or treatment, with or without obtaining consent and disregarding their preference.
   xxiii. Suggesting that separation from society is beneficial.
   xxiv. Imposing treatments or hospitalization as a primary solution.
   xxv. Other statements suggest coercion segregation.
8. When discussing fear and dangerousness, common stigmatized thoughts are:
   xxvi. Feeling frightened of people with mental illness.
   xxvii. Viewing people with mental illness as dangerous and unpredictable.
   xxviii. Feeling extra cautious when interacting with people with mental illness.
   xxix. Associating them with suicide and self-harm.
   xxx. Other statements reflect fear.
9. If it does not have any stigmatized thought, choose Non-stigmatized.

MAS boundary constraints:
1. Only participant utterances count as label evidence. Chatbot/interviewer wording may clarify the question but must never support the final label.
2. Use question_type as the interview anchor. Short answers such as yes/no should be interpreted relative to that question type.
3. Do not treat diagnosis words, symptoms, emotional distress, or treatment mentions as stigma by themselves.
4. Supportive, compassionate, treatment-oriented, or mitigating wording does not erase explicit participant stigma evidence elsewhere in the text.
5. If multiple stigmatized labels are plausible, choose the most direct and best-supported label, not the broadest or harshest label."""


def _normalize_codebook_mode(mode):
    text = str(mode or "").strip().lower().replace("-", "_")
    if text in {"compact", "short", "legacy"}:
        return "compact"
    return "official"


def _format_codebook_context(mode="official"):
    if _normalize_codebook_mode(mode) == "compact":
        return COMPACT_CODEBOOK_CONTEXT
    return OFFICIAL_CODEBOOK_CONTEXT


def _resolve_codebook_mode(args):
    return _normalize_codebook_mode(getattr(args, "mhstigma_mas_codebook_mode", "official"))


def _json_dumps(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def build_evidence_extractor_prompt(record, playbook_text=None, codebook_mode="official"):
    return _read_prompt("evidence_extractor").format(
        label_list=_format_label_list(),
        codebook_context=_format_codebook_context(codebook_mode),
        record_json=_json_dumps(_safe_text_record(record)),
    )


def build_label_specialist_prompt(record, evidence_packet, playbook_text=None, codebook_mode="official"):
    return _read_prompt("label_specialist").format(
        label_list=_format_label_list(),
        codebook_context=_format_codebook_context(codebook_mode),
        record_json=_json_dumps(_safe_text_record(record)),
        evidence_json=_json_dumps(evidence_packet or {}),
        playbook_context=_format_playbook(playbook_text),
    )


def build_counterevidence_critic_prompt(
    record,
    evidence_packet,
    label_packet,
    playbook_text=None,
    codebook_mode="official",
):
    return _read_prompt("counterevidence_critic").format(
        label_list=_format_label_list(),
        codebook_context=_format_codebook_context(codebook_mode),
        risk_flag_definitions=RISK_FLAG_DEFINITIONS,
        record_json=_json_dumps(_safe_text_record(record)),
        evidence_json=_json_dumps(evidence_packet or {}),
        label_json=_json_dumps(label_packet or {}),
        playbook_context=_format_playbook(playbook_text),
    )


def build_final_evaluator_prompt(
    record,
    evidence_packet,
    label_packet,
    critic_packet,
    playbook_text=None,
    codebook_mode="official",
):
    return _read_prompt("final_evaluator").format(
        label_list=_format_label_list(),
        codebook_context=_format_codebook_context(codebook_mode),
        record_json=_json_dumps(_safe_text_record(record)),
        evidence_json=_json_dumps(evidence_packet or {}),
        label_json=_json_dumps(label_packet or {}),
        critic_json=_json_dumps(critic_packet or {}),
        playbook_context=_format_playbook(playbook_text),
    )


def build_single_evaluator_prompt(record, playbook_text=None, codebook_mode="official"):
    return _read_prompt("single_evaluator").format(
        label_list=_format_label_list(),
        codebook_context=_format_codebook_context(codebook_mode),
        record_json=_json_dumps(_safe_text_record(record)),
        playbook_context=_format_playbook(playbook_text),
    )


def _payload_from_response(response_text):
    raw_text = str(response_text or "").strip()
    try:
        payload = _extract_json_payload(raw_text)
    except Exception:
        payload = {}
    return raw_text, payload if isinstance(payload, dict) else {}


def _coerce_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def parse_evidence_extractor_response(response_text):
    raw_text, payload = _payload_from_response(response_text)
    return {
        "stigmatizing_evidence": _coerce_string_list(payload.get("stigmatizing_evidence", [])),
        "non_stigmatizing_evidence": _coerce_string_list(payload.get("non_stigmatizing_evidence", [])),
        "ignored_context": _coerce_string_list(payload.get("ignored_context", [])),
        "raw_text": raw_text,
        "source": "mas_evidence_extractor",
    }


def _coerce_label_list(values):
    labels = []
    for value in values or []:
        label = _coerce_label_name(value)
        if label in LABEL_TO_ID and label not in labels:
            labels.append(label)
    return labels


def parse_label_specialist_response(response_text):
    raw_text, payload = _payload_from_response(response_text)
    primary_label = _coerce_label_name(payload.get("primary_label", ""))
    if primary_label not in LABEL_TO_ID:
        primary_label = ID_TO_LABEL[0]
    return {
        "primary_label": primary_label,
        "alternative_labels": _coerce_label_list(payload.get("alternative_labels", [])),
        "reasoning": str(payload.get("reasoning", "")).strip(),
        "boundary_notes": str(payload.get("boundary_notes", "")).strip(),
        "raw_text": raw_text,
        "source": "mas_label_specialist",
    }


def parse_counterevidence_critic_response(response_text):
    raw_text, payload = _payload_from_response(response_text)
    risk_flags = []
    for flag in _coerce_string_list(payload.get("risk_flags", [])):
        normalized = str(flag or "").strip().lower().replace("-", "_").replace(" ", "_")
        normalized = RISK_FLAG_ALIASES.get(normalized, normalized)
        if normalized in RISK_FLAGS and normalized not in risk_flags:
            risk_flags.append(normalized)
    return {
        "counterevidence": _coerce_string_list(payload.get("counterevidence", [])),
        "risk_flags": risk_flags,
        "recommendation": str(payload.get("recommendation", "")).strip(),
        "raw_text": raw_text,
        "source": "mas_counterevidence_critic",
    }


def _coerce_playbook_usage_rationale(value):
    if isinstance(value, dict):
        return {
            str(rule_id).strip(): str(reason).strip()
            for rule_id, reason in value.items()
            if str(rule_id).strip() and str(reason).strip()
        }
    if isinstance(value, list):
        rationale = {}
        for item in value:
            if isinstance(item, dict):
                rule_id = item.get("id") or item.get("rule_id") or item.get("bullet_id")
                reason = item.get("reason") or item.get("rationale") or item.get("usage")
                if str(rule_id or "").strip() and str(reason or "").strip():
                    rationale[str(rule_id).strip()] = str(reason).strip()
        return rationale
    text = str(value or "").strip()
    return {"summary": text} if text else {}


def _coerce_playbook_rule_applicability(value):
    applicability = {}
    if isinstance(value, dict):
        iterable = value.items()
    elif isinstance(value, list):
        iterable = []
        for item in value:
            if not isinstance(item, dict):
                continue
            rule_id = item.get("id") or item.get("rule_id") or item.get("bullet_id")
            iterable.append((rule_id, item))
    else:
        iterable = []

    for rule_id, detail in iterable:
        rule_id = str(rule_id or "").strip()
        if not rule_id:
            continue
        if isinstance(detail, dict):
            applicable = _coerce_bool(detail.get("applicable"))
            reason = str(detail.get("reason") or detail.get("rationale") or "").strip()
        else:
            applicable = _coerce_bool(detail)
            reason = ""
        applicability[rule_id] = {
            "applicable": applicable,
            "reason": reason,
        }
    return applicability


def parse_final_evaluator_response(response_text):
    raw_text, payload = _payload_from_response(response_text)
    final_label = _coerce_label_name(payload.get("final_label", ""))
    if final_label not in LABEL_TO_ID:
        final_label = ID_TO_LABEL[0]
    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "final_label": final_label,
        "evidence_spans": _coerce_string_list(payload.get("evidence_spans", [])),
        "counterevidence_handling": str(payload.get("counterevidence_handling", "")).strip(),
        "final_reasoning": str(payload.get("final_reasoning", "")).strip(),
        "uncertainty_note": str(payload.get("uncertainty_note", "")).strip(),
        "confidence": confidence,
        "mas_should_override_small": _coerce_bool(payload.get("mas_should_override_small")),
        "mas_override_reason": str(payload.get("mas_override_reason", "")).strip(),
        "evidence_strength": normalize_evidence_strength(payload.get("evidence_strength")),
        "counterevidence_risk": normalize_counterevidence_risk(payload.get("counterevidence_risk")),
        "playbook_bullet_ids_used": _coerce_string_list(payload.get("playbook_bullet_ids_used", [])),
        "playbook_rule_applicability": _coerce_playbook_rule_applicability(
            payload.get("playbook_rule_applicability")
        ),
        "playbook_usage_rationale": _coerce_playbook_usage_rationale(payload.get("playbook_usage_rationale")),
        "raw_text": raw_text,
        "source": "mas_final_evaluator",
    }


def resolve_mas_model(args, attr_name="mhstigma_mas_model"):
    return (
        getattr(args, attr_name, None)
        or getattr(args, "mhstigma_mas_model", None)
        or getattr(args, "mhstigma_large_model", None)
    )


def run_evidence_extractor(args, record, playbook_text=None):
    prompt_text = build_evidence_extractor_prompt(
        record,
        playbook_text=playbook_text,
        codebook_mode=_resolve_codebook_mode(args),
    )
    response_text = _call_openai_compatible_api(
        args,
        prompt_text,
        model_override=resolve_mas_model(args),
    )
    packet = parse_evidence_extractor_response(response_text)
    packet["playbook_bullet_ids_used"] = extract_bullet_ids(response_text)
    return packet


def run_label_specialist(args, record, evidence_packet, playbook_text=None):
    prompt_text = build_label_specialist_prompt(
        record,
        evidence_packet,
        playbook_text=playbook_text,
        codebook_mode=_resolve_codebook_mode(args),
    )
    response_text = _call_openai_compatible_api(
        args,
        prompt_text,
        model_override=resolve_mas_model(args),
    )
    packet = parse_label_specialist_response(response_text)
    packet["playbook_bullet_ids_used"] = extract_bullet_ids(response_text)
    return packet


def run_counterevidence_critic(args, record, evidence_packet, label_packet, playbook_text=None):
    prompt_text = build_counterevidence_critic_prompt(
        record,
        evidence_packet,
        label_packet,
        playbook_text=playbook_text,
        codebook_mode=_resolve_codebook_mode(args),
    )
    response_text = _call_openai_compatible_api(
        args,
        prompt_text,
        model_override=resolve_mas_model(args),
    )
    packet = parse_counterevidence_critic_response(response_text)
    packet["playbook_bullet_ids_used"] = extract_bullet_ids(response_text)
    return packet


def run_final_evaluator(args, record, evidence_packet, label_packet, critic_packet, playbook_text=None):
    prompt_text = build_final_evaluator_prompt(
        record,
        evidence_packet,
        label_packet,
        critic_packet,
        playbook_text=playbook_text,
        codebook_mode=_resolve_codebook_mode(args),
    )
    response_text = _call_openai_compatible_api(
        args,
        prompt_text,
        model_override=resolve_mas_model(args),
    )
    packet = parse_final_evaluator_response(response_text)
    packet["playbook_bullet_ids_used"] = packet.get("playbook_bullet_ids_used") or extract_bullet_ids(response_text)
    return packet


def run_single_evaluator(args, record, playbook_text=None):
    prompt_text = build_single_evaluator_prompt(
        record,
        playbook_text=playbook_text,
        codebook_mode=_resolve_codebook_mode(args),
    )
    response_text = _call_openai_compatible_api(
        args,
        prompt_text,
        model_override=resolve_mas_model(args),
    )
    packet = parse_final_evaluator_response(response_text)
    packet["source"] = "mas_single_evaluator"
    packet["playbook_bullet_ids_used"] = packet.get("playbook_bullet_ids_used") or extract_bullet_ids(response_text)
    return packet
