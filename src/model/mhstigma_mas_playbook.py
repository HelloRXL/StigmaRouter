import json
import math
import os
import re
from collections import Counter

from model.mhstigma_label_constraints import (
    get_question_type_candidate_labels,
    label_family,
)


PLAYBOOK_RULES_FILENAME = "stigma_playbook_rules.jsonl"
PLAYBOOK_RULE_CONTEXT_HEADER = "Retrieved playbook rules:"
PLAYBOOK_RULE_SECTION = "hard_scenario_taxonomy"
DEFAULT_PLAYBOOK_TOP_K = 8
MAX_PLAYBOOK_TOP_K = 50
DEFAULT_GLOBAL_PLAYBOOK_TOP_K = 1
MAX_PLAYBOOK_RULE_CHARS = 700
DEFAULT_PLAYBOOK_RETRIEVAL_MODE = "minilm_embedding"
DEFAULT_PLAYBOOK_EMBEDDING_MODEL = os.getenv(
    "MHSTIGMA_PLAYBOOK_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
DEFAULT_PLAYBOOK_EMBEDDING_DEVICE = os.getenv(
    "MHSTIGMA_PLAYBOOK_EMBEDDING_DEVICE",
    "",
)
PLAYBOOK_RETRIEVAL_MODES = ("rule_score", "similarity", "minilm_embedding")
_EMBEDDING_MODEL_CACHE = {}
_EMBEDDING_VECTOR_CACHE = {}
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "but",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "when",
    "with",
}
_PLAYBOOK_CONDITION_STOPWORDS = {
    "participant",
    "response",
    "evidence",
    "label",
    "labels",
    "stigma",
    "stigmatized",
    "cue",
    "cues",
    "question",
    "directly",
    "explicit",
    "explicitly",
}

PLAYBOOK_SECTIONS = (
    "STANCE SOURCE CONFUSION",
    "INSUFFICIENT OR AMBIGUOUS EVIDENCE",
    "LABEL BOUNDARY CONFUSION",
    "QUESTION CUE OVERRELIANCE",
    "STIGMA NONSTIGMA BOUNDARY",
    "OTHERS",
)

SECTION_SLUGS = {
    "STANCE SOURCE CONFUSION": "ssc",
    "INSUFFICIENT OR AMBIGUOUS EVIDENCE": "iae",
    "LABEL BOUNDARY CONFUSION": "lbc",
    "QUESTION CUE OVERRELIANCE": "qco",
    "STIGMA NONSTIGMA BOUNDARY": "snb",
    "OTHERS": "oth",
}

SECTION_TO_SCENARIO = {
    "STANCE SOURCE CONFUSION": "stance_source_confusion",
    "INSUFFICIENT OR AMBIGUOUS EVIDENCE": "insufficient_or_ambiguous_evidence",
    "LABEL BOUNDARY CONFUSION": "label_boundary_confusion",
    "QUESTION CUE OVERRELIANCE": "question_cue_overreliance",
    "STIGMA NONSTIGMA BOUNDARY": "stigma_vs_nonstigma_boundary",
    "OTHERS": "global",
}
SCENARIO_TO_SECTION = {
    scenario: section
    for section, scenario in SECTION_TO_SCENARIO.items()
}

SECTION_ALIASES = {
    "ROLE CONFUSION": "STANCE SOURCE CONFUSION",
    "WEAK EVIDENCE": "INSUFFICIENT OR AMBIGUOUS EVIDENCE",
    "MULTI TURN CONTRADICTION": "INSUFFICIENT OR AMBIGUOUS EVIDENCE",
    "RARE CLASS AMBIGUITY": "LABEL BOUNDARY CONFUSION",
    "QUESTION LEAKAGE": "QUESTION CUE OVERRELIANCE",
    "COUNTER EVIDENCE PRESENT": "STIGMA NONSTIGMA BOUNDARY",
}

SCENARIO_ALIASES = {
    "role_confusion": "stance_source_confusion",
    "weak_evidence": "insufficient_or_ambiguous_evidence",
    "multi_turn_contradiction": "insufficient_or_ambiguous_evidence",
    "multi_turn_revision_contradiction": "insufficient_or_ambiguous_evidence",
    "rare_class_ambiguity": "label_boundary_confusion",
    "question_leakage": "question_cue_overreliance",
    "counter_evidence_present": "stigma_vs_nonstigma_boundary",
    "counterevidence_present": "stigma_vs_nonstigma_boundary",
    "global": "global",
}

LABEL_KEYWORDS = {
    "Non-stigmatized": ("non-stigmatized", "non stigmatized", "supportive", "empathy", "respect"),
    "responsibility": ("responsibility", "responsible", "blame", "fault", "weakness", "control"),
    "social distance": ("social distance", "avoid", "distance", "stay away", "associate", "live with"),
    "fear/dangerousness": ("fear", "danger", "dangerous", "unsafe", "threat", "unpredictable"),
    "anger": ("anger", "angry", "annoy", "irritat", "frustrat", "disgust"),
    "coercion segregation": (
        "coercion",
        "segregation",
        "hospital",
        "institution",
        "forced",
        "remove",
        "separate",
    ),
    "helping": ("helping", "help", "assist", "support"),
    "pity": ("pity", "sympathy", "compassion"),
}


def normalize_section_name(section):
    text = re.sub(r"[_-]+", " ", str(section or "OTHERS").strip()).upper()
    text = re.sub(r"\s+", " ", text)
    text = SECTION_ALIASES.get(text, text)
    return text if text in PLAYBOOK_SECTIONS else "OTHERS"


def initialize_empty_mas_playbook():
    return "\n\n".join(f"## {section}" for section in PLAYBOOK_SECTIONS)


def parse_playbook_line(line):
    match = re.match(r"\[([^\]]+)\]\s+helpful=(\d+)\s+harmful=(\d+)\s+::\s+(.*)", str(line).strip())
    if not match:
        return None
    return {
        "id": match.group(1),
        "helpful": int(match.group(2)),
        "harmful": int(match.group(3)),
        "content": match.group(4),
    }


def format_playbook_line(bullet_id, helpful, harmful, content):
    return f"[{bullet_id}] helpful={int(helpful)} harmful={int(harmful)} :: {str(content).strip()}"


def extract_bullet_ids(text):
    return re.findall(r"\[([A-Za-z][A-Za-z0-9_-]*-\d{3,5})\]", str(text or ""))


def _tokens(text):
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if token not in _STOPWORDS and len(token) > 1
    }


def _token_counts(text):
    return Counter(
        token
        for token in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if token not in _STOPWORDS and len(token) > 1
    )


def _cosine_counts(left, right):
    if not left or not right:
        return 0.0
    overlap = set(left) & set(right)
    numerator = sum(left[token] * right[token] for token in overlap)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def _dot(left, right):
    return float(sum(float(a) * float(b) for a, b in zip(left, right)))


def _normalize_slug(value):
    text = re.sub(r"[^a-zA-Z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    return text


def _normalize_scenario(value):
    text = _normalize_slug(value)
    return SCENARIO_ALIASES.get(text, text or "global")


def section_for_scenario(value):
    scenario = _normalize_scenario(value)
    return SCENARIO_TO_SECTION.get(scenario, "OTHERS")


def _as_text_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        pieces = re.split(r"[,;]", value)
        return [piece.strip() for piece in pieces if piece.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _normalize_label_family(value):
    family = label_family(value)
    if not family:
        return ""
    lowered = str(family).strip().lower().replace("_", " ")
    for known in LABEL_KEYWORDS:
        if lowered == known.lower():
            return known
    return ""


def _extract_label_families(*values):
    labels = []

    def add_label(label):
        normalized = _normalize_label_family(label)
        if normalized and normalized not in labels:
            labels.append(normalized)

    for value in values:
        if value is None:
            continue
        if isinstance(value, (list, tuple, set)):
            for item in value:
                add_label(item)
            continue
        text = str(value)
        add_label(text)
        lowered = text.lower()
        for label, keywords in LABEL_KEYWORDS.items():
            if any(keyword in lowered for keyword in keywords):
                add_label(label)
    return labels


def _parse_structured_rule_content(content):
    fields = {}
    for part in str(content or "").split(" | "):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        key = _normalize_slug(key)
        value = value.strip()
        if not value:
            continue
        if key in {"rule", "use_when", "avoid_when", "evidence_pattern", "labels", "source_memory_ids"}:
            fields[key] = value
    return fields


def _risk_from_counts(helpful, harmful):
    if harmful > helpful:
        return "high"
    if harmful:
        return "medium"
    return "low"


def _status_from_rule(rule, helpful=0, harmful=0):
    explicit_status = str(rule.get("status", "") if isinstance(rule, dict) else "").strip().lower()
    if explicit_status in {"active", "inactive"}:
        return explicit_status
    content = str(rule.get("rule", rule.get("content", "")) if isinstance(rule, dict) else "").strip()
    if harmful > helpful or len(content) > MAX_PLAYBOOK_RULE_CHARS:
        return "inactive"
    return "active"


def _coerce_int(value, default=0):
    try:
        if value in (None, ""):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_float(value, default=0.0):
    try:
        if value in (None, ""):
            return default
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _normalize_rule(rule, section_hint=None):
    rule = dict(rule or {})
    helpful = _coerce_int(rule.get("helpful"), _coerce_int(rule.get("support_count"), 0))
    harmful = _coerce_int(rule.get("harmful"), 0)
    support_count = _coerce_int(rule.get("support_count"), helpful)
    validation_score = _coerce_float(rule.get("validation_score"), helpful - harmful)
    section = str(rule.get("section") or section_hint or PLAYBOOK_RULE_SECTION).strip() or PLAYBOOK_RULE_SECTION
    scenario = _normalize_scenario(rule.get("scenario") or SECTION_TO_SCENARIO.get(normalize_section_name(section_hint)))
    raw_content = str(rule.get("rule", rule.get("content", "")) or "").strip()
    structured_fields = _parse_structured_rule_content(raw_content)
    content = str(structured_fields.get("rule") or raw_content).strip()
    provided_labels = _extract_label_families(rule.get("labels", []))
    structured_labels = _extract_label_families(_as_text_list(structured_fields.get("labels")))
    use_when = str(rule.get("use_when") or structured_fields.get("use_when") or "").strip()
    avoid_when = str(rule.get("avoid_when") or structured_fields.get("avoid_when") or "").strip()
    evidence_pattern = str(rule.get("evidence_pattern") or structured_fields.get("evidence_pattern") or "").strip()
    labels = provided_labels or structured_labels or _extract_label_families(content, use_when, evidence_pattern)
    risk = str(rule.get("risk") or _risk_from_counts(helpful, harmful)).strip().lower()
    if risk not in {"low", "medium", "high"}:
        risk = _risk_from_counts(helpful, harmful)
    source_memory_ids = rule.get("source_memory_ids", _as_text_list(structured_fields.get("source_memory_ids")))
    if isinstance(source_memory_ids, str):
        source_memory_ids = _as_text_list(source_memory_ids)
    elif not isinstance(source_memory_ids, list):
        source_memory_ids = []
    normalized = {
        "id": str(rule.get("id") or rule.get("bullet_id") or "").strip(),
        "section": section,
        "scenario": scenario,
        "labels": labels,
        "rule": content,
        "use_when": use_when,
        "risk": risk,
        "source_memory_ids": [str(item) for item in source_memory_ids if str(item).strip()],
        "status": str(rule.get("status", "") or "").strip().lower(),
        "support_count": support_count,
        "validation_score": validation_score,
    }
    if avoid_when:
        normalized["avoid_when"] = avoid_when
    if evidence_pattern:
        normalized["evidence_pattern"] = evidence_pattern
    normalized["status"] = _status_from_rule(normalized, helpful=helpful, harmful=harmful)
    if not normalized["use_when"]:
        normalized["use_when"] = _default_use_when(normalized)
    return normalized


def _default_use_when(rule):
    scenario = rule.get("scenario", "global")
    labels = ", ".join(rule.get("labels") or [])
    if scenario == "global":
        return "Use as a global MHStigma boundary rule."
    if labels:
        return f"Use for {scenario} cases involving {labels}."
    return f"Use for {scenario} cases."


def build_structured_playbook_rules(playbook_text):
    rules = []
    current_section = "OTHERS"
    seen = set()
    for line in str(playbook_text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            current_section = normalize_section_name(stripped[3:])
            continue
        parsed = parse_playbook_line(stripped)
        if not parsed or parsed["id"] in seen:
            continue
        seen.add(parsed["id"])
        rules.append(
            _normalize_rule(
                {
                    "id": parsed["id"],
                    "section": PLAYBOOK_RULE_SECTION,
                    "scenario": SECTION_TO_SCENARIO.get(current_section, "global"),
                    "content": parsed["content"],
                    "helpful": parsed["helpful"],
                    "harmful": parsed["harmful"],
                    "support_count": parsed["helpful"],
                    "validation_score": parsed["helpful"] - parsed["harmful"],
                },
                section_hint=current_section,
            )
        )
    return sort_playbook_rules(rules)


def sort_playbook_rules(rules):
    normalized = [_normalize_rule(rule) for rule in rules or [] if isinstance(rule, dict)]
    return sorted(
        normalized,
        key=lambda rule: (
            rule.get("status") == "active",
            float(rule.get("validation_score") or 0.0),
            int(rule.get("support_count") or 0),
            -1 if rule.get("risk") == "low" else -2 if rule.get("risk") == "medium" else -3,
            rule.get("id", ""),
        ),
        reverse=True,
    )


def write_playbook_rules_jsonl(path, rules):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for rule in sort_playbook_rules(rules):
            handle.write(json.dumps(rule, ensure_ascii=False, sort_keys=True) + "\n")


def read_playbook_rules_jsonl(path):
    if not path or not os.path.exists(path):
        return []
    rules = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                rules.append(_normalize_rule(payload))
    return sort_playbook_rules(rules)


def _context_labels(context):
    context = context or {}
    labels = []
    for key in (
        "labels",
        "label_pair",
        "small_label",
        "small_pred",
        "judge_label",
        "final_label",
        "final_pred",
        "predicted_label",
    ):
        for label in _extract_label_families(context.get(key)):
            if label not in labels:
                labels.append(label)
    for label in get_question_type_candidate_labels(context.get("question_type")):
        family = _normalize_label_family(label)
        if family and family not in labels:
            labels.append(family)
    return labels


def _question_type_labels(context):
    context = context or {}
    labels = []
    for label in get_question_type_candidate_labels(context.get("question_type")):
        family = _normalize_label_family(label)
        if family and family not in labels:
            labels.append(family)
    return labels


def _context_scenarios(context):
    context = context or {}
    scenarios = []
    primary = _normalize_scenario(context.get("primary_scenario"))
    if primary and primary != "global":
        scenarios.append(primary)
    for flag in context.get("secondary_flags") or []:
        scenario = _normalize_scenario(flag)
        if scenario and scenario != "global" and scenario not in scenarios:
            scenarios.append(scenario)
    return scenarios


def _flatten_context_text(value):
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(_flatten_context_text(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return " ".join(_flatten_context_text(item) for item in value)
    return str(value)


def _flatten_participant_context_text(value):
    if value is None:
        return ""
    if isinstance(value, dict):
        pieces = []
        if value.get("participant_answer") is not None:
            pieces.append(_flatten_context_text(value.get("participant_answer")))
        for key, item in value.items():
            if key in {"question", "question_anchor"}:
                continue
            if key != "participant_answer":
                pieces.append(_flatten_participant_context_text(item))
        return " ".join(pieces)
    if isinstance(value, (list, tuple, set)):
        return " ".join(_flatten_participant_context_text(item) for item in value)
    return str(value)


def _condition_tokens(text):
    return _tokens(text) - _PLAYBOOK_CONDITION_STOPWORDS


def _context_terms(context):
    context = context or {}
    return _tokens(
        " ".join(
            _flatten_participant_context_text(context.get(key))
            for key in (
                "text",
                "qa_context",
                "question_type",
                "primary_scenario",
                "secondary_flags",
                "label_pair",
            )
        )
    )


def _context_similarity_text(context):
    context = context or {}
    return " ".join(
        _flatten_participant_context_text(context.get(key))
        for key in (
            "text",
            "qa_context",
            "question_type",
            "primary_scenario",
            "secondary_flags",
            "label_pair",
        )
    )


def _rule_retrieval_text(rule):
    return " ".join(
        str(rule.get(field) or "")
        for field in (
            "rule",
            "use_when",
            "avoid_when",
            "evidence_pattern",
            "labels",
            "scenario",
        )
    )


def _is_active_rule(rule):
    if rule.get("status") != "active":
        return False
    if len(str(rule.get("rule", ""))) > MAX_PLAYBOOK_RULE_CHARS:
        return False
    if "helpful" in rule or "harmful" in rule:
        if int(rule.get("harmful") or 0) > int(rule.get("helpful") or 0):
            return False
    if float(rule.get("validation_score") or 0.0) < 0:
        return False
    return bool(rule.get("id") and rule.get("rule"))


def _rule_score(rule, context):
    labels = set(_context_labels(context))
    question_labels = set(_question_type_labels(context))
    scenarios = set(_context_scenarios(context))
    context_terms = _context_terms(context)
    rule_labels = set(_extract_label_families(rule.get("labels") or []))
    scenario = rule.get("scenario")
    score = 0.0
    score += min(float(rule.get("validation_score") or 0.0), 8.0) * 0.2
    score += min(int(rule.get("support_count") or 0), 8) * 0.1
    if scenario == "global" or rule.get("section") == "global":
        score += 2.0
    if scenario in scenarios:
        score += 6.0
    score += 2.5 * len(labels & rule_labels)
    if labels and rule_labels and len(labels & rule_labels) >= min(2, len(rule_labels)):
        score += 1.5
    if question_labels and rule_labels:
        if rule_labels & question_labels:
            score += 1.0
        elif "Non-stigmatized" not in rule_labels and scenario != "global":
            score -= 6.0
    text = f"{rule.get('rule', '')} {rule.get('use_when', '')} {rule.get('evidence_pattern', '')}".lower()
    avoid_text = str(rule.get("avoid_when", "")).lower()
    question_type = str((context or {}).get("question_type") or "").replace("_", " ").lower()
    if question_type and question_type in text:
        score += 1.0
    rule_terms = _tokens(text)
    if context_terms and rule_terms:
        overlap = len(context_terms & rule_terms)
        score += min(overlap, 8) * 0.8
        if overlap >= 3:
            score += 2.0
    evidence_overlap = len(context_terms & _condition_tokens(rule.get("evidence_pattern", "")))
    if evidence_overlap:
        score += min(evidence_overlap, 6) * 1.0
        if evidence_overlap >= 2:
            score += 1.0
    avoid_overlap = len(context_terms & _condition_tokens(avoid_text))
    if avoid_overlap:
        score -= min(avoid_overlap, 6) * 2.0
        if avoid_overlap >= 2:
            score -= 2.0
    if rule.get("risk") == "high":
        score -= 1.0
    elif rule.get("risk") == "low":
        score += 0.3
    return score


def _rule_similarity_score(rule, context_counts):
    return _cosine_counts(context_counts, _token_counts(_rule_retrieval_text(rule)))


def _select_by_similarity(active_rules, context, top_k):
    context_counts = _token_counts(_context_similarity_text(context))
    scored = sorted(
        active_rules,
        key=lambda rule: (_rule_similarity_score(rule, context_counts), rule.get("id", "")),
        reverse=True,
    )
    return scored[:top_k]


def _load_embedding_model(model_name):
    cache_key = (model_name, DEFAULT_PLAYBOOK_EMBEDDING_DEVICE)
    if cache_key not in _EMBEDDING_MODEL_CACHE:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Playbook retrieval mode 'minilm_embedding' requires sentence-transformers. "
                "Install sentence-transformers or use --playbook-retrieval-mode rule_score."
            ) from exc
        kwargs = {}
        if DEFAULT_PLAYBOOK_EMBEDDING_DEVICE:
            kwargs["device"] = DEFAULT_PLAYBOOK_EMBEDDING_DEVICE
        _EMBEDDING_MODEL_CACHE[cache_key] = SentenceTransformer(model_name, **kwargs)
    return _EMBEDDING_MODEL_CACHE[cache_key]


def _encode_embedding_texts(texts, model_name):
    model = _load_embedding_model(model_name)
    vectors = [None] * len(texts)
    missing_positions = []
    missing_texts = []
    for index, text in enumerate(texts):
        key = (model_name, str(text or ""))
        cached = _EMBEDDING_VECTOR_CACHE.get(key)
        if cached is None:
            missing_positions.append(index)
            missing_texts.append(key[1])
        else:
            vectors[index] = cached
    if missing_texts:
        encoded = model.encode(
            missing_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        for position, text, vector in zip(missing_positions, missing_texts, encoded):
            value = vector.tolist() if hasattr(vector, "tolist") else list(vector)
            _EMBEDDING_VECTOR_CACHE[(model_name, text)] = value
            vectors[position] = value
    return vectors


def _select_by_minilm_embedding(active_rules, context, top_k, embedding_model=None):
    model_name = embedding_model or DEFAULT_PLAYBOOK_EMBEDDING_MODEL
    texts = [_context_similarity_text(context)] + [
        _rule_retrieval_text(rule) for rule in active_rules
    ]
    vectors = _encode_embedding_texts(texts, model_name)
    query_vector = vectors[0]
    rule_vectors = vectors[1:]
    scored = sorted(
        zip(active_rules, rule_vectors),
        key=lambda item: (_dot(query_vector, item[1]), item[0].get("id", "")),
        reverse=True,
    )
    return [rule for rule, _vector in scored[:top_k]]


def _select_by_rule_score(active_rules, context, top_k):
    top_k = max(0, int(top_k or DEFAULT_PLAYBOOK_TOP_K))
    global_rules = [
        rule for rule in active_rules
        if rule.get("scenario") == "global" or rule.get("section") == "global"
    ]
    non_global_rules = [rule for rule in active_rules if rule not in global_rules]
    scored_global = sorted(
        global_rules,
        key=lambda rule: (_rule_score(rule, context), rule.get("id", "")),
        reverse=True,
    )
    selected = scored_global[: min(DEFAULT_GLOBAL_PLAYBOOK_TOP_K, top_k)]
    selected_ids = {rule["id"] for rule in selected}
    scored = sorted(
        non_global_rules,
        key=lambda rule: (_rule_score(rule, context), rule.get("id", "")),
        reverse=True,
    )
    scenario_cap = max(1, int(math.ceil(top_k / 2.0)))
    scenario_counts = {}
    for rule in scored:
        if len(selected) >= top_k:
            break
        if rule["id"] in selected_ids:
            continue
        scenario = rule.get("scenario") or "global"
        if scenario_counts.get(scenario, 0) >= scenario_cap:
            continue
        selected.append(rule)
        selected_ids.add(rule["id"])
        scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1
    for rule in scored:
        if len(selected) >= top_k:
            break
        if rule["id"] in selected_ids:
            continue
        selected.append(rule)
        selected_ids.add(rule["id"])
    if len(selected) < top_k:
        for rule in scored_global:
            if len(selected) >= top_k:
                break
            if rule["id"] in selected_ids:
                continue
            selected.append(rule)
            selected_ids.add(rule["id"])
    return selected


def retrieve_playbook_rules(
    context,
    top_k=DEFAULT_PLAYBOOK_TOP_K,
    rules=None,
    retrieval_mode=DEFAULT_PLAYBOOK_RETRIEVAL_MODE,
    embedding_model=DEFAULT_PLAYBOOK_EMBEDDING_MODEL,
):
    top_k = max(0, int(top_k or DEFAULT_PLAYBOOK_TOP_K))
    if top_k <= 0:
        return []
    active_rules = [rule for rule in sort_playbook_rules(rules or []) if _is_active_rule(rule)]
    if not active_rules:
        return []
    mode = str(retrieval_mode or DEFAULT_PLAYBOOK_RETRIEVAL_MODE)
    if mode == "similarity":
        return _select_by_similarity(active_rules, context, top_k)
    if mode == "minilm_embedding":
        return _select_by_minilm_embedding(
            active_rules,
            context,
            top_k,
            embedding_model=embedding_model,
        )
    if mode != DEFAULT_PLAYBOOK_RETRIEVAL_MODE:
        raise ValueError(f"Unknown playbook retrieval mode: {mode}")
    return _select_by_rule_score(active_rules, context, top_k)


def format_playbook_rules_for_prompt(rules):
    rules = [_normalize_rule(rule) for rule in rules or [] if isinstance(rule, dict)]
    if not rules:
        return "(no playbook bullets loaded)"
    lines = [
        PLAYBOOK_RULE_CONTEXT_HEADER,
        "Use these as constraints, not label shortcuts; a rule cannot justify stigma without explicit participant evidence.",
    ]
    for rule in rules:
        use_when = rule.get("use_when") or "Use only when explicit participant evidence matches this rule."
        avoid_when = rule.get("avoid_when") or "Do not use if participant evidence does not match the condition."
        lines.append(f"- [{rule['id']}]")
        lines.append(f"  If: {use_when}")
        lines.append(f"  Then: {rule['rule']}")
        lines.append(f"  Avoid: {avoid_when}")
    return "\n".join(lines)


def estimate_playbook_context_tokens(playbook_context):
    text = str(playbook_context or "").strip()
    if not text or text.startswith("(no playbook"):
        return 0
    return max(1, int(math.ceil(len(text) / 4.0)))


def build_retrieved_playbook_context(
    context,
    rules,
    top_k=DEFAULT_PLAYBOOK_TOP_K,
    retrieval_mode=DEFAULT_PLAYBOOK_RETRIEVAL_MODE,
    embedding_model=DEFAULT_PLAYBOOK_EMBEDDING_MODEL,
):
    selected = retrieve_playbook_rules(
        context,
        top_k=top_k,
        rules=rules,
        retrieval_mode=retrieval_mode,
        embedding_model=embedding_model,
    )
    formatted = format_playbook_rules_for_prompt(selected)
    return {
        "rules": selected,
        "text": formatted,
        "ids": [rule["id"] for rule in selected],
        "token_estimate": estimate_playbook_context_tokens(formatted),
    }


def resolve_playbook_top_k(args):
    try:
        value = int(getattr(args, "mhstigma_mas_playbook_top_k", DEFAULT_PLAYBOOK_TOP_K) or DEFAULT_PLAYBOOK_TOP_K)
    except (TypeError, ValueError):
        value = DEFAULT_PLAYBOOK_TOP_K
    return min(max(value, 1), MAX_PLAYBOOK_TOP_K)


def resolve_playbook_retrieval_mode(args):
    mode = str(getattr(args, "mhstigma_mas_playbook_retrieval_mode", DEFAULT_PLAYBOOK_RETRIEVAL_MODE) or DEFAULT_PLAYBOOK_RETRIEVAL_MODE)
    if mode not in PLAYBOOK_RETRIEVAL_MODES:
        return DEFAULT_PLAYBOOK_RETRIEVAL_MODE
    return mode


def resolve_playbook_embedding_model(args):
    return str(
        getattr(args, "mhstigma_mas_playbook_embedding_model", DEFAULT_PLAYBOOK_EMBEDDING_MODEL)
        or DEFAULT_PLAYBOOK_EMBEDDING_MODEL
    )


def is_formatted_playbook_context(playbook_text):
    text = str(playbook_text or "").strip()
    return text.startswith(PLAYBOOK_RULE_CONTEXT_HEADER) or text.startswith("(no playbook")


def update_bullet_counts(playbook_text, bullet_tags):
    tag_map = {}
    for tag in bullet_tags or []:
        if not isinstance(tag, dict):
            continue
        bullet_id = tag.get("id") or tag.get("bullet")
        tag_value = str(tag.get("tag", "neutral")).strip().lower()
        if bullet_id:
            tag_map[str(bullet_id)] = tag_value

    updated_lines = []
    for line in str(playbook_text or "").splitlines():
        parsed = parse_playbook_line(line)
        if not parsed or parsed["id"] not in tag_map:
            updated_lines.append(line)
            continue

        tag_value = tag_map[parsed["id"]]
        helpful = parsed["helpful"] + (1 if tag_value == "helpful" else 0)
        harmful = parsed["harmful"] + (1 if tag_value == "harmful" else 0)
        updated_lines.append(format_playbook_line(parsed["id"], helpful, harmful, parsed["content"]))
    return "\n".join(updated_lines)


def _insert_bullet(playbook_text, section, bullet_line):
    lines = str(playbook_text or initialize_empty_mas_playbook()).splitlines()
    target_header = f"## {section}"
    target_index = None
    for idx, line in enumerate(lines):
        if line.strip() == target_header:
            target_index = idx
            break

    if target_index is None:
        lines.append("")
        lines.append(target_header)
        lines.append(bullet_line)
        return "\n".join(lines)

    insert_at = target_index + 1
    while insert_at < len(lines) and not lines[insert_at].strip().startswith("## "):
        insert_at += 1
    lines.insert(insert_at, bullet_line)
    return "\n".join(lines)


def _format_added_rule_content(operation):
    rule_text = str(operation.get("rule") or operation.get("content") or "").strip()
    if not rule_text:
        return ""
    labels = _as_text_list(operation.get("labels"))
    source_memory_ids = _as_text_list(operation.get("source_memory_ids"))
    structured_fields = {
        "Rule": rule_text,
        "Use when": str(operation.get("use_when") or "").strip(),
        "Avoid when": str(operation.get("avoid_when") or "").strip(),
        "Evidence pattern": str(operation.get("evidence_pattern") or "").strip(),
        "Labels": ", ".join(labels),
        "Source memory IDs": ", ".join(source_memory_ids),
    }
    if any(value for key, value in structured_fields.items() if key != "Rule"):
        return " | ".join(f"{key}: {value}" for key, value in structured_fields.items() if value)
    return rule_text


def apply_curator_operations(playbook_text, operations, next_id=1):
    updated = playbook_text or initialize_empty_mas_playbook()
    applied = []
    current_id = int(next_id)

    for operation in operations or []:
        if not isinstance(operation, dict):
            continue
        op_type = str(operation.get("type", "")).strip().upper()
        if op_type != "ADD":
            continue

        section = normalize_section_name(operation.get("section") or section_for_scenario(operation.get("scenario")))
        content = str(operation.get("rule") or operation.get("content") or "").strip()
        if not content:
            continue
        slug = SECTION_SLUGS.get(section, "oth")
        bullet_id = f"{slug}-{current_id:05d}"
        current_id += 1
        bullet_content = _format_added_rule_content(operation)
        updated = _insert_bullet(updated, section, format_playbook_line(bullet_id, 0, 0, bullet_content))
        applied_operation = {
            "type": "ADD",
            "section": section,
            "bullet_id": bullet_id,
            "content": content,
        }
        for key in ("scenario", "labels", "use_when", "avoid_when", "evidence_pattern", "source_memory_ids"):
            value = operation.get(key)
            if value not in (None, "", []):
                applied_operation[key] = _as_text_list(value) if key in {"labels", "source_memory_ids"} else str(value).strip()
        applied.append(applied_operation)

    return updated, current_id, applied


def get_playbook_stats(playbook_text):
    stats = {
        "total_bullets": 0,
        "high_performing": 0,
        "problematic": 0,
        "unused": 0,
        "by_section": {},
    }
    current_section = "OTHERS"
    for line in str(playbook_text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            current_section = normalize_section_name(stripped[3:])
            stats["by_section"].setdefault(current_section, {"count": 0, "helpful": 0, "harmful": 0})
            continue
        parsed = parse_playbook_line(stripped)
        if not parsed:
            continue
        stats["total_bullets"] += 1
        if parsed["helpful"] > 5 and parsed["harmful"] < 2:
            stats["high_performing"] += 1
        elif parsed["harmful"] >= parsed["helpful"] and parsed["harmful"] > 0:
            stats["problematic"] += 1
        elif parsed["helpful"] + parsed["harmful"] == 0:
            stats["unused"] += 1
        bucket = stats["by_section"].setdefault(current_section, {"count": 0, "helpful": 0, "harmful": 0})
        bucket["count"] += 1
        bucket["helpful"] += parsed["helpful"]
        bucket["harmful"] += parsed["harmful"]
    return stats
