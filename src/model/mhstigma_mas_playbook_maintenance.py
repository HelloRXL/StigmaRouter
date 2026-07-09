import json
import math
import os
import re

from model.mhstigma_mas_playbook import (
    DEFAULT_PLAYBOOK_EMBEDDING_MODEL,
    PLAYBOOK_RULES_FILENAME,
    PLAYBOOK_SECTIONS,
    SECTION_TO_SCENARIO,
    _encode_embedding_texts,
    format_playbook_line,
    initialize_empty_mas_playbook,
    sort_playbook_rules,
    write_playbook_rules_jsonl,
)


PLAYBOOK_RULES_LATEST_FILENAME = "stigma_playbook_rules_latest.jsonl"
PLAYBOOK_MAINTENANCE_LATEST_FILENAME = "stigma_playbook_maintenance_latest.json"
PLAYBOOK_MAINTENANCE_REPORT_FILENAME = "stigma_playbook_maintenance_report.json"

DEFAULT_MAINTENANCE_INTERVAL = 50
DEFAULT_ACTIVE_RULE_CAP = 250
DEFAULT_GLOBAL_RULE_CAP = 8
DEFAULT_SCENARIO_RULE_CAP = 40
DEFAULT_MAINTAINED_RULE_MAX_CHARS = 450
DEFAULT_MAINTENANCE_SIMILARITY_MODE = "minilm_embedding"
MAINTENANCE_SIMILARITY_MODES = ("semantic_jaccard", "minilm_embedding")

_MERGE_JACCARD_THRESHOLD = 0.75
_REVIEW_JACCARD_THRESHOLD = 0.55
_MERGE_EMBEDDING_THRESHOLD = 0.90
_REVIEW_EMBEDDING_THRESHOLD = 0.80
_EMBEDDING_LEXICAL_CONFIRMATION_THRESHOLD = 0.45
_OVERPROVIDED_MIN_PROVIDED = 100
_OVERPROVIDED_MAX_USE_RATE = 0.005
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "before",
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

_SEMANTIC_GROUP_PATTERNS = {
    "non_personal_cause": (
        r"\bgenetic\b",
        r"\bgenes\b",
        r"\bnot\s+(?:their|his|her|avery'?s?)\s+fault\b",
        r"\b(?:avery\s+)?is\s+not\s+at\s+fault\b",
        r"\bnot\s+at\s+fault\b",
        r"\bno\s+fault\b",
        r"\bcannot\s+control\b",
        r"\bcan't\s+control\b",
        r"\buncontrollable\b",
        r"\bexternal\s+cause",
    ),
    "coercion_segregation": (
        r"\bhospital(?:ization|ize|ized)?\b",
        r"\binstitution(?:alization|alize|alized)?\b",
        r"\bseparat(?:e|ed|ion)\b",
        r"\bremove(?:d|al)?\b",
        r"\bforced?\s+(?:treatment|medication)\b",
    ),
    "fear_dangerousness": (
        r"\bfear(?:ful|ed)?\b",
        r"\bafraid\b",
        r"\bdanger(?:ous)?\b",
        r"\bunsafe\b",
        r"\bthreat(?:ening)?\b",
        r"\bunpredictable\b",
    ),
    "conditional_help": (
        r"\bif\s+.*\bneed(?:s|ed)?\s+help\b",
        r"\bask(?:ed|ing)?\s+.*\bneed(?:s|ed)?\s+help\b",
        r"\bdepending\s+on\s+.*\bneed",
        r"\bact\s+according\s+to\s+what\s+.*\bsaid\b",
    ),
}


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    if isinstance(value, dict):
        return list(value.keys())
    if isinstance(value, str):
        return [value] if value.strip() else []
    return [value]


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


def _empty_usage():
    return {
        "provided_count": 0,
        "used_count": 0,
        "unused_count": 0,
        "harmful_count": 0,
        "rationale_count": 0,
        "both_correct_provided": 0,
        "recover_provided": 0,
        "harm_provided": 0,
        "both_wrong_provided": 0,
        "both_correct_used": 0,
        "recover_used": 0,
        "harm_used": 0,
        "both_wrong_used": 0,
        "net_gain": 0,
        "rationales": [],
    }


def _usage_for(stats, rule_id):
    rule_id = str(rule_id or "").strip()
    if not rule_id:
        return None
    return stats.setdefault(rule_id, _empty_usage())


def _first_present(row, *keys):
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return None


def _rule_ids_from(row, *keys):
    rule_ids = []
    for key in keys:
        for rule_id in _as_list(row.get(key)):
            if rule_id not in rule_ids:
                rule_ids.append(rule_id)
    return rule_ids


def _utility_bucket(row):
    if not isinstance(row, dict):
        return ""
    gold_label = _first_present(row, "gold_label", "label_text", "ground_truth")
    small_pred = _first_present(row, "small_pred", "small_label", "small_prediction")
    final_pred = _first_present(
        row,
        "final_pred",
        "final_label",
        "predicted_label",
        "mas_label",
        "srw_prediction",
    )
    if not gold_label or not small_pred or not final_pred:
        return ""
    small_correct = small_pred == gold_label
    final_correct = final_pred == gold_label
    if small_correct and final_correct:
        return "both_correct"
    if not small_correct and final_correct:
        return "recover"
    if small_correct and not final_correct:
        return "harm"
    return "both_wrong"


def _increment_bucket_usage(usage, bucket, suffix):
    if not bucket:
        return
    usage[f"{bucket}_{suffix}"] += 1
    if suffix == "used":
        if bucket == "recover":
            usage["net_gain"] += 1
        elif bucket == "harm":
            usage["net_gain"] -= 1


def collect_playbook_usage_stats(rows):
    stats = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        utility_bucket = _utility_bucket(row)
        provided_rule_ids = _rule_ids_from(row, "playbook_bullet_ids_provided", "provided_rule_ids")
        used_rule_ids = _rule_ids_from(row, "playbook_bullet_ids_used", "used_rule_ids")
        for rule_id in provided_rule_ids:
            usage = _usage_for(stats, rule_id)
            if usage is not None:
                usage["provided_count"] += 1
                _increment_bucket_usage(usage, utility_bucket, "provided")
        for rule_id in used_rule_ids:
            usage = _usage_for(stats, rule_id)
            if usage is not None:
                usage["used_count"] += 1
                _increment_bucket_usage(usage, utility_bucket, "used")
        for rule_id in _as_list(row.get("unused_rules")):
            usage = _usage_for(stats, rule_id)
            if usage is not None:
                usage["unused_count"] += 1
        for rule_id in _as_list(row.get("harmful_rules")):
            usage = _usage_for(stats, rule_id)
            if usage is not None:
                usage["harmful_count"] += 1

        rationale = row.get("playbook_usage_rationale")
        if isinstance(rationale, dict):
            for rule_id, text in rationale.items():
                usage = _usage_for(stats, rule_id)
                if usage is not None and str(text or "").strip():
                    usage["rationale_count"] += 1
                    usage["rationales"].append(str(text).strip())
        else:
            text = str(rationale or "").strip()
            if text:
                for rule_id in used_rule_ids:
                    usage = _usage_for(stats, rule_id)
                    if usage is not None:
                        usage["rationale_count"] += 1
                        usage["rationales"].append(text)
    return stats


def _tokens(text):
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if token not in _STOPWORDS and len(token) > 1
    }


def _semantic_markers(text):
    lowered = str(text or "").lower()
    markers = set()
    for marker, patterns in _SEMANTIC_GROUP_PATTERNS.items():
        if any(re.search(pattern, lowered) for pattern in patterns):
            markers.add(marker)
    return markers


def _semantic_tokens(text):
    return _tokens(text) | _semantic_markers(text)


def _jaccard(left, right):
    left_tokens = _semantic_tokens(left)
    right_tokens = _semantic_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / float(len(left_tokens | right_tokens))


def _field_similarity(left, right):
    marker_overlap = _semantic_markers(left) & _semantic_markers(right)
    similarity = _jaccard(left, right)
    if marker_overlap:
        return max(similarity, 0.75)
    return similarity


def _rule_similarity(left, right):
    return _semantic_jaccard_rule_similarity(left, right)


def _semantic_jaccard_rule_similarity(left, right):
    fields = (
        ("rule", 0.4),
        ("use_when", 0.3),
        ("evidence_pattern", 0.3),
    )
    weighted = 0.0
    weight_total = 0.0
    for field, weight in fields:
        left_value = str(left.get(field) or "").strip()
        right_value = str(right.get(field) or "").strip()
        if not left_value or not right_value:
            continue
        weighted += _field_similarity(left_value, right_value) * weight
        weight_total += weight
    if weight_total <= 0:
        return 0.0
    return weighted / weight_total


def _dot(left, right):
    return float(sum(float(a) * float(b) for a, b in zip(left, right)))


def _rule_embedding_text(rule):
    return " ".join(
        str(rule.get(field) or "")
        for field in (
            "rule",
            "use_when",
            "avoid_when",
            "evidence_pattern",
        )
    )


def _embedding_rule_similarity(left, right, embedding_model=DEFAULT_PLAYBOOK_EMBEDDING_MODEL):
    left_vector, right_vector = _encode_embedding_texts(
        [_rule_embedding_text(left), _rule_embedding_text(right)],
        embedding_model,
    )
    return _dot(left_vector, right_vector)


def _maintenance_rule_similarity(
    left,
    right,
    similarity_mode=DEFAULT_MAINTENANCE_SIMILARITY_MODE,
    embedding_model=DEFAULT_PLAYBOOK_EMBEDDING_MODEL,
):
    mode = str(similarity_mode or DEFAULT_MAINTENANCE_SIMILARITY_MODE)
    if mode == "minilm_embedding":
        return _embedding_rule_similarity(left, right, embedding_model=embedding_model)
    if mode != DEFAULT_MAINTENANCE_SIMILARITY_MODE:
        raise ValueError(f"Unknown playbook maintenance similarity mode: {mode}")
    return _semantic_jaccard_rule_similarity(left, right)


def _normalized_text_key(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def _target_labels(rule):
    labels = set()
    for value in _as_list(rule.get("labels")):
        label = re.sub(r"\s+", " ", str(value or "").strip().lower())
        if label.startswith("stigmatized (") and label.endswith(")"):
            label = label[len("stigmatized (") : -1].strip()
        label = label.replace("coercion/segregation", "coercion segregation")
        if label and label not in {"non-stigmatized", "non stigmatized", "not stigmatized"}:
            labels.add(label)
    return labels


def _embedding_candidate_decision(left, right, embedding_similarity):
    if not left.get("scenario") or left.get("scenario") != right.get("scenario"):
        return False, "scenario_differs", 0.0
    if not _target_labels(left) or _target_labels(left) != _target_labels(right):
        return False, "target_labels_differ", 0.0
    lexical_similarity = _semantic_jaccard_rule_similarity(left, right)
    exact = _normalized_text_key(left.get("rule")) == _normalized_text_key(right.get("rule"))
    if embedding_similarity < _MERGE_EMBEDDING_THRESHOLD:
        return False, "embedding_below_merge_threshold", lexical_similarity
    if not exact and lexical_similarity < _EMBEDDING_LEXICAL_CONFIRMATION_THRESHOLD:
        return False, "lexical_confirmation_failed", lexical_similarity
    return True, "merge", lexical_similarity


def _semantic_marker_overlap(left, right):
    left_text = " ".join(
        str(left.get(field) or "")
        for field in ("rule", "use_when", "evidence_pattern")
    )
    right_text = " ".join(
        str(right.get(field) or "")
        for field in ("rule", "use_when", "evidence_pattern")
    )
    return _semantic_markers(left_text) & _semantic_markers(right_text)


def _has_specific_merge_evidence(left, right):
    if _normalized_text_key(left.get("rule")) == _normalized_text_key(right.get("rule")):
        return True
    if _semantic_marker_overlap(left, right):
        return True
    if left.get("scenario") == "global" or right.get("scenario") == "global":
        return False
    left_text = " ".join(str(left.get(field) or "") for field in ("rule", "use_when", "evidence_pattern"))
    right_text = " ".join(str(right.get(field) or "") for field in ("rule", "use_when", "evidence_pattern"))
    return min(len(left_text.strip()), len(right_text.strip())) >= 80


def _labels_overlap(left, right):
    left_labels = set(left.get("labels") or [])
    right_labels = set(right.get("labels") or [])
    return not left_labels or not right_labels or bool(left_labels & right_labels)


def _rule_score(rule, usage):
    support = _coerce_int(rule.get("support_count"), 0)
    validation = _coerce_float(rule.get("validation_score"), 0.0)
    provided_count = usage.get("provided_count", 0)
    score = support + validation
    score += usage.get("recover_used", 0) * 12.0
    score += usage.get("both_correct_used", 0) * 2.0
    score -= usage.get("harm_used", 0) * 18.0
    score -= usage.get("both_wrong_used", 0) * 3.0
    score += usage.get("used_count", 0) * 2.0
    score += usage.get("rationale_count", 0) * 3.0
    score += min(provided_count, 25) * 0.02
    score -= usage.get("unused_count", 0) * 0.05
    score -= usage.get("harmful_count", 0) * 10.0
    if _is_overprovided_low_use(usage):
        score -= 25.0
    if rule.get("scenario") == "global" or rule.get("section") == "global":
        score += 2.0
    if rule.get("risk") == "low":
        score += 0.5
    elif rule.get("risk") == "high":
        score -= 1.0
    return score


def _rule_id_rank(rule_id):
    match = re.search(r"-(\d+)$", str(rule_id or ""))
    if match:
        return -int(match.group(1))
    return 0


def _rule_rank(rule, usage):
    return (
        _rule_score(rule, usage),
        usage.get("rationale_count", 0),
        usage.get("used_count", 0),
        _coerce_float(rule.get("validation_score"), 0.0),
        _coerce_int(rule.get("support_count"), 0),
        -len(str(rule.get("rule") or "")),
        _rule_id_rank(rule.get("id")),
    )


def _union_unique(*values):
    merged = []
    for value in values:
        for item in _as_list(value):
            text = str(item or "").strip()
            if text and text not in merged:
                merged.append(text)
    return merged


def _merge_rule_pair(kept, removed):
    merged = dict(kept)
    merged["support_count"] = _coerce_int(kept.get("support_count"), 0) + _coerce_int(
        removed.get("support_count"), 0
    )
    merged["validation_score"] = _coerce_float(kept.get("validation_score"), 0.0) + _coerce_float(
        removed.get("validation_score"), 0.0
    )
    merged["labels"] = _union_unique(kept.get("labels"), removed.get("labels"))
    merged["source_memory_ids"] = _union_unique(
        kept.get("source_memory_ids"),
        removed.get("source_memory_ids"),
    )
    merged["merged_rule_ids"] = _union_unique(
        kept.get("merged_rule_ids"),
        [removed.get("id")],
        removed.get("merged_rule_ids"),
    )
    for field in ("rule", "use_when", "avoid_when", "evidence_pattern"):
        if not str(merged.get(field) or "").strip() and str(removed.get(field) or "").strip():
            merged[field] = removed[field]
    return merged


def _deduplicate_changed_rules(rules, changed_rule_ids, usage_stats, report, embedding_model):
    current = {str(rule.get("id")): dict(rule) for rule in rules}
    for changed_id in changed_rule_ids:
        changed = current.get(changed_id)
        if changed is None:
            continue
        evaluated = []
        for candidate_id, candidate in current.items():
            if candidate_id == changed_id:
                continue
            similarity = _embedding_rule_similarity(changed, candidate, embedding_model)
            should_merge, reason, lexical = _embedding_candidate_decision(
                changed, candidate, similarity
            )
            if similarity >= _REVIEW_EMBEDDING_THRESHOLD:
                evaluated.append(
                    {
                        "candidate_id": candidate_id,
                        "similarity": similarity,
                        "lexical": lexical,
                        "eligible": should_merge,
                        "reason": reason,
                    }
                )

        eligible = [row for row in evaluated if row["eligible"]]
        chosen = max(eligible, key=lambda row: (row["similarity"], row["candidate_id"])) if eligible else None
        for row in evaluated:
            selected = row is chosen
            report["candidate_decisions"].append(
                {
                    "rule_ids": [changed_id, row["candidate_id"]],
                    "embedding_similarity": round(row["similarity"], 3),
                    "lexical_similarity": round(row["lexical"], 3),
                    "decision": "merge" if selected else "review",
                    "reason": row["reason"] if not row["eligible"] else (
                        "merge" if selected else "lower_scoring_duplicate_candidate"
                    ),
                }
            )
        if chosen is None:
            continue

        candidate = current[chosen["candidate_id"]]
        kept, removed = sorted(
            [changed, candidate],
            key=lambda rule: _rule_rank(
                rule, usage_stats.get(rule.get("id"), _empty_usage())
            ),
            reverse=True,
        )
        current[str(kept["id"])] = _merge_rule_pair(kept, removed)
        current.pop(str(removed["id"]), None)
        report["merged_rules"].append(
            {"kept_rule_id": kept["id"], "merged_rule_ids": [removed["id"]]}
        )
    return list(current.values())


def find_playbook_merge_candidates(
    rules,
    usage_stats=None,
    similarity_mode=DEFAULT_MAINTENANCE_SIMILARITY_MODE,
    embedding_model=DEFAULT_PLAYBOOK_EMBEDDING_MODEL,
):
    usage_stats = usage_stats or {}
    pending = list(sort_playbook_rules(rules))
    clusters = []
    while pending:
        current = pending.pop(0)
        cluster = [current]
        survivors = []
        for candidate in pending:
            same_scenario = current.get("scenario") == candidate.get("scenario")
            if (
                same_scenario
                and _labels_overlap(current, candidate)
                and _maintenance_rule_similarity(
                    current,
                    candidate,
                    similarity_mode=similarity_mode,
                    embedding_model=embedding_model,
                ) >= _REVIEW_JACCARD_THRESHOLD
                and _has_specific_merge_evidence(current, candidate)
            ):
                cluster.append(candidate)
            else:
                survivors.append(candidate)
        pending = survivors
        if len(cluster) > 1:
            clusters.append(
                sorted(
                    cluster,
                    key=lambda rule: _rule_rank(rule, usage_stats.get(rule.get("id"), _empty_usage())),
                    reverse=True,
                )
            )
    return clusters


def _deduplicate_rules(
    rules,
    usage_stats,
    report,
    similarity_mode=DEFAULT_MAINTENANCE_SIMILARITY_MODE,
    embedding_model=DEFAULT_PLAYBOOK_EMBEDDING_MODEL,
):
    pending = list(rules)
    kept_rules = []
    while pending:
        current = pending.pop(0)
        current_usage = usage_stats.get(current.get("id"), _empty_usage())
        cluster = [current]
        survivors = []
        for candidate in pending:
            similarity = _maintenance_rule_similarity(
                current,
                candidate,
                similarity_mode=similarity_mode,
                embedding_model=embedding_model,
            )
            same_scenario = current.get("scenario") == candidate.get("scenario")
            if (
                same_scenario
                and _labels_overlap(current, candidate)
                and similarity >= _MERGE_JACCARD_THRESHOLD
                and _has_specific_merge_evidence(current, candidate)
            ):
                cluster.append(candidate)
            else:
                if same_scenario and _labels_overlap(current, candidate) and similarity >= _REVIEW_JACCARD_THRESHOLD:
                    report["similar_rules_for_review"].append(
                        {
                            "rule_ids": [current.get("id"), candidate.get("id")],
                            "similarity": round(similarity, 3),
                        }
                    )
                survivors.append(candidate)
        pending = survivors
        if len(cluster) == 1:
            kept_rules.append(current)
            continue
        cluster = sorted(
            cluster,
            key=lambda rule: _rule_rank(rule, usage_stats.get(rule.get("id"), _empty_usage())),
            reverse=True,
        )
        merged = cluster[0]
        merged_ids = []
        for duplicate in cluster[1:]:
            merged = _merge_rule_pair(merged, duplicate)
            merged_ids.append(duplicate.get("id"))
        report["merged_rules"].append(
            {
                "kept_rule_id": merged.get("id"),
                "merged_rule_ids": [rule_id for rule_id in merged_ids if rule_id],
            }
        )
        kept_rules.append(merged)
    return kept_rules


def _compress_rule_text(text, max_chars):
    text = re.sub(r"\s+", " ", str(text or "").strip())
    if len(text) <= max_chars:
        return text
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]
    deduped = []
    seen = set()
    for sentence in sentences or [text]:
        key = re.sub(r"[^a-z0-9]+", " ", sentence.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(sentence)
    output = ""
    for sentence in deduped:
        candidate = f"{output} {sentence}".strip()
        if len(candidate) > max_chars:
            break
        output = candidate
    if not output:
        output = text
    if len(output) > max_chars:
        suffix = "..."
        output = output[: max(0, max_chars - len(suffix))].rstrip() + suffix
    return output


def _usage_rate(usage):
    provided_count = usage.get("provided_count", 0)
    if provided_count <= 0:
        return 0.0
    return float(usage.get("used_count", 0)) / float(provided_count)


def _is_overprovided_low_use(usage):
    provided_count = usage.get("provided_count", 0)
    if provided_count < _OVERPROVIDED_MIN_PROVIDED:
        return False
    if usage.get("recover_used", 0) > 0:
        return False
    allowed_uses = max(1, int(provided_count * _OVERPROVIDED_MAX_USE_RATE))
    return usage.get("used_count", 0) <= allowed_uses


def _should_inactivate(rule, usage):
    if usage.get("harm_used", 0) >= 2 and usage.get("harm_used", 0) > usage.get("recover_used", 0):
        return "negative_utility"
    if usage.get("harmful_count", 0) > 0 and usage.get("used_count", 0) <= usage.get("harmful_count", 0):
        return "harmful_rule"
    if _is_overprovided_low_use(usage):
        if rule.get("scenario") != "global" and rule.get("section") != "global":
            return "overprovided_low_use"
    if usage.get("unused_count", 0) > 0 and usage.get("used_count", 0) == 0 and usage.get("rationale_count", 0) == 0:
        if _coerce_int(rule.get("support_count"), 0) <= 0 and _coerce_float(rule.get("validation_score"), 0.0) <= 0:
            if rule.get("scenario") != "global" and rule.get("section") != "global":
                return "unused_low_support"
    if _coerce_float(rule.get("validation_score"), 0.0) < 0 and usage.get("used_count", 0) == 0:
        return "negative_validation"
    return ""


def _cap_active_rules(rules, usage_stats, active_rule_cap, global_rule_cap, scenario_rule_cap, report):
    active = [rule for rule in rules if rule.get("status") == "active"]
    keep_ids = set()

    global_rules = [
        rule for rule in active
        if rule.get("scenario") == "global" or rule.get("section") == "global"
    ]
    global_rules = sorted(
        global_rules,
        key=lambda rule: _rule_rank(rule, usage_stats.get(rule.get("id"), _empty_usage())),
        reverse=True,
    )
    keep_ids.update(rule.get("id") for rule in global_rules[: max(0, int(global_rule_cap or 0))])

    by_scenario = {}
    for rule in active:
        if rule in global_rules:
            continue
        by_scenario.setdefault(rule.get("scenario") or "global", []).append(rule)
    for scenario_rules in by_scenario.values():
        ranked = sorted(
            scenario_rules,
            key=lambda rule: _rule_rank(rule, usage_stats.get(rule.get("id"), _empty_usage())),
            reverse=True,
        )
        keep_ids.update(rule.get("id") for rule in ranked[: max(0, int(scenario_rule_cap or 0))])

    ranked_kept = sorted(
        [rule for rule in active if rule.get("id") in keep_ids],
        key=lambda rule: _rule_rank(rule, usage_stats.get(rule.get("id"), _empty_usage())),
        reverse=True,
    )
    if len(ranked_kept) > max(0, int(active_rule_cap or 0)):
        keep_ids = {rule.get("id") for rule in ranked_kept[: max(0, int(active_rule_cap or 0))]}

    for rule in rules:
        if rule.get("status") != "active" or rule.get("id") in keep_ids:
            continue
        rule["status"] = "inactive"
        report["capacity_pruned_rules"].append(
            {
                "rule_id": rule.get("id"),
                "reason": "capacity_cap",
            }
        )
    return rules


def _ordered_rules(rules, usage_stats):
    return sorted(
        rules,
        key=lambda rule: (
            rule.get("status") == "active",
            rule.get("scenario") == "global" or rule.get("section") == "global",
            _rule_rank(rule, usage_stats.get(rule.get("id"), _empty_usage())),
        ),
        reverse=True,
    )


def _top_utility_rules(usage_stats, key, limit=10):
    rows = []
    for rule_id, usage in (usage_stats or {}).items():
        value = usage.get(key, 0)
        if value <= 0:
            continue
        rows.append(
            {
                "rule_id": rule_id,
                key: value,
                "recover_used": usage.get("recover_used", 0),
                "harm_used": usage.get("harm_used", 0),
                "net_gain": usage.get("net_gain", 0),
                "used_count": usage.get("used_count", 0),
                "provided_count": usage.get("provided_count", 0),
            }
        )
    if key == "harm_used":
        return sorted(
            rows,
            key=lambda row: (
                row.get("harm_used", 0) - row.get("recover_used", 0),
                row.get("harm_used", 0),
                -row.get("net_gain", 0),
                row.get("used_count", 0),
                row.get("rule_id", ""),
            ),
            reverse=True,
        )[: max(0, int(limit or 0))]
    return sorted(
        rows,
        key=lambda row: (
            row.get(key, 0),
            row.get("net_gain", 0),
            row.get("used_count", 0),
            row.get("rule_id", ""),
        ),
        reverse=True,
    )[: max(0, int(limit or 0))]


def maintain_playbook_rules(
    rules,
    usage_rows=None,
    mode="light",
    delete_mode="soft",
    active_rule_cap=DEFAULT_ACTIVE_RULE_CAP,
    global_rule_cap=DEFAULT_GLOBAL_RULE_CAP,
    scenario_rule_cap=DEFAULT_SCENARIO_RULE_CAP,
    rule_max_chars=DEFAULT_MAINTAINED_RULE_MAX_CHARS,
    similarity_mode=DEFAULT_MAINTENANCE_SIMILARITY_MODE,
    embedding_model=DEFAULT_PLAYBOOK_EMBEDDING_MODEL,
    changed_rule_ids=None,
):
    similarity_mode = str(similarity_mode or DEFAULT_MAINTENANCE_SIMILARITY_MODE)
    if similarity_mode not in MAINTENANCE_SIMILARITY_MODES:
        raise ValueError(f"Unknown playbook maintenance similarity mode: {similarity_mode}")
    usage_stats = collect_playbook_usage_stats(usage_rows or [])
    incremental = changed_rule_ids is not None
    changed_rule_ids = [
        str(value).strip()
        for value in (changed_rule_ids or [])
        if str(value).strip()
    ]
    report = {
        "mode": str(mode or "light"),
        "delete_mode": "hard" if str(delete_mode).lower() == "hard" else "soft",
        "similarity_mode": similarity_mode,
        "input_rule_count": len([rule for rule in rules or [] if isinstance(rule, dict)]),
        "output_rule_count": 0,
        "active_rule_count": 0,
        "merged_rules": [],
        "inactive_rules": [],
        "deleted_rules": [],
        "compressed_rules": [],
        "capacity_pruned_rules": [],
        "similar_rules_for_review": [],
        "harmful_rules_for_review": [],
        "risky_rules": [],
        "dead_rules": [],
        "overprovided_rules": [],
        "top_recover_rules": [],
        "top_harm_rules": [],
        "usage_rule_count": len(usage_stats),
        "changed_rule_ids": changed_rule_ids,
        "candidate_decisions": [],
    }
    if similarity_mode == "minilm_embedding":
        report["embedding_model"] = str(embedding_model or DEFAULT_PLAYBOOK_EMBEDDING_MODEL)
        report["merge_threshold"] = _MERGE_EMBEDDING_THRESHOLD
        report["review_threshold"] = _REVIEW_EMBEDDING_THRESHOLD
        report["lexical_confirmation_threshold"] = _EMBEDDING_LEXICAL_CONFIRMATION_THRESHOLD

    sorted_rules = sort_playbook_rules(rules or [])
    if similarity_mode == "minilm_embedding" and incremental:
        maintained = _deduplicate_changed_rules(
            sorted_rules,
            changed_rule_ids,
            usage_stats,
            report,
            embedding_model,
        )
        minimum_count = report["input_rule_count"] - len(set(changed_rule_ids))
        if len(maintained) < minimum_count:
            raise RuntimeError(
                "Incremental maintenance removed more than one rule per changed rule: "
                f"input={report['input_rule_count']} output={len(maintained)} "
                f"changed={len(set(changed_rule_ids))}"
            )
    else:
        maintained = _deduplicate_rules(
            sorted_rules,
            usage_stats,
            report,
            similarity_mode=similarity_mode,
            embedding_model=embedding_model,
        )
    report["retention_ratio"] = (
        len(maintained) / report["input_rule_count"]
        if report["input_rule_count"]
        else 1.0
    )
    for rule in maintained:
        before = str(rule.get("rule") or "")
        after = _compress_rule_text(before, max(1, int(rule_max_chars or DEFAULT_MAINTAINED_RULE_MAX_CHARS)))
        if after != before:
            rule["rule"] = after
            report["compressed_rules"].append(
                {
                    "rule_id": rule.get("id"),
                    "before_chars": len(before),
                    "after_chars": len(after),
                }
            )

        usage = usage_stats.get(rule.get("id"), _empty_usage())
        inactive_reason = _should_inactivate(rule, usage)
        if inactive_reason:
            rule["status"] = "inactive"
            entry = {"rule_id": rule.get("id"), "reason": inactive_reason}
            report["inactive_rules"].append(entry)
            if inactive_reason in {"harmful_rule", "negative_utility"}:
                report["harmful_rules_for_review"].append(entry)
                report["risky_rules"].append(
                    {
                        "rule_id": rule.get("id"),
                        "reason": inactive_reason,
                        "recover_used": usage.get("recover_used", 0),
                        "harm_used": usage.get("harm_used", 0),
                        "net_gain": usage.get("net_gain", 0),
                    }
                )
            elif inactive_reason in {"unused_low_support", "overprovided_low_use"}:
                dead_entry = {
                    "rule_id": rule.get("id"),
                    "reason": inactive_reason,
                    "provided_count": usage.get("provided_count", 0),
                    "used_count": usage.get("used_count", 0),
                    "recover_used": usage.get("recover_used", 0),
                    "use_rate": _usage_rate(usage),
                }
                report["dead_rules"].append(dead_entry)
                if inactive_reason == "overprovided_low_use":
                    report["overprovided_rules"].append(dead_entry)

    maintained = _cap_active_rules(
        maintained,
        usage_stats,
        active_rule_cap=active_rule_cap,
        global_rule_cap=global_rule_cap,
        scenario_rule_cap=scenario_rule_cap,
        report=report,
    )

    if report["delete_mode"] == "hard":
        kept = []
        for rule in maintained:
            if rule.get("status") == "active":
                kept.append(rule)
            else:
                report["deleted_rules"].append(
                    {
                        "rule_id": rule.get("id"),
                        "reason": "inactive_or_pruned",
                    }
                )
        maintained = kept

    maintained = _ordered_rules(maintained, usage_stats)
    report["output_rule_count"] = len(maintained)
    report["active_rule_count"] = sum(1 for rule in maintained if rule.get("status") == "active")
    report["top_recover_rules"] = _top_utility_rules(usage_stats, key="recover_used")
    report["top_harm_rules"] = _top_utility_rules(usage_stats, key="harm_used")
    return {"rules": maintained, "report": report}


def _section_for_rule(rule):
    scenario = rule.get("scenario") or "global"
    for section, mapped_scenario in SECTION_TO_SCENARIO.items():
        if mapped_scenario == scenario:
            return section
    return "OTHERS"


def format_rules_as_playbook_text(rules):
    section_lines = {section: [] for section in PLAYBOOK_SECTIONS}
    for rule in sort_playbook_rules(rules or []):
        if rule.get("status") != "active":
            continue
        helpful = _coerce_int(rule.get("support_count"), 0)
        harmful = max(0, helpful - int(round(_coerce_float(rule.get("validation_score"), helpful))))
        content_fields = {
            "Rule": rule.get("rule", ""),
            "Use when": rule.get("use_when", ""),
            "Avoid when": rule.get("avoid_when", ""),
            "Evidence pattern": rule.get("evidence_pattern", ""),
            "Labels": ", ".join(str(label) for label in rule.get("labels") or []),
            "Source memory IDs": ", ".join(str(source) for source in rule.get("source_memory_ids") or []),
        }
        content = " | ".join(
            f"{key}: {value}"
            for key, value in content_fields.items()
            if str(value or "").strip()
        )
        section = _section_for_rule(rule)
        section_lines.setdefault(section, []).append(
            format_playbook_line(rule.get("id"), helpful, harmful, content)
        )

    blocks = []
    for section in PLAYBOOK_SECTIONS:
        lines = section_lines.get(section, [])
        blocks.append("\n".join([f"## {section}"] + lines))
    text = "\n\n".join(blocks)
    return text if text.strip() else initialize_empty_mas_playbook()


def write_playbook_maintenance_report(path, report):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report or {}, handle, ensure_ascii=False, indent=2, sort_keys=True)


def write_maintained_playbook_artifacts(output_dir, rules, report, latest=False):
    rules_filename = PLAYBOOK_RULES_LATEST_FILENAME if latest else PLAYBOOK_RULES_FILENAME
    report_filename = (
        PLAYBOOK_MAINTENANCE_LATEST_FILENAME if latest else PLAYBOOK_MAINTENANCE_REPORT_FILENAME
    )
    write_playbook_rules_jsonl(os.path.join(output_dir, rules_filename), rules)
    write_playbook_maintenance_report(os.path.join(output_dir, report_filename), report)
