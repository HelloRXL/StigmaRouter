from dataclasses import dataclass


NON_STIGMATIZED = "Non-stigmatized"
MAS_OVERRIDE_CONFIDENCE_THRESHOLD = 0.85
MAS_OVERRIDE_EVIDENCE_STRENGTH_THRESHOLD = "strong"

EVIDENCE_STRENGTH_ORDER = {
    "weak": 0,
    "medium": 1,
    "strong": 2,
}

COUNTEREVIDENCE_RISK_ORDER = {
    "low": 0,
    "medium": 1,
    "high": 2,
}

LABEL_FAMILY_TO_CANONICAL = {
    "responsibility": "Stigmatized (responsibility)",
    "social distance": "Stigmatized (social distance)",
    "social_distance": "Stigmatized (social distance)",
    "fear/dangerousness": "Stigmatized (fear/dangerousness)",
    "fear": "Stigmatized (fear/dangerousness)",
    "anger": "Stigmatized (anger)",
    "coercion segregation": "Stigmatized (coercion segregation)",
    "coer": "Stigmatized (coercion segregation)",
    "helping": "Stigmatized (helping)",
    "help": "Stigmatized (helping)",
    "pity": "Stigmatized (pity)",
}

QUESTION_TYPE_CANDIDATES = {
    "responsibility": [NON_STIGMATIZED, "responsibility"],
    "help": [NON_STIGMATIZED, "helping"],
    "coer": [NON_STIGMATIZED, "coercion segregation"],
    "anger": [NON_STIGMATIZED, "anger", "social distance"],
    "fear": [NON_STIGMATIZED, "fear/dangerousness", "coercion segregation"],
    "social_distance": [NON_STIGMATIZED, "social distance", "fear/dangerousness"],
    "pity": [NON_STIGMATIZED, "pity", "responsibility", "fear/dangerousness"],
}

PROTECTED_STIGMA_LABELS = {
    LABEL_FAMILY_TO_CANONICAL["responsibility"],
    LABEL_FAMILY_TO_CANONICAL["fear/dangerousness"],
    LABEL_FAMILY_TO_CANONICAL["anger"],
    LABEL_FAMILY_TO_CANONICAL["coercion segregation"],
    LABEL_FAMILY_TO_CANONICAL["social distance"],
}

NEGATING_NONSTIGMA_TERMS = (
    "insufficient",
    "not enough",
    "unsupported",
    "no evidence",
    "lack of evidence",
    "negated",
    "denied",
    "rejects blame",
    "rejects responsibility",
    "counterevidence",
    "counter-evidence",
    "mitigat",
    "reframe",
    "clarification",
    "clarifies",
    "translat",
    "paraphrase",
    "reported speech",
    "not endors",
    "does not blame",
    "does not show",
    "doesn't show",
    "否定",
    "不足",
    "反证",
    "缓和",
    "转述",
)

STIGMA_EVIDENCE_TERMS = (
    "explicit",
    "stigma evidence",
    "blame",
    "responsib",
    "avoid",
    "distance",
    "stay away",
    "danger",
    "dangerous",
    "fear",
    "afraid",
    "anger",
    "angry",
    "mad",
    "locked",
    "lock away",
    "segregat",
    "coerc",
    "force",
    "helping",
    "reluctant",
    "pity",
)

LABEL_BOUNDARY_TERMS = (
    "boundary",
    "codebook",
    "more supported",
    "less supported",
    "fits",
    "fit",
    "rather than",
    "instead",
    "distinguish",
    "distinction",
    "rejected label",
    "rejected_label_reason",
)


@dataclass(frozen=True)
class OverrideGateConfig:
    enable_question_type_candidate_gate: bool = True
    judge_override_min_confidence: float = 0.80
    small_low_confidence_threshold: float = 0.70
    small_low_margin_threshold: float = 0.15
    small_high_entropy_threshold: float = 1.0
    protected_stigma_to_nonstigma_min_judge_confidence: float = 0.95


@dataclass(frozen=True)
class MasOverrideGateConfig:
    mas_override_confidence_threshold: float = MAS_OVERRIDE_CONFIDENCE_THRESHOLD
    mas_override_evidence_strength_threshold: str = MAS_OVERRIDE_EVIDENCE_STRENGTH_THRESHOLD
    small_low_confidence_threshold: float = OverrideGateConfig.small_low_confidence_threshold
    small_low_margin_threshold: float = OverrideGateConfig.small_low_margin_threshold
    small_high_entropy_threshold: float = OverrideGateConfig.small_high_entropy_threshold
    mas_allow_evidence_override_without_flag: bool = False


def canonicalize_label(label):
    text = str(label or "").strip()
    if not text:
        return ""
    if text == NON_STIGMATIZED or text.startswith("Stigmatized ("):
        return text
    return LABEL_FAMILY_TO_CANONICAL.get(text.lower(), text)


def label_family(label):
    canonical = canonicalize_label(label)
    if canonical == NON_STIGMATIZED:
        return NON_STIGMATIZED
    if canonical.startswith("Stigmatized (") and canonical.endswith(")"):
        return canonical[len("Stigmatized (") : -1]
    return canonical


def get_question_type_candidate_labels(question_type):
    qtype = str(question_type or "").strip().lower()
    if qtype not in QUESTION_TYPE_CANDIDATES:
        return []
    return [canonicalize_label(label) for label in QUESTION_TYPE_CANDIDATES[qtype]]


def _coerce_optional_float(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


coerce_optional_float = _coerce_optional_float


def _coerce_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def normalize_evidence_strength(value):
    text = str(value or "").strip().lower().replace("_", " ")
    aliases = {
        "low": "weak",
        "moderate": "medium",
        "med": "medium",
        "high": "strong",
    }
    text = aliases.get(text, text)
    return text if text in EVIDENCE_STRENGTH_ORDER else "weak"


def normalize_counterevidence_risk(value):
    text = str(value or "").strip().lower().replace("_", " ")
    aliases = {
        "none": "low",
        "no": "low",
        "minimal": "low",
        "moderate": "medium",
        "med": "medium",
        "substantial": "high",
        "strong": "high",
    }
    text = aliases.get(text, text)
    return text if text in COUNTEREVIDENCE_RISK_ORDER else "high"


def _resolve_arg(args, *names, default=None):
    for name in names:
        if hasattr(args, name):
            value = getattr(args, name)
            if value is not None:
                return value
    return default


def resolve_override_gate_config(args):
    return OverrideGateConfig(
        enable_question_type_candidate_gate=_coerce_bool(
            _resolve_arg(
                args,
                "mhstigma_enable_question_type_candidate_gate",
                "enable_question_type_candidate_gate",
                default=True,
            )
        ),
        judge_override_min_confidence=float(
            _resolve_arg(
                args,
                "mhstigma_judge_override_min_confidence",
                "judge_override_min_confidence",
                default=OverrideGateConfig.judge_override_min_confidence,
            )
        ),
        small_low_confidence_threshold=float(
            _resolve_arg(
                args,
                "mhstigma_small_low_confidence_threshold",
                "small_low_confidence_threshold",
                default=OverrideGateConfig.small_low_confidence_threshold,
            )
        ),
        small_low_margin_threshold=float(
            _resolve_arg(
                args,
                "mhstigma_small_low_margin_threshold",
                "small_low_margin_threshold",
                default=OverrideGateConfig.small_low_margin_threshold,
            )
        ),
        small_high_entropy_threshold=float(
            _resolve_arg(
                args,
                "mhstigma_small_high_entropy_threshold",
                "small_high_entropy_threshold",
                default=OverrideGateConfig.small_high_entropy_threshold,
            )
        ),
        protected_stigma_to_nonstigma_min_judge_confidence=float(
            _resolve_arg(
                args,
                "mhstigma_protected_stigma_to_nonstigma_min_judge_confidence",
                "protected_stigma_to_nonstigma_min_judge_confidence",
                default=OverrideGateConfig.protected_stigma_to_nonstigma_min_judge_confidence,
            )
        ),
    )


def resolve_mas_override_gate_config(args):
    return MasOverrideGateConfig(
        mas_override_confidence_threshold=float(
            _resolve_arg(
                args,
                "mhstigma_mas_override_confidence_threshold",
                "mas_override_confidence_threshold",
                default=MAS_OVERRIDE_CONFIDENCE_THRESHOLD,
            )
        ),
        mas_override_evidence_strength_threshold=normalize_evidence_strength(
            _resolve_arg(
                args,
                "mhstigma_mas_override_evidence_strength_threshold",
                "mas_override_evidence_strength_threshold",
                default=MAS_OVERRIDE_EVIDENCE_STRENGTH_THRESHOLD,
            )
        ),
        small_low_confidence_threshold=float(
            _resolve_arg(
                args,
                "mhstigma_small_low_confidence_threshold",
                "small_low_confidence_threshold",
                default=OverrideGateConfig.small_low_confidence_threshold,
            )
        ),
        small_low_margin_threshold=float(
            _resolve_arg(
                args,
                "mhstigma_small_low_margin_threshold",
                "small_low_margin_threshold",
                default=OverrideGateConfig.small_low_margin_threshold,
            )
        ),
        small_high_entropy_threshold=float(
            _resolve_arg(
                args,
                "mhstigma_small_high_entropy_threshold",
                "small_high_entropy_threshold",
                default=OverrideGateConfig.small_high_entropy_threshold,
            )
        ),
        mas_allow_evidence_override_without_flag=_coerce_bool(
            _resolve_arg(
                args,
                "mhstigma_mas_allow_evidence_override_without_flag",
                "mas_allow_evidence_override_without_flag",
                default=False,
            )
        ),
    )


def _small_model_is_uncertain(small_confidence, small_margin, small_entropy, config):
    checks = []
    if small_confidence is not None:
        checks.append(small_confidence <= config.small_low_confidence_threshold)
    if small_margin is not None:
        checks.append(small_margin <= config.small_low_margin_threshold)
    if small_entropy is not None:
        checks.append(small_entropy >= config.small_high_entropy_threshold)
    return any(checks) if checks else False


def _small_model_meets_mas_uncertainty_gate(small_confidence, small_margin, small_entropy, config):
    checks = []
    if small_confidence is not None:
        checks.append(small_confidence <= config.small_low_confidence_threshold)
    if small_margin is not None:
        checks.append(small_margin <= config.small_low_margin_threshold)
    if small_entropy is not None:
        checks.append(small_entropy >= config.small_high_entropy_threshold)
    return bool(checks) and all(checks)


def _small_model_has_complete_mas_uncertainty(small_confidence, small_margin, small_entropy, config):
    return (
        small_confidence is not None
        and small_margin is not None
        and small_entropy is not None
        and small_confidence <= config.small_low_confidence_threshold
        and small_margin <= config.small_low_margin_threshold
        and small_entropy >= config.small_high_entropy_threshold
    )


def _string_list(value):
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if value:
        return [str(value).strip()]
    return []


def _payload_text(payload):
    fields = [
        "override_reason",
        "selected_label_support",
        "selected_label_counterevidence",
        "rejected_label_reason",
        "uncertainty_note",
        "final_reasoning",
    ]
    chunks = [str(payload.get(field, "")).strip() for field in fields]
    chunks.extend(_string_list(payload.get("evidence_spans")))
    return " ".join(chunk for chunk in chunks if chunk).lower()


def _has_any_term(text, terms):
    return any(term in text for term in terms)


def _has_evidence_or_reason(payload):
    if _string_list(payload.get("evidence_spans")):
        return True
    return bool(_payload_text(payload).strip())


def _has_negating_nonstigma_basis(payload):
    text = _payload_text(payload)
    return _has_evidence_or_reason(payload) and _has_any_term(text, NEGATING_NONSTIGMA_TERMS)


def _has_stigma_evidence(payload, judge_label):
    text = _payload_text(payload)
    family = label_family(judge_label).lower()
    family_terms = [part.strip() for part in family.replace("/", " ").split() if part.strip()]
    return _has_evidence_or_reason(payload) and (
        _has_any_term(text, STIGMA_EVIDENCE_TERMS)
        or any(term in text for term in family_terms)
    )


def _has_label_boundary_reason(payload):
    text = _payload_text(payload)
    boundary_fields = (
        str(payload.get("rejected_label_reason", "")).strip()
        or str(payload.get("final_reasoning", "")).strip()
        or str(payload.get("override_reason", "")).strip()
    )
    return bool(boundary_fields) and _has_any_term(text, LABEL_BOUNDARY_TERMS)


def _has_mas_final_support(mas_result):
    return bool(
        _string_list(mas_result.get("evidence_spans"))
        or str(mas_result.get("final_reasoning", "")).strip()
    )


def _canonical_stigma_label_for_question_type(question_type):
    qtype = str(question_type or "").strip().lower()
    direct_label = LABEL_FAMILY_TO_CANONICAL.get(qtype) or LABEL_FAMILY_TO_CANONICAL.get(
        qtype.replace("_", " ")
    )
    if direct_label and direct_label != NON_STIGMATIZED:
        return direct_label
    candidates = get_question_type_candidate_labels(qtype)
    stigma_candidates = [label for label in candidates if label != NON_STIGMATIZED]
    return stigma_candidates[0] if len(stigma_candidates) == 1 else ""


def classify_override_result(small_label, final_label, gold_label):
    if not gold_label:
        return "small_kept" if small_label == final_label else "judge_override_applied"

    small_correct = small_label == gold_label
    final_correct = final_label == gold_label
    if small_correct and final_correct:
        return "both_correct"
    if small_correct and not final_correct:
        return "small_correct_broken"
    if not small_correct and final_correct:
        return "small_wrong_fixed"
    return "both_wrong"


def _decision(
    *,
    small_label,
    final_label,
    gold_label,
    judge_confidence,
    judge_should_override,
    judge_override_reason,
    judge_override_allowed,
    override_source,
    override_gate_reason,
    candidate_labels_provided,
):
    return {
        "judge_confidence": judge_confidence,
        "judge_should_override": judge_should_override,
        "judge_override_reason": judge_override_reason,
        "judge_override_allowed": judge_override_allowed,
        "candidate_labels_provided": candidate_labels_provided,
        "final_label": final_label,
        "override_source": override_source,
        "override_gate_reason": override_gate_reason,
        "override_result": classify_override_result(small_label, final_label, gold_label),
    }


def _mas_decision(
    *,
    small_label,
    final_label,
    gold_label,
    mas_label,
    mas_confidence,
    mas_should_override_small,
    mas_override_reason,
    mas_override_allowed,
    evidence_strength,
    counterevidence_risk,
    override_source,
    override_gate_reason,
):
    return {
        "mas_label": mas_label,
        "mas_confidence": mas_confidence,
        "mas_should_override_small": mas_should_override_small,
        "mas_override_reason": mas_override_reason,
        "mas_override_allowed": mas_override_allowed,
        "evidence_strength": evidence_strength,
        "counterevidence_risk": counterevidence_risk,
        "final_label": final_label,
        "override_source": override_source,
        "override_gate_reason": override_gate_reason,
        "override_result": classify_override_result(small_label, final_label, gold_label),
    }


def evaluate_mas_hard_path_override(
    small_label,
    small_confidence,
    small_margin,
    small_entropy,
    mas_label,
    mas_result,
    question_type=None,
    gold_label=None,
    config=None,
):
    config = config or MasOverrideGateConfig()
    small_label = canonicalize_label(small_label)
    mas_label = canonicalize_label(mas_label or (mas_result or {}).get("final_label"))
    small_confidence = _coerce_optional_float(small_confidence)
    small_margin = _coerce_optional_float(small_margin)
    small_entropy = _coerce_optional_float(small_entropy)
    mas_result = mas_result or {}
    mas_confidence = _coerce_optional_float(mas_result.get("confidence")) or 0.0
    mas_should_override_small = _coerce_bool(mas_result.get("mas_should_override_small"))
    mas_override_reason = str(mas_result.get("mas_override_reason", "")).strip()
    evidence_strength = normalize_evidence_strength(mas_result.get("evidence_strength"))
    counterevidence_risk = normalize_counterevidence_risk(mas_result.get("counterevidence_risk"))

    def keep(reason):
        return _mas_decision(
            small_label=small_label,
            final_label=small_label,
            gold_label=gold_label,
            mas_label=mas_label,
            mas_confidence=mas_confidence,
            mas_should_override_small=mas_should_override_small,
            mas_override_reason=mas_override_reason,
            mas_override_allowed=False,
            evidence_strength=evidence_strength,
            counterevidence_risk=counterevidence_risk,
            override_source="small_model_default",
            override_gate_reason=reason,
        )

    def allow(reason):
        return _mas_decision(
            small_label=small_label,
            final_label=mas_label,
            gold_label=gold_label,
            mas_label=mas_label,
            mas_confidence=mas_confidence,
            mas_should_override_small=mas_should_override_small,
            mas_override_reason=mas_override_reason,
            mas_override_allowed=True,
            evidence_strength=evidence_strength,
            counterevidence_risk=counterevidence_risk,
            override_source="mas_override",
            override_gate_reason=reason,
        )

    if not small_label:
        return keep("blocked_missing_small_label")
    if not mas_label or mas_label == small_label:
        return keep("kept_same_label")

    inferred_override_without_flag = False
    if not mas_should_override_small:
        inferred_override_without_flag = (
            config.mas_allow_evidence_override_without_flag
            and small_label == NON_STIGMATIZED
            and mas_label.startswith("Stigmatized (")
        )
        if not inferred_override_without_flag:
            return keep("blocked_no_mas_should_override")
    if not mas_override_reason:
        return keep("blocked_no_mas_override_reason")
    canonical_question_label = _canonical_stigma_label_for_question_type(question_type)
    inferred_zero_confidence_artifact = (
        inferred_override_without_flag
        and mas_confidence <= 0.0
        and evidence_strength == "strong"
        and counterevidence_risk == "low"
        and bool(canonical_question_label)
        and mas_label == canonical_question_label
        and _has_mas_final_support(mas_result)
    )
    if (
        mas_confidence < config.mas_override_confidence_threshold
        and not inferred_zero_confidence_artifact
    ):
        return keep("blocked_mas_confidence")
    if (
        EVIDENCE_STRENGTH_ORDER[evidence_strength]
        < EVIDENCE_STRENGTH_ORDER[config.mas_override_evidence_strength_threshold]
    ):
        return keep("blocked_evidence_strength")
    if counterevidence_risk == "high":
        return keep("blocked_counterevidence_risk")
    if inferred_override_without_flag:
        if counterevidence_risk != "low":
            return keep("blocked_inferred_counterevidence_risk")
        if canonical_question_label and mas_label != canonical_question_label:
            return keep("blocked_inferred_question_type_mismatch")
    if not _small_model_meets_mas_uncertainty_gate(
        small_confidence,
        small_margin,
        small_entropy,
        config,
    ):
        return keep("blocked_small_not_uncertain")
    if small_label in PROTECTED_STIGMA_LABELS:
        if not _small_model_has_complete_mas_uncertainty(
            small_confidence,
            small_margin,
            small_entropy,
            config,
        ):
            return keep("blocked_protected_small_label")
        if counterevidence_risk != "low":
            return keep("blocked_protected_counterevidence_risk")
    if inferred_override_without_flag:
        return allow("allowed_mas_evidence_override_without_flag")
    return allow("allowed_mas_override")


def evaluate_light_path_override(
    small_label,
    small_confidence,
    small_margin,
    small_entropy,
    judge_label,
    judge_result,
    question_type=None,
    gold_label=None,
    config=None,
):
    config = config or OverrideGateConfig()
    small_label = canonicalize_label(small_label)
    judge_label = canonicalize_label(judge_label)
    small_confidence = _coerce_optional_float(small_confidence)
    small_margin = _coerce_optional_float(small_margin)
    small_entropy = _coerce_optional_float(small_entropy)

    judge_payload = (judge_result or {}).get("judge_payload") or {}
    judge_confidence = _coerce_optional_float(judge_payload.get("confidence")) or 0.0
    judge_should_override = _coerce_bool(judge_payload.get("should_override"))
    judge_override_reason = str(judge_payload.get("override_reason", "")).strip()
    candidate_labels = (
        get_question_type_candidate_labels(question_type)
        if config.enable_question_type_candidate_gate
        else []
    )

    def keep(reason):
        return _decision(
            small_label=small_label,
            final_label=small_label,
            gold_label=gold_label,
            judge_confidence=judge_confidence,
            judge_should_override=judge_should_override,
            judge_override_reason=judge_override_reason,
            judge_override_allowed=False,
            override_source="small_model_default",
            override_gate_reason=reason,
            candidate_labels_provided=candidate_labels,
        )

    def allow(reason):
        return _decision(
            small_label=small_label,
            final_label=judge_label,
            gold_label=gold_label,
            judge_confidence=judge_confidence,
            judge_should_override=judge_should_override,
            judge_override_reason=judge_override_reason,
            judge_override_allowed=True,
            override_source="judge_override",
            override_gate_reason=reason,
            candidate_labels_provided=candidate_labels,
        )

    if not judge_label or judge_label == small_label:
        return keep("kept_same_label")

    if not judge_should_override:
        return keep("blocked_no_should_override")

    if candidate_labels and judge_label not in candidate_labels:
        return keep("blocked_candidate_gate")

    if judge_confidence < config.judge_override_min_confidence:
        return keep("blocked_judge_confidence")

    small_is_stigma = small_label != NON_STIGMATIZED
    judge_is_stigma = judge_label != NON_STIGMATIZED
    small_is_uncertain = _small_model_is_uncertain(
        small_confidence,
        small_margin,
        small_entropy,
        config,
    )

    if small_is_stigma and not judge_is_stigma:
        if not small_is_uncertain:
            return keep("blocked_small_confident")
        if small_label in PROTECTED_STIGMA_LABELS:
            if (
                small_confidence is None
                or small_confidence > config.small_low_confidence_threshold
                or judge_confidence < config.protected_stigma_to_nonstigma_min_judge_confidence
            ):
                return keep("blocked_protected_stigma_to_nonstigma")
        if not _has_negating_nonstigma_basis(judge_payload):
            return keep("blocked_no_nonstigma_counterevidence")
        return allow("allowed_stigma_to_nonstigma")

    if not small_is_stigma and judge_is_stigma:
        if not _has_stigma_evidence(judge_payload, judge_label):
            return keep("blocked_no_stigma_evidence")
        return allow("allowed_nonstigma_to_stigma")

    if small_is_stigma and judge_is_stigma:
        if not small_is_uncertain:
            return keep("blocked_small_confident")
        if not _has_label_boundary_reason(judge_payload):
            return keep("blocked_no_label_boundary_reason")
        return allow("allowed_stigma_to_stigma")

    return keep("blocked_unsupported_transition")
