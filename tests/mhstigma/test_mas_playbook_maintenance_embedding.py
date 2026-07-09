import model.mhstigma_mas_playbook_maintenance as maintenance
from model.mhstigma_mas_playbook_maintenance import maintain_playbook_rules


def _rule(
    rule_id,
    text,
    *,
    scenario="label_boundary_confusion",
    labels=None,
    use_when=None,
    avoid_when=None,
    evidence_pattern=None,
):
    return {
        "id": rule_id,
        "status": "active",
        "scenario": scenario,
        "section": "LABEL BOUNDARY CONFUSION",
        "labels": list(labels or ["anger"]),
        "rule": text,
        "use_when": use_when or (
            "Use when participant wording describes irritation, annoyance, "
            "or frustration toward Avery in the interview answer."
        ),
        "avoid_when": avoid_when or "Do not use when the participant rejects anger or irritation.",
        "evidence_pattern": evidence_pattern or (
            "Participant describes a negative emotion toward Avery and ties it "
            "to Avery's behavior in the situation."
        ),
        "support_count": 1,
        "validation_score": 1.0,
    }


def test_minilm_embedding_maintenance_can_merge_semantically_close_rules(monkeypatch):
    def fake_encode(texts, model_name):
        assert model_name == "unit-minilm"
        vectors = []
        for text in texts:
            if "irritation" in text or "annoyed" in text:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors

    monkeypatch.setattr(maintenance, "_encode_embedding_texts", fake_encode)
    rules = [
        _rule(
            "lbc-001",
            "Classify annoyance toward Avery as anger when the participant endorses irritation in a specific social situation.",
        ),
        _rule(
            "lbc-002",
            "Treat explicit irritation with Avery's behavior as anger even if the participant avoids the word angry.",
        ),
    ]

    result = maintain_playbook_rules(
        rules,
        similarity_mode="minilm_embedding",
        embedding_model="unit-minilm",
        changed_rule_ids=["lbc-002"],
    )

    assert result["report"]["similarity_mode"] == "minilm_embedding"
    assert result["report"]["embedding_model"] == "unit-minilm"
    assert result["report"]["merged_rules"]
    assert len(result["rules"]) == 1


def test_minilm_does_not_merge_different_targets_sharing_nonstigmatized(monkeypatch):
    monkeypatch.setattr(
        maintenance,
        "_encode_embedding_texts",
        lambda texts, model_name: [[1.0, 0.0] for _ in texts],
    )
    rules = [
        _rule(
            "snb-001",
            "Conditional institutionalization is coercion.",
            labels=["coercion segregation", "Non-stigmatized"],
        ),
        _rule(
            "snb-002",
            "Conditional personal blame is responsibility.",
            labels=["responsibility", "Non-stigmatized"],
        ),
    ]

    result = maintain_playbook_rules(
        rules,
        similarity_mode="minilm_embedding",
        embedding_model="unit-minilm",
        changed_rule_ids=["snb-002"],
    )

    assert len(result["rules"]) == 2
    assert result["report"]["merged_rules"] == []
    assert result["report"]["candidate_decisions"][0]["reason"] == "target_labels_differ"


def test_minilm_requires_lexical_confirmation(monkeypatch):
    monkeypatch.setattr(
        maintenance,
        "_encode_embedding_texts",
        lambda texts, model_name: [[1.0, 0.0] for _ in texts],
    )
    rules = [
        _rule(
            "iae-001",
            "Slight explicit fear is fear evidence.",
            labels=["fear/dangerousness"],
        ),
        _rule(
            "iae-002",
            "Monitoring future conduct is ambiguous caution.",
            labels=["fear/dangerousness"],
            use_when="Use when the speaker proposes future observation without admitting fear.",
            avoid_when="Do not use when the speaker explicitly reports fear or danger.",
            evidence_pattern="Monitoring language without an expressed threat judgment.",
        ),
    ]

    result = maintain_playbook_rules(
        rules,
        similarity_mode="minilm_embedding",
        embedding_model="unit-minilm",
        changed_rule_ids=["iae-002"],
    )

    assert len(result["rules"]) == 2
    assert result["report"]["candidate_decisions"][0]["reason"] == "lexical_confirmation_failed"


def test_incremental_minilm_never_clusters_untouched_rules(monkeypatch):
    monkeypatch.setattr(
        maintenance,
        "_encode_embedding_texts",
        lambda texts, model_name: [[1.0, 0.0] for _ in texts],
    )
    rules = [
        _rule("lbc-001", "Explicit irritation toward Avery is anger."),
        _rule("lbc-002", "Explicit irritation toward Avery is anger."),
        _rule("lbc-003", "A newly added responsibility cue.", labels=["responsibility"]),
    ]

    result = maintain_playbook_rules(
        rules,
        similarity_mode="minilm_embedding",
        embedding_model="unit-minilm",
        changed_rule_ids=["lbc-003"],
    )

    assert {rule["id"] for rule in result["rules"]} == {"lbc-001", "lbc-002", "lbc-003"}


def test_incremental_merge_is_one_to_one_and_does_not_append_text(monkeypatch):
    monkeypatch.setattr(
        maintenance,
        "_encode_embedding_texts",
        lambda texts, model_name: [[1.0, 0.0] for _ in texts],
    )
    rules = [
        _rule(
            "lbc-001",
            "Explicit irritation toward Avery is anger.",
            use_when="Representative condition.",
        ),
        _rule(
            "lbc-002",
            "Explicit irritation toward Avery is anger.",
            use_when="Another existing condition.",
        ),
        _rule(
            "lbc-003",
            "Explicit irritation toward Avery is anger.",
            use_when="New duplicate condition.",
        ),
    ]

    result = maintain_playbook_rules(
        rules,
        similarity_mode="minilm_embedding",
        embedding_model="unit-minilm",
        changed_rule_ids=["lbc-003"],
    )

    assert len(result["rules"]) == 2
    assert len(result["report"]["merged_rules"]) == 1
    assert ";" not in next(rule for rule in result["rules"] if rule.get("merged_rule_ids"))["use_when"]


def test_maintenance_rejects_unknown_similarity_mode():
    try:
        maintain_playbook_rules([], similarity_mode="unknown")
    except ValueError as exc:
        assert "Unknown playbook maintenance similarity mode" in str(exc)
    else:
        raise AssertionError("Expected unknown maintenance similarity mode to fail")
