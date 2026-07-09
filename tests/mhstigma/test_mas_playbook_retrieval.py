import pytest
import sys
from types import SimpleNamespace

import model.mhstigma_mas_playbook as playbook
from model.mhstigma_mas_playbook import (
    build_retrieved_playbook_context,
    retrieve_playbook_rules,
)


def _rule(rule_id, text, **extra):
    payload = {
        "id": rule_id,
        "status": "active",
        "rule": text,
        "use_when": "",
        "avoid_when": "",
        "evidence_pattern": "",
        "labels": [],
        "scenario": "global",
    }
    payload.update(extra)
    return payload


def test_similarity_retrieval_ranks_by_text_cosine():
    context = {
        "text": "participant: I would not rent my home to Avery because I worry the tenant could be destructive.",
        "question_type": "social_distance",
    }
    rules = [
        _rule(
            "rule-001",
            "Tenant selection, renting a home, destructive behavior, and housing comfort.",
        ),
        _rule(
            "rule-002",
            "Forced hospitalization and separation from the neighborhood.",
        ),
        _rule(
            "rule-003",
            "Work project help and conditional assistance.",
        ),
    ]

    selected = retrieve_playbook_rules(
        context,
        top_k=2,
        rules=rules,
        retrieval_mode="similarity",
    )

    assert [rule["id"] for rule in selected] == ["rule-001", "rule-003"]


def test_default_retrieval_mode_matches_minilm_embedding_mode(monkeypatch):
    def fake_encode(texts, model_name):
        assert model_name == playbook.DEFAULT_PLAYBOOK_EMBEDDING_MODEL
        vectors = []
        for text in texts:
            if "participant" in text:
                vectors.append([1.0, 0.0])
            elif "Help" in text:
                vectors.append([0.9, 0.1])
            else:
                vectors.append([0.0, 1.0])
        return vectors

    monkeypatch.setattr(playbook, "_encode_embedding_texts", fake_encode)
    context = {
        "text": "participant: I would help Avery with work, but only indirectly.",
        "question_type": "helping",
    }
    rules = [
        _rule("rule-001", "Help and indirect assistance.", labels=["helping"]),
        _rule("rule-002", "Fear and dangerousness.", labels=["fear/dangerousness"]),
    ]

    default_ids = [
        rule["id"]
        for rule in retrieve_playbook_rules(context, top_k=2, rules=rules)
    ]
    explicit_ids = [
        rule["id"]
        for rule in retrieve_playbook_rules(
            context,
            top_k=2,
            rules=rules,
            retrieval_mode="minilm_embedding",
        )
    ]

    assert default_ids == explicit_ids


def test_minilm_embedding_retrieval_uses_dense_vector_cosine(monkeypatch):
    def fake_encode(texts, model_name):
        assert model_name == "unit-minilm"
        vectors = []
        for text in texts:
            if "participant" in text:
                vectors.append([1.0, 0.0])
            elif "tenant" in text:
                vectors.append([0.9, 0.1])
            else:
                vectors.append([0.0, 1.0])
        return vectors

    monkeypatch.setattr(playbook, "_encode_embedding_texts", fake_encode)
    context = {
        "text": "participant: I would not choose Avery as my tenant.",
        "question_type": "social_distance",
    }
    rules = [
        _rule("rule-001", "tenant housing comfort"),
        _rule("rule-002", "hospitalization forced treatment"),
    ]

    selected = retrieve_playbook_rules(
        context,
        top_k=1,
        rules=rules,
        retrieval_mode="minilm_embedding",
        embedding_model="unit-minilm",
    )

    assert [rule["id"] for rule in selected] == ["rule-001"]


def test_minilm_embedding_model_uses_auto_device_by_default(monkeypatch):
    calls = []

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            calls.append((model_name, kwargs))

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=FakeSentenceTransformer),
    )
    monkeypatch.setattr(playbook, "DEFAULT_PLAYBOOK_EMBEDDING_DEVICE", "")
    playbook._EMBEDDING_MODEL_CACHE.clear()

    first = playbook._load_embedding_model("unit-minilm-auto")
    second = playbook._load_embedding_model("unit-minilm-auto")

    assert first is second
    assert calls == [("unit-minilm-auto", {})]


def test_minilm_embedding_model_allows_explicit_device(monkeypatch):
    calls = []

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            calls.append((model_name, kwargs))

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=FakeSentenceTransformer),
    )
    monkeypatch.setattr(playbook, "DEFAULT_PLAYBOOK_EMBEDDING_DEVICE", "cuda:1")
    playbook._EMBEDDING_MODEL_CACHE.clear()

    playbook._load_embedding_model("unit-minilm-cuda")

    assert calls == [("unit-minilm-cuda", {"device": "cuda:1"})]


def test_build_context_rejects_unknown_retrieval_mode():
    with pytest.raises(ValueError, match="Unknown playbook retrieval mode"):
        build_retrieved_playbook_context(
            {"text": "participant: yes"},
            [_rule("rule-001", "A valid rule.")],
            top_k=1,
            retrieval_mode="unknown",
        )
