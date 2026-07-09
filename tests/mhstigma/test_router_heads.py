from types import SimpleNamespace

import torch

from model.mhstigma_supervised_router import (
    ConfidenceLinearRouteHead,
    FullLinearRouteHead,
    MLPRouteHead,
    RepresentationLinearRouteHead,
    build_route_head,
)


def test_route_head_input_widths_are_orthogonal():
    assert ConfidenceLinearRouteHead(hidden_size=8, num_labels=3).classifier.in_features == 12
    assert RepresentationLinearRouteHead(hidden_size=8, num_labels=3).classifier.in_features == 8
    assert FullLinearRouteHead(hidden_size=8, num_labels=3).classifier.in_features == 20
    assert MLPRouteHead(hidden_size=8, num_labels=3).classifier[0].in_features == 20


def test_confidence_only_head_ignores_representation():
    head = ConfidenceLinearRouteHead(hidden_size=4, num_labels=3).eval()
    logits = torch.tensor([[2.0, 1.0, 0.0]])

    first = head(torch.zeros(1, 4), logits)
    second = head(torch.ones(1, 4), logits)

    assert torch.equal(first, second)


def test_representation_only_head_ignores_class_logits():
    head = RepresentationLinearRouteHead(hidden_size=4, num_labels=3).eval()
    representation = torch.ones(1, 4)

    first = head(representation, torch.tensor([[2.0, 1.0, 0.0]]))
    second = head(representation, torch.tensor([[0.0, 1.0, 2.0]]))

    assert torch.equal(first, second)


def test_build_route_head_supports_all_configured_head_names():
    for head_type, expected_type in (
        ("confidence_linear", ConfidenceLinearRouteHead),
        ("representation_linear", RepresentationLinearRouteHead),
        ("full_linear", FullLinearRouteHead),
        ("mlp", MLPRouteHead),
    ):
        head = build_route_head(
            SimpleNamespace(mhstigma_route_head_type=head_type),
            hidden_size=8,
            num_labels=3,
        )
        assert isinstance(head, expected_type)
