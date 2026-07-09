import os
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F


SUPERVISED_ROUTER_CHECKPOINT_NAME = "mhstigma_supervised_router.pt"
ROUTE_HEAD_TYPES = (
    "confidence_linear",
    "representation_linear",
    "full_linear",
    "mlp",
    "confidence_linear_hfused",
)


def compute_route_entropy(class_logits, eps=1e-12):
    probabilities = F.softmax(class_logits, dim=-1)
    safe_probabilities = torch.clamp(probabilities, min=eps)
    return -(probabilities * torch.log(safe_probabilities)).sum(dim=-1)


def _build_confidence_route_features(class_logits, num_labels):
    if class_logits.shape[-1] != num_labels:
        raise ValueError(
            f"Expected {num_labels} class logits, got {class_logits.shape[-1]}"
        )
    class_probs = F.softmax(class_logits, dim=-1)
    top_probs = torch.topk(class_probs, k=2, dim=-1).values
    max_prob = top_probs[:, 0:1]
    margin = top_probs[:, 0:1] - top_probs[:, 1:2]
    entropy = compute_route_entropy(class_logits).unsqueeze(-1)
    pred_onehot = F.one_hot(
        torch.argmax(class_logits, dim=-1),
        num_classes=num_labels,
    ).to(dtype=class_logits.dtype)
    return {
        "features": torch.cat(
            [
                class_logits,
                class_probs,
                max_prob,
                margin,
                entropy,
                pred_onehot,
            ],
            dim=-1,
        ),
        "max_prob": max_prob.squeeze(-1),
        "pred_ids": torch.argmax(class_logits, dim=-1),
    }


def confidence_route_feature_size(num_labels):
    return (3 * int(num_labels)) + 3


class EntropyThresholdRouteHead(nn.Module):
    def __init__(self, hidden_size, alpha=4.0, max_threshold=2.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.alpha = float(alpha)
        self.max_threshold = float(max_threshold)
        self.threshold_head = nn.Linear(hidden_size, 1)

    def forward(self, h_fused, class_logits):
        route_entropy = compute_route_entropy(class_logits)
        route_thresholds = torch.sigmoid(self.threshold_head(h_fused)).squeeze(-1)
        route_thresholds = route_thresholds * self.max_threshold
        return self.alpha * (route_entropy - route_thresholds)


class ConfidenceLinearRouteHead(nn.Module):
    def __init__(self, hidden_size, num_labels=8):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_labels = int(num_labels)
        self.input_size = confidence_route_feature_size(self.num_labels)
        self.classifier = nn.Linear(self.input_size, 1)

    def forward(self, h_fused, class_logits):
        del h_fused
        confidence_features = _build_confidence_route_features(
            class_logits,
            self.num_labels,
        )
        return self.classifier(confidence_features["features"]).squeeze(-1)


class RepresentationLinearRouteHead(nn.Module):
    def __init__(self, hidden_size, num_labels=8):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_labels = int(num_labels)
        self.input_size = self.hidden_size
        self.classifier = nn.Linear(self.input_size, 1)

    def forward(self, h_fused, class_logits):
        del class_logits
        return self.classifier(h_fused).squeeze(-1)


class FullLinearRouteHead(nn.Module):
    def __init__(self, hidden_size, num_labels=8):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_labels = int(num_labels)
        self.input_size = self.hidden_size + confidence_route_feature_size(
            self.num_labels
        )
        self.classifier = nn.Linear(self.input_size, 1)

    def forward(self, h_fused, class_logits):
        confidence_features = _build_confidence_route_features(
            class_logits,
            self.num_labels,
        )
        route_features = torch.cat(
            [h_fused, confidence_features["features"]],
            dim=-1,
        )
        return self.classifier(route_features).squeeze(-1)


class MLPRouteHead(nn.Module):
    def __init__(self, hidden_size, num_labels=8):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_labels = int(num_labels)
        self.input_size = self.hidden_size + confidence_route_feature_size(
            self.num_labels
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.input_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )

    def forward(self, h_fused, class_logits):
        confidence_features = _build_confidence_route_features(class_logits, self.num_labels)
        route_features = torch.cat(
            [
                h_fused,
                confidence_features["features"],
            ],
            dim=-1,
        )
        return self.classifier(route_features).squeeze(-1)


class ConfidenceLinearHFusedRouteHead(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_labels=8,
        non_stigma_label_id=0,
        candidate_max_prob=0.95,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_labels = int(num_labels)
        self.non_stigma_label_id = int(non_stigma_label_id)
        self.candidate_max_prob = float(candidate_max_prob)
        self.input_size = self.hidden_size + confidence_route_feature_size(
            self.num_labels
        )
        self.classifier = nn.Linear(self.input_size, 1)

    def forward(self, h_fused, class_logits):
        confidence_features = _build_confidence_route_features(class_logits, self.num_labels)
        route_features = torch.cat([h_fused, confidence_features["features"]], dim=-1)
        route_logits = self.classifier(route_features).squeeze(-1)
        candidate_mask = (
            (confidence_features["pred_ids"] == self.non_stigma_label_id)
            & (confidence_features["max_prob"] < self.candidate_max_prob)
        )
        blocked_logits = torch.full_like(route_logits, -20.0)
        return torch.where(candidate_mask, route_logits, blocked_logits)


def build_route_head(args, hidden_size, num_labels=8):
    route_head_type = str(getattr(args, "mhstigma_route_head_type", "mlp") or "mlp").strip().lower()
    if route_head_type == "confidence_linear":
        return ConfidenceLinearRouteHead(
            hidden_size=hidden_size,
            num_labels=num_labels,
        )
    if route_head_type == "representation_linear":
        return RepresentationLinearRouteHead(
            hidden_size=hidden_size,
            num_labels=num_labels,
        )
    if route_head_type == "full_linear":
        return FullLinearRouteHead(
            hidden_size=hidden_size,
            num_labels=num_labels,
        )
    if route_head_type == "mlp":
        return MLPRouteHead(hidden_size=hidden_size, num_labels=num_labels)
    if route_head_type == "confidence_linear_hfused":
        return ConfidenceLinearHFusedRouteHead(
            hidden_size=hidden_size,
            num_labels=num_labels,
            candidate_max_prob=getattr(args, "mhstigma_route_candidate_max_prob", 0.95),
        )
    raise ValueError(
        f"Unsupported MHStigma route head type: {route_head_type}. "
        f"Expected one of {', '.join(ROUTE_HEAD_TYPES)}."
    )


def _route_positive_weight(route_targets, route_logits):
    positive_count = torch.sum(route_targets > 0.5).to(dtype=route_logits.dtype)
    negative_count = torch.sum(route_targets <= 0.5).to(dtype=route_logits.dtype)
    if positive_count.item() <= 0 or negative_count.item() <= 0:
        return None
    return (negative_count / positive_count).to(device=route_logits.device)


def _binary_loss_with_logits(
    logits,
    targets,
    positive_weight=None,
    sample_weights=None,
    loss_type="bce",
    gamma_pos=0.0,
    gamma_neg=2.0,
    calibration_loss_weight=0.0,
):
    loss_type = str(loss_type or "bce").strip().lower()
    base_loss = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=positive_weight,
        reduction="none",
    )
    probabilities = torch.sigmoid(logits)
    if loss_type == "asymmetric_focal":
        pt = torch.where(targets > 0.5, probabilities, 1.0 - probabilities)
        gamma = torch.where(
            targets > 0.5,
            torch.full_like(targets, float(gamma_pos)),
            torch.full_like(targets, float(gamma_neg)),
        )
        base_loss = base_loss * torch.pow(torch.clamp(1.0 - pt, min=0.0), gamma)
    elif loss_type != "bce":
        raise ValueError(f"Unsupported route loss type: {loss_type}")

    if sample_weights is not None:
        base_loss = base_loss * sample_weights.to(dtype=base_loss.dtype, device=base_loss.device)

    loss = base_loss.mean()
    if float(calibration_loss_weight) > 0:
        loss = loss + (float(calibration_loss_weight) * torch.mean((probabilities - targets) ** 2))
    return loss


def compute_joint_losses(
    class_logits,
    route_logits,
    class_labels=None,
    route_labels=None,
    route_label_mask=None,
    route_sample_weights=None,
    classification_loss_weight=1.0,
    route_loss_weight=1.0,
    route_loss_type="bce",
    route_focal_gamma_pos=0.0,
    route_focal_gamma_neg=2.0,
    route_calibration_loss_weight=0.0,
):
    losses = {}
    total_loss = None

    if class_labels is not None:
        classification_loss = F.cross_entropy(class_logits, class_labels)
        losses["classification_loss"] = classification_loss
        total_loss = classification_loss_weight * classification_loss

    if route_labels is not None:
        route_targets = route_labels.float()
        if route_label_mask is not None:
            valid_mask = route_label_mask.to(dtype=torch.bool)
            if valid_mask.any():
                valid_route_logits = route_logits[valid_mask]
                valid_route_targets = route_targets[valid_mask]
                valid_sample_weights = (
                    route_sample_weights[valid_mask]
                    if route_sample_weights is not None
                    else None
                )
                route_loss = _binary_loss_with_logits(
                    valid_route_logits,
                    valid_route_targets,
                    positive_weight=_route_positive_weight(valid_route_targets, valid_route_logits),
                    sample_weights=valid_sample_weights,
                    loss_type=route_loss_type,
                    gamma_pos=route_focal_gamma_pos,
                    gamma_neg=route_focal_gamma_neg,
                    calibration_loss_weight=route_calibration_loss_weight,
                )
            else:
                route_loss = None
        else:
            route_loss = _binary_loss_with_logits(
                route_logits,
                route_targets,
                positive_weight=_route_positive_weight(route_targets, route_logits),
                sample_weights=route_sample_weights,
                loss_type=route_loss_type,
                gamma_pos=route_focal_gamma_pos,
                gamma_neg=route_focal_gamma_neg,
                calibration_loss_weight=route_calibration_loss_weight,
            )
        if route_loss is not None:
            losses["route_loss"] = route_loss
            weighted_route_loss = route_loss_weight * route_loss
            total_loss = weighted_route_loss if total_loss is None else total_loss + weighted_route_loss

    if total_loss is not None:
        losses["total_loss"] = total_loss

    return losses


class SupervisedRoutingMHStigmaModel(nn.Module):
    def __init__(self, base_model, args, route_head=None):
        super().__init__()
        self.base_model = base_model
        self.args = args
        self.hidden_size = base_model.hidden_size
        self.classification_loss_weight = float(
            getattr(args, "mhstigma_classification_loss_weight", 1.0)
        )
        self.route_loss_weight = float(getattr(args, "mhstigma_route_loss_weight", 1.0))
        self.route_loss_type = str(getattr(args, "mhstigma_route_loss_type", "bce") or "bce")
        self.route_focal_gamma_pos = float(getattr(args, "mhstigma_route_focal_gamma_pos", 0.0) or 0.0)
        self.route_focal_gamma_neg = float(getattr(args, "mhstigma_route_focal_gamma_neg", 2.0) or 0.0)
        self.route_calibration_loss_weight = float(
            getattr(args, "mhstigma_route_calibration_loss_weight", 0.0) or 0.0
        )
        self.route_head = route_head or build_route_head(args, hidden_size=self.hidden_size, num_labels=8)
        self.route_head_only_training = False

    def enable_route_head_only_training(self):
        self.route_head_only_training = True
        for parameter in self.base_model.parameters():
            parameter.requires_grad = False
        for parameter in self.route_head.parameters():
            parameter.requires_grad = True
        self.base_model.eval()
        self.route_head.train()
        return self

    def forward(
        self,
        global_input_ids,
        global_attention_mask,
        local_input_ids,
        local_attention_mask,
        local_turn_mask,
        labels=None,
        route_labels=None,
        route_label_mask=None,
        route_sample_weights=None,
    ):
        if self.route_head_only_training:
            self.base_model.eval()
        base_context = torch.no_grad() if self.route_head_only_training else nullcontext()

        with base_context:
            base_output = self.base_model(
                global_input_ids=global_input_ids,
                global_attention_mask=global_attention_mask,
                local_input_ids=local_input_ids,
                local_attention_mask=local_attention_mask,
                local_turn_mask=local_turn_mask,
                labels=labels,
            )

        route_h_fused = base_output["h_fused"]
        route_class_logits = base_output["logits"]
        class_labels_for_loss = labels
        if self.route_head_only_training and route_labels is not None:
            route_h_fused = route_h_fused.detach()
            route_class_logits = route_class_logits.detach()
            class_labels_for_loss = None

        route_head_output = self.route_head(route_h_fused, route_class_logits)
        route_logits = route_head_output
        route_probs = torch.sigmoid(route_logits)

        output = {
            "logits": base_output["logits"],
            "h_global": base_output["h_global"],
            "h_local": base_output["h_local"],
            "h_fused": base_output["h_fused"],
            "attention_weights": base_output["attention_weights"],
            "gate": base_output["gate"],
            "route_logits": route_logits,
            "route_probs": route_probs,
        }

        losses = compute_joint_losses(
            class_logits=base_output["logits"],
            route_logits=route_logits,
            class_labels=class_labels_for_loss,
            route_labels=route_labels,
            route_label_mask=route_label_mask,
            route_sample_weights=route_sample_weights,
            classification_loss_weight=(
                self.classification_loss_weight if route_labels is not None else 1.0
            ),
            route_loss_weight=self.route_loss_weight,
            route_loss_type=self.route_loss_type,
            route_focal_gamma_pos=self.route_focal_gamma_pos,
            route_focal_gamma_neg=self.route_focal_gamma_neg,
            route_calibration_loss_weight=self.route_calibration_loss_weight,
        )
        if "total_loss" in losses:
            output["loss"] = losses["total_loss"]
        if "classification_loss" in losses:
            output["classification_loss"] = losses["classification_loss"]
        if "route_loss" in losses:
            output["route_loss"] = losses["route_loss"]

        return output


def get_supervised_router_checkpoint_path(checkpoint_dir):
    return os.path.join(checkpoint_dir, SUPERVISED_ROUTER_CHECKPOINT_NAME)


def save_supervised_router_checkpoint(route_head, checkpoint_path):
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
    torch.save(route_head.state_dict(), checkpoint_path)


def load_supervised_router_checkpoint(route_head, checkpoint_path, map_location="cpu"):
    state_dict = torch.load(checkpoint_path, map_location=map_location)
    route_head.load_state_dict(state_dict)
    return route_head
