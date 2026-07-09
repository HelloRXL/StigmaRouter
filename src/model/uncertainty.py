import numpy as np
import torch


def _to_numpy(logits):
    if isinstance(logits, torch.Tensor):
        logits = logits.detach().cpu().numpy()
    return np.asarray(logits, dtype=np.float64)


def probabilities_from_logits(logits):
    logits = _to_numpy(logits)
    if logits.ndim == 1:
        logits = logits[None, :]
    # 先减去每一行最大值，避免 softmax 在数值上溢出。
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)


def uncertainty_from_probabilities(probabilities):
    probabilities = _to_numpy(probabilities)
    if probabilities.ndim == 1:
        probabilities = probabilities[None, :]

    # 后续路由阶段主要依赖 top-1 / top-2 及其置信度信息。
    top_indices = np.argsort(probabilities, axis=-1)[:, ::-1]
    top1_indices = top_indices[:, 0]
    top2_indices = top_indices[:, 1]
    top1_probs = probabilities[np.arange(probabilities.shape[0]), top1_indices]
    top2_probs = probabilities[np.arange(probabilities.shape[0]), top2_indices]
    entropy = -np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=-1)

    metrics = []
    for idx in range(probabilities.shape[0]):
        metrics.append(
            {
                "max_prob": float(top1_probs[idx]),
                "margin": float(top1_probs[idx] - top2_probs[idx]),
                "entropy": float(entropy[idx]),
                "top1_id": int(top1_indices[idx]),
                "top2_id": int(top2_indices[idx]),
            }
        )
    return metrics


def uncertainty_from_logits(logits):
    probabilities = probabilities_from_logits(logits)
    metrics = uncertainty_from_probabilities(probabilities)
    return probabilities, metrics
