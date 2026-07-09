from model.mhstigma_label_constraints import (
    classify_override_result,
    coerce_optional_float,
)


def derive_route_target(light_path_result, gold_label):
    return 0 if light_path_result.get("final_label") == gold_label else 1


def run_mhstigma_light_path(args, record, small_prediction_row):
    small_pred = small_prediction_row["small_prediction"]
    gold_label = record.get("label_text") or record.get("ground_truth")
    small_confidence = coerce_optional_float(small_prediction_row.get("max_prob"))
    small_margin = coerce_optional_float(small_prediction_row.get("margin"))
    small_entropy = coerce_optional_float(small_prediction_row.get("entropy"))
    result = {
        "small_pred": small_pred,
        "small_label": small_pred,
        "small_confidence": small_confidence,
        "small_margin": small_margin,
        "small_entropy": small_entropy,
        "small_support": small_prediction_row,
        "small_label_packet": None,
        "codebook_pred": None,
        "codebook_support": None,
        "judge_label": None,
        "judge_confidence": 0.0,
        "judge_should_override": False,
        "judge_override_allowed": False,
        "judge_override_reason": "",
        "candidate_labels_provided": [],
        "judge_result": None,
        "final_label": small_pred,
        "decision_mode": "small_model_only",
        "override_source": "small_model_only",
        "override_gate_reason": "small_model_only",
        "override_result": classify_override_result(small_pred, small_pred, gold_label),
    }
    result["gold_label"] = gold_label
    result["route_target"] = derive_route_target(result, gold_label)
    return result
