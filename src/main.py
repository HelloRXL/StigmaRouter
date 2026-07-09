import argparse
import os

from model.mhstigma_supervised_router import ROUTE_HEAD_TYPES


MHSTIGMA_DEFAULT_SMALL_MODEL_PATH = os.getenv(
    "MHSTIGMA_SMALL_MODEL_PATH",
    "roberta-base",
)
MHSTIGMA_DEFAULT_MODEL_CACHE_DIR = os.getenv(
    "MHSTIGMA_MODEL_CACHE_DIR",
    os.getenv("HF_HOME", ""),
)
MHSTIGMA_DEFAULT_RUNS_DIR = "out/mhstigma_runs"
MHSTIGMA_DEFAULT_INPUT_MODE = "conversations"
MHSTIGMA_DEFAULT_SPLIT_MODE = "paper"
MHSTIGMA_DEFAULT_API_BASE = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
MHSTIGMA_DEFAULT_REVIEWER_MODEL = os.getenv("OPENAI_MODEL", "qwen3-32b")
MHSTIGMA_DEFAULT_JUDGE_MODEL = os.getenv("OPENAI_JUDGE_MODEL", "qwen3-32b")
MHSTIGMA_DEFAULT_CODEBOOK_AGENT_MODEL = os.getenv("OPENAI_CODEBOOK_MODEL", "qwen3-32b")
MHSTIGMA_DEFAULT_SMALL_LABEL_AGENT_MODEL = os.getenv("OPENAI_SMALL_LABEL_MODEL", "qwen3-32b")
MHSTIGMA_DEFAULT_MAS_MODEL = os.getenv("OPENAI_MAS_MODEL", "qwen3-32b")
MHSTIGMA_DEFAULT_REQUEST_INTERVAL = 3.0
MHSTIGMA_DEFAULT_RETRY_ATTEMPTS = 10
MHSTIGMA_DEFAULT_RETRY_BACKOFF = 2.0
MHSTIGMA_DEFAULT_WARMSTART_NUM_TRAIN_EPOCHS = 6.0
MHSTIGMA_DEFAULT_JOINT_NUM_TRAIN_EPOCHS = 2.0
MHSTIGMA_DEFAULT_CLASSIFICATION_LOSS_WEIGHT = 0.5
MHSTIGMA_DEFAULT_ROUTE_LOSS_WEIGHT = 1.0
MHSTIGMA_DEFAULT_ROUTE_LOSS_TYPE = "asymmetric_focal"
MHSTIGMA_DEFAULT_ROUTE_FOCAL_GAMMA_POS = 0.0
MHSTIGMA_DEFAULT_ROUTE_FOCAL_GAMMA_NEG = 2.0
MHSTIGMA_DEFAULT_ROUTE_CALIBRATION_LOSS_WEIGHT = 0.0
MHSTIGMA_DEFAULT_ROUTE_HARM_NEGATIVE_LOSS_WEIGHT = 4.0
MHSTIGMA_DEFAULT_ROUTE_LABEL_REFRESH = 1
MHSTIGMA_DEFAULT_ROUTE_HEAD_TYPE = "confidence_linear_hfused"
MHSTIGMA_DEFAULT_ROUTE_CANDIDATE_MAX_PROB = 0.95
MHSTIGMA_DEFAULT_ROUTER_ALPHA = 4.0
MHSTIGMA_DEFAULT_ROUTER_MAX_THRESHOLD = 2.2
MHSTIGMA_DEFAULT_MAX_LOCAL_TURNS = 3
MHSTIGMA_DEFAULT_LOCAL_MAX_LENGTH = 128
MHSTIGMA_DEFAULT_HIERARCHICAL_FUSION_MODE = "gated"


def non_negative_float(value):
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"{value} must be >= 0")
    return parsed


def get_args():
    parser = argparse.ArgumentParser(description="MHStigma RoBERTa + SRW + router pipeline")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="out")
    parser.add_argument("--model_dir", type=str, default=MHSTIGMA_DEFAULT_MODEL_CACHE_DIR)
    parser.add_argument("--data", type=str, default="mhstigma")
    parser.add_argument("--data_size", type=int, default=0)

    parser.add_argument("--mhstigma_repo_dir", type=str, default="")
    parser.add_argument("--mhstigma_phase", type=str, default="phase2", choices=["phase2"])
    parser.add_argument(
        "--mhstigma_input_mode",
        type=str,
        default=MHSTIGMA_DEFAULT_INPUT_MODE,
        choices=["qa_only", "answer_only", "conversations"],
    )
    parser.add_argument(
        "--mhstigma_split_mode",
        type=str,
        default=MHSTIGMA_DEFAULT_SPLIT_MODE,
        choices=["official", "paper"],
    )
    parser.add_argument("--mhstigma_runs_dir", type=str, default=MHSTIGMA_DEFAULT_RUNS_DIR)
    parser.add_argument("--mhstigma_run_name", type=str, default="")
    parser.add_argument("--mhstigma_exact_out_dir", action="store_true")
    parser.add_argument("--mhstigma_paper_train_ratio", type=float, default=0.6)
    parser.add_argument("--mhstigma_paper_val_ratio", type=float, default=0.2)
    parser.add_argument("--mhstigma_paper_test_ratio", type=float, default=0.2)
    parser.add_argument("--mhstigma_data_fraction", type=float, default=1.0)

    parser.add_argument("--mhstigma_model_mode", type=str, default="hierarchical", choices=["hierarchical"])
    parser.add_argument("--mhstigma_small_model_name_or_path", type=str, default=MHSTIGMA_DEFAULT_SMALL_MODEL_PATH)
    parser.add_argument("--mhstigma_small_checkpoint_dir", type=str, default="")
    parser.add_argument("--mhstigma_train_small", action="store_true")
    parser.add_argument("--mhstigma_overwrite_output_dir", action="store_true")
    parser.add_argument("--mhstigma_num_train_epochs", type=float, default=3.0)
    parser.add_argument(
        "--mhstigma_warmstart_num_train_epochs",
        type=non_negative_float,
        default=MHSTIGMA_DEFAULT_WARMSTART_NUM_TRAIN_EPOCHS,
    )
    parser.add_argument(
        "--mhstigma_joint_num_train_epochs",
        type=non_negative_float,
        default=MHSTIGMA_DEFAULT_JOINT_NUM_TRAIN_EPOCHS,
    )
    parser.add_argument("--mhstigma_learning_rate", type=float, default=1e-5)
    parser.add_argument("--mhstigma_weight_decay", type=float, default=0.01)
    parser.add_argument("--mhstigma_warmup_ratio", type=float, default=0.1)
    parser.add_argument("--mhstigma_train_batch_size", type=int, default=8)
    parser.add_argument("--mhstigma_eval_batch_size", type=int, default=8)
    parser.add_argument("--mhstigma_gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--mhstigma_max_length", type=int, default=512)
    parser.add_argument("--mhstigma_logging_steps", type=int, default=50)
    parser.add_argument(
        "--mhstigma_hierarchical_fusion_mode",
        type=str,
        default=MHSTIGMA_DEFAULT_HIERARCHICAL_FUSION_MODE,
        choices=["gated", "global_only"],
    )
    parser.add_argument("--mhstigma_max_local_turns", type=int, default=MHSTIGMA_DEFAULT_MAX_LOCAL_TURNS)
    parser.add_argument("--mhstigma_local_max_length", type=int, default=MHSTIGMA_DEFAULT_LOCAL_MAX_LENGTH)

    parser.add_argument("--mhstigma_route_mode", type=str, default="supervised_router", choices=["supervised_router"])
    parser.add_argument("--mhstigma_classification_loss_weight", type=non_negative_float, default=MHSTIGMA_DEFAULT_CLASSIFICATION_LOSS_WEIGHT)
    parser.add_argument("--mhstigma_route_loss_weight", type=non_negative_float, default=MHSTIGMA_DEFAULT_ROUTE_LOSS_WEIGHT)
    parser.add_argument(
        "--mhstigma_route_loss_type",
        type=str,
        default=MHSTIGMA_DEFAULT_ROUTE_LOSS_TYPE,
        choices=["bce", "asymmetric_focal"],
    )
    parser.add_argument("--mhstigma_route_focal_gamma_pos", type=non_negative_float, default=MHSTIGMA_DEFAULT_ROUTE_FOCAL_GAMMA_POS)
    parser.add_argument("--mhstigma_route_focal_gamma_neg", type=non_negative_float, default=MHSTIGMA_DEFAULT_ROUTE_FOCAL_GAMMA_NEG)
    parser.add_argument("--mhstigma_route_calibration_loss_weight", type=non_negative_float, default=MHSTIGMA_DEFAULT_ROUTE_CALIBRATION_LOSS_WEIGHT)
    parser.add_argument("--mhstigma_route_harm_negative_loss_weight", type=non_negative_float, default=MHSTIGMA_DEFAULT_ROUTE_HARM_NEGATIVE_LOSS_WEIGHT)
    parser.add_argument("--mhstigma_route_label_refresh", type=int, default=MHSTIGMA_DEFAULT_ROUTE_LABEL_REFRESH)
    parser.add_argument(
        "--mhstigma_route_head_type",
        type=str,
        default=MHSTIGMA_DEFAULT_ROUTE_HEAD_TYPE,
        choices=ROUTE_HEAD_TYPES,
    )
    parser.add_argument("--mhstigma_route_candidate_max_prob", type=float, default=MHSTIGMA_DEFAULT_ROUTE_CANDIDATE_MAX_PROB)
    parser.add_argument("--mhstigma_router_alpha", type=non_negative_float, default=MHSTIGMA_DEFAULT_ROUTER_ALPHA)
    parser.add_argument("--mhstigma_router_max_threshold", type=non_negative_float, default=MHSTIGMA_DEFAULT_ROUTER_MAX_THRESHOLD)
    parser.add_argument("--mhstigma_force_route_cache_refresh", action="store_true")
    parser.add_argument("--mhstigma_supervised_router_checkpoint_path", type=str, default="")
    parser.add_argument("--mhstigma_reset_supervised_router_head", action="store_true")

    parser.add_argument("--mhstigma_codebook_agent_model", type=str, default=MHSTIGMA_DEFAULT_CODEBOOK_AGENT_MODEL)
    parser.add_argument("--mhstigma_small_label_agent_model", type=str, default=MHSTIGMA_DEFAULT_SMALL_LABEL_AGENT_MODEL)
    parser.add_argument("--mhstigma_small_direct_threshold", type=float, default=None)
    parser.add_argument("--mhstigma_small_label_cache_path", type=str, default="")
    parser.add_argument("--mhstigma_codebook_cache_path", type=str, default="")
    parser.add_argument("--mhstigma_judge_cache_path", type=str, default="")
    parser.add_argument("--mhstigma_large_model", type=str, default=MHSTIGMA_DEFAULT_REVIEWER_MODEL)
    parser.add_argument("--mhstigma_judge_model", type=str, default=MHSTIGMA_DEFAULT_JUDGE_MODEL)
    parser.add_argument("--mhstigma_large_api_base", type=str, default=MHSTIGMA_DEFAULT_API_BASE)
    parser.add_argument("--mhstigma_large_api_key", type=str, default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--mhstigma_large_timeout", type=int, default=120)
    parser.add_argument("--mhstigma_large_temperature", type=float, default=0.0)
    parser.add_argument("--mhstigma_large_max_tokens", type=int, default=512)
    parser.add_argument("--mhstigma_large_retry_attempts", type=int, default=MHSTIGMA_DEFAULT_RETRY_ATTEMPTS)
    parser.add_argument("--mhstigma_large_retry_backoff", type=float, default=MHSTIGMA_DEFAULT_RETRY_BACKOFF)
    parser.add_argument("--mhstigma_large_request_interval", type=float, default=MHSTIGMA_DEFAULT_REQUEST_INTERVAL)
    parser.add_argument("--mhstigma_mas_model", type=str, default=MHSTIGMA_DEFAULT_MAS_MODEL)
    parser.add_argument("--mhstigma_mas_codebook_mode", type=str, default="official", choices=["official", "compact"])
    parser.add_argument(
        "--mhstigma_mas_playbook_retrieval_mode",
        type=str,
        default="minilm_embedding",
        choices=["rule_score", "similarity", "minilm_embedding"],
    )
    parser.add_argument(
        "--mhstigma_mas_playbook_embedding_model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument(
        "--mhstigma_mas_playbook_maintenance_similarity_mode",
        type=str,
        default="minilm_embedding",
        choices=["semantic_jaccard", "minilm_embedding"],
    )
    parser.add_argument(
        "--mhstigma_mas_playbook_maintenance_embedding_model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument("--mhstigma_srw_stance_resolver_mode", type=str, default="always", choices=["always", "conditional"])

    return parser.parse_args()


def main():
    args = get_args()
    if args.data != "mhstigma":
        raise ValueError("This extracted project only supports --data mhstigma.")
    from model.small_classifier import run_mhstigma_small_pipeline

    run_mhstigma_small_pipeline(args)


if __name__ == "__main__":
    main()
