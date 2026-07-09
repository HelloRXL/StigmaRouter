import ast
import csv
import json
import os
import re
import random

from datasets import Dataset


LABEL_TO_ID = {
    "Non-stigmatized": 0,
    "Stigmatized (responsibility)": 1,
    "Stigmatized (social distance)": 2,
    "Stigmatized (fear/dangerousness)": 3,
    "Stigmatized (anger)": 4,
    "Stigmatized (coercion segregation)": 5,
    "Stigmatized (helping)": 6,
    "Stigmatized (pity)": 7,
}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}
INPUT_MODES = ("qa_only", "answer_only", "conversations")


def discover_default_repo_dir(start_dir=None):
    # worktree 下 src/data 到工作区根目录会比普通仓库多几层，
    # 这里沿祖先目录向上找数据仓库，避免默认路径在 worktree 中失效。
    current_dir = os.path.abspath(start_dir or os.path.dirname(__file__))
    while True:
        candidate = os.path.join(current_dir, "Mental-Health-Stigma-Interview-Corpus-main")
        if os.path.exists(candidate):
            return candidate
        parent_dir = os.path.dirname(current_dir)
        if parent_dir == current_dir:
            break
        current_dir = parent_dir

    return os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "..",
            "Mental-Health-Stigma-Interview-Corpus-main",
        )
    )


# 默认指向同级数据仓库，这样新增任务可以直接读取本地数据，
# 同时兼容 worktree 相对路径更深的目录结构。
DEFAULT_REPO_DIR = discover_default_repo_dir()


def normalize_text(text):
    if text is None:
        return ""
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def resolve_repo_dir(repo_dir=None):
    candidate = repo_dir or DEFAULT_REPO_DIR
    candidate = os.path.abspath(candidate)
    if not os.path.exists(candidate):
        raise FileNotFoundError(f"MH stigma repository not found: {candidate}")
    return candidate


def parse_conversations(raw_conversations):
    if isinstance(raw_conversations, list):
        return raw_conversations
    if raw_conversations is None or raw_conversations == "":
        return []
    return ast.literal_eval(raw_conversations)


def format_role_messages(messages):
    chunks = []
    for msg in messages:
        role = normalize_text(msg.get("role", "unknown"))
        content = normalize_text(msg.get("content", ""))
        if content:
            chunks.append(f"{role}: {content}")
    return " ".join(chunks).strip()


def conversation_to_text(messages):
    return format_role_messages(messages)


def conversation_to_answer_only(messages, displayed_text=""):
    # 官方发布版已经给了 participant-only 的压缩视图。
    # 这里优先复用 displayed_text，尽量贴近原始数据集的公开用法。
    displayed_text = normalize_text(displayed_text)
    if displayed_text:
        return displayed_text
    participant_messages = []
    for msg in messages:
        if normalize_text(msg.get("role", "")).lower() == "participant":
            content = normalize_text(msg.get("content", ""))
            if content:
                participant_messages.append(content)
    return " ".join(participant_messages).strip()


def conversation_to_qa_only(messages):
    # 这里尽量模拟原始表格里的 Q/A 视角：
    # 保留提问与回答，尽量排除 ACK1/ACK2 这类纯反馈式话术。
    qa_messages = []
    for msg in messages:
        role = normalize_text(msg.get("role", "")).lower()
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        if role == "participant":
            qa_messages.append({"role": "participant", "content": content})
        elif role == "chatbot" and "?" in content:
            qa_messages.append({"role": "chatbot", "content": content})

    if not qa_messages:
        trimmed = list(messages)
        while trimmed and normalize_text(trimmed[-1].get("role", "")).lower() != "participant":
            trimmed.pop()
        qa_messages = trimmed or messages

    return format_role_messages(qa_messages)


def build_views(messages, displayed_text):
    conversation_text = conversation_to_text(messages)
    answer_only_text = conversation_to_answer_only(messages, displayed_text=displayed_text)
    qa_only_text = conversation_to_qa_only(messages)
    return {
        "qa_only": qa_only_text,
        "answer_only": answer_only_text,
        "conversations": conversation_text,
    }


def extract_roles(messages):
    return [normalize_text(msg.get("role", "")) for msg in messages]


def extract_participant_turn_texts(messages):
    participant_turn_texts = []
    for msg in messages:
        role = normalize_text(msg.get("role", "")).lower()
        content = normalize_text(msg.get("content", ""))
        if role == "participant" and content:
            participant_turn_texts.append(content)
    return participant_turn_texts


def load_raw_split(repo_dir, split):
    repo_dir = resolve_repo_dir(repo_dir)
    if split in {"train", "test"}:
        with open(os.path.join(repo_dir, f"{split}.csv"), newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    if split == "all":
        with open(os.path.join(repo_dir, "conversations.jsonl"), encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    raise ValueError(f"Unsupported MH stigma split: {split}")


def format_row(row, input_mode="qa_only"):
    if input_mode not in INPUT_MODES:
        raise ValueError(f"Unsupported input mode: {input_mode}")

    conversations = parse_conversations(row.get("conversations"))
    views = build_views(conversations, row.get("displayed_text", ""))
    label_name = row.get("ground_truth") or row.get("label")
    label_id = LABEL_TO_ID[label_name]
    roles = extract_roles(conversations)
    participant_turn_texts = extract_participant_turn_texts(conversations)

    # 一次性把三种文本视图都存下来，避免后续模块切换模式时重复解析原始会话。
    return {
        "participant_id": row.get("participant_id"),
        "question_type": normalize_text(row.get("question_type", "")),
        "label_text": label_name,
        "label_id": label_id,
        "labels": label_id,
        "input_mode": input_mode,
        "text": views[input_mode],
        "qa_only_text": views["qa_only"],
        "answer_only_text": views["answer_only"],
        "conversations_text": views["conversations"],
        "displayed_text": normalize_text(row.get("displayed_text", "")),
        "conversations": conversations,
        "roles": roles,
        "participant_turn_texts": participant_turn_texts,
    }


def load_records(repo_dir=None, split="train", input_mode="qa_only", data_size=0):
    rows = load_raw_split(repo_dir, split)
    records = [format_row(row, input_mode=input_mode) for row in rows]
    if data_size and data_size > 0:
        records = records[:data_size]
    return records


def load_hf_dataset(repo_dir=None, split="train", input_mode="qa_only", data_size=0):
    return Dataset.from_list(load_records(repo_dir=repo_dir, split=split, input_mode=input_mode, data_size=data_size))


def load_train_test(repo_dir=None, input_mode="qa_only", train_size=0, test_size=0):
    train_records = load_records(repo_dir=repo_dir, split="train", input_mode=input_mode, data_size=train_size)
    test_records = load_records(repo_dir=repo_dir, split="test", input_mode=input_mode, data_size=test_size)
    return train_records, test_records


def split_records_for_paper(records, seed=42, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2):
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-8:
        raise ValueError(f"MH stigma paper split ratios must sum to 1.0, got {total_ratio}")

    rng = random.Random(seed)
    grouped_records = {}
    for record in records:
        grouped_records.setdefault(record["label_id"], []).append(record)

    train_records, val_records, test_records = [], [], []

    # 论文说明是按类别采样 60/20/20；
    # 这里按每个标签分别打乱再切分，尽量贴近论文的分层切分方式。
    for label_id, label_records in grouped_records.items():
        label_records = list(label_records)
        rng.shuffle(label_records)

        total_count = len(label_records)
        train_count = int(round(total_count * train_ratio))
        val_count = int(round(total_count * val_ratio))

        if train_count + val_count > total_count:
            overflow = train_count + val_count - total_count
            if val_count >= overflow:
                val_count -= overflow
            else:
                train_count -= (overflow - val_count)
                val_count = 0

        train_slice = label_records[:train_count]
        val_slice = label_records[train_count:train_count + val_count]
        test_slice = label_records[train_count + val_count:]

        train_records.extend(train_slice)
        val_records.extend(val_slice)
        test_records.extend(test_slice)

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    rng.shuffle(test_records)
    return train_records, val_records, test_records


def _validate_data_fraction(data_fraction):
    if data_fraction <= 0.0 or data_fraction > 1.0:
        raise ValueError(f"MHStigma data fraction must be in (0, 1], got {data_fraction}")
    return data_fraction


def _scale_records_for_fraction(records, data_fraction=1.0, seed=42):
    data_fraction = _validate_data_fraction(data_fraction)
    if data_fraction >= 1.0 or not records:
        return list(records)

    rng = random.Random(seed)
    grouped_records = {}
    for record in records:
        grouped_records.setdefault(record["label_id"], []).append(record)

    scaled_records = []
    for label_id in sorted(grouped_records):
        label_records = list(grouped_records[label_id])
        rng.shuffle(label_records)
        target_count = int(round(len(label_records) * data_fraction))
        if target_count <= 0:
            target_count = 1
        scaled_records.extend(label_records[: min(target_count, len(label_records))])

    rng.shuffle(scaled_records)
    return scaled_records


def scale_paper_split_for_fraction(
    train_records,
    val_records,
    test_records,
    data_fraction=1.0,
    seed=42,
):
    data_fraction = _validate_data_fraction(data_fraction)
    if data_fraction >= 1.0:
        return list(train_records), list(val_records), list(test_records)

    return (
        _scale_records_for_fraction(train_records, data_fraction=data_fraction, seed=seed),
        _scale_records_for_fraction(val_records, data_fraction=data_fraction, seed=seed + 1),
        _scale_records_for_fraction(test_records, data_fraction=data_fraction, seed=seed + 2),
    )


def load_paper_split(
    repo_dir=None,
    input_mode="qa_only",
    seed=42,
    train_ratio=0.6,
    val_ratio=0.2,
    test_ratio=0.2,
    data_fraction=1.0,
):
    all_records = load_records(repo_dir=repo_dir, split="all", input_mode=input_mode, data_size=0)
    train_records, val_records, test_records = split_records_for_paper(
        all_records,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    return scale_paper_split_for_fraction(
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        data_fraction=data_fraction,
        seed=seed,
    )


def load_data(args, split="test"):
    # 保持和原仓库 load_data 一致的返回形式：平行的文本列表和标签列表。
    split_mode = getattr(args, "mhstigma_split_mode", "official")
    if split_mode == "paper":
        train_records, val_records, test_records = load_paper_split(
            repo_dir=getattr(args, "mhstigma_repo_dir", None),
            input_mode=getattr(args, "mhstigma_input_mode", "qa_only"),
            seed=getattr(args, "seed", 42),
            train_ratio=getattr(args, "mhstigma_paper_train_ratio", 0.6),
            val_ratio=getattr(args, "mhstigma_paper_val_ratio", 0.2),
            test_ratio=getattr(args, "mhstigma_paper_test_ratio", 0.2),
            data_fraction=getattr(args, "mhstigma_data_fraction", 1.0),
        )
        records_by_split = {
            "train": train_records,
            "validation": val_records,
            "val": val_records,
            "test": test_records,
        }
        records = records_by_split[split]
    else:
        records = load_records(
            repo_dir=getattr(args, "mhstigma_repo_dir", None),
            split=split,
            input_mode=getattr(args, "mhstigma_input_mode", "qa_only"),
            data_size=getattr(args, "data_size", 0),
        )
    texts = [record["text"] for record in records]
    labels = [record["label_text"] for record in records]
    return texts, labels
