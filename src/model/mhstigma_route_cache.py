import hashlib
import json
from pathlib import Path


def normalize_cache_payload(payload):
    return json.loads(json.dumps(payload, sort_keys=True, ensure_ascii=True))


def _hash_key(parts):
    normalized = normalize_cache_payload(parts)
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _record_prompt_identity(record):
    return {
        "input_mode": record.get("input_mode", "unknown"),
        "text": record.get("text", ""),
    }


def build_small_label_cache_key(record, small_prediction_row, model_name, prompt_text=None):
    from model.mhstigma_small_label_agent import _read_prompt_template

    prompt_signature = _read_prompt_template()

    return _hash_key(
        {
            "stage": "small_label",
            "model_name": model_name or "",
            "prompt_template": prompt_signature,
            "record": _record_prompt_identity(record),
            "small_prediction": small_prediction_row.get("small_prediction"),
        }
    )


def build_codebook_cache_key(record, model_name, prompt_text=None):
    from model.mhstigma_codebook_agent import CODEBOOK_AGENT_PROMPT

    prompt_signature = CODEBOOK_AGENT_PROMPT

    return _hash_key(
        {
            "stage": "codebook",
            "model_name": model_name or "",
            "prompt_template": prompt_signature,
            "record": _record_prompt_identity(record),
        }
    )


def build_judge_cache_key(record, small_label_packet, codebook_packet, model_name, prompt_text=None):
    from debate.judge import _read_judge_prompt_template

    prompt_signature = _read_judge_prompt_template()

    return _hash_key(
        {
            "stage": "judge",
            "model_name": model_name or "",
            "prompt_template": prompt_signature,
            "record": _record_prompt_identity(record),
            "small_label_packet": normalize_cache_payload(small_label_packet),
            "codebook_packet": normalize_cache_payload(codebook_packet),
        }
    )


class MHStigmaRouteCache:
    def __init__(self, path):
        self.path = Path(path)
        self._entries = {}
        self.hits = 0
        self.misses = 0
        self._load()

    def _load(self):
        self._entries = {}
        if not self.path.exists():
            return

        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                if not isinstance(entry, dict) or "key" not in entry or "value" not in entry:
                    continue
                self._entries[str(entry["key"])] = normalize_cache_payload(entry["value"])

    def get(self, key):
        value = self._entries.get(str(key))
        if value is None:
            self.misses += 1
            return None
        self.hits += 1
        return normalize_cache_payload(value)

    def set(self, key, value):
        normalized_value = normalize_cache_payload(value)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"key": str(key), "value": normalized_value}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=True))
            handle.write("\n")
        self._entries[str(key)] = normalized_value
        return normalize_cache_payload(normalized_value)

    def delete(self, key):
        key = str(key)
        if key not in self._entries:
            return False
        del self._entries[key]
        self._rewrite()
        return True

    def clear(self):
        self._entries = {}
        self._rewrite()

    def _rewrite(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            for key, value in self._entries.items():
                handle.write(
                    json.dumps(
                        {"key": key, "value": normalize_cache_payload(value)},
                        sort_keys=True,
                        ensure_ascii=True,
                    )
                )
                handle.write("\n")


_CACHE_INSTANCES = {}


def resolve_route_cache_path(args, stage=None):
    stage_attr_map = {
        "small_label": "mhstigma_small_label_cache_path",
        "codebook": "mhstigma_codebook_cache_path",
        "judge": "mhstigma_judge_cache_path",
    }
    if stage in stage_attr_map:
        stage_path = str(getattr(args, stage_attr_map[stage], "") or "").strip()
        if stage_path:
            return stage_path
    return str(getattr(args, "mhstigma_route_cache_path", "") or "").strip()


def get_route_cache(args, stage=None):
    cache_path = resolve_route_cache_path(args, stage=stage)
    if not cache_path:
        return None
    cache = _CACHE_INSTANCES.get(cache_path)
    if cache is None:
        cache = MHStigmaRouteCache(cache_path)
        _CACHE_INSTANCES[cache_path] = cache
    return cache


def reset_route_cache_stats(args, stages):
    for stage in stages:
        cache = get_route_cache(args, stage=stage)
        if cache is None:
            continue
        cache.hits = 0
        cache.misses = 0


def collect_route_cache_stats(args, stages):
    stats = {}
    for stage in stages:
        cache = get_route_cache(args, stage=stage)
        stats[f"{stage}_cache_hits"] = 0 if cache is None else int(getattr(cache, "hits", 0))
        stats[f"{stage}_cache_misses"] = 0 if cache is None else int(getattr(cache, "misses", 0))
    return stats
