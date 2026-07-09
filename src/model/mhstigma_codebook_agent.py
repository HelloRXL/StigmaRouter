import json
import random
import re
import time
from types import SimpleNamespace

import requests

from data.mhstigma import ID_TO_LABEL, LABEL_TO_ID
from model.mhstigma_route_cache import build_codebook_cache_key, get_route_cache


CODEBOOK_AGENT_PROMPT = """You are a senior MHStigma codebook agent.

Your job is to read the interview record and return one structured support packet
grounded in the source text and the official MHStigma codebook.

Official label set:
{label_list}

Input mode:
{input_mode}

Instructions:
1. Stay faithful to the source text and the official codebook.
2. Identify the most supported label.
3. Quote the most useful evidence spans from the source text.
4. Write a concise claim and reasoning grounded in the text.
5. Return only strict JSON with the required fields.

Source text:
{text}

Return strict JSON in this format:
{{
  "evidence_spans": ["key phrase 1", "key phrase 2"],
  "claim": "one-sentence explanation of the best label",
  "reasoning": "codebook-based reasoning grounded in the text",
  "label": "one label copied exactly from the official label set"
}}
"""

LABEL_ALIASES = {
    "non-stigmatized": "Non-stigmatized",
    "non stigmatized": "Non-stigmatized",
    "responsibility": "Stigmatized (responsibility)",
    "stigmatized (responsibility)": "Stigmatized (responsibility)",
    "social distance": "Stigmatized (social distance)",
    "stigmatized (social distance)": "Stigmatized (social distance)",
    "fear and dangerousness": "Stigmatized (fear/dangerousness)",
    "fear/dangerousness": "Stigmatized (fear/dangerousness)",
    "dangerousness": "Stigmatized (fear/dangerousness)",
    "stigmatized (fear/dangerousness)": "Stigmatized (fear/dangerousness)",
    "anger": "Stigmatized (anger)",
    "stigmatized (anger)": "Stigmatized (anger)",
    "coercion segregation": "Stigmatized (coercion segregation)",
    "coercion/segregation": "Stigmatized (coercion segregation)",
    "stigmatized (coercion segregation)": "Stigmatized (coercion segregation)",
    "helping": "Stigmatized (helping)",
    "stigmatized (helping)": "Stigmatized (helping)",
    "pity": "Stigmatized (pity)",
    "stigmatized (pity)": "Stigmatized (pity)",
}

_LAST_API_REQUEST_TS = None
JSON_MODE_SYSTEM_PROMPT = (
    "You are a careful assistant. Always output valid JSON only, "
    "with no markdown fences or extra commentary."
)


def _normalize_label_text(text):
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _coerce_label_name(label_text):
    normalized = _normalize_label_text(label_text)
    if label_text in LABEL_TO_ID:
        return label_text
    return LABEL_ALIASES.get(normalized)


def _format_label_list():
    return "\n".join([f"- {ID_TO_LABEL[label_id]}" for label_id in sorted(ID_TO_LABEL.keys())])


def _extract_json_payload(text):
    text = str(text).strip()
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced_match:
        text = fenced_match.group(1)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    json_match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if json_match:
        return json.loads(json_match.group(1))
    raise ValueError(f"Failed to parse JSON payload from codebook agent response: {text}")


def _extract_label_from_text(text):
    normalized_text = _normalize_label_text(text)
    for label in sorted(LABEL_TO_ID.keys(), key=len, reverse=True):
        if label in text:
            return label
    for alias, canonical in sorted(LABEL_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if alias in normalized_text:
            return canonical
    raise ValueError(f"Failed to extract MH stigma label from codebook agent response: {text}")


def _coerce_string_list(value):
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _resolve_api_args(args):
    return SimpleNamespace(
        mhstigma_large_api_base=getattr(args, "mhstigma_codebook_agent_api_base", None)
        or getattr(args, "mhstigma_large_api_base", None),
        mhstigma_large_api_key=getattr(args, "mhstigma_codebook_agent_api_key", None)
        or getattr(args, "mhstigma_large_api_key", None),
        mhstigma_large_model=getattr(args, "mhstigma_codebook_agent_model", None)
        or getattr(args, "mhstigma_large_model", None),
        mhstigma_large_temperature=getattr(args, "mhstigma_codebook_agent_temperature", None)
        if getattr(args, "mhstigma_codebook_agent_temperature", None) is not None
        else getattr(args, "mhstigma_large_temperature", 0.0),
        mhstigma_large_max_tokens=getattr(args, "mhstigma_codebook_agent_max_tokens", None)
        if getattr(args, "mhstigma_codebook_agent_max_tokens", None) is not None
        else getattr(args, "mhstigma_large_max_tokens", 512),
        mhstigma_large_timeout=getattr(args, "mhstigma_codebook_agent_timeout", None)
        if getattr(args, "mhstigma_codebook_agent_timeout", None) is not None
        else getattr(args, "mhstigma_large_timeout", 60),
        mhstigma_large_retry_attempts=getattr(args, "mhstigma_codebook_agent_retry_attempts", None)
        if getattr(args, "mhstigma_codebook_agent_retry_attempts", None) is not None
        else getattr(args, "mhstigma_large_retry_attempts", 1),
        mhstigma_large_retry_backoff=getattr(args, "mhstigma_codebook_agent_retry_backoff", None)
        if getattr(args, "mhstigma_codebook_agent_retry_backoff", None) is not None
        else getattr(args, "mhstigma_large_retry_backoff", 1.0),
        mhstigma_large_request_interval=getattr(args, "mhstigma_codebook_agent_request_interval", None)
        if getattr(args, "mhstigma_codebook_agent_request_interval", None) is not None
        else getattr(args, "mhstigma_large_request_interval", 0.0),
    )


def _normalize_base_url(base_url):
    return base_url.rstrip("/")


def _compute_retry_delay(response, attempt_idx, args):
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            return max(float(retry_after), 0.0)
        except ValueError:
            pass

    return (args.mhstigma_large_retry_backoff ** attempt_idx) + random.uniform(0.0, 0.5)


def _build_api_session():
    session = requests.Session()
    # Keep MHStigma agent/judge traffic independent from shell-level proxy vars.
    session.trust_env = False
    return session


def _respect_request_interval(args):
    global _LAST_API_REQUEST_TS

    request_interval = max(float(getattr(args, "mhstigma_large_request_interval", 0.0) or 0.0), 0.0)
    if request_interval <= 0.0:
        return

    now = time.monotonic()
    if _LAST_API_REQUEST_TS is not None:
        wait_seconds = request_interval - (now - _LAST_API_REQUEST_TS)
        if wait_seconds > 0.0:
            time.sleep(wait_seconds)
            now = time.monotonic()

    _LAST_API_REQUEST_TS = now


def _is_ollama_qwen_reasoning_model(args, target_model):
    base_url = str(getattr(args, "mhstigma_large_api_base", "") or "").lower()
    model_name = str(target_model or "").lower()
    return (
        "qwen3.5" in model_name
        or "ollama" in base_url
        or ":11434" in base_url
    )


def _is_vllm_qwen_reasoning_model(args, target_model):
    base_url = str(getattr(args, "mhstigma_large_api_base", "") or "").lower()
    model_name = str(target_model or "").lower()
    return "vllm" in model_name or "vllm" in base_url or ":8000" in base_url


def _build_chat_completion_payload(args, prompt_text, target_model):
    payload = {
        "model": target_model,
        "messages": [
            {"role": "system", "content": JSON_MODE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ],
        "stream": False,
        "temperature": args.mhstigma_large_temperature,
        "max_tokens": args.mhstigma_large_max_tokens,
        "response_format": {"type": "json_object"},
    }
    if "qwen3" in str(target_model or "").lower():
        payload["enable_thinking"] = False
    if _is_vllm_qwen_reasoning_model(args, target_model):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if _is_ollama_qwen_reasoning_model(args, target_model):
        payload["reasoning_effort"] = "none"
    return payload


def _call_openai_compatible_api(args, prompt_text, model_override=None):
    if not args.mhstigma_large_api_base:
        raise ValueError("MHStigma codebook agent requires --mhstigma_codebook_agent_api_base or OPENAI_BASE_URL.")
    if not args.mhstigma_large_api_key:
        raise ValueError("MHStigma codebook agent requires --mhstigma_codebook_agent_api_key or OPENAI_API_KEY.")
    target_model = model_override or args.mhstigma_large_model
    if not target_model:
        raise ValueError("MHStigma codebook agent requires --mhstigma_codebook_agent_model or OPENAI_MODEL.")

    last_exception = None

    session = _build_api_session()
    try:
        for attempt_idx in range(args.mhstigma_large_retry_attempts):
            try:
                _respect_request_interval(args)
                response = session.post(
                    f"{_normalize_base_url(args.mhstigma_large_api_base)}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {args.mhstigma_large_api_key}",
                        "Content-Type": "application/json",
                    },
                    json=_build_chat_completion_payload(args, prompt_text, target_model),
                    timeout=args.mhstigma_large_timeout,
                )

                if response.status_code == 200:
                    payload = response.json()
                    return payload["choices"][0]["message"]["content"]

                if response.status_code in {429, 500, 502, 503, 504} and attempt_idx + 1 < args.mhstigma_large_retry_attempts:
                    delay = _compute_retry_delay(response, attempt_idx, args)
                    print(
                        f"[CodebookAgent] request got HTTP {response.status_code}, "
                        f"retry in {delay:.2f}s "
                        f"({attempt_idx + 1}/{args.mhstigma_large_retry_attempts})"
                    )
                    time.sleep(delay)
                    continue

                response.raise_for_status()
            except requests.RequestException as exc:
                last_exception = exc
                if attempt_idx + 1 >= args.mhstigma_large_retry_attempts:
                    break

                delay = (args.mhstigma_large_retry_backoff ** attempt_idx) + random.uniform(0.0, 0.5)
                print(
                    f"[CodebookAgent] request failed with {type(exc).__name__}, "
                    f"retry in {delay:.2f}s "
                    f"({attempt_idx + 1}/{args.mhstigma_large_retry_attempts})"
                )
                time.sleep(delay)
    finally:
        close = getattr(session, "close", None)
        if callable(close):
            close()

    if last_exception is not None:
        raise last_exception
    raise RuntimeError("MHStigma codebook agent request failed without a captured exception.")


def build_codebook_agent_prompt(record):
    return CODEBOOK_AGENT_PROMPT.format(
        label_list=_format_label_list(),
        input_mode=record.get("input_mode", "unknown"),
        text=record.get("text", ""),
    )


def parse_codebook_agent_response(response_text, source="full_codebook_agent"):
    raw_text = str(response_text).strip()
    payload = {}
    try:
        payload = _extract_json_payload(raw_text)
    except Exception:
        payload = {}

    label = _coerce_label_name(payload.get("label", ""))
    if label not in LABEL_TO_ID:
        label = _extract_label_from_text(raw_text)

    return {
        "label": label,
        "evidence_spans": _coerce_string_list(payload.get("evidence_spans", [])),
        "claim": str(payload.get("claim", "")).strip(),
        "reasoning": str(payload.get("reasoning", "")).strip(),
        "raw_text": raw_text,
        "source": source,
    }


def run_mhstigma_codebook_agent(args, record):
    prompt_text = build_codebook_agent_prompt(record)
    api_args = _resolve_api_args(args)
    route_cache = get_route_cache(args, stage="codebook")
    cache_key = None
    if route_cache is not None:
        cache_key = build_codebook_cache_key(
            record,
            model_name=api_args.mhstigma_large_model,
            prompt_text=prompt_text,
        )
        if not getattr(args, "mhstigma_force_route_cache_refresh", False):
            cached_packet = route_cache.get(cache_key)
            if cached_packet is not None:
                return cached_packet

    response_text = _call_openai_compatible_api(
        api_args,
        prompt_text,
        model_override=api_args.mhstigma_large_model,
    )
    packet = parse_codebook_agent_response(response_text)
    if route_cache is not None and cache_key is not None:
        route_cache.set(cache_key, packet)
    return packet
