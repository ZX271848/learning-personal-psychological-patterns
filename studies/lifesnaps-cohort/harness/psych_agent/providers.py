"""Explicit API identities; never choose a fallback provider or model."""

import os

API_PROVIDERS = ("deepseek", "qwen")
# Legacy Qwen adapter: supply your own workspace endpoint, never another user's.
QWEN_BASE_URL = os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
QWEN_MODEL = "qwen3.8-flash"
QWEN_PROTOCOL_VERSION = "qwen38-flash-medium-concise-native-json-v1"
QWEN_THINKING_TOKENS = 16384
QWEN_OUTPUT_TOKENS = 24576


def protocol_version(provider):
    if provider == "qwen":
        return QWEN_PROTOCOL_VERSION
    if provider == "deepseek":
        from .client import DEEPSEEK_PROTOCOL_VERSION
        return DEEPSEEK_PROTOCOL_VERSION
    return None


def effective_effort(provider, requested):
    if provider == "deepseek":
        return "low" if requested == "low" else "high"
    return requested if provider == "qwen" else None


def validate_qwen(base_url, model, effort, *, local_options=False):
    if (base_url.rstrip("/") not in (QWEN_BASE_URL, QWEN_BASE_URL + "/chat/completions")
            or model != QWEN_MODEL or effort != "medium" or local_options):
        raise ValueError("This experiment uses the configured Beijing workspace, qwen3.8-flash, medium thinking and no local extras/slots")
