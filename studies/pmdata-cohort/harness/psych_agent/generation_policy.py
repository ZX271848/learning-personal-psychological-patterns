"""Caller-owned generation limits, including provider retry reservations.

These limits include thinking and final output; they are ceilings, not targets.
Explicit CLI/request limits are applied by callers and must not be raised here.
"""
from __future__ import annotations
from .providers import API_PROVIDERS, QWEN_OUTPUT_TOKENS


DEEPSEEK_OUTPUTS = {
    "explorer": 8192, "explorer_correction": 8192,
    "feature_agent": 8192, "feature_consolidation": 8192,
    "matcher": 4096, "admission": 4096, "pi": 4096,
    "council_speaker": 4096, "council_pi": 8192,
}
QWEN_OUTPUTS = {purpose: QWEN_OUTPUT_TOKENS for purpose in DEEPSEEK_OUTPUTS}
DEEPSEEK_DEFAULT_OUTPUTS = {purpose: (8192 if purpose == "matcher" else 65536) for purpose in DEEPSEEK_OUTPUTS}


def provider_defaults(client):
    return provider_name(client) == "deepseek" and bool(getattr(client, "provider_default_output", False))

# Execution headroom within the unchanged, independently charged task ceiling.
# This applies equally to deployment predictions and validation judgments.
MATCHER_EXECUTION_POLICY = {
    "version": "matcher-headroom-v1",
    "configured_output_tokens": 4096,
    "effective_output_tokens": 8192,
    "task_generation_limit": "unchanged: 4 * case_count * 4096",
    "automatic_length_retry": "shared_client_single_content_repair",
    "final_answer_words": 300,
    "reasoning_words": 500,
    "local_prose_word_tolerance": 3000,
}

REPORT_EXECUTION_POLICY = {
    "version": "reports-headroom-and-single-repair-v1",
    "default_request_output_tokens": 8192,
    "automatic_content_repairs": 1,
    "applies_to": "DeepSeek report responses, including admission/matcher/PI/council; supersedes earlier retry flags",
    "preflight": "one_complete_request; each retry must fit remaining task and money budgets",
    "task_generation_limits": "unchanged",
}


def report_output_limit(client, configured):
    if provider_defaults(client):
        return 65536
    return 8192 if provider_name(client) == "deepseek" and int(configured) == 4096 else int(configured)


def report_reservation(client, configured):
    if provider_name(client) in API_PROVIDERS:
        return report_output_limit(client, configured)
    return request_reservation(client, configured)


def matcher_output_limit(client, configured):
    if provider_defaults(client):
        return 8192
    if provider_name(client) == "deepseek" and int(configured) == 4096:
        return MATCHER_EXECUTION_POLICY["effective_output_tokens"]
    return int(configured)


def provider_name(client_or_provider):
    return client_or_provider if isinstance(client_or_provider, str) else getattr(client_or_provider, "provider", "local")


def output_limit(client_or_provider, purpose, local_default):
    """Resolve only a default: explicitly configured limits bypass this helper."""
    provider = provider_name(client_or_provider)
    if provider not in API_PROVIDERS:
        return local_default
    if purpose.startswith("council_speaker_"):
        purpose = "council_speaker"
    if provider_defaults(client_or_provider):
        return DEEPSEEK_DEFAULT_OUTPUTS.get(purpose, 65536)
    return (QWEN_OUTPUTS if provider == "qwen" else DEEPSEEK_OUTPUTS).get(purpose, local_default)


def retry_attempts(client_or_provider):
    # DeepSeek: initial attempt + at most two HTTP retries + one empty-final
    # retry in the shared client policy. Local retains its sole empty retry.
    return 4 if provider_name(client_or_provider) in API_PROVIDERS else 2


def request_reservation(client_or_provider, maximum):
    return retry_attempts(client_or_provider) * int(maximum)


def admission_limit(client_or_provider):
    return request_reservation(client_or_provider, output_limit(client_or_provider, "admission", 2048))


def pi_limit(client_or_provider):
    return request_reservation(client_or_provider, output_limit(client_or_provider, "pi", 768))


def council_limit(client_or_provider):
    return request_reservation(client_or_provider, 4 * output_limit(client_or_provider, "council_speaker", 512)
                               + output_limit(client_or_provider, "council_pi", 768))
