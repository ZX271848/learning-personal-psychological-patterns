"""Bounded explicit-provider chat client. No provider fallback or redirects."""
from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager, nullcontext
import json
import hashlib
import http.client
import math
import os
import random
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from email.utils import parsedate_to_datetime
from typing import Any

from .slots import SlotPool
from .providers import (API_PROVIDERS, QWEN_BASE_URL, QWEN_THINKING_TOKENS,
                        validate_qwen, protocol_version, effective_effort)
from .response_text import check_prose_text, is_prose_path


TOOL_ENVELOPE_DECODER_VERSION = "whole-tool-envelope-v1"
DEEPSEEK_PROTOCOL_VERSION = "deepseek-json-object-medium-20260919-v1"

def _strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON property")
            result[key] = value
        return result
    def constant(value):
        raise ValueError("Invalid JSON number")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def _json_syntax_kind(message):
    # Whitelist the stdlib parser's fixed diagnoses rather than retaining any
    # response substring (some decoder messages can include a supplied character).
    return {"Extra data": "extra_data", "Expecting value": "expected_value",
            "Expecting property name enclosed in double quotes": "expected_quoted_property",
            "Expecting ':' delimiter": "expected_colon",
            "Expecting ',' delimiter": "expected_comma",
            "Unterminated string starting at": "unterminated_string",
            "Invalid \\escape": "invalid_escape",
            "Invalid \\uXXXX escape": "invalid_unicode_escape"}.get(message, "invalid_syntax")


def _schema_issue(value, schema, path="$", *, text_length_multiplier=1):
    """Validate the bounded JSON-schema subset used by this harness.

    No provider-side strict schema is available in DeepSeek JSON object mode.
    Diagnostics contain only known schema paths and categories, never supplied
    values or unknown property names. The explicit response text mode (10) uses
    the shared prose word limit; minimum lengths and structural rules stay strict.
    """
    def issue(category, **details):
        return {"category": category, "path": path[:120], **details}
    if "anyOf" in schema:
        return None if any(_schema_issue(value, branch, path, text_length_multiplier=text_length_multiplier)
                           is None for branch in schema["anyOf"]) else issue("any_of")
    kind = schema.get("type")
    types = {"object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
             "string": lambda v: isinstance(v, str), "boolean": lambda v: type(v) is bool,
             "integer": lambda v: type(v) is int, "null": lambda v: v is None,
             "number": lambda v: type(v) in (int, float) and math.isfinite(v)}
    if kind is not None and (kind not in types or not types[kind](value)):
        actual = next((name for name, check in types.items() if check(value)), "unsupported")
        return issue("type", expected=kind, actual=actual)
    if "enum" in schema and not any(type(value) is type(item) and value == item for item in schema["enum"]):
        return issue("enum")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if not set(schema.get("required", [])).issubset(value):
            return issue("missing_required", fields=[key for key in schema.get("required", []) if key not in value][:5])
        if schema.get("additionalProperties") is False and set(value) - set(properties):
            return issue("additional_properties", count=len(set(value) - set(properties)))
        for key, item in value.items():
            if key in properties:
                failure = _schema_issue(item, properties[key], path + "." + key,
                                        text_length_multiplier=text_length_multiplier)
                if failure:
                    return failure
        return None
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf):
            return issue("array_length", count=len(value))
        for index, item in enumerate(value):
            failure = _schema_issue(item, schema.get("items", {}), path + f"[{index}]",
                                    text_length_multiplier=text_length_multiplier)
            if failure:
                return failure
        return None
    if isinstance(value, str):
        if text_length_multiplier == 10 and is_prose_path(path) and "enum" not in schema:
            within_maximum = check_prose_text(value)
        else:
            within_maximum = len(value) <= schema.get("maxLength", math.inf)
        return None if len(value) >= schema.get("minLength", 0) and within_maximum else issue("string_length", count=len(value))
    if type(value) in (int, float):
        return None if schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf) else issue("numeric_range")
    return None


def _schema_matches(value, schema):
    return _schema_issue(value, schema) is None


def _project_report_fields(value, schema):
    """Ignore unused report metadata; never invent or repair decision values.

    Only closed objects lose undeclared fields. Tool arguments do not use this
    projection. Required fields, types, IDs, enums and list bounds are validated
    on the retained report exactly as before.
    """
    if "anyOf" in schema:
        for branch in schema["anyOf"]:
            projected, count = _project_report_fields(value, branch)
            if _schema_issue(projected, branch, text_length_multiplier=10) is None:
                return projected, count
        return value, 0
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        closed = schema.get("additionalProperties") is False
        result, removed = {}, 0
        for key, item in value.items():
            if key in properties:
                result[key], count = _project_report_fields(item, properties[key])
                removed += count
            elif closed:
                removed += 1
            else:
                result[key] = item
        return result, removed
    if isinstance(value, list):
        result, removed = [], 0
        for item in value:
            projected, count = _project_report_fields(item, schema.get("items", {}))
            result.append(projected)
            removed += count
        return result, removed
    return value, 0


def _check_schema_subset(schema):
    allowed = {"type", "properties", "required", "additionalProperties", "items", "enum", "anyOf",
               "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "description", "title"}
    if not isinstance(schema, dict) or set(schema) - allowed:
        raise ValueError("Unsupported output schema keyword for DeepSeek local validation")
    if "type" in schema and schema["type"] not in ("object", "array", "string", "boolean", "integer", "number", "null"):
        raise ValueError("Unsupported output schema type for DeepSeek local validation")
    if "additionalProperties" in schema and type(schema["additionalProperties"]) is not bool:
        raise ValueError("Unsupported additional-properties schema")
    for nested in [*schema.get("properties", {}).values(), *schema.get("anyOf", [])]:
        _check_schema_subset(nested)
    if "items" in schema:
        _check_schema_subset(schema["items"])


def _deepseek_usage(source):
    """Whitelisted billing fields; completion_tokens already includes reasoning."""
    source = source if isinstance(source, dict) else {}
    result = {key: value for key in ("prompt_tokens", "completion_tokens", "total_tokens",
                                    "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")
              if type(value := source.get(key)) is int and value >= 0}
    for name, field in (("prompt_tokens_details", "cached_tokens"),
                        ("completion_tokens_details", "reasoning_tokens")):
        details = source.get(name)
        if isinstance(details, dict) and type(details.get(field)) is int and details[field] >= 0:
            result[name] = {field: details[field]}
    if "prompt_cache_hit_tokens" in result:
        result["prompt_tokens_details"] = {"cached_tokens": result["prompt_cache_hit_tokens"]}
    return result


def _retry_delay(header, attempt):
    """Honor seconds/date Retry-After up to 30s; jitter and retry count stay bounded."""
    delay = None
    if header:
        try:
            delay = float(header)
        except (ValueError, TypeError):
            try:
                delay = parsedate_to_datetime(header).timestamp() - time.time()
            except (ValueError, TypeError, OverflowError):
                pass
    delay = max(0.0, min(30.0, delay)) if delay is not None and math.isfinite(delay) else min(8.0, 2 ** attempt)
    return min(30.0, delay + random.uniform(0.0, 0.25))


def _tool_envelope_tools(purpose, schema):
    """Recognize only our two-key action contract, never arbitrary structured output."""
    if purpose not in ("explorer", "feature_agent") or not isinstance(schema, dict):
        return None
    properties = schema.get("properties")
    if (schema.get("type") != "object" or not isinstance(properties, dict)
            or set(properties) != {"tool", "arguments"}
            or schema.get("required") not in (["tool", "arguments"], ["arguments", "tool"])
            or schema.get("additionalProperties") is not False):
        return None
    tool, arguments = properties["tool"], properties["arguments"]
    if not isinstance(tool, dict) or not isinstance(arguments, dict):
        return None
    choices = tool.get("enum")
    if (tool.get("type") != "string" or arguments.get("type") != "object"
            or not isinstance(choices, list) or not choices
            or any(not isinstance(item, str) or not item for item in choices)):
        return None
    return set(choices)


def _decode_reasoning_tool_envelope(message, finish_reason, tools):
    """Recover a complete JSON action misplaced by the backend's channel parser.

    No reasoning substring, code fence, free prose or partial output is mined.
    Downstream tool validation still owns tool arguments and authorization.
    """
    if tools is None or finish_reason != "stop" or message.get("tool_calls"):
        return None
    text = message.get("reasoning_content")
    if not isinstance(text, str) or not text.strip():
        return None

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Repeated JSON key")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError("Non-JSON numeric constant")

    try:
        value = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, TypeError, RecursionError):
        return None
    if (not isinstance(value, dict) or set(value) != {"tool", "arguments"}
            or not isinstance(value["tool"], str) or value["tool"] not in tools
            or not isinstance(value["arguments"], dict)):
        return None
    return text.strip()


class BudgetExceeded(RuntimeError):
    pass


class CompletionError(RuntimeError):
    pass


class OutputSchemaError(CompletionError):
    """Structural diagnostic; rejected final text is transient correction context only."""
    def __init__(self, diagnostic, usage, charged_generation_tokens, *, seconds=0, rejected_content=None):
        self.diagnostic = deepcopy(diagnostic)
        self.rejected_content = rejected_content
        self.usage = deepcopy(usage)
        self.charged_generation_tokens = charged_generation_tokens
        self.seconds = seconds
        self.attempts = 1
        self.retry_usage = None
        super().__init__("Provider final JSON failed the requested output schema: "
                         + json.dumps(diagnostic, ensure_ascii=False, separators=(",", ":"))[:420])


class _RetryableHTTP(CompletionError):
    def __init__(self, status, retry_after, charged, seconds):
        super().__init__(f"HTTP {status} from configured inference server")
        self.status, self.retry_after = status, retry_after
        self.charged_generation_tokens, self.seconds = charged, seconds


class _RetryableTransport(CompletionError):
    def __init__(self, kind, charged, seconds):
        super().__init__(f"Provider network interruption ({kind})")
        self.retry_after = None
        self.charged_generation_tokens, self.seconds = charged, seconds


class RequestLimiter:
    """A bounded HTTP-attempt pool shared by all clients in one local run."""

    def __init__(self, limit=8):
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError("HTTP concurrency must be an integer between 1 and 256")
        self.limit = limit
        self._permits = threading.BoundedSemaphore(limit)

    @contextmanager
    def lease(self, timeout):
        started = time.monotonic()
        if not self._permits.acquire(timeout=timeout):
            raise CompletionError("HTTP concurrency queue timed out before sending a request")
        try:
            yield time.monotonic() - started
        finally:
            self._permits.release()


class OutputTruncated(CompletionError):
    """Bounded-output failure with accounting metadata, never partial text.

    ``usage`` describes the truncated attempt. If an empty-final retry preceded
    it, ``retry_usage`` describes that earlier attempt and the charged total and
    seconds include both. Consumers may repair their own output protocol; this
    exception never makes a partial prediction or tool action valid.
    """

    def __init__(self, usage, charged_generation_tokens, *, max_tokens, seconds):
        super().__init__("Inference exhausted its output budget; partial output was not accepted")
        self.usage = deepcopy(usage)
        self.charged_generation_tokens = charged_generation_tokens
        self.max_tokens = max_tokens
        self.seconds = seconds
        self.attempts = 1
        self.retry_usage = None


class _EmptyFinalContent(CompletionError):
    def __init__(self, usage, seconds, *, charged_generation_tokens):
        super().__init__("Inference returned no final content (reasoning may have exhausted the budget)")
        self.usage = usage
        self.seconds = seconds
        self.charged_generation_tokens = charged_generation_tokens


class _NativeToolContentFailure(CompletionError):
    def __init__(self, category, native_message, usage, charged, seconds):
        super().__init__("Native tool response requires one action: " + category)
        self.category, self.native_message = category, deepcopy(native_message)
        self.usage, self.charged_generation_tokens, self.seconds = deepcopy(usage), charged, seconds


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise CompletionError("Inference endpoint redirects are forbidden")


class Client:
    """The generation budget includes reasoning and reservations for in-flight calls.

    A failed/unknown request is charged its reservation, because the server might
    have generated tokens before the connection failed. Explicit HTTP rejection
    before inference refunds it. Actual server token counts are logged separately.
    All endpoint additions must be explicitly supplied as ``allowed_hosts``.
    """

    def __init__(self, base_url: str, artifact_dir, *, model: str = "local",
                 total_generation_budget: int = 250_000,
                 max_total_tokens: int | None = None, timeout: float = 180,
                 temperature: float = 0.15, seed: int | None = 17,
                 allowed_hosts=(), thinking_budget_field="thinking_budget_tokens",
                 enable_thinking: bool = True, cache_namespace: str = "v1",
                 extra_body: dict | None = None, slot_pool: SlotPool | None = None,
                 explorer_slot: int | None = None, max_concurrent_requests: int = 8,
                 request_limiter: RequestLimiter | None = None,
                 provider: str = "local", reasoning_effort: str = "medium", monetary_budget=None,
                 provider_default_output: bool = False):
        if provider not in ("local", *API_PROVIDERS):
            raise ValueError("Unknown inference provider")
        self.provider = provider
        self.provider_default_output = bool(provider_default_output)
        if self.provider_default_output and (provider != "deepseek" or reasoning_effort != "low"):
            raise ValueError("Provider-default output profile requires DeepSeek low; matcher uses no thinking")
        self.reasoning_effort = reasoning_effort
        self.monetary_budget = monetary_budget
        parts = urllib.parse.urlsplit(base_url)
        allowed = {"localhost", "127.0.0.1", "::1", *allowed_hosts}
        if provider == "deepseek":
            if (parts.scheme != "https" or parts.hostname != "api.deepseek.com" or parts.port not in (None, 443)
                    or parts.path.rstrip("/") not in ("", "/v1", "/chat/completions", "/v1/chat/completions")
                    or model != "deepseek-flash" or reasoning_effort not in ("low", "medium")
                    or slot_pool is not None or extra_body or not enable_thinking):
                raise ValueError("DeepSeek requires its fixed HTTPS endpoint, deepseek-flash, enabled low/medium thinking and no local extras/slots")
            allowed = {"api.deepseek.com"}
        if provider == "qwen":
            validate_qwen(base_url, model, reasoning_effort,
                          local_options=slot_pool is not None or bool(extra_body) or not enable_thinking)
            allowed = {urllib.parse.urlsplit(QWEN_BASE_URL).hostname}
        if (parts.scheme not in {"http", "https"} or parts.hostname not in allowed
                or parts.username or parts.password or parts.query or parts.fragment):
            raise ValueError("Use a loopback inference URL or an explicitly allowed cluster host")
        path = parts.path.rstrip("/")
        if path.endswith("/chat/completions"):
            self.url = base_url.rstrip("/")
        else:
            self.url = base_url.rstrip("/") + ("/chat/completions" if path.endswith("/v1") else "/v1/chat/completions")
        self.model = model
        self.timeout = float(timeout)
        self.temperature = float(temperature)
        # Optional run-owned evidence projection; applies to every scoped role.
        self.message_transform = None
        self.seed = seed
        self.thinking_budget_field = thinking_budget_field
        self.enable_thinking = bool(enable_thinking)
        self.extra_body = dict(extra_body or {})
        forbidden = {"messages", "model", "max_tokens", "max_completion_tokens", "n_predict",
                     "n", "best_of", "stream", "response_format", "id_slot"}
        if forbidden.intersection(self.extra_body):
            raise ValueError("extra_body cannot override messages, model, generation budget, schema or slot routing")
        if slot_pool is None and explorer_slot is not None:
            raise ValueError("explorer_slot requires an explicitly enabled slot pool")
        if slot_pool is not None and (type(explorer_slot) is not int or explorer_slot not in slot_pool.explorer_slots):
            raise ValueError("An enabled slot pool requires one of its reserved explorer slots")
        self.slot_pool = slot_pool
        self.explorer_slot = explorer_slot
        if type(max_concurrent_requests) is not int or not 1 <= max_concurrent_requests <= 256:
            raise ValueError("HTTP concurrency must be an integer between 1 and 256")
        if request_limiter is not None and (not isinstance(request_limiter, RequestLimiter)
                                           or request_limiter.limit != max_concurrent_requests):
            raise ValueError("Shared HTTP limiter must match max_concurrent_requests")
        self.request_limiter = request_limiter or RequestLimiter(max_concurrent_requests)
        self.max_concurrent_requests = max_concurrent_requests
        self.budget = int(max_total_tokens if max_total_tokens is not None else total_generation_budget)
        if self.budget <= 0:
            raise ValueError("Generation budget must be positive")
        self.log_path = Path(artifact_dir) / "inference-usage.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._scopes = {}
        self._reserved = 0
        self._charged = 0
        self._calls = self._failures = 0
        self._prompt_tokens = self._completion_tokens = self._cached_tokens = 0
        self._restore_usage()
        self.cache_identity = {"endpoint": self.url, "model": model,
                               "temperature": temperature, "seed": seed,
                               "thinking_budget_field": thinking_budget_field,
                               "enable_thinking": enable_thinking,
                               "extra_body": self.extra_body, "namespace": cache_namespace}
        if provider in API_PROVIDERS:
            self.cache_identity = {"endpoint": self.url, "model": model, "provider": provider,
                "protocol": protocol_version(provider), "reasoning_effort_requested": reasoning_effort,
                "reasoning_effort_effective": effective_effort(provider, reasoning_effort),
                "thinking": "enabled", "namespace": cache_namespace}

        if self.provider_default_output:
            self.cache_identity.update(execution_profile="deepseek-direct-default-output-v1",
                thinking="low_roles_none_matcher", output_limit_source="provider_default")

    def _restore_usage(self):
        """A resumed run retains its budget; interrupted calls stay conservatively charged."""
        if not self.log_path.exists():
            return
        pending = {}
        completed = last_id = 0
        needs_newline = False
        with self.log_path.open(encoding="utf-8") as handle:
            for line in handle:
                needs_newline = not line.endswith("\n")
                try:
                    record = json.loads(line)
                except ValueError:
                    # A killed process may leave a partial final line; the start
                    # record, already durable before HTTP, retains its reservation.
                    continue
                call_id = record.get("call_id")
                if not isinstance(call_id, int):
                    continue
                last_id = max(last_id, call_id)
                if record.get("event") == "started":
                    pending[call_id] = max(0, int(record.get("max_tokens", 0)))
                    continue
                pending.pop(call_id, None)
                completed += 1
                usage = record.get("usage") or {}
                actual = usage.get("completion_tokens", 0)
                actual = actual if isinstance(actual, int) else 0
                self._charged += max(0, int(record.get("charged_generation_tokens", actual)))
                self._completion_tokens += actual
                prompt = usage.get("prompt_tokens", 0)
                self._prompt_tokens += prompt if isinstance(prompt, int) else 0
                details = usage.get("prompt_tokens_details") or {}
                cached = details.get("cached_tokens", usage.get("prompt_cache_hit_tokens", usage.get("cache_read_input_tokens", 0)))
                self._cached_tokens += cached if isinstance(cached, int) else 0
                self._failures += int(record.get("error") is not None)
        if needs_newline:
            # Separate a killed writer's partial record from the next start event.
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write("\n")
        self._charged += sum(pending.values())
        self._failures += len(pending)
        self._calls = max(last_id, completed + len(pending))

    @property
    def counters(self):
        with self._lock:
            return self._snapshot()

    def _snapshot(self):
        return {"calls": self._calls, "failures": self._failures,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "cached_tokens": self._cached_tokens,
                "charged_generation_tokens": self._charged,
                "reserved_generation_tokens": self._reserved,
                "generation_budget": self.budget,
                "remaining_generation_tokens": max(0, self.budget - self._charged - self._reserved)}

    def scope(self, name, artifact_dir, *, explorer_slot=None, total_generation_budget=None):
        """Create/reuse a role account backed by this client's atomic global budget.

        Global inference-usage is authoritative. Role logs are mirrors of those
        same requests, not additional billable requests; they are rebuilt on
        resume so a crash between the two writes cannot lose role attribution.
        """
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", name):
            raise ValueError("Scope name must be 1..96 letters, digits, dots, underscores or hyphens")
        budget = self.budget if total_generation_budget is None else total_generation_budget
        if type(budget) is not int or budget <= 0:
            raise ValueError("Scope generation budget must be a positive integer")
        if explorer_slot is None:
            explorer_slot = self.explorer_slot
        if self.slot_pool is None and explorer_slot is not None:
            raise ValueError("Scoped explorer_slot requires an enabled slot pool")
        if self.slot_pool is not None and (type(explorer_slot) is not int or explorer_slot not in self.slot_pool.explorer_slots):
            raise ValueError("Scoped explorer must have a reserved slot")
        path = (Path(artifact_dir) / "inference-usage.jsonl").resolve()
        if path == self.log_path.resolve():
            raise ValueError("Scope log must differ from the authoritative global log")
        with self._lock:
            if name in self._scopes:
                found = self._scopes[name]
                if (found.log_path, found.explorer_slot, found.budget) != (path, explorer_slot, budget):
                    raise ValueError("Existing scope configuration cannot change within this process")
                return found
            if any(scope.log_path == path for scope in self._scopes.values()):
                raise ValueError("Each scope requires a distinct role log")
            result = ScopedClient(self, name, path, explorer_slot, budget)
            self._scopes[name] = result
            return result

    def _write_record(self, record, scope):
        # Called under the one global accounting lock. A role mirror failure is
        # explicit; its authoritative global record still supports exact resume.
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        if scope is not None:
            mirror = {**record, "call_id": record["scope_call_id"], "global_call_id": record["call_id"]}
            with scope.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(mirror, ensure_ascii=False) + "\n")
                handle.flush()

    def complete(self, messages, purpose, max_tokens=1536, thinking_budget=512,
                 schema=None) -> dict[str, Any]:
        return self._complete_scoped(None, messages, purpose, max_tokens, thinking_budget, schema)

    def request_cache_identity(self, purpose, schema, messages=None):
        if self.provider not in API_PROVIDERS:
            return deepcopy(self.cache_identity)
        from .native_tools import request_identity
        return request_identity(self.cache_identity, purpose, schema, messages)

    def complete_checked(self, messages, purpose, max_tokens=1536, thinking_budget=512, schema=None, *, response_check):
        return self._complete_scoped(None, messages, purpose, max_tokens, thinking_budget, schema, response_check=response_check)

    def _complete_scoped(self, scope, messages, purpose, max_tokens, thinking_budget, schema, *, response_check=None):
        if self.message_transform is not None:
            messages = self.message_transform(messages)
        content_failure = None
        content_retry_kind = None
        native_retry_messages = []
        http_errors = []
        report_repair = (self.provider in API_PROVIDERS and schema is not None
                         and purpose not in ("explorer", "feature_agent", "feature_consolidation")
                         and _tool_envelope_tools("explorer", schema) is None)

        def with_previous_usage(failure):
            failure.attempts = 1 + int(content_failure is not None) + len(http_errors)
            if content_failure is not None:
                failure.retry_usage = deepcopy(content_failure.usage)
                failure.charged_generation_tokens += content_failure.charged_generation_tokens
                failure.seconds += content_failure.seconds
            failure.charged_generation_tokens += sum(e.charged_generation_tokens for e in http_errors)
            failure.seconds += sum(e.seconds for e in http_errors)
            if native_retry_messages:
                failure.native_retry_messages = deepcopy(native_retry_messages)
            return failure

        while True:
            try:
                result = self._complete_once(messages, purpose, max_tokens, thinking_budget, schema, _scope=scope, response_check=response_check)
            except (_RetryableHTTP, _RetryableTransport) as failure:
                http_errors.append(failure)
                if len(http_errors) > 2:
                    error = CompletionError("Provider transient request retry limit exhausted")
                    if native_retry_messages:
                        error.native_retry_messages = deepcopy(native_retry_messages)
                    raise error from None
                # The slot/HTTP permit and attempt reservation have been released.
                time.sleep(_retry_delay(failure.retry_after, len(http_errors)))
                continue
            except (_EmptyFinalContent, OutputSchemaError, _NativeToolContentFailure) as failure:
                repairable_schema = (isinstance(failure, OutputSchemaError)
                    and self.provider in API_PROVIDERS and (_tool_envelope_tools(purpose, schema) is not None or report_repair))
                if isinstance(failure, _NativeToolContentFailure):
                    from .native_tools import rejected_messages
                    addition = rejected_messages(failure.native_message, correction=content_failure is None)
                    native_retry_messages.extend(addition)
                    messages = deepcopy(messages) + addition
                if content_failure is not None or isinstance(failure, OutputSchemaError) and not repairable_schema:
                    raise with_previous_usage(failure)
                # Empty-final and tool-format correction share ONE retry slot.
                # With at most two transient HTTP retries, the full call still
                # fits the existing four-attempt DeepSeek reservation.
                content_failure = failure
                content_retry_kind = ("native_tool_correction" if isinstance(failure, _NativeToolContentFailure)
                                      else "report_schema_correction" if repairable_schema and report_repair
                                      else "tool_schema_correction" if repairable_schema else "empty_final")
                if repairable_schema and report_repair:
                    rejected = ([{"role": "assistant", "content": failure.rejected_content}]
                                if isinstance(failure.rejected_content, str) else [])
                    messages = deepcopy(messages) + rejected + [{"role": "user", "content":
                        "The previous report failed its output contract. Return the same requested report using only "
                        "the schema's fields and valid types/values. Do not alter the evidence or decision criteria. "
                        "Be concise; give complete final JSON. Technical issue: "
                        + json.dumps(failure.diagnostic, ensure_ascii=False)}]
                elif repairable_schema:
                    messages = deepcopy(messages) + [{"role": "user", "content":
                        "Your previous response was rejected before any tool was executed. "
                        "Return exactly ONE JSON object with exactly two keys: "
                        "{\"tool\":\"one allowed tool name\",\"arguments\":{}}. "
                        "Use an allowed tool and its argument object from the existing contract. "
                        "No second object, array of calls, code fence, extra keys or prose. "
                        "Perform only one next action and wait for its result."}]
                continue
            except OutputTruncated as truncated:
                if self.provider_default_output or not report_repair or content_failure is not None:
                    raise with_previous_usage(truncated)
                content_failure = truncated
                content_retry_kind = "report_length_correction"
                messages = deepcopy(messages) + [{"role": "user", "content":
                    "The previous attempt exhausted its output allowance without a complete report. "
                    "Do not repeat the deliberation. Make the requested decision from the existing evidence "
                    "and return complete compact JSON now. "
                    + ("Internal reasoning has a ceiling of 500 words; final prose has a separate ceiling of 300 words. "
                       if self.provider == "deepseek" and not self.provider_default_output else "Use the shortest direct reasoning and return concise, clear JSON. ") +
                    "Preserve uncertainty where justified; do not invent evidence to finish."}]
                continue
            except Exception as failure:
                if native_retry_messages:
                    failure.native_retry_messages = deepcopy(native_retry_messages)
                raise
            if content_failure is not None:
                result.update(seconds=content_failure.seconds + result["seconds"], attempts=2,
                              retry_usage=content_failure.usage, content_retry_kind=content_retry_kind)
            if http_errors:
                transport_errors = [e for e in http_errors if isinstance(e, _RetryableTransport)]
                status_errors = [e for e in http_errors if isinstance(e, _RetryableHTTP)]
                result.update(seconds=result["seconds"] + sum(e.seconds for e in http_errors),
                    http_retry_attempts=len(status_errors),
                    http_retry_charged_generation_tokens=sum(e.charged_generation_tokens for e in status_errors),
                    transport_retry_attempts=len(transport_errors),
                    transport_retry_charged_generation_tokens=sum(e.charged_generation_tokens for e in transport_errors))
            if native_retry_messages:
                result["native_retry_messages"] = deepcopy(native_retry_messages)
            return result

    def _complete_once(self, messages, purpose, max_tokens=1536, thinking_budget=512,
                       schema=None, *, _scope=None, response_check=None) -> dict[str, Any]:
        waiting = time.monotonic()
        # Each attempt leases separately. Budget/HTTP/log failures and the
        # empty-final retry all leave this context before trying again.
        explorer_slot = self.explorer_slot if _scope is None else _scope.explorer_slot
        placement = (self.slot_pool.lease(purpose, explorer_slot, timeout=self.timeout)
                     if self.slot_pool is not None else nullcontext(None))
        with placement as slot:
            slot_wait = time.monotonic() - waiting if slot is not None else 0.0
            # Waiters have not reserved tokens or entered the HTTP ledger yet.
            # Scoped roles and optional concurrent participants use this same
            # pool; it is independent of the llama.cpp-only slot topology.
            with self.request_limiter.lease(self.timeout) as http_wait:
                return self._complete_on_slot(messages, purpose, max_tokens, thinking_budget, schema,
                    slot_id=slot, slot_wait_seconds=slot_wait, http_wait_seconds=http_wait, _scope=_scope, response_check=response_check)

    def _complete_on_slot(self, messages, purpose, max_tokens=1536, thinking_budget=512,
                          schema=None, *, slot_id=None, slot_wait_seconds=0.0, http_wait_seconds=0.0,
                          _scope=None, response_check=None) -> dict[str, Any]:
        maximum = (8192 if purpose == "matcher" else 65536) if self.provider_default_output else int(max_tokens)
        if maximum <= 0:
            raise ValueError("max_tokens must be positive")
        if self.provider == "local" and thinking_budget is not None and (int(thinking_budget) < 0 or int(thinking_budget) >= maximum):
            raise ValueError("thinking_budget must leave room for the final answer")
        if self.provider == "deepseek":
            # Keep the old provider's explicit operator-selected prose policy.
            from .response_text import RESPONSE_LENGTH_INSTRUCTION, BOUNDED_RESPONSE_INSTRUCTION, DIRECT_RESPONSE_INSTRUCTION
            messages = deepcopy(messages)
            for message in messages:
                if message.get("role") == "system" and isinstance(message.get("content"), str):
                    if self.provider_default_output:
                        message["content"] = message["content"].replace(BOUNDED_RESPONSE_INSTRUCTION, "").replace(RESPONSE_LENGTH_INSTRUCTION, "") + "\n" + DIRECT_RESPONSE_INSTRUCTION
                    else:
                        message["content"] = message["content"].replace(RESPONSE_LENGTH_INSTRUCTION, BOUNDED_RESPONSE_INSTRUCTION)
        body = {"model": self.model, "messages": messages, "max_tokens": maximum,
                "temperature": self.temperature, "stream": False, **self.extra_body}
        slot_record = {"http_wait_seconds": round(http_wait_seconds, 4)}
        if slot_id is not None:
            body["id_slot"] = slot_id
            slot_record.update(slot_id=slot_id, slot_wait_seconds=round(slot_wait_seconds, 4))
        if self.seed is not None and self.provider == "local":
            body["seed"] = self.seed
        headers = {"Content-Type": "application/json"}
        native_tools = None
        if self.provider in API_PROVIDERS:
            # Keys never enter client state, cache identity, messages or any ledger.
            key_name = "DASHSCOPE_API_KEY" if self.provider == "qwen" else "DEEPSEEK_API_KEY"
            key = os.environ.get(key_name, "")
            if not key or any(char.isspace() for char in key):
                raise CompletionError(key_name + " is missing or invalid")
            headers["Authorization"] = "Bearer " + key
            del key
            body.pop("temperature", None)  # The provider ignores it in thinking mode.
            if self.provider == "qwen":
                # DashScope max_tokens excludes thinking. Keep the harness ceiling
                # inclusive by dividing it, not by silently adding hidden tokens.
                if maximum <= QWEN_THINKING_TOKENS:
                    raise ValueError("Qwen total output allowance must exceed its 16384-token medium-thinking ceiling")
                body.update(enable_thinking=True, reasoning_effort="medium", preserve_thinking=True,
                            max_tokens=maximum - QWEN_THINKING_TOKENS)
            else:
                body.update(thinking={"type": "enabled"}, reasoning_effort=self.reasoning_effort)
                if self.provider_default_output:
                    body.pop("max_tokens", None)
                    if purpose == "matcher":
                        body["thinking"] = {"type": "disabled"}
                        body.pop("reasoning_effort", None)
                    slot_record.update(output_limit_source="provider_default", thinking_mode=body["thinking"]["type"],
                                       reasoning_effort_effective="none" if purpose == "matcher" else "low")
            from .native_tools import tools_for, wire_messages, NATIVE_TOOL_PROTOCOL_VERSION, QWEN_NATIVE_PROTOCOL_VERSION
            native_tools = tools_for(purpose, schema, self.provider)
            if native_tools is not None:
                body.update(tools=native_tools, messages=wire_messages(messages))
                slot_record["native_tool_protocol"] = NATIVE_TOOL_PROTOCOL_VERSION
                if self.provider == "qwen":
                    body["parallel_tool_calls"] = False
                    slot_record["native_tool_protocol"] = QWEN_NATIVE_PROTOCOL_VERSION
            elif schema is not None:
                _check_schema_subset(schema)
                instruction = ("\n\nReturn one JSON object only, with no Markdown or commentary, matching this JSON schema: "
                               + json.dumps(schema, ensure_ascii=False, separators=(",", ":")))
                prepared = deepcopy(messages)
                if prepared and prepared[0].get("role") == "system":
                    prepared[0]["content"] += instruction
                else:
                    prepared.insert(0, {"role": "system", "content": instruction.strip()})
                body.update(messages=prepared, response_format={"type": "json_object"})
        else:
            template = dict(body.get("chat_template_kwargs") or {})
            template["enable_thinking"] = self.enable_thinking and thinking_budget != 0
            body["chat_template_kwargs"] = template
            if self.thinking_budget_field and thinking_budget is not None:
                body[self.thinking_budget_field] = int(thinking_budget)
            if schema is not None:
                body["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "psych_agent_output", "strict": True, "schema": schema}}
        raw = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        from .live import enabled as live_enabled, LiveCompletion, read_completion, StreamError
        streaming = live_enabled() and self.provider == "deepseek"
        if streaming:
            body.update(stream=True, stream_options={"include_usage": True})
            raw = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if native_tools is not None:
            # The digest includes actual tools, wire reasoning and call IDs. It
            # records request identity without putting private context in logs.
            slot_record["native_request_sha256"] = hashlib.sha256(raw).hexdigest()
        accounts = [self] if _scope is None else [self, _scope]
        monetary_ticket = None
        with self._lock:
            if any(account._charged + account._reserved + maximum > account.budget for account in accounts):
                raise BudgetExceeded(f"Global or role generation budget cannot reserve {maximum} more tokens")
            if self.monetary_budget is not None:
                accounting_messages = body["messages"]
                if native_tools is not None:
                    # Budget-only framing: tools consume input tokens but are
                    # never inserted as an extra system message on the wire.
                    accounting_messages = [*accounting_messages, {"role": "system", "content":
                        json.dumps({"tools": native_tools}, ensure_ascii=False, separators=(",", ":"))}]
                monetary_ticket = self.monetary_budget.reserve(accounting_messages, maximum)
            for account in accounts:
                account._reserved += maximum
                account._calls += 1
            call_id = self._calls
            if _scope is not None:
                slot_record.update(scope=_scope.name, scope_call_id=_scope._calls)
            try:
                self._write_record({"event": "started", "call_id": call_id,
                                    "time": time.time(), "purpose": purpose,
                                    "max_tokens": maximum, **slot_record}, _scope)
            except Exception:
                for account in accounts:
                    account._reserved -= maximum
                    account._failures += 1
                # No HTTP request has been sent. Preserve unique IDs even if a
                # start was partially persisted; settle it at zero when possible.
                try:
                    self._write_record({"event": "completed", "call_id": call_id, "time": time.time(),
                                        "purpose": purpose, "max_tokens": maximum, "usage": {},
                                        "charged_generation_tokens": 0, "seconds": 0,
                                        "error": "Usage ledger write failed before inference", **slot_record}, _scope)
                except OSError:
                    pass
                if monetary_ticket is not None:
                    self.monetary_budget.finish(monetary_ticket, None, rejected=True)
                raise
        started = time.monotonic()
        usage = {}
        error = None
        charged = maximum
        content = None
        finish_reason = None
        http_rejected = False
        content_source = "message.content"
        decoder_record = {}
        native_result = {}
        envelope_tools = _tool_envelope_tools(purpose, schema) if self.provider == "local" else None
        live_call = LiveCompletion(self, _scope, purpose, call_id, body) if live_enabled() else None
        if envelope_tools is not None:
            decoder_record["tool_envelope_decoder_version"] = TOOL_ENVELOPE_DECODER_VERSION
        try:
            request = urllib.request.Request(self.url, data=raw,
                                             headers=headers, method="POST")
            # Ignore HTTP(S)_PROXY environment variables: participant data stays
            # on the explicit local/cluster route, including on misconfigured PCs.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
            with opener.open(request, timeout=self.timeout) as response:
                if streaming and "text/event-stream" in response.headers.get("Content-Type", ""):
                    payload = read_completion(response, live_call.delta)
                else:
                    payload = json.load(response)
                    if live_call:
                        completed_message = ((payload.get("choices") or [{}])[0].get("message") or {})
                        for field in ("content", "reasoning_content"):
                            if isinstance(completed_message.get(field), str):
                                live_call.delta(field, completed_message[field])
            usage = payload.get("usage") or {}
            if self.provider in API_PROVIDERS:
                usage = _deepseek_usage(usage)
            if isinstance(usage.get("completion_tokens"), int):
                charged = max(0, usage["completion_tokens"])
            choices = payload.get("choices") or []
            if not choices:
                raise CompletionError("Inference response contains no choices")
            choice = choices[0]
            finish_reason = choice.get("finish_reason")
            message = choice.get("message", {})
            content = message.get("content")
            if finish_reason == "length":
                raise OutputTruncated(usage, charged, max_tokens=maximum,
                                      seconds=time.monotonic() - started)
            if self.provider in API_PROVIDERS and finish_reason not in (("stop", "tool_calls") if native_tools is not None else ("stop",)):
                raise CompletionError("Provider did not complete a final JSON response")
            if native_tools is not None:
                from .native_tools import project_response, NativeActionError, NativeProtocolError
                try:
                    native_result = project_response(message, allow_redundant_closer=self.provider_default_output)
                    if native_result.get("argument_normalization"):
                        decoder_record["argument_normalization"] = native_result["argument_normalization"]
                except NativeActionError as failure:
                    decoder_record["native_tool_diagnostic"] = failure.category
                    raise _NativeToolContentFailure(failure.category, failure.native_message, usage, charged,
                                                    time.monotonic() - started) from None
                except NativeProtocolError as failure:
                    raise CompletionError(str(failure)) from None
                content = native_result["content"]
                content_source = "message.tool_calls"
            if content is None or isinstance(content, str) and not content.strip():
                normalized = _decode_reasoning_tool_envelope(message, finish_reason, envelope_tools)
                if normalized is not None:
                    content = normalized
                    content_source = "message.reasoning_content.tool_envelope"
                    decoder_record["decoder_event"] = "reasoning_tool_envelope_normalized"
            if not isinstance(content, str) or not content.strip():
                raise _EmptyFinalContent(usage, time.monotonic() - started,
                                         charged_generation_tokens=charged)
            if self.provider in API_PROVIDERS and schema is not None and native_tools is None:
                try:
                    parsed = _strict_json(content)
                    tool_contract = _tool_envelope_tools(purpose, schema)
                    if (isinstance(parsed, dict) and tool_contract is None
                            and _tool_envelope_tools("explorer", schema) is None):
                        parsed, ignored = _project_report_fields(parsed, schema)
                        if ignored:
                            content = json.dumps(parsed, ensure_ascii=False, allow_nan=False)
                            decoder_record["ignored_report_field_count"] = ignored
                    diagnostic = (_schema_issue(parsed, schema, text_length_multiplier=10) if isinstance(parsed, dict)
                                  else {"category": "top_level_not_object", "path": "$"})
                    if diagnostic is None and response_check is not None:
                        # The consuming task supplies its relational contract too:
                        # structurally valid JSON must not bypass missing/duplicate
                        # reference checks until after the bounded repair boundary.
                        diagnostic = response_check(parsed)
                    if diagnostic and tool_contract and isinstance(parsed, dict):
                        supplied = parsed.get("tool")
                        diagnostic["tool"] = supplied if isinstance(supplied, str) and supplied in tool_contract else "unknown_or_absent"
                except json.JSONDecodeError as failure:
                    diagnostic = {"category": "json_syntax", "syntax_kind": _json_syntax_kind(failure.msg),
                                  "path": "$", "line": failure.lineno, "column": failure.colno}
                except ValueError:
                    diagnostic = {"category": "duplicate_key_or_non_json_number", "path": "$"}
                except (TypeError, RecursionError, OverflowError):
                    diagnostic = {"category": "invalid_json_structure", "path": "$"}
                if diagnostic:
                    decoder_record["schema_diagnostic"] = diagnostic
                    raise OutputSchemaError(diagnostic, usage, charged, seconds=time.monotonic() - started,
                                            rejected_content=content)
        except StreamError as exc:
            usage = _deepseek_usage(exc.usage) if self.provider in API_PROVIDERS else exc.usage
            if isinstance(usage.get("completion_tokens"), int):
                charged = max(0, usage["completion_tokens"])
            error = str(exc)
            raise CompletionError(error) from None
        except urllib.error.HTTPError as exc:
            # Do not persist server response bodies: they may echo private prompts.
            charged = 0 if 400 <= exc.code < 500 else maximum
            http_rejected = 400 <= exc.code < 500
            error = f"HTTP {exc.code} from configured inference server"
            if self.provider in API_PROVIDERS and exc.code in (429, 500, 502, 503, 504):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                raise _RetryableHTTP(exc.code, retry_after, charged, time.monotonic() - started) from None
            if self.provider in API_PROVIDERS:
                raise CompletionError(error) from None
            raise CompletionError(error) from exc
        except Exception as exc:
            # Transport retries share the existing TWO-retry allowance with
            # transient HTTP statuses. No model/tool action has been accepted;
            # keep the request unchanged and charge every attempted generation.
            # Do not retry generic local OSError, schema errors or truncation.
            if self.provider in API_PROVIDERS and isinstance(exc, (
                    urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException)):
                error = f"Provider network interruption ({type(exc).__name__})"
                raise _RetryableTransport(type(exc).__name__, charged, time.monotonic() - started) from None
            if self.provider in API_PROVIDERS and not isinstance(exc, CompletionError):
                error = f"Provider transport or response decoding failed ({type(exc).__name__})"
                raise CompletionError(error) from None
            error = str(exc)[:240]
            raise
        finally:
            seconds = time.monotonic() - started
            if live_call:
                live_call.finish(error, usage)
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            details = usage.get("prompt_tokens_details") or {}
            cached_tokens = details.get("cached_tokens", usage.get("prompt_cache_hit_tokens", usage.get("cache_read_input_tokens", 0)))
            try:
                with self._lock:
                    for account in accounts:
                        account._reserved -= maximum
                        account._charged += charged
                        account._prompt_tokens += prompt_tokens if isinstance(prompt_tokens, int) else 0
                        account._completion_tokens += completion_tokens if isinstance(completion_tokens, int) else 0
                        account._cached_tokens += cached_tokens if isinstance(cached_tokens, int) else 0
                        account._failures += int(error is not None)
                    record = {"event": "completed", "call_id": call_id, "time": time.time(), "purpose": purpose,
                              "seconds": round(seconds, 4), "usage": usage,
                              "charged_generation_tokens": charged, "max_tokens": maximum,
                              "thinking_budget": thinking_budget, "finish_reason": finish_reason,
                              "error": error, "content_source": content_source, **decoder_record, **slot_record}
                    if self.provider in API_PROVIDERS:
                        record.update(provider=self.provider, provider_protocol=protocol_version(self.provider),
                            reasoning_effort_requested=self.reasoning_effort,
                            reasoning_effort_effective=("none" if self.provider_default_output and purpose == "matcher" else effective_effort(self.provider, self.reasoning_effort)),
                            thinking_budget=QWEN_THINKING_TOKENS if self.provider == "qwen" else None, charge_basis=("reported_usage" if "completion_tokens" in usage else
                            "http_rejection" if charged == 0 else "unknown_conservative_reservation"))
                    self._write_record(record, _scope)
            finally:
                if monetary_ticket is not None:
                    self.monetary_budget.finish(monetary_ticket,
                        usage if "completion_tokens" in usage else None, rejected=http_rejected)
        return {"content": content, "usage": usage, "seconds": seconds,
                "finish_reason": finish_reason, "content_source": content_source, **decoder_record, **native_result}


class ScopedClient:
    """One role's accounting and slot facade; requests share the parent transport."""

    def __init__(self, parent, name, log_path, explorer_slot, budget):
        self.parent, self.name = parent, name
        self.log_path, self.explorer_slot, self.budget = log_path, explorer_slot, budget
        self._reserved = self._charged = self._calls = self._failures = 0
        self._prompt_tokens = self._completion_tokens = self._cached_tokens = 0
        self._restore_mirror()
        Client._restore_usage(self)

    @property
    def provider(self):
        return self.parent.provider

    @property
    def provider_default_output(self):
        return self.parent.provider_default_output

    @property
    def cache_identity(self):
        # Placement, role name and billing scope do not alter inference semantics.
        return self.parent.cache_identity

    @property
    def slot_pool(self):
        return self.parent.slot_pool

    @property
    def counters(self):
        with self.parent._lock:
            result = Client._snapshot(self)
            global_remaining = self.parent._snapshot()["remaining_generation_tokens"]
            result["role_remaining_generation_tokens"] = result["remaining_generation_tokens"]
            result["global_remaining_generation_tokens"] = global_remaining
            result["remaining_generation_tokens"] = min(result["remaining_generation_tokens"], global_remaining)
            return result

    def complete(self, messages, purpose, max_tokens=1536, thinking_budget=512, schema=None):
        return self.parent._complete_scoped(self, messages, purpose, max_tokens, thinking_budget, schema)

    def complete_checked(self, messages, purpose, max_tokens=1536, thinking_budget=512, schema=None, *, response_check):
        return self.parent._complete_scoped(self, messages, purpose, max_tokens, thinking_budget, schema, response_check=response_check)

    def request_cache_identity(self, purpose, schema, messages=None):
        return self.parent.request_cache_identity(purpose, schema, messages)

    def _restore_mirror(self):
        """Rebuild a derived role log from durable, attributed global records."""
        if self.log_path.exists():
            with self.log_path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("scope") != self.name or "global_call_id" not in row:
                        raise ValueError("Cannot adopt an unrelated or independent legacy log as a scoped role")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.log_path.parent,
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            if self.parent.log_path.exists():
                with self.parent.log_path.open(encoding="utf-8") as source:
                    for line in source:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if row.get("scope") == self.name:
                            if type(row.get("scope_call_id")) is not int:
                                raise ValueError("Global ledger lacks a valid scoped call ID")
                            mirror = {**row, "call_id": row["scope_call_id"], "global_call_id": row["call_id"]}
                            handle.write(json.dumps(mirror, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            temporary.replace(self.log_path)
        finally:
            temporary.unlink(missing_ok=True)
