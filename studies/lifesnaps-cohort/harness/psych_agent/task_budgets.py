"""Independent bounded tasks, with one authoritative ledger for actual costs."""
from __future__ import annotations

import json
from pathlib import Path

from .generation_policy import (admission_limit, council_limit, pi_limit, retry_attempts,
                                provider_name, DEEPSEEK_OUTPUTS, QWEN_OUTPUTS, DEEPSEEK_DEFAULT_OUTPUTS, provider_defaults)
from .providers import API_PROVIDERS

VERSION = "independent-task-budgets-v1"
ADMISSION_LIMIT = 4096
COUNCIL_LIMIT = 5632


def ledger_totals(paths, purposes=None):
    """Deduplicate starts/completions and mirrored global request IDs."""
    records = {}
    for path in dict.fromkeys(Path(p) for p in paths):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            call_id = item.get("global_call_id", item.get("call_id"))
            if type(call_id) is not int or (purposes is not None and item.get("purpose") not in purposes):
                continue
            # Scope mirrors use global_call_id; the sole global ledger itself
            # uses call_id. All supplied paths must belong to this same run.
            key = call_id
            amount = item.get("max_tokens", 0) if item.get("event") == "started" else item.get("charged_generation_tokens", (item.get("usage") or {}).get("completion_tokens", 0))
            previous = records.get(key)
            if previous and previous["event"] != "started" and item.get("event") == "started":
                continue
            records[key] = {"purpose": item.get("purpose", "unknown"), "event": item.get("event"),
                "tokens": max(0, int(amount or 0))}
    by_purpose, calls_by_purpose = {}, {}
    for item in records.values():
        by_purpose[item["purpose"]] = by_purpose.get(item["purpose"], 0) + item["tokens"]
        calls_by_purpose[item["purpose"]] = calls_by_purpose.get(item["purpose"], 0) + 1
    return {"tokens": sum(by_purpose.values()), "calls": len(records), "by_purpose": by_purpose,
            "calls_by_purpose": calls_by_purpose}


def budget_protocol(role_limit=12000, feature_limit=10000, *, provider="local"):
    policy = provider
    use_defaults = provider_defaults(policy)
    provider = provider_name(provider)
    protocol = {"version": VERSION, "explorer_per_role_round": role_limit,
        "feature_per_task": feature_limit, "feature_decisions_per_task": 6,
        "admission_per_task": ADMISSION_LIMIT, "council_per_round": COUNCIL_LIMIT,
        "validation_per_task": "2 * case_count * hypothesis_count * matcher_output_tokens; exact cached cells spend zero",
        "main_truncation_corrections_per_aim": 1,
        "accounting": "Global ledger counts every actual request once; scoped ledgers are mirrors. Delegated costs never debit explorer quotas.",
        "global_limit": "derived_emergency_fuse; no shared 48K round or 200K exploration pool"}
    if provider_name(provider) in API_PROVIDERS:
        protocol.update(version=f"independent-task-budgets-{provider}-v1", provider=provider,
            output_limits_including_thinking=dict(DEEPSEEK_DEFAULT_OUTPUTS if use_defaults else QWEN_OUTPUTS if provider == "qwen" else DEEPSEEK_OUTPUTS), request_attempt_reservation=retry_attempts(provider),
            admission_per_task=admission_limit(policy), council_per_round=council_limit(policy),
            pi_per_task=pi_limit(policy), validation_per_task="4 * case_count * hypothesis_count * matcher_output_tokens; exact cached cells spend zero")
    if use_defaults:
        protocol.update(version="independent-task-budgets-deepseek-default-output-v1",
            output_limit_source="provider defaults reserved for accounting; max_tokens omitted",
            matcher_thinking="disabled", role_thinking="low")
    return protocol


def emergency_fuse(*, rounds, calls_per_aim, role_limit, feature_limit, validation_count,
                   matcher_output, exploratory_pool_evals=2, holdout_count=0, already_charged=0,
                   provider="local", provider_default_output=False, stacking_count=0,
                   independent_matching=False, reflection_count=0):
    """Cover every authorized task, even if all scopes spend their full quota.

    Deliberately uses max calls (rather than calls minus submission slots) for
    feature requests, and four review versions per aim plus one council appeal.
    Each distinct validation table is capped independently. Restarts reuse the
    same scopes; this is capacity, never a claim of tokens actually generated.
    """
    if provider_default_output:
        from types import SimpleNamespace
        provider = SimpleNamespace(provider=provider, provider_default_output=True)
    attempts = retry_attempts(provider)
    # Accepted model grows by at most one per round. This bound also covers all
    # per-role proposals plus the council candidate in a shared validation pool.
    portrait_bound = rounds + 4 * calls_per_aim + 1 if independent_matching else 1
    table = attempts * validation_count * matcher_output * portrait_bound
    per_round = (4 * role_limit + 4 * calls_per_aim * feature_limit
                 + 17 * admission_limit(provider) + council_limit(provider)
                 + (3 + 4 * exploratory_pool_evals) * table)
    if reflection_count:
        # Worst case: one stage check per round, each with frozen train/reflection
        # tables and one PI call. Cached atomic matches incur no new model cost.
        # A replacement can additionally compare one training-selected candidate
        # with its incumbents on reflection; retained cells normally hit cache.
        per_round += pi_limit(provider) + attempts * (validation_count + 2 * reflection_count) * matcher_output * portrait_bound
    return int(already_charged + pi_limit(provider) + rounds * per_round
               + attempts * (holdout_count + stacking_count) * matcher_output * portrait_bound)
