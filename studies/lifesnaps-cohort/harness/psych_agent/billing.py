"""A shared CNY spending fuse; provider invoices remain authoritative.

Only token counts, prices and accounting IDs are persisted. Interrupted requests
retain their conservative reservation instead of being counted as free.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
import uuid


class SpendingLimitExceeded(RuntimeError):
    pass


def peak_time(timestamp):
    stamp = datetime.fromtimestamp(timestamp, timezone.utc)
    return stamp.weekday() < 5 and (1 <= stamp.hour < 4 or 6 <= stamp.hour < 10)


def usage_cost_cny(usage, timestamp, provider="deepseek"):
    """2026-09-19 DeepSeek Flash CNY prices; completion includes reasoning."""
    prompt = max(0, int(usage.get("prompt_tokens", 0) or 0))
    details = usage.get("prompt_tokens_details") or {}
    cached = max(0, min(prompt, int(usage.get("prompt_cache_hit_tokens", details.get("cached_tokens", 0)) or 0)))
    completion = max(0, int(usage.get("completion_tokens", 0) or 0))
    if provider == "qwen":
        # Beijing qwen3.8-flash, 2026-09-19; implicit cache only. Thinking is
        # already included in completion_tokens, so never add it a second time.
        return (.8 * (prompt - cached) + .1 * cached + 2.7 * completion) / 1_000_000
    if provider != "deepseek":
        raise ValueError("Unknown billing provider")
    factor = 2 if peak_time(timestamp) else 1
    return factor * ((prompt - cached) + .02 * cached + 4 * completion) / 1_000_000


class MonetaryBudget:
    """One writer process, shared by all its Client parents and role scopes."""

    def __init__(self, path, limit_cny=450, *, provider="deepseek"):
        if not 0 < float(limit_cny) <= 490:
            raise ValueError("The authorized experiment spending limit must be within 0–490 CNY")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.limit_cny = float(limit_cny)
        if provider not in ("deepseek", "qwen"):
            raise ValueError("Unknown billing provider")
        self.provider = provider
        self.lock = threading.RLock()
        self.records = self._read(self.path)
        if any(r.get("provider", "deepseek") != provider for r in self.records.values()):
            raise ValueError("Different provider in spending ledger; use a fresh experiment directory")

    @staticmethod
    def _read(path):
        records = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                    records[value["id"]] = value
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError("Spending ledger is damaged; refusing to reset its charges") from exc
        return records

    def _write(self, value):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
        self.records[value["id"]] = value

    def reserve(self, messages, maximum):
        # UTF-8 byte length plus chat framing deliberately overestimates typical
        # tokenizer input; reserve peak pricing even if this request starts idle.
        input_bound = len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) + 1024 + 96 * len(messages)
        amount = (2 * input_bound + 8 * int(maximum)) / 1_000_000
        if self.provider == "qwen":
            amount = (.8 * input_bound + 2.7 * int(maximum)) / 1_000_000
        with self.lock:
            charged = sum(row["accounted_cny"] for row in self.records.values())
            if charged + amount > self.limit_cny:
                raise SpendingLimitExceeded("The experiment CNY limit cannot cover another request; checkpoint is retained")
            ticket = {"id": uuid.uuid4().hex, "time": time.time(), "status": "reserved", "provider": self.provider,
                      "accounted_cny": amount, "reserved_cny": amount,
                      "input_token_bound": input_bound, "max_output_tokens": int(maximum)}
            self._write(ticket)
            return dict(ticket)

    def finish(self, ticket, usage=None, rejected=False):
        with self.lock:
            old = self.records[ticket["id"]]
            if old["status"] != "reserved":
                return dict(old)
            reported = isinstance(usage, dict) and "prompt_tokens" in usage and "completion_tokens" in usage
            if rejected:
                amount, basis = 0.0, "http_rejected_without_generation"
            elif reported:
                amount, basis = usage_cost_cny(usage, old["time"], self.provider), "reported_tokens_estimated_price"
            else:
                amount, basis = old["reserved_cny"], "unknown_conservative_reservation"
            value = {**old, "status": "finished", "finished_at": time.time(),
                     "accounted_cny": amount, "basis": basis}
            if reported and not rejected:
                details = usage.get("prompt_tokens_details") or {}
                generation = usage.get("completion_tokens_details") or {}
                value["usage"] = {"prompt_tokens": int(usage["prompt_tokens"]),
                    "cached_tokens": int(usage.get("prompt_cache_hit_tokens", details.get("cached_tokens", 0)) or 0),
                    "completion_tokens": int(usage["completion_tokens"]),
                    "reasoning_tokens": int(generation.get("reasoning_tokens", 0) or 0)}
            self._write(value)
            return dict(value)

    def snapshot(self):
        with self.lock:
            records = list(self.records.values())
            actual = [r for r in records if r.get("basis") == "reported_tokens_estimated_price"]
            known = sum(r["accounted_cny"] for r in actual)
            accounted = sum(r["accounted_cny"] for r in records)
            return {"limit_cny": self.limit_cny, "reported_usage_estimate_cny": round(known, 4),
                    "pending_or_unknown_reservation_cny": round(accounted - known, 4),
                    "remaining_cny": round(max(0, self.limit_cny - accounted), 4),
                    "request_count": len(records),
                    "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in actual),
                    "cached_tokens": sum(r["usage"]["cached_tokens"] for r in actual),
                    "completion_tokens": sum(r["usage"]["completion_tokens"] for r in actual),
                    "reasoning_tokens": sum(r["usage"]["reasoning_tokens"] for r in actual),
                    "price_note": ("Qwen3.8-Flash Beijing CNY list prices; free quota excluded; invoice is authoritative."
                                   if self.provider == "qwen" else
                                   "DeepSeek Flash CNY list prices; provider balance/invoice is authoritative.")}
