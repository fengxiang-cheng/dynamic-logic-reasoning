from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

import httpx


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
SCHEMA_VERSION = "cgir-call-v1"
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")


def _number(value: Any) -> int | float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value if math.isfinite(value) and value >= 0 else None
    return None


def normalize_usage(raw: Any) -> dict[str, Any]:
    usage = raw if isinstance(raw, dict) else {}
    details = usage.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if reasoning is None:
        reasoning = usage.get("native_tokens_reasoning")
    result = {key: _number(usage.get(key)) for key in TOKEN_FIELDS[:-1]}
    result["reasoning_tokens"] = _number(reasoning)
    result["cost"] = _number(usage.get("cost"))
    result["available"] = bool(usage)
    return result


def sum_usage(attempts: list[dict[str, Any]], *, no_request: bool = False) -> dict[str, Any]:
    fields = (*TOKEN_FIELDS, "cost")
    result: dict[str, Any] = {}
    observed: dict[str, int | float] = {}
    for field in fields:
        values = [item.get("usage", {}).get(field) for item in attempts]
        known = [value for value in values if _number(value) is not None]
        observed[field] = sum(known)
        result[field] = sum(known) if values and len(known) == len(values) else None
        if not values and no_request:
            result[field] = 0
    result.update({
        "observed": observed,
        "complete": all(result[field] is not None for field in TOKEN_FIELDS[:3]),
        "attempts_with_usage": sum(bool(a.get("usage", {}).get("available")) for a in attempts),
        "attempts_missing_usage": sum(not bool(a.get("usage", {}).get("available")) for a in attempts),
        "no_request": no_request,
    })
    return result


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class CGIROpenRouterClient:

    def __init__(self, config: dict[str, Any] | None = None,
                 checkpoint_path: str | Path | None = None, *,
                 transport: httpx.AsyncBaseTransport | None = None,
                 api_key: str | None = None) -> None:
        self.config = copy.deepcopy(config or {})
        self.invocation_id = str(self.config.get("invocation_id") or uuid.uuid4().hex)
        self._key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        self._path = Path(checkpoint_path) if checkpoint_path else None
        self._retries = max(0, int(self.config.get("max_retries", 2)))
        self._retry_truncated = bool(self.config.get("retry_truncated_responses", True))
        self._base = max(0.0, float(self.config.get("retry_base_seconds", 1.0)))
        self._backoff_cap = max(0.0, float(self.config.get("retry_max_seconds", 30.0)))
        self._timeout = float(self.config.get("request_timeout_seconds", 300))
        self._semaphore = asyncio.Semaphore(max(1, int(self.config.get("concurrency", 4))))
        self._write_lock = asyncio.Lock()
        self._call_locks: dict[str, asyncio.Lock] = {}
        self._cache: dict[str, dict[str, Any]] = {}
        self._orphans: dict[str, list[dict[str, Any]]] = {}
        self.checkpoint_warnings: list[str] = []
        self._load_checkpoint()
        headers = {"Content-Type": "application/json", "X-Title": "CGIR Dynamic Evaluation"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        self._http = httpx.AsyncClient(timeout=self._timeout, headers=headers, transport=transport)

    async def __aenter__(self) -> CGIROpenRouterClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def close(self) -> None:
        await self._http.aclose()

    def _scrub(self, value: Any) -> Any:
        if isinstance(value, str):
            if self._key:
                value = value.replace(self._key, "[REDACTED]")
            return re.sub(r"(?i)Bearer\s+[^\s\"']+", "Bearer [REDACTED]", value)
        if isinstance(value, list):
            return [self._scrub(item) for item in value]
        if isinstance(value, dict):
            return {key: ("[REDACTED]" if key.lower() in {"authorization", "api_key", "apikey"}
                          else self._scrub(item)) for key, item in value.items()}
        return value

    def _load_checkpoint(self) -> None:
        if not self._path or not self._path.exists():
            return
        pending: dict[str, list[dict[str, Any]]] = {}
        started_attempts: dict[str, dict[str, Any]] = {}
        finished_attempts: set[str] = set()
        completed: set[str] = set()
        for index, line in enumerate(self._path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, TypeError):
                self.checkpoint_warnings.append(f"Unreadable checkpoint line {index}; retained on disk")
                continue
            if not isinstance(row, dict) or row.get("schema_version") != SCHEMA_VERSION:
                continue
            if row.get("record_type") == "attempt_started":
                started_attempts[row["attempt_id"]] = row
            if row.get("record_type") == "attempt":
                pending.setdefault(row.get("call_id", ""), []).append(row)
                if row.get("attempt_id"):
                    finished_attempts.add(row["attempt_id"])
            if row.get("record_type") == "call":
                if row.get("ok") is True:
                    completed.add(row.get("call_id", ""))
                    completed.update(row.get("recovered_call_ids", []))
                if (row.get("ok") is True and row.get("finish_reason") == "stop"
                        and isinstance(row.get("provenance"), dict)
                        and row.get("call_key") == _digest(row["provenance"])):
                    self._cache[row["call_key"]] = row
        for attempt_id, row in started_attempts.items():
            if attempt_id not in finished_attempts and row.get("call_id") not in completed:
                row.update({"record_type": "attempt", "ok": False, "retryable": True,
                            "request_seconds": None, "usage": normalize_usage(None),
                            "error": {"code": "INTERRUPTED_REQUEST_USAGE_UNKNOWN"}})
                pending.setdefault(row["call_id"], []).append(row)
        for call_id, attempts in pending.items():
            if call_id not in completed:
                for attempt in attempts:
                    self._orphans.setdefault(attempt["call_key"], []).append(attempt)

    async def _append(self, row: dict[str, Any]) -> None:
        if not self._path:
            return
        safe = self._scrub(row)
        async with self._write_lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(safe, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def _request(self, model: dict[str, Any], step: str, messages: list[dict[str, Any]],
                 max_tokens: int, temperature: float, reasoning_effort: str | None
                 ) -> tuple[dict[str, Any], dict[str, Any]]:
        model_id = model.get("model") or model.get("model_id")
        if not isinstance(model_id, str) or not model_id or max_tokens <= 0:
            raise ValueError("A model ID and positive max_tokens are required")
        payload: dict[str, Any] = {
            "model": model_id, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "response_format": {"type": "json_object"},
        }
        if model.get("reasoning_enabled") is False:
            payload.update({"reasoning": {"enabled": False}, "include_reasoning": False})
        elif reasoning_effort is not None:
            payload.update({"reasoning": {"effort": reasoning_effort}, "include_reasoning": True})
        if model.get("provider"):
            payload["provider"] = {"only": [model["provider"]], "allow_fallbacks": False}
        seed = model.get("seed", self.config.get("seed"))
        if seed is not None and model.get("send_seed", True):
            payload["seed"] = seed
        for key in ("top_p", "top_k", "frequency_penalty", "presence_penalty"):
            if key in model:
                payload[key] = model[key]
        provenance = {
            "schema_version": SCHEMA_VERSION, "request": payload, "step": step,
            "run_version": self.config.get("run_version", "cgir-v1"),
            "run_id": self.config.get("run_id"), "prompt_version": self.config.get("prompt_version"),
            "dataset_digest": self.config.get("dataset_digest"), "seed": seed,
            "model_revision": model.get("revision"),
            "retry_policy": {"max_retries": self._retries, "base_seconds": self._base,
                             "cap_seconds": self._backoff_cap, "timeout_seconds": self._timeout,
                             "retry_truncated_responses": self._retry_truncated},
        }
        return payload, provenance

    async def call(self, model: dict[str, Any], step: str, messages: list[dict[str, Any]],
                   max_tokens: int, temperature: float = 0,
                   reasoning_effort: str | None = "medium") -> dict[str, Any]:
        started = time.perf_counter()
        try:
            payload, provenance = self._request(model, step, messages, max_tokens,
                                                temperature, reasoning_effort)
            call_key = _digest(provenance)
        except (ValueError, TypeError, KeyError):
            return {"ok": False, "cached": False, "content": "", "attempts": [],
                    "invocation_id": self.invocation_id,
                    "usage": sum_usage([], no_request=True), "timing": self._zero_timing(),
                    "error": {"code": "INVALID_CONFIG", "message": "Invalid call configuration"}}
        lock = self._call_locks.setdefault(call_key, asyncio.Lock())
        async with lock:
            if call_key in self._cache:
                original = self._cache[call_key]
                record = copy.deepcopy(original)
                record.update({
                    "record_type": "cache_hit", "call_id": uuid.uuid4().hex,
                    "invocation_id": self.invocation_id,
                    "source_call_id": original["call_id"], "cached": True,
                    "original_usage": original["usage"], "original_timing": original["timing"],
                    "original_attempt_count": original.get("attempt_count", 0),
                    "attempts": [], "attempt_count": 0, "usage": sum_usage([], no_request=True),
                    "current_invocation_usage": sum_usage([], no_request=True),
                    "current_invocation_timing": self._zero_timing(),
                    "timing": {**self._zero_timing(),
                               "logical_elapsed_seconds": time.perf_counter() - started},
                })
                await self._append(record)
                return self._scrub(record)
            return await self._execute(model, step, payload, provenance, call_key, started)

    @staticmethod
    def _zero_timing() -> dict[str, float]:
        return {"request_seconds": 0.0, "queue_seconds": 0.0,
                "backoff_seconds": 0.0, "logical_elapsed_seconds": 0.0}

    async def _execute(self, model: dict[str, Any], step: str, payload: dict[str, Any],
                       provenance: dict[str, Any], call_key: str,
                       started: float) -> dict[str, Any]:
        call_id = uuid.uuid4().hex
        recovered = self._orphans.pop(call_key, [])
        attempts = copy.deepcopy(recovered)
        timing = self._zero_timing()
        current_timing = self._zero_timing()
        current_attempts: list[dict[str, Any]] = []
        for attempt in recovered:
            timing["request_seconds"] += attempt.get("request_seconds", 0) or 0
            timing["queue_seconds"] += attempt.get("queue_seconds", 0)
        record: dict[str, Any] = {
            "record_type": "call", "schema_version": SCHEMA_VERSION, "call_key": call_key,
            "call_id": call_id, "provenance": provenance, "step": step,
            "invocation_id": self.invocation_id,
            "model_name": model.get("name", model.get("model_name", payload["model"])),
            "model_id": payload["model"], "requested_provider": model.get("provider"),
            "actual_provider": None, "started_at_epoch": time.time(), "cached": False,
            "ok": False, "content": "", "reasoning": "", "finish_reason": None,
            "attempts": attempts, "recovered_call_ids": sorted({a["call_id"] for a in recovered}),
            "error": None,
        }
        if not self._key:
            record["error"] = {"code": "MISSING_API_KEY", "message": "OPENROUTER_API_KEY is not set"}
        else:
            for index in range(self._retries + 1):
                attempt = await self._attempt(payload, call_key, call_id, index + 1)
                attempts.append(attempt)
                current_attempts.append(attempt)
                current_timing["request_seconds"] += attempt["request_seconds"]
                current_timing["queue_seconds"] += attempt["queue_seconds"]
                timing["request_seconds"] += attempt["request_seconds"]
                timing["queue_seconds"] += attempt["queue_seconds"]
                await self._append(attempt)
                record["actual_provider"] = attempt.get("actual_provider")
                record["error"] = attempt.get("error")
                record["finish_reason"] = attempt.get("finish_reason")
                if attempt["ok"]:
                    raw = attempt["raw_response"]
                    message = raw["choices"][0]["message"]
                    record.update({"ok": True, "content": message.get("content", ""),
                                   "reasoning": message.get("reasoning") or "",
                                   "reasoning_details": message.get("reasoning_details"),
                                   "response_id": raw.get("id"), "created": raw.get("created")})
                    break
                if not attempt["retryable"] or index == self._retries:
                    break
                delay = min(self._backoff_cap, self._base * 2 ** index)
                delay = max(delay, min(self._backoff_cap, attempt.get("retry_after_seconds") or 0))
                backoff_start = time.perf_counter()
                await asyncio.sleep(delay)
                slept = time.perf_counter() - backoff_start
                timing["backoff_seconds"] += slept
                current_timing["backoff_seconds"] += slept
                await self._append({"record_type": "backoff", "schema_version": SCHEMA_VERSION,
                                    "invocation_id": self.invocation_id,
                                    "call_key": call_key, "call_id": call_id,
                                    "after_attempt": index + 1, "seconds": slept})
        timing["logical_elapsed_seconds"] = time.perf_counter() - started
        current_timing["logical_elapsed_seconds"] = timing["logical_elapsed_seconds"]
        if recovered:
            timing["current_invocation_elapsed_seconds"] = timing["logical_elapsed_seconds"]
            timing["logical_elapsed_seconds"] = None
            timing["backoff_seconds"] = None
            if any(attempt.get("request_seconds") is None for attempt in recovered):
                timing["request_seconds"] = None
        record.update({"attempt_count": len(attempts), "usage": sum_usage(attempts, no_request=not attempts),
                       "current_invocation_usage": sum_usage(current_attempts, no_request=not current_attempts),
                       "current_invocation_timing": current_timing,
                       "timing": timing, "recovered_attempt_count": len(recovered)})
        safe = self._scrub(record)
        await self._append(safe)
        if safe["ok"]:
            self._cache[call_key] = copy.deepcopy(safe)
        return safe

    async def _attempt(self, payload: dict[str, Any], call_key: str, call_id: str,
                       index: int) -> dict[str, Any]:
        queued_at = time.perf_counter()
        attempt: dict[str, Any] = {
            "record_type": "attempt", "schema_version": SCHEMA_VERSION,
            "call_key": call_key, "call_id": call_id, "attempt_index": index,
            "attempt_id": uuid.uuid4().hex,
            "invocation_id": self.invocation_id,
            "started_at_epoch": time.time(), "ok": False, "retryable": False,
            "raw_response": None, "response_text": None, "usage": normalize_usage(None),
            "http_status": None, "actual_provider": None, "error": None,
            "finish_reason": None, "request_seconds": 0.0, "queue_seconds": 0.0,
        }
        async with self._semaphore:
            attempt["queue_seconds"] = time.perf_counter() - queued_at
            await self._append({**attempt, "record_type": "attempt_started"})
            requested_at = time.perf_counter()
            try:
                response = await self._http.post(OPENROUTER_URL, json=payload)
                attempt["http_status"] = response.status_code
            except httpx.HTTPError as exc:
                attempt.update({"retryable": True,
                                "error": {"code": "TRANSPORT_ERROR", "type": type(exc).__name__}})
                return attempt
            finally:
                attempt["request_seconds"] = time.perf_counter() - requested_at
        try:
            raw = response.json()
        except (ValueError, UnicodeError):
            raw = None
        attempt["raw_response"] = self._scrub(raw)
        if raw is None:
            attempt["response_text"] = self._scrub(response.text)
        if isinstance(raw, dict):
            attempt["usage"] = normalize_usage(raw.get("usage"))
            attempt["actual_provider"] = raw.get("provider")
        try:
            attempt["retry_after_seconds"] = max(0.0, float(response.headers.get("Retry-After", "0")))
        except ValueError:
            attempt["retry_after_seconds"] = None
        if response.status_code >= 400 or (isinstance(raw, dict) and raw.get("error")):
            attempt["error"] = {"code": "HTTP_ERROR" if response.status_code >= 400 else "API_ERROR",
                                "status": response.status_code}
            attempt["retryable"] = response.status_code in {408, 409, 429} or response.status_code >= 500
            return attempt
        try:
            if not isinstance(raw, dict):
                raise ValueError
            choice = raw["choices"][0]
            message = choice["message"]
            if not isinstance(message, dict):
                raise ValueError
            attempt["finish_reason"] = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, ValueError):
            attempt.update({"retryable": True, "error": {"code": "MALFORMED_RESPONSE"}})
            return attempt
        requested = (payload.get("provider", {}).get("only") or [None])[0]
        actual = attempt["actual_provider"]
        if requested and actual and str(requested).casefold() != str(actual).casefold():
            attempt["error"] = {"code": "PROVIDER_MISMATCH"}
            return attempt
        if attempt["finish_reason"] != "stop":
            attempt.update({"error": {"code": "TRUNCATED" if attempt["finish_reason"] == "length"
                                      else "UNEXPECTED_FINISH_REASON"},
                            "retryable": attempt["finish_reason"] == "length" and self._retry_truncated})
            return attempt
        if not isinstance(message.get("content"), str):
            attempt.update({"retryable": True, "error": {"code": "MALFORMED_RESPONSE"}})
            return attempt
        attempt["ok"] = True
        return attempt


OpenRouterClient = CGIROpenRouterClient
