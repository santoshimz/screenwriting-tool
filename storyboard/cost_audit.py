"""Append-only, per-project audit ledger for paid model/API calls."""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from storyboard.prepro_store import assets_dir

SCHEMA_VERSION = "storyboard-cost-audit-v1"
PRICING_SNAPSHOT_DATE = "2026-09-22"
PRICING_SOURCE = "https://developers.openai.com/api/docs/pricing"
SAFE_RUN_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")

# USD per one million tokens. Prices are copied into every event so historical
# reports remain reproducible even after this catalog changes.
TOKEN_PRICES: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {
        "input": 0.15,
        "cached_input": 0.075,
        "output": 0.60,
    },
    "gpt-image-1": {
        "text_input": 5.00,
        "image_input": 10.00,
        "cached_image_input": 2.50,
        "image_output": 40.00,
    },
    "gemini-2.5-flash": {
        "input": 0.30,
        "cached_input": 0.075,
        "output": 2.50,
    },
    "gemini-3.5-flash-lite": {
        "input": 0.30,
        "cached_input": 0.03,
        "output": 2.50,
    },
    "gemini-2.5-flash-image": {
        "text_input": 0.30,
        "image_input": 0.30,
        "cached_image_input": 0.075,
        "image_output": 30.00,
    },
    "gemini-nano-banana-3": {
        "text_input": 1.50,
        "image_input": 1.50,
        "cached_image_input": 0.375,
        "image_output": 30.00,
    },
}

# Used only when an image response omits token usage. Such rows are clearly
# marked estimated and never included in the exact subtotal.
IMAGE_OUTPUT_ESTIMATES: dict[str, dict[str, dict[str, float]]] = {
    "gpt-image-1": {
        "low": {"1024x1024": 0.011, "1024x1536": 0.016, "1536x1024": 0.016},
        "medium": {"1024x1024": 0.042, "1024x1536": 0.063, "1536x1024": 0.063},
        "high": {"1024x1024": 0.167, "1024x1536": 0.25, "1536x1024": 0.25},
    }
}

# Seedance 2.5 on BytePlus ModelArk bills completion tokens (successful tasks only).
SEEDANCE_USD_PER_MILLION_TOKENS = 10.70
SEEDANCE_PRICING_SOURCE = "https://docs.byteplus.com/en/docs/ModelArk/2607688"
# ElevenLabs bills characters against the account plan; the per-1k rate varies by plan,
# so it is an estimate unless ELEVENLABS_USD_PER_1K_CHARS is set to the contracted rate.
ELEVENLABS_DEFAULT_USD_PER_1K_CHARS = 0.20


def _env_float(name: str, default: float | None) -> float | None:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def seedance_token_rate() -> float:
    return float(_env_float("SEEDANCE_USD_PER_M_TOKENS", SEEDANCE_USD_PER_MILLION_TOKENS))


def elevenlabs_char_rate() -> tuple[float, bool]:
    configured = _env_float("ELEVENLABS_USD_PER_1K_CHARS", None)
    if configured is not None:
        return configured, True
    return ELEVENLABS_DEFAULT_USD_PER_1K_CHARS, False


def _metered_cost(provider: str, usage: dict[str, Any]) -> dict[str, Any] | None:
    if provider == "seedance":
        tokens = int(usage.get("completion_tokens") or usage.get("total_tokens") or 0)
        if not tokens:
            return None
        rate = seedance_token_rate()
        return {
            "total_usd": tokens * rate / 1_000_000,
            "exact": True,
            "basis": "response_usage",
            "components": {"video_output_usd": tokens * rate / 1_000_000},
            "rates_per_million": {"completion_tokens": rate},
            "pricing_source": SEEDANCE_PRICING_SOURCE,
        }
    if provider == "elevenlabs":
        chars = int(usage.get("characters") or 0)
        if not chars:
            return None
        rate, contracted = elevenlabs_char_rate()
        return {
            "total_usd": chars * rate / 1000,
            "exact": contracted,
            "basis": "contracted_character_rate" if contracted else "character_catalog_estimate",
            "components": {"characters_usd": chars * rate / 1000},
            "rate_per_1k_characters": rate,
        }
    return None


_AUDIT_CONTEXT: ContextVar[dict[str, Any]] = ContextVar("storyboard_audit_context", default={})
# Parallel calls append to the same run; the summary rewrite must not interleave.
_WRITE_LOCK = threading.Lock()


class AuditPersistenceError(RuntimeError):
    """Raised to stop paid work when its audit trail cannot be persisted."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return _jsonable(dump())
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _jsonable(to_dict())
    return str(value)


def usage_dict(response_or_usage: Any) -> dict[str, Any]:
    usage = getattr(response_or_usage, "usage", response_or_usage)
    value = _jsonable(usage)
    return value if isinstance(value, dict) else {}


def _run_dir(project_id: str, run_id: str) -> Path:
    if not SAFE_RUN_ID.match(run_id):
        raise ValueError("Invalid audit run id")
    path = assets_dir(project_id) / "audit" / "runs" / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def start_run(project_id: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    run_id = "run_" + uuid.uuid4().hex
    root = _run_dir(project_id, run_id)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "project_id": project_id,
        "run_id": run_id,
        "status": "running",
        "started_at": utc_now(),
        "completed_at": None,
        "metadata": _jsonable(metadata or {}),
        "pricing_snapshot_date": PRICING_SNAPSHOT_DATE,
        "pricing_source": PRICING_SOURCE,
    }
    (root / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _write_summary(project_id, run_id)
    return manifest


def finish_run(project_id: str, run_id: str, status: str = "completed") -> dict[str, Any]:
    root = _run_dir(project_id, run_id)
    path = root / "run.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {
        "schema_version": SCHEMA_VERSION,
        "project_id": project_id,
        "run_id": run_id,
        "started_at": None,
        "metadata": {},
    }
    manifest["status"] = status
    manifest["completed_at"] = utc_now()
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return _write_summary(project_id, run_id)


@contextmanager
def audit_scope(**fields: Any) -> Iterator[None]:
    current = dict(_AUDIT_CONTEXT.get())
    current.update({k: v for k, v in fields.items() if v is not None})
    token = _AUDIT_CONTEXT.set(current)
    try:
        yield
    finally:
        _AUDIT_CONTEXT.reset(token)


def current_context() -> dict[str, Any]:
    return dict(_AUDIT_CONTEXT.get())


def _chat_cost(model: str, usage: dict[str, Any]) -> dict[str, Any]:
    rates = TOKEN_PRICES.get(model)
    if not rates or "input" not in rates:
        return {"total_usd": None, "exact": False, "basis": "unpriced_model", "components": {}}
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    if not any(key in usage for key in ("prompt_tokens", "input_tokens", "completion_tokens", "output_tokens")):
        return {"total_usd": None, "exact": False, "basis": "usage_unavailable", "components": {}}
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    uncached = max(0, prompt - cached)
    components = {
        "uncached_input_usd": uncached * rates["input"] / 1_000_000,
        "cached_input_usd": cached * rates["cached_input"] / 1_000_000,
        "output_usd": completion * rates["output"] / 1_000_000,
    }
    return {"total_usd": sum(components.values()), "exact": True, "basis": "response_usage", "components": components, "rates_per_million": rates}


def _image_cost(model: str, usage: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    rates = TOKEN_PRICES.get(model)
    if rates and usage:
        in_details = usage.get("input_tokens_details") or {}
        out_details = usage.get("output_tokens_details") or {}
        text_in = int(in_details.get("text_tokens") or 0)
        image_in = int(in_details.get("image_tokens") or 0)
        image_out = int(out_details.get("image_tokens") or usage.get("output_tokens") or 0)
        # If the endpoint returns only a combined input count, retain it as an
        # unclassified token count instead of silently pretending it is free.
        combined_in = int(usage.get("input_tokens") or 0)
        unclassified = max(0, combined_in - text_in - image_in)
        components = {
            "text_input_usd": text_in * rates["text_input"] / 1_000_000,
            "image_input_usd": image_in * rates["image_input"] / 1_000_000,
            "image_output_usd": image_out * rates["image_output"] / 1_000_000,
        }
        exact = unclassified == 0
        if "raw_usage_metadata" in usage:
            raw = usage["raw_usage_metadata"]
            exact = (
                exact and combined_in == text_in + image_in > 0
                and usage.get("output_tokens") == image_out > 0
                and usage.get("total_tokens") == combined_in + image_out
                and not raw.get("thoughtsTokenCount")
                and not raw.get("cachedContentTokenCount")
                and any(
                    str(row.get("modality") or "").upper() == "IMAGE"
                    for row in raw.get("candidatesTokensDetails") or []
                    if isinstance(row, dict)
                )
            )
        if unclassified:
            components["unclassified_input_usd"] = None
        return {
            "total_usd": sum(v for v in components.values() if isinstance(v, (int, float))),
            "exact": exact,
            "basis": "response_usage" if exact else "partial_response_usage",
            "components": components,
            "unclassified_input_tokens": unclassified,
            "rates_per_million": rates,
        }
    quality = str(request.get("quality") or "").lower()
    size = str(request.get("size") or "")
    estimate = (((IMAGE_OUTPUT_ESTIMATES.get(model) or {}).get(quality) or {}).get(size))
    return {
        "total_usd": estimate,
        "exact": False,
        "basis": "output_only_catalog_estimate" if estimate is not None else "usage_unavailable",
        "components": {"estimated_image_output_usd": estimate} if estimate is not None else {},
        "warning": "Input/reference costs are unknown because provider usage was absent.",
    }


def redact_error(message: str | None) -> str | None:
    if not message:
        return message
    for name, value in os.environ.items():
        if name.endswith(("_API_KEY", "_TOKEN", "_SECRET")) and value.strip():
            message = message.replace(value, "[REDACTED]")
    return re.sub(r"(?i)((?:bearer\s+|[?&]key=|x-goog-api-key[:=]\s*))[^\s&,]+",
                  r"\1[REDACTED]", message)


def record_call(
    *,
    provider: str,
    endpoint: str,
    model: str,
    status: str,
    response: Any = None,
    usage: dict[str, Any] | None = None,
    request: dict[str, Any] | None = None,
    error: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any] | None:
    ctx = current_context()
    project_id = str(ctx.get("project_id") or "")
    run_id = str(ctx.get("run_id") or "")
    if not project_id or not run_id:
        return None
    request_data = _jsonable(request or {})
    usage_data = usage_dict(usage if usage is not None else response)
    if provider in ("openai", "gemini") and status == "completed":
        cost = (
            _image_cost(model, usage_data, request_data)
            if (endpoint.startswith("images.") or ":generateContent" in endpoint)
            else _chat_cost(model, usage_data)
        )
    elif provider == "pollinations":
        cost = {"total_usd": 0.0, "exact": True, "basis": "free_provider", "components": {}}
    elif provider == "offline":
        cost = {"total_usd": 0.0, "exact": True, "basis": "offline_local_render", "components": {}}
    elif status == "completed" and _metered_cost(provider, usage_data) is not None:
        cost = _metered_cost(provider, usage_data)
    elif provider == "seedance" and status == "error":
        cost = {"total_usd": 0.0, "exact": True, "basis": "failed_task_not_billed", "components": {}}
    elif status == "error":
        cost = {"total_usd": None, "exact": False, "basis": "failed_request_billing_unknown", "components": {}, "warning": "Confirm failed-request billing in the provider dashboard."}
    else:
        cost = {"total_usd": None, "exact": False, "basis": "provider_pricing_unavailable", "components": {}}
    event = {
        "schema_version": SCHEMA_VERSION,
        "event_id": "evt_" + uuid.uuid4().hex,
        "timestamp": utc_now(),
        "project_id": project_id,
        "run_id": run_id,
        "beat_id": ctx.get("beat_id"),
        "beat_order": ctx.get("beat_order"),
        "attempt": ctx.get("attempt"),
        "operation": ctx.get("operation"),
        "provider": provider,
        "endpoint": endpoint,
        "model": model,
        "status": status,
        "request_id": request_id or getattr(response, "_request_id", None),
        "request": request_data,
        "usage": usage_data,
        "cost": cost,
        "error": redact_error(error),
        "pricing_snapshot_date": PRICING_SNAPSHOT_DATE,
        "pricing_source": PRICING_SOURCE,
    }
    try:
        root = _run_dir(project_id, run_id)
        with _WRITE_LOCK:
            with (root / "events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            _write_summary(project_id, run_id)
    except Exception as exc:
        raise AuditPersistenceError(f"Could not persist API cost event: {exc}") from exc
    return event


def read_events(project_id: str, run_id: str) -> list[dict[str, Any]]:
    path = _run_dir(project_id, run_id) / "events.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def build_report(project_id: str, run_id: str) -> dict[str, Any]:
    root = _run_dir(project_id, run_id)
    run_path = root / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.is_file() else {"project_id": project_id, "run_id": run_id, "status": "unknown"}
    events = read_events(project_id, run_id)
    exact_total = 0.0
    estimated_total = 0.0
    unknown = 0
    non_exact = 0
    by_operation: dict[str, dict[str, Any]] = {}
    by_beat: dict[str, dict[str, Any]] = {}
    for event in events:
        cost = event.get("cost") or {}
        amount = cost.get("total_usd")
        if amount is None:
            unknown += 1
        elif cost.get("exact"):
            exact_total += float(amount)
        else:
            estimated_total += float(amount)
        if not cost.get("exact"):
            non_exact += 1
        for key, bucket in ((str(event.get("operation") or "other"), by_operation), (str(event.get("beat_id") or "project"), by_beat)):
            row = bucket.setdefault(key, {"calls": 0, "exact_usd": 0.0, "estimated_usd": 0.0, "unknown_cost_calls": 0})
            row["calls"] += 1
            if amount is None:
                row["unknown_cost_calls"] += 1
            elif cost.get("exact"):
                row["exact_usd"] += float(amount)
            else:
                row["estimated_usd"] += float(amount)
    return {
        "schema_version": SCHEMA_VERSION,
        "run": run,
        "totals": {
            "calls": len(events),
            "exact_usd": round(exact_total, 8),
            "estimated_usd": round(estimated_total, 8),
            "reported_usd": round(exact_total + estimated_total, 8),
            "unknown_cost_calls": unknown,
            "non_exact_calls": non_exact,
            "is_fully_exact": non_exact == 0,
        },
        "by_operation": by_operation,
        "by_beat": by_beat,
        "events": events,
        "report_path": str(root / "summary.json"),
    }


def latest_report(project_id: str) -> dict[str, Any] | None:
    runs = assets_dir(project_id) / "audit" / "runs"
    if not runs.is_dir():
        return None
    manifests = sorted(runs.glob("*/run.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not manifests:
        return None
    return build_report(project_id, manifests[0].parent.name)


def _write_summary(project_id: str, run_id: str) -> dict[str, Any]:
    report = build_report(project_id, run_id)
    path = _run_dir(project_id, run_id) / "summary.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
