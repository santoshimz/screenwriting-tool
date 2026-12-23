"""Optional structured LLM planning before storyboard image generation.

The planner turns screenplay context into explicit narrative, spatial, continuity,
physics, and reference-selection decisions. It never generates an image and never
changes exact dialogue. Output is schema-validated, cached by context hash, and
treated as advisory input to the deterministic production-brief compiler.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from storyboard.cost_audit import AuditPersistenceError, record_call
from storyboard.generation_policy import atomic_json, sha256_file, sha256_text, utc_now
from storyboard.llm_client import (
    DEFAULT_GEMINI_TEXT_MODEL,
    build_chat_client,
    is_schema_bad_request,
    resolve_llm_provider,
)
from storyboard.offline_mode import offline_mode
from storyboard.prepro_store import load_playbook

PLANNER_ID = "codex-storyboard-semantic-planner-v1"
AUTHORITY = {"screenplay_fact", "continuity_fact", "inference", "visualization_choice"}


def _clean(value: Any, limit: int = 1200) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def planner_enabled() -> bool:
    value = (os.environ.get("PREPRO_LLM_STORYBOARD_PLANNER") or "auto").strip().lower()
    return value not in {"0", "false", "no", "off", "disabled"}


def planner_provider() -> str:
    return resolve_llm_provider()


def planner_model(provider: str | None = None) -> str:
    prov = (provider or planner_provider()).strip().lower()
    if prov == "gemini":
        return (
            (
                os.environ.get("GEMINI_PLANNER_MODEL")
                or os.environ.get("GEMINI_VERIFY_MODEL")
                or DEFAULT_GEMINI_TEXT_MODEL
            ).strip()
            or DEFAULT_GEMINI_TEXT_MODEL
        )
    return (
        os.environ.get("OPENAI_STORYBOARD_PLANNER_MODEL")
        or os.environ.get("OPENAI_VERIFY_MODEL")
        or "gpt-5.6-terra"
    )


def _indexes(bundle: dict[str, Any]) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    characters = {str(x.get("id")): x for x in ((bundle.get("bible") or {}).get("characters") or []) if x.get("id")}
    locations = {str(x.get("id")): x for x in ((bundle.get("bible") or {}).get("locations") or []) if x.get("id")}
    sequences = {str(x.get("id")): x for x in ((bundle.get("sequences") or {}).get("sequences") or []) if x.get("id")}
    return characters, locations, sequences


def build_planner_context(
    project_id: str,
    bundle: dict[str, Any],
    shot: dict[str, Any],
    base_prompt: str,
) -> dict[str, Any]:
    """Build bounded context plus an allow-list of selectable reference beats."""
    from storyboard.codex_prompt_compiler import resolve_active_character_ids
    from storyboard.image_providers import continuity_still
    from storyboard.prepro_store import assets_dir

    characters, locations, sequences = _indexes(bundle)
    shots = list((bundle.get("shot_plan") or {}).get("shots") or [])
    current_index = next((i for i, row in enumerate(shots) if row.get("id") == shot.get("id")), -1)
    sequence_id = str(shot.get("sequence_id") or "")
    sequence = sequences.get(sequence_id) or {}
    location = locations.get(str(shot.get("location_id") or "")) or {}
    root = assets_dir(project_id).resolve()

    neighborhood = []
    for index in range(max(0, current_index - 8), min(len(shots), current_index + 4)):
        row = shots[index]
        if row.get("sequence_id") != sequence_id:
            continue
        neighborhood.append(
            {
                "relative_position": index - current_index,
                "id": row.get("id"),
                "beat_order": row.get("beat_order") or row.get("order"),
                "action": _clean(row.get("action")),
                "speaker": _clean(row.get("speaker")),
                "dialogue": _clean(row.get("dialogue")),
                "shot": {
                    "size": row.get("shot_size"), "angle": row.get("angle"),
                    "movement": row.get("movement"), "coverage": row.get("coverage"),
                    "lens_mm": row.get("lens_mm"), "blocking": _clean(row.get("blocking")),
                },
            }
        )

    reference_candidates = []
    if current_index > 0:
        for index in range(max(0, current_index - 24), current_index):
            row = shots[index]
            if row.get("sequence_id") != sequence_id:
                continue
            sid = str(row.get("id") or "")
            still = continuity_still(root, bundle, sid)
            if not still:
                continue
            path, trust = still
            reference_candidates.append(
                {
                    "beat_id": sid,
                    "distance": current_index - index,
                    "path": path,
                    "trust": trust,
                    "sha256": sha256_file(root / path),
                    "active_character_ids": resolve_active_character_ids(bundle, row),
                    "action": _clean(row.get("action"), 500),
                    "speaker": _clean(row.get("speaker"), 120),
                    "dialogue": _clean(row.get("dialogue"), 500),
                    "coverage": row.get("coverage"),
                }
            )

    requested_ids = list(dict.fromkeys([*(shot.get("character_ids") or []), *(sequence.get("character_ids") or [])]))
    character_context = []
    for cid in requested_ids:
        character = characters.get(str(cid))
        if not character:
            continue
        character_context.append(
            {
                "id": cid, "name": character.get("name"),
                "aliases": character.get("aliases") or [],
                "description": _clean(character.get("visual_desc") or character.get("script_desc"), 600),
                "notes": _clean(character.get("notes"), 600),
                "costume_lock": _clean(character.get("costume_lock"), 1000),
                "has_likeness_reference": bool(character.get("likeness_paths")),
            }
        )

    elements = []
    for element in sequence.get("elements") or []:
        text = _clean(element.get("text"), 1000)
        if text:
            elements.append({"type": element.get("type"), "text": text})
        if len(json.dumps(elements, ensure_ascii=False)) > 6000:
            break

    return {
        "project_id": project_id,
        "current_beat": {
            "id": shot.get("id"), "beat_order": shot.get("beat_order") or shot.get("order"),
            "action": _clean(shot.get("action")), "speaker": _clean(shot.get("speaker")),
            "dialogue_verbatim_do_not_rewrite": _clean(shot.get("dialogue"), 3000),
            "shot_size": shot.get("shot_size"), "angle": shot.get("angle"),
            "movement": shot.get("movement"), "coverage": shot.get("coverage"),
            "lens_mm": shot.get("lens_mm"), "blocking": _clean(shot.get("blocking")),
            "configured_character_ids": shot.get("character_ids") or [],
        },
        "nearby_beats": neighborhood,
        "sequence": {
            "id": sequence_id,
            "heading": sequence.get("source_scene_heading") or sequence.get("scene_heading"),
            "summary": _clean(sequence.get("beat_summary") or sequence.get("scene_summary"), 2000),
            "time_of_day": sequence.get("tod"), "look_feel": _clean(sequence.get("look_feel"), 1000),
            "elements": elements, "costume_by_character": sequence.get("costume_by_character") or {},
        },
        "location": {
            "id": location.get("id"), "name": location.get("canonical_name"),
            "description": _clean(location.get("visual_desc"), 1500),
            "space_tags": location.get("space_tags") or [],
        },
        "characters": character_context,
        "story_plan": _story_plan_context(shot, sequence),
        "reference_candidates": reference_candidates,
        "source_prompt_locks": [
            line.strip() for line in str(base_prompt or "").splitlines()
            if line.strip().startswith(("WARDROBE", "EXPRESSION", "CAST", "STAGE", "Lock:", "Continuity:", "Anatomy/physics:"))
        ][:30],
    }


def _story_plan_context(shot: dict[str, Any], sequence: dict[str, Any]) -> dict[str, Any]:
    """Upstream story-analysis plan for this beat: a draft to refine, not screenplay canon."""
    plan = shot.get("beat_plan") if isinstance(shot.get("beat_plan"), dict) else {}
    scene = {k: sequence.get(k) for k in ("story_day", "scene_type", "weather", "background") if sequence.get(k)}
    if not plan and not scene:
        return {}
    return {
        "authority": "inference",
        "note": "Planned from the whole scene before generation; keep it unless the beat evidence contradicts it.",
        "scene": scene,
        "beat": {
            k: plan.get(k)
            for k in ("on_screen", "off_screen", "addressee", "background", "performances", "must_show", "must_not_show", "shot")
            if plan.get(k) not in (None, "", [], {})
        },
    }


PLAN_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False,
    "required": ["resolved_action", "active_characters", "narrative_intent", "story_exclusions", "blocking", "set_dressing", "continuity", "reference_selection", "physics", "inference_notes"],
    "properties": {
        "resolved_action": {"type": "string"},
        "active_characters": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["id", "role", "evidence", "confidence"], "properties": {"id": {"type": "string"}, "role": {"type": "string"}, "evidence": {"type": "string"}, "confidence": {"type": "number", "minimum": 0, "maximum": 1}}}},
        "narrative_intent": {"type": "string"},
        "story_exclusions": {"type": "array", "items": {"type": "string"}},
        "blocking": {"type": "array", "items": {"type": "string"}},
        "set_dressing": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["detail", "authority", "reason"], "properties": {"detail": {"type": "string"}, "authority": {"type": "string", "enum": sorted(AUTHORITY)}, "reason": {"type": "string"}}}},
        "continuity": {"type": "object", "additionalProperties": False, "required": ["location", "lighting", "wardrobe", "screen_direction"], "properties": {"location": {"type": "string"}, "lighting": {"type": "string"}, "wardrobe": {"type": "array", "items": {"type": "string"}}, "screen_direction": {"type": "string"}}},
        "reference_selection": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["beat_id", "purpose"], "properties": {"beat_id": {"type": "string"}, "purpose": {"type": "string"}}}},
        "physics": {"type": "array", "items": {"type": "string"}},
        "inference_notes": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["claim", "authority", "evidence", "confidence"], "properties": {"claim": {"type": "string"}, "authority": {"type": "string", "enum": sorted(AUTHORITY)}, "evidence": {"type": "string"}, "confidence": {"type": "number", "minimum": 0, "maximum": 1}}}},
    },
}


def _strings(value: Any, maximum: int = 20, limit: int = 700) -> list[str]:
    if not isinstance(value, list):
        return []
    return [_clean(item, limit) for item in value[:maximum] if _clean(item, limit)]


def normalize_plan(raw: Any, context: dict[str, Any]) -> dict[str, Any]:
    """Validate IDs and authorities locally even if provider validation changes."""
    if not isinstance(raw, dict):
        raise ValueError("planner output is not an object")
    valid_characters = {str(row.get("id")) for row in context.get("characters") or []}
    valid_references = {str(row.get("beat_id")) for row in context.get("reference_candidates") or []}
    active = []
    for row in raw.get("active_characters") or []:
        if not isinstance(row, dict) or str(row.get("id")) not in valid_characters:
            continue
        active.append({"id": str(row["id"]), "role": _clean(row.get("role"), 300), "evidence": _clean(row.get("evidence"), 700), "confidence": max(0.0, min(1.0, float(row.get("confidence") or 0)))})
    references = []
    seen_refs: set[str] = set()
    for row in raw.get("reference_selection") or []:
        if not isinstance(row, dict):
            continue
        beat_id = str(row.get("beat_id") or "")
        if beat_id not in valid_references or beat_id in seen_refs:
            continue
        seen_refs.add(beat_id)
        references.append({"beat_id": beat_id, "purpose": _clean(row.get("purpose"), 700)})
        if len(references) >= 5:
            break
    set_dressing = []
    for row in raw.get("set_dressing") or []:
        if not isinstance(row, dict):
            continue
        authority = str(row.get("authority") or "visualization_choice")
        authority = authority if authority in AUTHORITY else "visualization_choice"
        detail = _clean(row.get("detail"), 500)
        if detail:
            set_dressing.append({"detail": detail, "authority": authority, "reason": _clean(row.get("reason"), 700)})
    notes = []
    for row in raw.get("inference_notes") or []:
        if not isinstance(row, dict):
            continue
        authority = str(row.get("authority") or "inference")
        authority = authority if authority in AUTHORITY else "inference"
        claim = _clean(row.get("claim"), 700)
        if claim:
            notes.append({"claim": claim, "authority": authority, "evidence": _clean(row.get("evidence"), 900), "confidence": max(0.0, min(1.0, float(row.get("confidence") or 0)))})
    continuity = raw.get("continuity") if isinstance(raw.get("continuity"), dict) else {}
    plan = {
        "resolved_action": _clean(raw.get("resolved_action"), 2000),
        "active_characters": active,
        "active_character_ids": [row["id"] for row in active],
        "narrative_intent": _clean(raw.get("narrative_intent"), 1200),
        "story_exclusions": _strings(raw.get("story_exclusions")),
        "blocking": _strings(raw.get("blocking")),
        "set_dressing": set_dressing,
        "continuity": {"location": _clean(continuity.get("location"), 1200), "lighting": _clean(continuity.get("lighting"), 1000), "wardrobe": _strings(continuity.get("wardrobe")), "screen_direction": _clean(continuity.get("screen_direction"), 800)},
        "reference_selection": references,
        "physics": _strings(raw.get("physics")),
        "inference_notes": notes,
    }
    if not plan["resolved_action"]:
        raise ValueError("planner output has no resolved_action")
    return plan


def plan_storyboard_beat(project_id: str, bundle: dict[str, Any], shot: dict[str, Any], base_prompt: str) -> dict[str, Any]:
    """Return planner metadata plus a validated plan, using cache when possible."""
    from storyboard.prepro_store import assets_dir

    context = build_planner_context(project_id, bundle, shot, base_prompt)
    playbook = load_playbook("llm_storyboard_planner.json")
    system_prompt = str(playbook.get("system_prompt") or "").strip()
    provider = planner_provider()
    model = planner_model(provider)
    context_hash = sha256_text(json.dumps({"planner_id": PLANNER_ID, "model": model, "system": system_prompt, "context": context}, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    cache_path = assets_dir(project_id) / "shots" / str(shot.get("id")) / "planning" / f"{context_hash}.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["status"] = "cached"
        cached["cache_path"] = str(cache_path)
        return cached

    request = {"provider": provider, "model": model, "system_prompt": system_prompt, "context": context, "response_format": {"type": "json_schema", "json_schema": {"name": "storyboard_semantic_plan", "strict": True, "schema": PLAN_SCHEMA}}}
    base = {"planner_id": PLANNER_ID, "provider": provider, "status": "disabled", "model": model, "context_sha256": context_hash, "request": request, "raw_response": None, "plan": {}, "error": None, "created_at": utc_now(), "cache_path": str(cache_path)}
    if not planner_enabled():
        return base
    if offline_mode():
        return {**base, "status": "offline", "error": "SCRIPTBOX_OFFLINE=1; planner not called"}
    if provider not in ("openai", "gemini"):
        return {**base, "status": "unavailable", "error": "OPENAI_API_KEY / GEMINI_API_KEY is not configured"}
    try:
        client = build_chat_client(provider)
        create_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
            "response_format": request["response_format"],
        }
        if provider == "gemini":
            max_tok = int(os.environ.get("GEMINI_STORYBOARD_PLANNER_MAX_TOKENS", "4096"))
            create_kwargs["max_tokens"] = max_tok
            token_audit_key = "max_tokens"
        else:
            max_tok = int(os.environ.get("OPENAI_STORYBOARD_PLANNER_MAX_TOKENS", "3500"))
            create_kwargs["max_completion_tokens"] = max_tok
            token_audit_key = "max_completion_tokens"
        try:
            response = client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            if provider == "gemini" and is_schema_bad_request(exc):
                create_kwargs["response_format"] = {"type": "json_object"}
                response = client.chat.completions.create(**create_kwargs)
            else:
                raise
        record_call(
            provider=provider,
            endpoint="chat.completions",
            model=model,
            status="completed",
            response=response,
            request={
                "planner_id": PLANNER_ID,
                "response_format": create_kwargs["response_format"].get("type", "json_schema"),
                token_audit_key: max_tok,
                "context_sha256": context_hash,
            },
        )
        raw_response = (response.choices[0].message.content or "{}").strip()
        plan = normalize_plan(json.loads(raw_response), context)
        result = {**base, "status": "completed", "raw_response": raw_response, "plan": plan, "completed_at": utc_now()}
        atomic_json(cache_path, result)
        return result
    except AuditPersistenceError:
        raise
    except Exception as exc:
        record_call(
            provider=provider,
            endpoint="chat.completions",
            model=model,
            status="error",
            request={"planner_id": PLANNER_ID, "context_sha256": context_hash},
            error=f"{type(exc).__name__}: {exc}",
        )
        return {**base, "status": "error", "error": f"{type(exc).__name__}: {exc}", "completed_at": utc_now()}
