"""Project wardrobe catalog, screenplay planning, and scene-level virtual try-ons."""
from __future__ import annotations

import hashlib
import json
import os
import re
from uuid import uuid4
from typing import Any

from storyboard.cost_audit import AuditPersistenceError, record_call
from storyboard.generation_policy import atomic_bytes, utc_now
from storyboard.offline_mode import offline_mode

SCHEMA_VERSION = "screenplay-wardrobe-v1"


def _clean(value: Any, limit: int = 1600) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _item_id(description: str, accessories: str = "", owner: str = "") -> str:
    key = f"{_clean(description).lower()}|{_clean(accessories).lower()}"
    if owner:
        key += f"|{owner}"
    return "wardrobe_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:14]


def _tryon_key(character_id: str, wardrobe_id: str, layer: str = "", *, wardrobe: dict | None = None) -> str:
    raw = f"{character_id}|{wardrobe_id}|{_clean(layer).lower()}"
    # Keep old filenames recoverable until one of the source images changes.
    revisions = (wardrobe or {}).get("tryon_revisions") or {}
    for source in (f"character:{character_id}", f"item:{wardrobe_id}"):
        if source in revisions:
            raw += f"|{source}:{revisions[source]}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _clear_tryon(assignment: dict[str, Any]) -> None:
    assignment.pop("tryon_path", None)
    assignment.pop("tryon_error", None)
    assignment["tryon_status"] = "pending"


def empty_wardrobe() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": {"status": "pending"},
        "items": [],
        "tryons": [],
    }


def _costume_text(item: dict[str, Any], layer: str = "") -> str:
    parts = [_clean(item.get("garment_description"))]
    if _clean(item.get("accessories")):
        parts.append(f"Accessories: {_clean(item.get('accessories'))}")
    if _clean(layer):
        parts.append(f"Scene layer: {_clean(layer)}")
    return "; ".join(p for p in parts if p)


def ensure_wardrobe_catalog(bundle: dict[str, Any]) -> dict[str, Any]:
    """Migrate legacy costume text/plates into a reusable project catalog."""
    from storyboard.scene_wardrobe import (
        effective_costume_map,
        synchronize_continued_wardrobe_on_bundle,
    )

    out = synchronize_continued_wardrobe_on_bundle(dict(bundle))
    wardrobe = dict(out.get("wardrobe") or empty_wardrobe())
    wardrobe.setdefault("schema_version", SCHEMA_VERSION)
    wardrobe.setdefault("analysis", {"status": "pending"})
    items = [dict(row) for row in (wardrobe.get("items") or [])]
    tryons = [dict(row) for row in (wardrobe.get("tryons") or [])]
    by_id = {str(row.get("id")): row for row in items if row.get("id")}
    chars = {
        str(row.get("id")): row
        for row in ((out.get("bible") or {}).get("characters") or [])
        if row.get("id")
    }
    locations = {
        str(row.get("id")): row
        for row in ((out.get("bible") or {}).get("locations") or [])
        if row.get("id")
    }
    sequences = list((out.get("sequences") or {}).get("sequences") or [])

    for seq in sequences:
        cast = [chars[cid] for cid in (seq.get("character_ids") or []) if cid in chars]
        effective = effective_costume_map(seq, cast, locations.get(seq.get("location_id")))
        assignments = dict(seq.get("wardrobe_assignments") or {})
        legacy_plate = _clean(seq.get("wardrobe_plate_path"), 500)
        used_in_scene: set[str] = set()
        for cid in (seq.get("character_ids") or []):
            info = effective.get(cid) or {}
            description = _clean(info.get("effective"))
            if not description:
                continue
            accessories = _clean(info.get("accessories"))
            had_assignment = cid in assignments
            manual = info.get("source") == "override"
            # Inferred garments belong to one character; manual picks may be shared.
            owner = "" if manual else cid
            wid = str((assignments.get(cid) or {}).get("wardrobe_id") or "")
            if not wid or wid not in by_id or (wid in used_in_scene and not manual):
                wid = _item_id(description, accessories, owner)
            used_in_scene.add(wid)
            if wid not in by_id:
                source = "manual" if info.get("source") == "override" else "screenplay_inference"
                character = chars.get(cid) or {}
                item = {
                    "id": wid,
                    "name": f"{_clean(character.get('name') or cid, 80).title()} — {_clean(seq.get('source_scene_heading') or seq.get('scene_heading'), 100)}",
                    "garment_description": description,
                    "colors": [],
                    "materials": [],
                    "accessories": accessories,
                    "cultural_context": "",
                    "source": source,
                    "evidence": _clean(seq.get("beat_summary"), 600),
                    "image_path": None,
                    "image_status": "pending",
                    "created_at": utc_now(),
                }
                items.append(item)
                by_id[wid] = item
            assignment = dict(assignments.get(cid) or {})
            if assignment.get("wardrobe_id") and assignment["wardrobe_id"] != wid:
                _clear_tryon(assignment)
            assignment.update(
                {
                    "wardrobe_id": wid,
                    "layer_variation": _clean(assignment.get("layer_variation"), 500),
                    "continuity_group_id": seq.get("wardrobe_continuity_id") or seq.get("id"),
                }
            )
            if legacy_plate and len(seq.get("character_ids") or []) == 1 and not had_assignment:
                assignment.setdefault("tryon_path", legacy_plate)
                assignment.setdefault("tryon_status", "ready")
                key = _tryon_key(cid, wid, assignment.get("layer_variation") or "", wardrobe=wardrobe)
                if not any(str(row.get("key")) == key for row in tryons):
                    tryons.append(
                        {
                            "key": key,
                            "character_id": cid,
                            "wardrobe_id": wid,
                            "layer_variation": assignment.get("layer_variation") or "",
                            "path": legacy_plate,
                            "status": "ready",
                            "source": "legacy_scene_plate",
                        }
                    )
            assignments[cid] = assignment
        seq["wardrobe_assignments"] = assignments
        seq["wardrobe_plate_paths_by_character"] = {
            cid: row.get("tryon_path")
            for cid, row in assignments.items()
            if row.get("tryon_path")
        }

    wardrobe["items"] = items
    wardrobe["tryons"] = tryons
    out["wardrobe"] = wardrobe
    out["sequences"] = {"sequences": sequences}
    return apply_assignments_to_costume_locks(out)


def apply_assignments_to_costume_locks(bundle: dict[str, Any]) -> dict[str, Any]:
    """Make catalog assignments authoritative for prompts and verification."""
    out = dict(bundle)
    items = {
        str(row.get("id")): row
        for row in ((out.get("wardrobe") or {}).get("items") or [])
        if row.get("id")
    }
    sequences = list((out.get("sequences") or {}).get("sequences") or [])
    for seq in sequences:
        costumes = dict(seq.get("costume_by_character") or {})
        plates: dict[str, str] = {}
        for cid, assignment in dict(seq.get("wardrobe_assignments") or {}).items():
            item = items.get(str(assignment.get("wardrobe_id") or ""))
            if item:
                costumes[cid] = _costume_text(item, assignment.get("layer_variation") or "")
            if assignment.get("tryon_path"):
                plates[cid] = str(assignment["tryon_path"])
        if costumes:
            seq["costume_by_character"] = costumes
        seq["wardrobe_plate_paths_by_character"] = plates
    out["sequences"] = {"sequences": sequences}
    return out


def reconcile_generated_assets(project_id: str, bundle: dict[str, Any]) -> dict[str, Any]:
    """Recover completed files after an interrupted or formerly concurrent write.

    Files are authoritative evidence that a paid generation completed. This keeps
    a later stale bundle write from hiding the result and causing another charge.
    It also collapses exact LLM duplicates back onto an existing manual item.
    """
    from storyboard.prepro_store import assets_dir

    out = ensure_wardrobe_catalog(bundle)
    wardrobe = dict(out.get("wardrobe") or empty_wardrobe())
    items = [dict(row) for row in (wardrobe.get("items") or [])]
    root = assets_dir(project_id)
    for item in items:
        if item.get("image_path"):
            continue
        for suffix in (".png", ".jpg", ".jpeg", ".webp"):
            rel = f"wardrobe/items/{item.get('id')}{suffix}"
            if (root / rel).is_file():
                item.update(
                    {
                        "image_path": rel,
                        "image_status": "ready",
                        "image_provider": item.get("image_provider") or "recovered",
                    }
                )
                break

    by_id = {str(row.get("id")): row for row in items if row.get("id")}
    normalize = lambda value: re.sub(r"[^a-z0-9]+", " ", _clean(value).lower()).strip()
    manual_by_description = {
        normalize(row.get("garment_description")): row
        for row in items
        if row.get("source") in {"manual", "upload"} and row.get("garment_description")
    }
    tryons = [dict(row) for row in (wardrobe.get("tryons") or [])]
    tryon_keys = {str(row.get("key")) for row in tryons if row.get("key")}
    sequences = list((out.get("sequences") or {}).get("sequences") or [])
    for seq in sequences:
        assignments = dict(seq.get("wardrobe_assignments") or {})
        for cid, value in list(assignments.items()):
            assignment = dict(value or {})
            current = by_id.get(str(assignment.get("wardrobe_id") or ""))
            manual = manual_by_description.get(normalize((current or {}).get("garment_description")))
            collapsed = False
            if current and manual and current.get("source") not in {"manual", "upload"}:
                assignment["wardrobe_id"] = manual["id"]
                collapsed = True
            key = _tryon_key(cid, str(assignment.get("wardrobe_id") or ""), assignment.get("layer_variation") or "", wardrobe=wardrobe)
            rel = f"wardrobe/tryons/{key}.png"
            if (root / rel).is_file():
                assignment.update({"tryon_path": rel, "tryon_status": "ready"})
                if key not in tryon_keys:
                    tryons.append(
                        {
                            "key": key,
                            "character_id": cid,
                            "wardrobe_id": assignment.get("wardrobe_id"),
                            "layer_variation": assignment.get("layer_variation") or "",
                            "path": rel,
                            "status": "ready",
                            "accepted": True,
                            "source": "recovered_completed_asset",
                        }
                    )
                    tryon_keys.add(key)
            elif collapsed:
                _clear_tryon(assignment)
            assignments[cid] = assignment
        seq["wardrobe_assignments"] = assignments

    assigned_ids = {
        str(assignment.get("wardrobe_id"))
        for seq in sequences
        for assignment in (seq.get("wardrobe_assignments") or {}).values()
        if assignment.get("wardrobe_id")
    }
    wardrobe["items"] = [
        item for item in items
        if item.get("id") in assigned_ids
        or item.get("source") in {"manual", "upload"}
        or (
            item.get("source") != "screenplay_inference"
            and not (
                item.get("source") == "screenplay_llm"
                and normalize(item.get("garment_description")) in manual_by_description
            )
        )
    ]
    wardrobe["tryons"] = tryons
    out["wardrobe"] = wardrobe
    out["sequences"] = {"sequences": sequences}
    return apply_assignments_to_costume_locks(out)


WARDROBE_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["assignments"],
    "properties": {
        "assignments": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "sequence_id", "character_id", "name", "garment_description",
                    "colors", "materials", "accessories", "cultural_context", "evidence",
                ],
                "properties": {
                    "sequence_id": {"type": "string"},
                    "character_id": {"type": "string"},
                    "name": {"type": "string"},
                    "garment_description": {"type": "string"},
                    "colors": {"type": "array", "items": {"type": "string"}},
                    "materials": {"type": "array", "items": {"type": "string"}},
                    "accessories": {"type": "string"},
                    "cultural_context": {"type": "string"},
                    "evidence": {"type": "string"},
                },
            },
        }
    },
}


def _planner_context(bundle: dict[str, Any]) -> dict[str, Any]:
    chars = {
        str(c.get("id")): {"id": c.get("id"), "name": c.get("name"), "notes": c.get("notes"),
                           "description": c.get("visual_desc") or c.get("script_desc") or ""}
        for c in ((bundle.get("bible") or {}).get("characters") or [])
        if c.get("id")
    }
    scenes = []
    for seq in ((bundle.get("sequences") or {}).get("sequences") or []):
        elements = [
            {"type": e.get("type"), "text": _clean(e.get("text"), 800)}
            for e in (seq.get("elements") or [])
            if e.get("type") in {"action", "dialogue", "parenthetical"} and e.get("text")
        ][:40]
        scenes.append(
            {
                "id": seq.get("id"),
                "heading": seq.get("source_scene_heading") or seq.get("scene_heading"),
                "time_of_day": seq.get("tod"),
                "continuity_group_id": seq.get("wardrobe_continuity_id") or seq.get("id"),
                "story_day": seq.get("story_day") or "",
                "scene_type": seq.get("scene_type") or "",
                "character_ids": seq.get("character_ids") or [],
                "existing_costumes": seq.get("costume_by_character") or {},
                "elements": elements,
            }
        )
    return {"characters": list(chars.values()), "scenes": scenes}


def analyze_wardrobe_with_llm(bundle: dict[str, Any], dump: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Plan wardrobe from screenplay; deterministic catalog remains the fallback.

    ``dump`` is an optional execution-dump stage that receives the planner request/response.
    """
    out = ensure_wardrobe_catalog(bundle)
    wardrobe = dict(out.get("wardrobe") or empty_wardrobe())
    context = _planner_context(out)
    key = _clean(os.environ.get("OPENAI_API_KEY"), 500)
    model = os.environ.get("OPENAI_WARDROBE_PLANNER_MODEL") or "gpt-4o-mini"
    system = (
        "You are a film costume continuity planner. Return one assignment for every character "
        "present in every supplied scene. Derive a specific drawable garment and accessories "
        "from screenplay evidence, setting, time, culture, and character context. Preserve exact "
        "screenplay-explicit or human-authored existing_costumes. Scenes sharing continuity_group_id "
        "must use the same wardrobe unless "
        "the screenplay explicitly changes it. A new scene alone is not evidence of a costume "
        "change. Scenes with the same non-empty story_day happen on one day: keep each "
        "character's outfit across them unless the screenplay or setting motivates a change "
        "(getting home at night, a different occasion); flashback or dream scene_type may differ. "
        "Within one scene, give every principal a visibly distinct outfit using different "
        "top colors, values, silhouettes, collar shapes, layers, materials, or patterns. Never put "
        "multiple unrelated principals in the same plain white, cream, beige, or pale button-down "
        "shirt merely because the setting is formal. If ceremonial clothing or a uniform is "
        "explicitly required, differentiate weave, border, cut, vest, shawl, sleeve, or accessories. "
        "Vary background wardrobe naturally as well; avoid cloned garments. If generic inferred "
        "existing_costumes duplicate one another without screenplay evidence, differentiate them. "
        "Do not copy clothing from actor likeness photographs."
    )
    request = {
        "model": model,
        "response_format": {"type": "json_schema", "json_schema": {"name": "wardrobe_plan", "strict": True, "schema": WARDROBE_PLAN_SCHEMA}},
        "context": context,
    }
    if dump:
        dump.input(planner_request={**request, "system_prompt": system})
    if offline_mode() or not key:
        wardrobe["analysis"] = {
            "status": "fallback",
            "model": None,
            "message": (
                "SCRIPTBOX_OFFLINE=1; deterministic screenplay wardrobe used."
                if offline_mode()
                else "OpenAI key unavailable; deterministic screenplay wardrobe used."
            ),
            "completed_at": utc_now(),
        }
        out["wardrobe"] = wardrobe
        return out, wardrobe["analysis"]
    try:
        from openai import OpenAI

        response = OpenAI(api_key=key).chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
            response_format=request["response_format"],
            max_completion_tokens=int(os.environ.get("OPENAI_WARDROBE_PLANNER_MAX_TOKENS", "3500")),
        )
        record_call(
            provider="openai", endpoint="chat.completions", model=model,
            status="completed", response=response,
            request={"operation": "wardrobe_planning", "response_format": "json_schema"},
        )
        raw = json.loads((response.choices[0].message.content or "{}").strip())
        if dump:
            dump.output(planner_response=raw)
        _apply_llm_assignments(out, raw.get("assignments") or [])
        wardrobe = dict(out.get("wardrobe") or wardrobe)
        wardrobe["analysis"] = {
            "status": "completed", "model": model,
            "assignment_count": len(raw.get("assignments") or []),
            "completed_at": utc_now(),
        }
        out["wardrobe"] = wardrobe
        return apply_assignments_to_costume_locks(out), wardrobe["analysis"]
    except AuditPersistenceError:
        raise
    except Exception as exc:
        record_call(
            provider="openai", endpoint="chat.completions", model=model,
            status="error", request={"operation": "wardrobe_planning"},
            error=f"{type(exc).__name__}: {exc}",
        )
        wardrobe["analysis"] = {
            "status": "fallback", "model": model,
            "message": f"Planner unavailable; deterministic wardrobe used: {type(exc).__name__}",
            "completed_at": utc_now(),
        }
        out["wardrobe"] = wardrobe
        return out, wardrobe["analysis"]


def _apply_llm_assignments(bundle: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    wardrobe = dict(bundle.get("wardrobe") or empty_wardrobe())
    items = [dict(row) for row in (wardrobe.get("items") or [])]
    by_id = {str(row.get("id")): row for row in items if row.get("id")}
    sequences = list((bundle.get("sequences") or {}).get("sequences") or [])
    seqs = {str(row.get("id")): row for row in sequences if row.get("id")}
    group_choice: dict[tuple[str, str], str] = {}
    for row in rows:
        seq = seqs.get(str(row.get("sequence_id") or ""))
        cid = str(row.get("character_id") or "")
        if not seq or cid not in set(seq.get("character_ids") or []):
            continue
        current_assignment = dict((seq.get("wardrobe_assignments") or {}).get(cid) or {})
        current_item = by_id.get(str(current_assignment.get("wardrobe_id") or "")) or {}
        existing = _clean((seq.get("costume_by_character") or {}).get(cid))
        # Preserve explicit human overrides. Heuristic migration entries are
        # deliberately replaceable by the screenplay-aware planner.
        description = (
            existing
            if current_item.get("source") == "manual"
            else _clean(row.get("garment_description")) or existing
        )
        if not description:
            continue
        accessories = _clean(row.get("accessories"))
        group_id = str(seq.get("wardrobe_continuity_id") or seq.get("id"))
        group_key = (group_id, cid)
        # A human-authored catalog choice is authoritative. Reuse its stable ID
        # instead of creating a second LLM item from the same wording with
        # accessories split into a separate field.
        manual_wid = (
            str(current_item.get("id") or "")
            if current_item.get("source") in {"manual", "upload"}
            else ""
        )
        wid = group_choice.get(group_key) or manual_wid or _item_id(description, accessories)
        group_choice[group_key] = wid
        if wid not in by_id:
            item = {
                "id": wid,
                "name": _clean(row.get("name"), 140) or f"Wardrobe for {cid}",
                "garment_description": description,
                "colors": [_clean(v, 80) for v in (row.get("colors") or []) if _clean(v, 80)],
                "materials": [_clean(v, 80) for v in (row.get("materials") or []) if _clean(v, 80)],
                "accessories": accessories,
                "cultural_context": _clean(row.get("cultural_context"), 500),
                "source": "screenplay_llm",
                "evidence": _clean(row.get("evidence"), 700),
                "image_path": None,
                "image_status": "pending",
                "created_at": utc_now(),
            }
            items.append(item)
            by_id[wid] = item
        assignments = dict(seq.get("wardrobe_assignments") or {})
        current = dict(assignments.get(cid) or {})
        if current.get("wardrobe_id") != wid:
            _clear_tryon(current)
        current.update({"wardrobe_id": wid, "continuity_group_id": group_id})
        assignments[cid] = current
        seq["wardrobe_assignments"] = assignments
    assigned_ids = {
        str(assignment.get("wardrobe_id"))
        for seq in sequences
        for assignment in (seq.get("wardrobe_assignments") or {}).values()
        if assignment.get("wardrobe_id")
    }
    # Heuristic migration records are staging data. Once the screenplay-aware
    # plan supersedes them, remove the unassigned records from the visible
    # catalog. Manual and uploaded looks always remain reusable.
    wardrobe["items"] = [
        item for item in items
        if item.get("id") in assigned_ids
        or item.get("source") not in {"screenplay_inference"}
    ]
    bundle["wardrobe"] = wardrobe
    bundle["sequences"] = {"sequences": sequences}


def assign_item(bundle: dict[str, Any], sequence_id: str, character_id: str, wardrobe_id: str, layer: str = "") -> dict[str, Any]:
    out = ensure_wardrobe_catalog(bundle)
    item_ids = {str(row.get("id")) for row in ((out.get("wardrobe") or {}).get("items") or [])}
    if wardrobe_id not in item_ids:
        raise KeyError("Wardrobe item not found")
    sequences = list((out.get("sequences") or {}).get("sequences") or [])
    target = next((row for row in sequences if row.get("id") == sequence_id), None)
    if not target:
        raise KeyError("Sequence not found")
    if character_id not in set(target.get("character_ids") or []):
        raise KeyError("Character is not assigned to this scene")
    group_id = target.get("wardrobe_continuity_id") or target.get("id")
    wardrobe = dict(out.get("wardrobe") or empty_wardrobe())
    cached = next(
        (
            row for row in (wardrobe.get("tryons") or [])
            if row.get("key") == _tryon_key(character_id, wardrobe_id, layer, wardrobe=wardrobe) and row.get("status") == "ready"
        ),
        None,
    )
    for seq in sequences:
        if (seq.get("wardrobe_continuity_id") or seq.get("id")) != group_id:
            continue
        if character_id not in set(seq.get("character_ids") or []):
            continue
        assignments = dict(seq.get("wardrobe_assignments") or {})
        assignment = {
            "wardrobe_id": wardrobe_id,
            "layer_variation": _clean(layer, 500),
            "continuity_group_id": group_id,
            "tryon_status": "ready" if cached else "pending",
        }
        if cached:
            assignment["tryon_path"] = cached.get("path")
        assignments[character_id] = assignment
        seq["wardrobe_assignments"] = assignments
    out["sequences"] = {"sequences": sequences}
    return apply_assignments_to_costume_locks(out)


def invalidate_tryons_for_item(bundle: dict[str, Any], wardrobe_id: str) -> dict[str, Any]:
    return _invalidate_tryons(bundle, "item", wardrobe_id)


def invalidate_tryons_for_character(bundle: dict[str, Any], character_id: str) -> dict[str, Any]:
    return _invalidate_tryons(bundle, "character", character_id)


def _invalidate_tryons(bundle: dict[str, Any], source: str, source_id: str) -> dict[str, Any]:
    out = dict(bundle)
    wardrobe = dict(out.get("wardrobe") or empty_wardrobe())
    revisions = dict(wardrobe.get("tryon_revisions") or {})
    revisions[f"{source}:{source_id}"] = uuid4().hex
    wardrobe["tryon_revisions"] = revisions
    field = "character_id" if source == "character" else "wardrobe_id"
    wardrobe["tryons"] = [row for row in wardrobe.get("tryons", []) if row.get(field) != source_id]
    sequences = [dict(seq) for seq in (out.get("sequences") or {}).get("sequences") or []]
    for seq in sequences:
        assignments = dict(seq.get("wardrobe_assignments") or {})
        for cid, value in assignments.items():
            assignment = dict(value or {})
            target = cid if source == "character" else assignment.get("wardrobe_id")
            if target == source_id:
                _clear_tryon(assignment)
                assignments[cid] = assignment
        seq["wardrobe_assignments"] = assignments
    out["wardrobe"] = wardrobe
    out["sequences"] = {"sequences": sequences}
    return apply_assignments_to_costume_locks(out)


def generate_item_image(project_id: str, bundle: dict[str, Any], wardrobe_id: str, provider: str | None = None, force: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    from storyboard.image_providers import generate_with_fallback
    from storyboard.prepro_store import assets_dir

    out = ensure_wardrobe_catalog(bundle)
    items = list((out.get("wardrobe") or {}).get("items") or [])
    item = next((row for row in items if row.get("id") == wardrobe_id), None)
    if not item:
        raise KeyError("Wardrobe item not found")
    existing = _clean(item.get("image_path"), 500)
    if existing and (assets_dir(project_id) / existing).is_file() and not force:
        return out, {"status": "cached", "wardrobe_id": wardrobe_id, "path": existing}
    prompt = (
        "Professional film costume department wardrobe catalog photograph. Show exactly one complete "
        "coordinated costume as a clean garment flat-lay or invisible-mannequin presentation, front view, "
        "neutral light gray seamless background, accurate colors and materials, no person, no face, no text, "
        "no logo, no collage. Garments: " + _clean(item.get("garment_description"))
    )
    if item.get("accessories"):
        prompt += ". Accessories arranged beside the clothing: " + _clean(item.get("accessories"))
    preferred_provider = (
        provider
        or (bundle.get("aesthetic") or {}).get("selected_image_model")
        or os.environ.get("PREPRO_DEFAULT_IMAGE_PROVIDER", "auto")
    )
    raw, used, errors = generate_with_fallback(
        prompt, preferred=preferred_provider, project_id=project_id,
        shot_id=f"wardrobe-item-{wardrobe_id}", allow_cursor=False,
    )
    rel = f"wardrobe/items/{wardrobe_id}.png"
    path = assets_dir(project_id) / rel
    atomic_bytes(path, raw)
    item.update({"image_path": rel, "image_status": "ready", "image_provider": used, "image_generated_at": utc_now()})
    out["wardrobe"]["items"] = items
    out = invalidate_tryons_for_item(out, wardrobe_id)
    return out, {"status": "ready", "wardrobe_id": wardrobe_id, "path": rel, "provider": used, "fallback_errors": errors, "prompt": prompt}


def tryon_portrait(project_id: str, character: dict[str, Any]) -> str | None:
    """Use the same active identity for the fitting preview and provider input."""
    from storyboard.character_profiles import approved_profile_primary_path
    from storyboard.prepro_store import assets_dir

    root = assets_dir(project_id)
    return approved_profile_primary_path(project_id, character) or next(
        (path for path in character.get("likeness_paths") or [] if (root / path).is_file()), None
    )


def generate_tryon_image(project_id: str, bundle: dict[str, Any], sequence_id: str, character_id: str, provider: str | None = None, force: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    from storyboard.image_providers import generate_with_fallback
    from storyboard.prepro_store import assets_dir

    out = ensure_wardrobe_catalog(bundle)
    sequences = list((out.get("sequences") or {}).get("sequences") or [])
    seq = next((row for row in sequences if row.get("id") == sequence_id), None)
    if not seq:
        raise KeyError("Sequence not found")
    assignment = dict((seq.get("wardrobe_assignments") or {}).get(character_id) or {})
    wid = str(assignment.get("wardrobe_id") or "")
    item = next((row for row in ((out.get("wardrobe") or {}).get("items") or []) if row.get("id") == wid), None)
    char = next((row for row in ((out.get("bible") or {}).get("characters") or []) if row.get("id") == character_id), None)
    if not item or not char:
        raise KeyError("Wardrobe assignment or character not found")
    wardrobe = dict(out.get("wardrobe") or empty_wardrobe())
    key = _tryon_key(character_id, wid, assignment.get("layer_variation") or "", wardrobe=wardrobe)
    likeness = tryon_portrait(project_id, char)
    if not likeness:
        raise ValueError(f"Add a likeness image or approved profile for {char.get('name') or character_id} before virtual try-on.")
    if not item.get("image_path") or not (assets_dir(project_id) / str(item["image_path"])).is_file():
        raise ValueError("Generate or upload the selected wardrobe item image before virtual try-on.")
    cached = next((row for row in (wardrobe.get("tryons") or []) if row.get("key") == key and row.get("status") == "ready"), None)
    if cached and not force and (assets_dir(project_id) / str(cached.get("path"))).is_file():
        return assign_item(out, sequence_id, character_id, wid, assignment.get("layer_variation") or ""), {**cached, "status": "cached"}
    refs = [(assets_dir(project_id) / str(likeness)).read_bytes()]
    refs.append((assets_dir(project_id) / str(item["image_path"])).read_bytes())
    prompt = (
        f"Virtual film costume fitting for {char.get('name') or character_id}. Image 1 is authoritative face "
        "identity only: preserve facial geometry, age, complexion, and hair; do not copy its clothing, pose, "
        "expression, jewelry, lighting, or background. "
    )
    prompt += "Image 2 is the authoritative wardrobe catalog reference; reproduce its garments, colors, materials, and accessories exactly. "
    prompt += (
        "Create one neutral full-body or three-quarter studio wardrobe plate, relaxed natural stance, arms visible, "
        "plain light gray seamless background, even fitting-room light, realistic anatomy, no text, no logo, no collage. "
        "Exact wardrobe: " + _costume_text(item, assignment.get("layer_variation") or "")
    )
    preferred_provider = (
        provider
        or (bundle.get("aesthetic") or {}).get("selected_image_model")
        or os.environ.get("PREPRO_DEFAULT_IMAGE_PROVIDER", "auto")
    )
    raw, used, errors = generate_with_fallback(
        prompt, refs, preferred=preferred_provider, project_id=project_id,
        shot_id=f"wardrobe-tryon-{key}", allow_cursor=False, require_references=True,
    )
    rel = f"wardrobe/tryons/{key}.png"
    path = assets_dir(project_id) / rel
    atomic_bytes(path, raw)
    row = {
        "key": key, "character_id": character_id, "wardrobe_id": wid,
        "layer_variation": assignment.get("layer_variation") or "", "path": rel,
        "status": "ready", "accepted": True, "provider": used,
        "generated_at": utc_now(), "accepted_at": utc_now(),
    }
    tryons = [r for r in (wardrobe.get("tryons") or []) if r.get("key") != key]
    tryons.append(row)
    wardrobe["tryons"] = tryons
    out["wardrobe"] = wardrobe
    for scene in sequences:
        current = dict((scene.get("wardrobe_assignments") or {}).get(character_id) or {})
        if current.get("wardrobe_id") != wid or _clean(current.get("layer_variation")) != _clean(assignment.get("layer_variation")):
            continue
        assignments = dict(scene.get("wardrobe_assignments") or {})
        current.pop("tryon_error", None)
        current.update({"tryon_path": rel, "tryon_status": "ready"})
        assignments[character_id] = current
        scene["wardrobe_assignments"] = assignments
    out["sequences"] = {"sequences": sequences}
    out = apply_assignments_to_costume_locks(out)
    return out, {"status": "ready", **row, "fallback_errors": errors, "prompt": prompt}
