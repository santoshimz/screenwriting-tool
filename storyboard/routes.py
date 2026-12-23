"""Storyboard / pre-production APIs."""
from __future__ import annotations

import json
import os
import re
import threading
from functools import wraps
from inspect import signature
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from writing.draft_store import (
    read_draft,
    validate_project_id,
    write_draft,
)
from writing.screenplay_import import import_pdf_bytes
from storyboard.prepro_store import project_write_lock
from storyboard.wardrobe import invalidate_tryons_for_character, tryon_portrait
from storyboard.execution_dump import (
    begin_stage,
    bundle_changes,
    dump_bundle_step,
    dump_stage,
    playbook_layers,
    playbooks,
    snapshot,
    write_prompt_texts,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
CODEX_IMPORT_ROOT = (ROOT_DIR / "output").resolve()
MAX_IMPORT_PDF_BYTES = 35 * 1024 * 1024

router = APIRouter(tags=["storyboard"])

_PROFILE_LOCKS: dict[str, threading.RLock] = {}
_EXPORT_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _profile_project_lock(project_id: str) -> threading.RLock:
    """Keep profile approval and deletion out of an in-flight regeneration."""
    with _LOCKS_GUARD:
        return _PROFILE_LOCKS.setdefault(project_id, threading.RLock())


def _export_project_lock(project_id: str) -> threading.RLock:
    """Serialize video exports per project without holding project_write_lock during ffmpeg."""
    with _LOCKS_GUARD:
        return _EXPORT_LOCKS.setdefault(project_id, threading.RLock())


def _serialize_by_project(lock_for):
    def decorate(func):
        params = signature(func)

        @wraps(func)
        def locked(*args, **kwargs):
            project_id = params.bind(*args, **kwargs).arguments["project_id"]
            with lock_for(project_id.strip()):
                return func(*args, **kwargs)

        return locked

    return decorate


_serialize_project_mutation = _serialize_by_project(project_write_lock)
_serialize_profile_mutation = _serialize_by_project(_profile_project_lock)
_serialize_export = _serialize_by_project(_export_project_lock)


def _require_project_id(project_id: str | None) -> str:
    if not project_id or not str(project_id).strip():
        raise HTTPException(
            status_code=400,
            detail="Missing project_id (query parameter).",
        )
    try:
        pid = validate_project_id(str(project_id).strip())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    from storyboard.prepro_store import set_active_project

    set_active_project(pid)
    return pid


def _load_style_templates() -> list[dict[str, Any]]:
    from storyboard.prepro_store import list_style_templates

    return list_style_templates()


def _ui_payload(project_id: str, bundle: dict[str, Any]) -> dict[str, Any]:
    from storyboard.cost_audit import latest_report
    from storyboard.generation_pipeline import generation_call_plan
    from storyboard.story_analysis import story_review

    styles = _load_style_templates()
    custom = (bundle.get("aesthetic") or {}).get("custom")
    if custom:
        styles = [s for s in styles if s.get("kind") != "custom"] + [custom]
    aes = bundle.get("aesthetic") or {}
    bible = bundle.get("bible") or {}
    from storyboard.generation_policy import still_has_drawn_dialogue

    seqs = (bundle.get("sequences") or {}).get("sequences") or []
    shots = [
        {**s, "caption_in_still": still_has_drawn_dialogue(bundle, s)}
        for s in (bundle.get("shot_plan") or {}).get("shots") or []
    ]
    prompts = (bundle.get("prompts") or {}).get("by_shot") or {}
    verify = (bundle.get("verify") or {}).get("by_shot") or {}
    first_shot = shots[0]["id"] if shots else None
    prompt_preview = {
        "shot_id": first_shot,
        "text": (prompts.get(first_shot) or {}).get("prompt") or "",
    }
    verify_demo = None
    if first_shot and first_shot in verify:
        verify_demo = verify[first_shot]
    elif first_shot and first_shot in prompts:
        verify_demo = {
            "shot_id": first_shot,
            "attempt": 0,
            "max_attempts": 5,
            "model": aes.get("selected_image_model")
            or os.environ.get("PREPRO_DEFAULT_IMAGE_PROVIDER", "auto"),
            "items": (prompts.get(first_shot) or {}).get("checklist") or [],
        }
    wardrobe = dict(bundle.get("wardrobe") or {})
    wardrobe_items = []
    for item in wardrobe.get("items") or []:
        row = dict(item)
        if row.get("image_path"):
            row["image_url"] = f"/api/prepro/asset?project_id={project_id}&path={row['image_path']}"
        wardrobe_items.append(row)
    wardrobe_tryons = []
    for item in wardrobe.get("tryons") or []:
        row = dict(item)
        if row.get("path"):
            row["url"] = f"/api/prepro/asset?project_id={project_id}&path={row['path']}"
        wardrobe_tryons.append(row)
    wardrobe_payload = {**wardrobe, "items": wardrobe_items, "tryons": wardrobe_tryons}
    return {
        "phase": 1,
        "fixture": False,
        "project_id": project_id,
        "project_title": None,
        "note": "Computed from screenplay draft via playbooks.",
        "selected_style_template_id": aes.get("style_template_id") or "96",
        "selected_image_model": aes.get("selected_image_model")
        or os.environ.get("PREPRO_DEFAULT_IMAGE_PROVIDER", "auto"),
        "selected_lut_id": aes.get("lut_id") or "none",
        "image_models": [
            {
                "id": "auto",
                "label": "Auto (OpenAI → Gemini → Grok → Pollinations → Cursor)",
                "enabled": True,
            },
            {"id": "openai", "label": "OpenAI", "enabled": True},
            {"id": "grok", "label": "Grok (xAI Imagine)", "enabled": True},
            {"id": "pollinations", "label": "Pollinations (free fallback)", "enabled": True},
            {
                "id": "cursor",
                "label": "Cursor GenerateImage (agent fallback)",
                "enabled": True,
            },
            {"id": "gemini", "label": "Gemini (Nano Banana 3)", "enabled": True},
        ],
        "shot_vocab": _shot_vocab(),
        "luts": _list_luts(),
        "characters": _enrich_characters(project_id, bible.get("characters") or []),
        "locations": bible.get("locations") or [],
        "sequences": _enrich_sequences(project_id, bundle, seqs),
        "shots": shots,
        "continuity_locks": (bundle.get("continuity") or {}).get("locks") or [],
        "style_templates": styles,
        "prompt_preview": prompt_preview,
        "prompts_by_shot": prompts,
        "verify_demo": verify_demo,
        "verify_by_shot": verify,
        "production_board": bundle.get("production_board") or {},
        "assemble": bundle.get("assemble") or {},
        "assets": _list_assets(project_id, shots),
        "cost_audit": latest_report(project_id),
        "story_review": story_review(project_id),
        "generation_call_plan": generation_call_plan(2),
        "aesthetic": aes,
        "look_moods": [
            {"id": "cinematic", "label": "Cinematic drama"},
            {"id": "noir", "label": "Noir"},
            {"id": "warm_nostalgia", "label": "Warm nostalgia"},
            {"id": "daylight_realism", "label": "Daylight realism"},
        ],
        "look_ref_paths": list(aes.get("look_ref_paths") or []),
        "look_ref_urls": [
            f"/api/prepro/asset?project_id={project_id}&path={p}"
            for p in (aes.get("look_ref_paths") or [])
            if isinstance(p, str)
        ],
        "look_detail_summary": aes.get("look_detail_summary") or "",
        "look_detail_clauses": list(aes.get("look_detail_clauses") or []),
        "look_detail_status": aes.get("look_detail_status"),
        "storyboard_sync": _read_storyboard_sync(project_id),
        "wardrobe": wardrobe_payload,
        "google_image_search": _google_image_search_status(),
    }


def _google_image_search_status() -> dict[str, Any]:
    try:
        from storyboard.image_search import cse_configured

        return {"configured": cse_configured()}
    except Exception:
        return {"configured": False}


def _read_storyboard_sync(project_id: str) -> dict[str, Any] | None:
    from storyboard.prepro_store import assets_dir

    path = assets_dir(project_id) / "STORYBOARD_SYNC.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _list_luts() -> list[dict[str, Any]]:
    from storyboard.prepro_store import load_playbook

    data = load_playbook("luts.json")
    return list(data.get("luts") or [])


def _lut_by_id(lut_id: str | None) -> dict[str, Any] | None:
    lid = (lut_id or "none").strip() or "none"
    for lut in _list_luts():
        if lut.get("id") == lid:
            return lut
    return {"id": "none", "name": "None"}


def _shot_vocab() -> dict[str, Any]:
    from storyboard.prepro_store import load_playbook

    vocab = load_playbook("cinematic_shot_vocab.json")
    lenses = load_playbook("lenses.json")
    lens_vals = sorted(
        {
            int(v)
            for v in (lenses.get("defaults") or {}).values()
            if isinstance(v, (int, float))
        }
        | {
            int(v)
            for by in (lenses.get("by_space") or {}).values()
            for v in (by or {}).values()
            if isinstance(v, (int, float))
        }
    )
    if not lens_vals:
        lens_vals = [18, 24, 28, 35, 40, 50, 60, 85, 100]
    return {
        "shot_sizes": vocab.get("shot_sizes") or [],
        "shot_size_glossary": vocab.get("shot_size_glossary") or {},
        "angles": vocab.get("angles") or [],
        "movements": vocab.get("movements") or [],
        "coverage": vocab.get("coverage") or [],
        "lenses_mm": lens_vals,
    }


def _enrich_characters(project_id: str, characters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from storyboard.character_profiles import PROFILE_VIEWS, is_profile_stale
    from storyboard.prepro_store import assets_dir

    root = assets_dir(project_id)
    resolved_root = root.resolve()
    out: list[dict[str, Any]] = []
    for c in characters:
        row = dict(c)
        urls: list[str] = []
        paths = list(row.get("likeness_paths") or [])
        valid_paths: list[str] = []
        for rel in paths:
            rel_n = str(rel).replace("\\", "/").lstrip("/")
            if ".." in rel_n.split("/"):
                continue
            full = (root / rel_n).resolve()
            if not full.is_relative_to(resolved_root) or not full.is_file():
                continue
            valid_paths.append(rel_n)
            urls.append(f"/api/prepro/asset?project_id={project_id}&path={rel_n}")
        row["likeness_paths"] = valid_paths
        row["likeness_urls"] = urls
        portrait = tryon_portrait(project_id, row)
        row["tryon_portrait_url"] = f"/api/prepro/asset?project_id={project_id}&path={portrait}" if portrait else None
        raw_profile = row.get("profile")
        if isinstance(raw_profile, dict):
            profile = dict(raw_profile)
            views = dict(profile.get("views") or {})
            clean_views: dict[str, Any] = {}
            view_urls: dict[str, str] = {}
            cid = str(row.get("id") or "")
            for view_name in PROFILE_VIEWS:
                entry = views.get(view_name)
                if not isinstance(entry, dict):
                    continue
                rel_p = str(entry.get("path") or "").replace("\\", "/").lstrip("/")
                if ".." in rel_p.split("/") or (cid and not rel_p.startswith(f"profiles/{cid}/")):
                    continue
                full_p = (root / rel_p).resolve()
                if not full_p.is_relative_to(resolved_root) or not full_p.is_file():
                    continue
                clean_views[view_name] = dict(entry)
                view_urls[view_name] = f"/api/prepro/asset?project_id={project_id}&path={rel_p}"
            profile["views"] = clean_views
            profile["view_urls"] = view_urls
            profile["stale"] = is_profile_stale(project_id, row)
            row["profile"] = profile
        from storyboard.voice_registry import public_voice

        row["voice"] = public_voice(project_id, dict(row.get("voice") or {}))
        out.append(row)
    return out


def _enrich_sequences(
    project_id: str, bundle: dict[str, Any], sequences: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    from storyboard.scene_wardrobe import enrich_sequence_wardrobe_fields

    locs = {
        loc.get("id"): loc
        for loc in ((bundle.get("bible") or {}).get("locations") or [])
    }
    chars = list((bundle.get("bible") or {}).get("characters") or [])
    out: list[dict[str, Any]] = []
    for seq in sequences:
        loc = locs.get(seq.get("location_id"))
        row = enrich_sequence_wardrobe_fields(seq, characters=chars, location=loc)
        row["look_ref_urls"] = [
            f"/api/prepro/asset?project_id={project_id}&path={p}"
            for p in (row.get("look_ref_paths") or [])
            if isinstance(p, str)
        ]
        out.append(row)
    return out


def _list_assets(project_id: str, shots: list[dict[str, Any]]) -> dict[str, Any]:
    from storyboard.prepro_store import list_project_assets, read_bundle

    assets = list_project_assets(project_id, shots)
    bible = read_bundle(project_id).get("bible") or {}
    likeness_rows = []
    for c in _enrich_characters(project_id, bible.get("characters") or []):
        for i, url in enumerate(c.get("likeness_urls") or []):
            likeness_rows.append(
                {
                    "character_id": c.get("id"),
                    "name": c.get("name"),
                    "actor": c.get("likeness_actor") or c.get("actor_name"),
                    "path": (c.get("likeness_paths") or [None])[i],
                    "url": url,
                }
            )
    assets["likeness"] = likeness_rows
    return assets


class CharacterUpdateBody(BaseModel):
    visual_desc: str | None = None
    notes: str | None = None
    likeness_actor: str | None = None
    actor_name: str | None = None
    name: str | None = None


class CharacterCreateBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    likeness_actor: str | None = None
    actor_name: str | None = None
    notes: str | None = None


def _character_slug(name: str) -> str:
    from storyboard.prepro_compute import character_slug

    return character_slug(name)


@router.put("/api/prepro/character")
@_serialize_project_mutation
def api_prepro_character_update(
    body: CharacterUpdateBody,
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.prepro_store import read_bundle, write_bundle

    bundle = read_bundle(pid)
    bible = dict(bundle.get("bible") or {})
    chars = list(bible.get("characters") or [])
    found = None
    for c in chars:
        if c.get("id") == character_id:
            if body.visual_desc is not None:
                c["visual_desc"] = body.visual_desc.strip()
                c.pop("profile_auto_desc", None)
            if body.notes is not None:
                c["notes"] = body.notes.strip()
            actor = body.likeness_actor if body.likeness_actor is not None else body.actor_name
            if actor is not None:
                c["likeness_actor"] = actor.strip()
                c["actor_name"] = actor.strip()
            if body.name is not None:
                new_name = re.sub(r"\s+", " ", body.name.strip()).upper()
                if not new_name:
                    raise HTTPException(status_code=400, detail="Name required.")
                if any(
                    (x.get("name") or "").upper() == new_name and x.get("id") != character_id
                    for x in chars
                ):
                    raise HTTPException(status_code=409, detail="A character with that name already exists.")
                c["name"] = new_name
            found = c
            break
    if not found:
        raise HTTPException(status_code=404, detail="Character not found.")
    bible["characters"] = chars
    bundle["bible"] = bible
    write_bundle(pid, bundle)
    payload = _ui_payload(pid, read_bundle(pid))
    return {"ok": True, "character": next(c for c in payload["characters"] if c["id"] == character_id), "characters": payload["characters"]}


@router.post("/api/prepro/character")
@_serialize_project_mutation
def api_prepro_character_create(
    body: CharacterCreateBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    """Add a cast member manually (survives recompute via manual flag)."""
    pid = _require_project_id(project_id)
    from storyboard.prepro_store import SAFE_NAME, read_bundle, write_bundle

    name = re.sub(r"\s+", " ", (body.name or "").strip()).upper()
    if not name:
        raise HTTPException(status_code=400, detail="Name required.")
    cid = f"char_{_character_slug(name)}"
    if not SAFE_NAME.match(cid):
        raise HTTPException(status_code=400, detail="Invalid character name.")

    bundle = read_bundle(pid)
    bible = dict(bundle.get("bible") or {})
    chars = list(bible.get("characters") or [])
    if any((c.get("name") or "").upper() == name or c.get("id") == cid for c in chars):
        raise HTTPException(status_code=409, detail="Character already exists.")

    actor = (body.likeness_actor or body.actor_name or "").strip()
    row = {
        "id": cid,
        "name": name,
        "aliases": [],
        "dialogue_count": 0,
        "sequence_ids": [],
        "scene_count": 0,
        "likeness_paths": [],
        "notes": (body.notes or "").strip(),
        "physics_profile": {"hands": 2, "default_posture": "standing"},
        "visual_desc": "",
        "manual": True,
        "likeness_actor": actor,
        "actor_name": actor,
    }
    chars.append(row)
    bible["characters"] = chars
    bundle["bible"] = bible
    write_bundle(pid, bundle)
    payload = _ui_payload(pid, read_bundle(pid))
    character = next(c for c in payload["characters"] if c["id"] == cid)
    return {"ok": True, "character": character, "characters": payload["characters"]}


@router.delete("/api/prepro/character")
@_serialize_project_mutation
def api_prepro_character_delete(
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
) -> dict[str, Any]:
    """Remove a cast member from the bible and strip them from sequence/shot cast lists."""
    pid = _require_project_id(project_id)
    from storyboard.prepro_store import SAFE_NAME, read_bundle, write_bundle

    if not SAFE_NAME.match(character_id):
        raise HTTPException(status_code=400, detail="Invalid character id.")

    bundle = read_bundle(pid)
    bible = dict(bundle.get("bible") or {})
    chars = list(bible.get("characters") or [])
    removed = next((c for c in chars if c.get("id") == character_id), None)
    if not removed:
        raise HTTPException(status_code=404, detail="Character not found.")
    from storyboard.elevenlabs_client import ElevenLabsError
    from storyboard.voice_registry import VoiceError, forget_character

    try:
        forget_character(pid, removed)
    except (VoiceError, ElevenLabsError) as exc:
        raise HTTPException(status_code=409, detail=f"Character kept: {exc}") from exc
    bundle = invalidate_tryons_for_character(bundle, character_id)
    bible["characters"] = [c for c in chars if c.get("id") != character_id]
    bundle["bible"] = bible

    seqs = list((bundle.get("sequences") or {}).get("sequences") or [])
    for seq in seqs:
        ids = [i for i in (seq.get("character_ids") or []) if i != character_id]
        seq["character_ids"] = ids
        seq["cast_count"] = len(ids)
        (seq.get("wardrobe_assignments") or {}).pop(character_id, None)
        (seq.get("costume_by_character") or {}).pop(character_id, None)
    bundle["sequences"] = {"sequences": seqs}

    shots = list((bundle.get("shot_plan") or {}).get("shots") or [])
    for shot in shots:
        shot["character_ids"] = [i for i in (shot.get("character_ids") or []) if i != character_id]
    if "shot_plan" in bundle or shots:
        bundle["shot_plan"] = {"shots": shots}

    write_bundle(pid, bundle)
    payload = _ui_payload(pid, read_bundle(pid))
    return {
        "ok": True,
        "deleted": character_id,
        "characters": payload["characters"],
        "wardrobe": payload["wardrobe"],
        "sequences": payload["sequences"],
        "shots": payload["shots"],
    }


@_serialize_project_mutation
def _save_likeness_image(project_id: str, character_id: str, raw: bytes) -> dict[str, Any]:
    """Normalize bytes with Pillow, write likeness asset, update bible. Raises HTTPException."""
    pid = project_id
    import io
    import uuid

    from PIL import Image
    from storyboard.prepro_store import SAFE_NAME, assets_dir, read_bundle, write_bundle

    if not SAFE_NAME.match(character_id):
        raise HTTPException(status_code=400, detail="Invalid character id.")
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 12MB).")
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    dest_dir = assets_dir(pid) / "likeness" / character_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex[:12]}.png"
    dest = dest_dir / name
    img.save(dest, format="PNG")
    rel = f"likeness/{character_id}/{name}"

    bundle = read_bundle(pid)
    bible = dict(bundle.get("bible") or {})
    chars = list(bible.get("characters") or [])
    found = False
    for c in chars:
        if c.get("id") == character_id:
            paths = list(c.get("likeness_paths") or [])
            previous_portrait = tryon_portrait(pid, c)
            paths.append(rel)
            c["likeness_paths"] = paths
            if previous_portrait != tryon_portrait(pid, c):
                bundle = invalidate_tryons_for_character(bundle, character_id)
            found = True
            break
    if not found:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=404, detail="Character not found.")
    bible["characters"] = chars
    bundle["bible"] = bible
    from storyboard.prepro_compute import rebuild_all_prompts

    bundle = rebuild_all_prompts(bundle)
    write_bundle(pid, bundle)
    payload = _ui_payload(pid, read_bundle(pid))
    character = next(c for c in payload["characters"] if c["id"] == character_id)
    return {
        "ok": True,
        "path": rel,
        "url": f"/api/prepro/asset?project_id={pid}&path={rel}",
        "character": character,
        "characters": payload["characters"],
        "assets": payload["assets"],
    }


@router.post("/api/prepro/character/likeness")
def api_prepro_character_likeness_upload(
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    content_type = (file.content_type or "").lower()
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload must be an image.")
    raw = file.file.read(12 * 1024 * 1024 + 1)
    return _save_likeness_image(pid, character_id, raw)


class LikenessSearchBody(BaseModel):
    query: str = Field(..., min_length=2, max_length=200)
    num: int = Field(default=10, ge=1, le=10)


class LikenessApplySearchBody(BaseModel):
    session_id: str = Field(..., min_length=16, max_length=64)
    result_id: str = Field(..., min_length=4, max_length=64)


@router.post("/api/prepro/character/likeness/search")
def api_prepro_character_likeness_search(
    body: LikenessSearchBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    _require_project_id(project_id)
    from storyboard.image_search import search_google_images

    try:
        return search_google_images(body.query, num=body.num)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/api/prepro/character/likeness/from-search")
def api_prepro_character_likeness_from_search(
    body: LikenessApplySearchBody,
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.image_search import download_public_image, resolve_search_result_url

    try:
        image_url = resolve_search_result_url(body.session_id, body.result_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    try:
        raw = download_public_image(image_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return _save_likeness_image(pid, character_id, raw)


@router.delete("/api/prepro/character/likeness")
@_serialize_project_mutation
def api_prepro_character_likeness_delete(
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
    path: str = Query(..., min_length=1, max_length=512),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.prepro_store import assets_dir, read_bundle, write_bundle

    rel = path.replace("\\", "/").lstrip("/")
    if ".." in rel.split("/") or not rel.startswith(f"likeness/{character_id}/"):
        raise HTTPException(status_code=400, detail="Invalid likeness path.")
    full = (assets_dir(pid) / rel).resolve()
    root = assets_dir(pid).resolve()
    bundle = read_bundle(pid)
    bible = dict(bundle.get("bible") or {})
    chars = list(bible.get("characters") or [])
    for c in chars:
        if c.get("id") == character_id:
            if rel not in (c.get("likeness_paths") or []):
                raise HTTPException(status_code=404, detail="Likeness not found.")
            previous_portrait = tryon_portrait(pid, c)
            c["likeness_paths"] = [p for p in c["likeness_paths"] if p != rel]
            if previous_portrait != tryon_portrait(pid, c):
                bundle = invalidate_tryons_for_character(bundle, character_id)
            break
    else:
        raise HTTPException(status_code=404, detail="Character not found.")
    bible["characters"] = chars
    bundle["bible"] = bible
    from storyboard.prepro_compute import rebuild_all_prompts

    bundle = rebuild_all_prompts(bundle)
    write_bundle(pid, bundle)
    if full.is_relative_to(root) and full.is_file():
        full.unlink()
    payload = _ui_payload(pid, read_bundle(pid))
    return {
        "ok": True,
        "characters": payload["characters"],
        "assets": payload["assets"],
    }


class CharacterProfileGenerateBody(BaseModel):
    mode: Literal["auto", "photo_anchored", "script_to_face"] = "auto"
    views: list[Literal["front", "three_quarter", "profile"]] | None = None
    provider: str | None = None
    force: bool = False


@router.post("/api/prepro/character/profile/generate")
@_serialize_profile_mutation
def api_prepro_character_profile_generate(
    body: CharacterProfileGenerateBody,
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.character_profiles import generate_character_profile, is_profile_stale, prune_profile_revisions
    from storyboard.generation_policy import atomic_bytes
    from storyboard.prepro_store import assets_dir
    from storyboard.cost_audit import audit_scope, build_report, finish_run, start_run
    from storyboard.image_providers import ImageProviderError
    from storyboard.prepro_store import SAFE_NAME, read_bundle, write_bundle

    if not SAFE_NAME.match(character_id):
        raise HTTPException(status_code=400, detail="Invalid character id.")
    run_id = start_run(pid, {"label": f"character profile {character_id}", "scope": "cast_profile", "target_count": len(body.views or (1, 2, 3))})["run_id"]
    try:
        with project_write_lock(pid):
            snapshot = read_bundle(pid)
        staged_files = {}
        with audit_scope(project_id=pid, run_id=run_id):
            _, result = generate_character_profile(
                pid,
                snapshot,
                character_id,
                mode=body.mode,
                views=body.views,
                provider=body.provider,
                force=body.force,
                staged_files=staged_files,
            )
        # Keep unrelated edits made while the provider was running.
        with project_write_lock(pid):
            latest = read_bundle(pid)
            character = next((row for row in latest["bible"]["characters"] if row["id"] == character_id), None)
            if character is None:
                raise KeyError("Character removed during generation")
            original = next(row for row in snapshot["bible"]["characters"] if row["id"] == character_id)
            identity_fields = ["name", "likeness_actor", "actor_name", "profile"]
            if result["mode"] == "script_to_face":
                identity_fields.extend(("visual_desc", "script_desc", "notes"))
            identity_changed = any(original.get(key) != character.get(key) for key in identity_fields)
            if identity_changed or is_profile_stale(pid, {**character, "profile": result["profile"]}):
                raise HTTPException(status_code=409, detail="Character identity changed during generation. Refresh and regenerate.")
            for rel, raw in staged_files.items():
                atomic_bytes(assets_dir(pid) / rel, raw)
            character["profile"] = result["profile"]
            write_bundle(pid, latest)
            prune_profile_revisions(pid, character)
        finish_run(pid, run_id, "completed")
    except KeyError as exc:
        finish_run(pid, run_id, "error")
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        finish_run(pid, run_id, "error")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImageProviderError as exc:
        finish_run(pid, run_id, "error")
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception:
        finish_run(pid, run_id, "error")
        raise
    payload = _ui_payload(pid, read_bundle(pid))
    character = next((c for c in payload["characters"] if c["id"] == character_id), None)
    return {
        "ok": True,
        "result": result,
        "profile": (character or {}).get("profile"),
        "character": character,
        "characters": payload["characters"],
        "audit": build_report(pid, run_id),
    }


@router.post("/api/prepro/character/profile/approve")
@_serialize_profile_mutation
@_serialize_project_mutation
def api_prepro_character_profile_approve(
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
    revision: str = "",
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.character_profiles import approve_character_profile, prune_profile_revisions
    from storyboard.prepro_compute import rebuild_all_prompts
    from storyboard.prepro_store import SAFE_NAME, read_bundle, write_bundle

    if not SAFE_NAME.match(character_id):
        raise HTTPException(status_code=400, detail="Invalid character id.")
    try:
        bundle = read_bundle(pid)
        character = next((row for row in bundle["bible"]["characters"] if row["id"] == character_id), None)
        if character is None:
            raise KeyError("Character not found")
        profile = character.get("profile") or {}
        if revision != profile.get("revision", ""):
            raise HTTPException(status_code=409, detail="Profile changed. Refresh and review the new portraits before approving.")
        bundle, result = approve_character_profile(pid, bundle, character_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    bundle = rebuild_all_prompts(bundle)
    write_bundle(pid, bundle)
    prune_profile_revisions(pid, {**character, "profile": result["profile"]})
    payload = _ui_payload(pid, read_bundle(pid))
    character = next((c for c in payload["characters"] if c["id"] == character_id), None)
    return {
        "ok": True,
        "result": result,
        "profile": (character or {}).get("profile"),
        "character": character,
        "characters": payload["characters"],
        "wardrobe": payload["wardrobe"],
        "sequences": payload["sequences"],
    }


@router.delete("/api/prepro/character/profile")
@_serialize_profile_mutation
@_serialize_project_mutation
def api_prepro_character_profile_delete(
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.character_profiles import delete_character_profile, remove_profile_assets
    from storyboard.prepro_compute import rebuild_all_prompts
    from storyboard.prepro_store import SAFE_NAME, read_bundle, write_bundle

    if not SAFE_NAME.match(character_id):
        raise HTTPException(status_code=400, detail="Invalid character id.")
    try:
        bundle = delete_character_profile(pid, read_bundle(pid), character_id, defer_cleanup=True)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    bundle = rebuild_all_prompts(bundle)
    write_bundle(pid, bundle)
    remove_profile_assets(pid, character_id)
    payload = _ui_payload(pid, read_bundle(pid))
    character = next((c for c in payload["characters"] if c["id"] == character_id), None)
    return {
        "ok": True,
        "character": character,
        "characters": payload["characters"],
        "wardrobe": payload["wardrobe"],
        "sequences": payload["sequences"],
    }


@router.get("/api/prepro")
@_serialize_project_mutation
def api_prepro_get(project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from writing.draft_store import read_draft
    from storyboard.prepro_store import read_bundle, write_bundle
    from storyboard.wardrobe import reconcile_generated_assets
    from storyboard.generation_repair import reconcile_generation_assets

    bundle = reconcile_generated_assets(pid, read_bundle(pid))
    bundle, _ = reconcile_generation_assets(pid, bundle)
    write_bundle(pid, bundle)
    payload = _ui_payload(pid, bundle)
    draft = read_draft(pid)
    if draft:
        payload["project_title"] = draft.get("title") or payload["project_title"]
    shots = payload.get("shots") or []
    if not shots:
        # empty — client may call compute
        payload["note"] = "No pre-production yet. Click Recompute from script."
    return payload


_DUMP_ENV_PREFIXES = ("PREPRO_", "SCRIPTBOX_", "OPENAI_", "GEMINI_", "GROK_", "GOOGLE_CSE_")
_DUMP_ENV_SECRET_MARKERS = ("KEY", "PASSWORD", "SECRET", "TOKEN")


def _dump_run_config() -> dict[str, Any]:
    """Non-secret runtime switches; key values are reported only as present/absent."""
    from storyboard.offline_mode import offline_mode

    env = {
        name: value
        for name, value in sorted(os.environ.items())
        if name.startswith(_DUMP_ENV_PREFIXES)
        and not any(marker in name for marker in _DUMP_ENV_SECRET_MARKERS)
    }
    keys_present = {
        name: bool((os.environ.get(name) or "").strip())
        for name in ("OPENAI_API_KEY", "XAI_API_KEY", "GROK_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CSE_API_KEY")
    }
    return {"offline": offline_mode(), "keys_present": keys_present, "env": env}


_COMPUTE_PLAYBOOKS = (
    "location_identity.json",
    "story_rules.json",
    "beat_rules.json",
    "cinematic_shot_vocab.json",
    "lenses.json",
    "blocking.json",
    "physics_continuity.json",
    "continuity_locks.json",
    "cinematic_aesthetic.json",
    "prompt_templates.json",
    "codex_prompt_compiler.json",
    "production_clustering.json",
    "scene_plan.json",
)


def _analyze_story(pid: str, draft: dict[str, Any]) -> None:
    """Derive the project's story pack from its script before compute reads the playbooks."""
    from storyboard.story_analysis import ensure_story_pack

    ensure_story_pack(pid, draft)


def _dump_compute(pid: str, draft: dict[str, Any], computed: dict[str, Any]) -> None:
    from storyboard.prepro_compute import attach_orphan_dialogue_cues, flatten_draft

    dump_stage(
        pid,
        "compute_from_draft",
        input=lambda: {
            "run_config": _dump_run_config(),
            "draft": draft,
            "playbook_layers": playbook_layers(_COMPUTE_PLAYBOOKS),
            "playbooks": playbooks(_COMPUTE_PLAYBOOKS),
        },
        output=lambda: {
            "script_elements": attach_orphan_dialogue_cues(flatten_draft(draft)),
            "bundle": computed,
        },
    )


def _dump_scene_summaries(pid: str, before: dict[str, Any], after: dict[str, Any]) -> None:
    from storyboard.scene_summary import summary_request_preview

    seqs_before = list((before.get("sequences") or {}).get("sequences") or [])
    seqs = list((after.get("sequences") or {}).get("sequences") or [])
    dump_stage(
        pid,
        "scene_summaries",
        input=lambda: {"sequences": seqs_before, "summary_request": summary_request_preview(seqs_before)},
        output=lambda: {
            "summaries": [
                {
                    "id": seq.get("id"),
                    "status": seq.get("scene_summary_status"),
                    "summary": seq.get("scene_summary"),
                    "heading": seq.get("scene_heading"),
                }
                for seq in seqs
            ],
            "sequences": seqs,
        },
    )


def _dump_merge(pid: str, previous: dict[str, Any], computed: dict[str, Any], merged: dict[str, Any]) -> None:
    dump_stage(
        pid,
        "merge_preserve_manual",
        input=lambda: {"previous_bundle": previous, "computed_bundle": computed},
        output=lambda: bundle_changes(computed, merged),
    )


@router.post("/api/prepro/compute")
@_serialize_project_mutation
def api_prepro_compute(
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from writing.draft_store import read_draft
    from storyboard.prepro_compute import compute_from_draft
    from storyboard.prepro_store import merge_preserve_manual, read_bundle, write_bundle

    draft = read_draft(pid)
    if draft is None:
        raise HTTPException(status_code=404, detail="No draft for this project.")
    old = read_bundle(pid)
    _analyze_story(pid, draft)
    computed = compute_from_draft(draft, existing_cast=(old.get("bible") or {}).get("characters"))
    _dump_compute(pid, draft, computed)
    from storyboard.scene_summary import apply_scene_heading_summaries

    before = snapshot(computed)
    fresh = apply_scene_heading_summaries(computed, prior_bundle=old, use_ml=True)
    _dump_scene_summaries(pid, before, fresh)
    before = snapshot(fresh)
    merged = merge_preserve_manual(old, fresh)
    _dump_merge(pid, old, before, merged)
    from storyboard.prepro_compute import rebuild_all_prompts
    from storyboard.scene_wardrobe import seed_story_day_arcs_on_bundle
    from storyboard.wardrobe import ensure_wardrobe_catalog

    # Persist day-arc kits on configured arc sequences (force re-lock costumes), then rebuild prompts.
    before_arcs = snapshot(merged)
    merged = seed_story_day_arcs_on_bundle(merged, force=True)
    dump_bundle_step(pid, "seed_story_day_arcs", before_arcs, merged)
    before_catalog = snapshot(merged)
    merged = ensure_wardrobe_catalog(merged)
    dump_bundle_step(pid, "wardrobe_catalog", before_catalog, merged)
    before_prompts = snapshot(merged)
    try:
        merged = rebuild_all_prompts(merged)
    except Exception:
        pass
    dump_bundle_step(pid, "rebuild_prompts", before_prompts, merged, with_prompt_texts=True)
    write_bundle(pid, merged)
    payload = _ui_payload(pid, read_bundle(pid))
    payload["project_title"] = draft.get("title") or "Untitled"
    return payload


class WardrobeAnalyzeBody(BaseModel):
    use_llm: bool = True


class WardrobeAssignBody(BaseModel):
    sequence_id: str = Field(..., min_length=1, max_length=128)
    character_id: str = Field(..., min_length=1, max_length=128)
    wardrobe_id: str = Field(..., min_length=1, max_length=128)
    layer_variation: str = Field(default="", max_length=500)


class WardrobeGenerateBody(BaseModel):
    wardrobe_id: str = Field(..., min_length=1, max_length=128)
    provider: str | None = None
    force: bool = False


class WardrobeTryonBody(BaseModel):
    sequence_id: str = Field(..., min_length=1, max_length=128)
    character_id: str = Field(..., min_length=1, max_length=128)
    provider: str | None = None
    force: bool = False


def _dump_wardrobe_image(pid: str, stage: str, request: dict[str, Any], result: dict[str, Any], run_id: str) -> None:
    from storyboard.cost_audit import build_report
    from storyboard.prepro_store import assets_dir

    out = begin_stage(pid, stage)
    if not out:
        return
    out.input(request=request, prompt=out.file("prompt.txt", str(result.get("prompt") or "")))
    image = assets_dir(pid) / str(result.get("path") or "")
    image_file = (
        out.file("image" + image.suffix, image.read_bytes())
        if result.get("path") and image.is_file()
        else None
    )
    out.output(
        result={k: v for k, v in result.items() if k != "prompt"},
        image=image_file,
        cost_audit=lambda: build_report(pid, run_id),
    )


@router.get("/api/prepro/wardrobe")
@_serialize_project_mutation
def api_prepro_wardrobe_get(
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.prepro_store import read_bundle, write_bundle
    from storyboard.wardrobe import reconcile_generated_assets

    bundle = reconcile_generated_assets(pid, read_bundle(pid))
    write_bundle(pid, bundle)
    payload = _ui_payload(pid, read_bundle(pid))
    return {"ok": True, "wardrobe": payload["wardrobe"], "sequences": payload["sequences"]}


@router.post("/api/prepro/wardrobe/analyze")
@_serialize_project_mutation
def api_prepro_wardrobe_analyze(
    body: WardrobeAnalyzeBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.cost_audit import audit_scope, build_report, finish_run, start_run
    from storyboard.prepro_compute import rebuild_all_prompts
    from storyboard.prepro_store import read_bundle, write_bundle
    from storyboard.wardrobe import analyze_wardrobe_with_llm, ensure_wardrobe_catalog, reconcile_generated_assets

    run_id = start_run(pid, {"label": "wardrobe planning", "scope": "wardrobe", "target_count": 1})["run_id"]
    dump = begin_stage(pid, "wardrobe_analyze")
    try:
        before = snapshot(read_bundle(pid))
        dump.input(request=body.model_dump(), bundle=before)
        with audit_scope(project_id=pid, run_id=run_id, operation="wardrobe_planning", attempt=1):
            if body.use_llm:
                bundle, analysis = analyze_wardrobe_with_llm(reconcile_generated_assets(pid, read_bundle(pid)), dump=dump)
            else:
                bundle = ensure_wardrobe_catalog(reconcile_generated_assets(pid, read_bundle(pid)))
                analysis = {"status": "deterministic", "completed_at": None}
                bundle["wardrobe"]["analysis"] = analysis
        bundle = rebuild_all_prompts(bundle)
        write_bundle(pid, bundle)
        finish_run(pid, run_id, "completed")
        if dump:
            dump.output(
                analysis=analysis,
                **bundle_changes(before, bundle),
                prompt_texts=write_prompt_texts(dump, bundle),
                cost_audit=lambda: build_report(pid, run_id),
            )
    except Exception:
        finish_run(pid, run_id, "error")
        raise
    payload = _ui_payload(pid, read_bundle(pid))
    return {"ok": True, "analysis": analysis, "wardrobe": payload["wardrobe"], "sequences": payload["sequences"], "audit": build_report(pid, run_id)}


@router.put("/api/prepro/wardrobe/assignment")
@_serialize_project_mutation
def api_prepro_wardrobe_assign(
    body: WardrobeAssignBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.prepro_compute import rebuild_all_prompts
    from storyboard.prepro_store import read_bundle, write_bundle
    from storyboard.wardrobe import assign_item

    try:
        bundle = assign_item(read_bundle(pid), body.sequence_id, body.character_id, body.wardrobe_id, body.layer_variation)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    bundle = rebuild_all_prompts(bundle)
    write_bundle(pid, bundle)
    return _ui_payload(pid, read_bundle(pid))


@router.post("/api/prepro/wardrobe/item/generate")
@_serialize_project_mutation
def api_prepro_wardrobe_item_generate(
    body: WardrobeGenerateBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.cost_audit import audit_scope, build_report, finish_run, start_run
    from storyboard.image_providers import ImageProviderError
    from storyboard.prepro_store import read_bundle, write_bundle
    from storyboard.wardrobe import generate_item_image, reconcile_generated_assets

    run_id = start_run(pid, {"label": f"wardrobe item {body.wardrobe_id}", "scope": "wardrobe", "target_count": 1})["run_id"]
    try:
        with audit_scope(project_id=pid, run_id=run_id, operation="wardrobe_item_generation", attempt=1):
            bundle, result = generate_item_image(pid, reconcile_generated_assets(pid, read_bundle(pid)), body.wardrobe_id, body.provider, body.force)
        write_bundle(pid, bundle)
        finish_run(pid, run_id, "completed")
        _dump_wardrobe_image(pid, f"wardrobe_item_{body.wardrobe_id.removeprefix('wardrobe_')}", body.model_dump(), result, run_id)
    except KeyError as exc:
        finish_run(pid, run_id, "error")
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ImageProviderError as exc:
        finish_run(pid, run_id, "error")
        failed = read_bundle(pid)
        for item in (failed.get("wardrobe") or {}).get("items") or []:
            if item.get("id") == body.wardrobe_id:
                item["image_status"] = "error"
                item["last_error"] = str(exc)[:1000]
                break
        write_bundle(pid, failed)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    payload = _ui_payload(pid, read_bundle(pid))
    return {"ok": True, "result": result, "wardrobe": payload["wardrobe"], "sequences": payload["sequences"], "audit": build_report(pid, run_id)}


@router.post("/api/prepro/wardrobe/try-on")
@_serialize_project_mutation
def api_prepro_wardrobe_tryon(
    body: WardrobeTryonBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.cost_audit import audit_scope, build_report, finish_run, start_run
    from storyboard.image_providers import ImageProviderError
    from storyboard.prepro_compute import rebuild_all_prompts
    from storyboard.prepro_store import read_bundle, write_bundle
    from storyboard.wardrobe import generate_tryon_image, reconcile_generated_assets

    run_id = start_run(pid, {"label": f"virtual try-on {body.sequence_id} {body.character_id}", "scope": "wardrobe", "target_count": 1})["run_id"]
    try:
        with audit_scope(project_id=pid, run_id=run_id, operation="wardrobe_tryon_generation", attempt=1):
            bundle, result = generate_tryon_image(pid, reconcile_generated_assets(pid, read_bundle(pid)), body.sequence_id, body.character_id, body.provider, body.force)
        bundle = rebuild_all_prompts(bundle)
        write_bundle(pid, bundle)
        finish_run(pid, run_id, "completed")
        _dump_wardrobe_image(pid, f"wardrobe_tryon_{body.sequence_id}_{body.character_id}", body.model_dump(), result, run_id)
    except (KeyError, ValueError) as exc:
        finish_run(pid, run_id, "error")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImageProviderError as exc:
        finish_run(pid, run_id, "error")
        failed = read_bundle(pid)
        sequences = list((failed.get("sequences") or {}).get("sequences") or [])
        target = next((row for row in sequences if row.get("id") == body.sequence_id), None)
        if target:
            assignments = dict(target.get("wardrobe_assignments") or {})
            assignment = dict(assignments.get(body.character_id) or {})
            assignment["tryon_status"] = "error"
            assignment["tryon_error"] = str(exc)[:1000]
            assignments[body.character_id] = assignment
            target["wardrobe_assignments"] = assignments
            failed["sequences"] = {"sequences": sequences}
            write_bundle(pid, failed)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    payload = _ui_payload(pid, read_bundle(pid))
    return {"ok": True, "result": result, "wardrobe": payload["wardrobe"], "sequences": payload["sequences"], "audit": build_report(pid, run_id)}


@router.post("/api/prepro/wardrobe/item/upload")
@_serialize_project_mutation
def api_prepro_wardrobe_item_upload(
    file: UploadFile = File(...),
    project_id: str = Query(..., min_length=8, max_length=64),
    wardrobe_id: str = Query(..., min_length=1, max_length=128),
) -> dict[str, Any]:
    import io

    from PIL import Image
    from storyboard.generation_policy import atomic_bytes

    pid = _require_project_id(project_id)
    from storyboard.prepro_store import SAFE_NAME, assets_dir, read_bundle, write_bundle
    from storyboard.wardrobe import ensure_wardrobe_catalog, invalidate_tryons_for_item

    if not SAFE_NAME.match(wardrobe_id):
        raise HTTPException(status_code=400, detail="Invalid wardrobe id.")
    limit = 15 * 1024 * 1024
    raw = file.file.read(limit + 1)
    if not raw or len(raw) > limit:
        raise HTTPException(status_code=400, detail="Wardrobe image must be between 1 byte and 15 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            suffix = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}.get(image.format)
            if suffix is None:
                normalized = io.BytesIO()
                image.convert("RGB").save(normalized, format="PNG")
                raw = normalized.getvalue()
                suffix = ".png"
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Invalid wardrobe image.") from exc
    bundle = ensure_wardrobe_catalog(read_bundle(pid))
    item = next((row for row in (bundle.get("wardrobe") or {}).get("items") or [] if row.get("id") == wardrobe_id), None)
    if not item:
        raise HTTPException(status_code=404, detail="Wardrobe item not found.")
    rel = f"wardrobe/items/{wardrobe_id}{suffix}"
    dest = assets_dir(pid) / rel
    atomic_bytes(dest, raw)
    item.update({"image_path": rel, "image_status": "ready", "image_provider": "upload", "image_generated_at": None})
    bundle = invalidate_tryons_for_item(bundle, wardrobe_id)
    write_bundle(pid, bundle)
    payload = _ui_payload(pid, read_bundle(pid))
    return {"ok": True, "wardrobe": payload["wardrobe"], "sequences": payload["sequences"]}


class GenerateBody(BaseModel):
    shot_id: str
    provider: str | None = None
    max_attempts: int = Field(default=5, ge=1, le=5)
    auto_approve: bool = False
    shot_size: str | None = None
    angle: str | None = None
    movement: str | None = None
    coverage: str | None = None
    lens_mm: int | None = None
    repair_from_existing: bool = False
    repair_instructions: str | None = Field(default=None, max_length=2000)
    identity_anchor_shot_id: str | None = Field(default=None, max_length=160)
    geography_anchor_shot_id: str | None = Field(default=None, max_length=160)
    identity_only_references: bool = False
    content_safe_center_crop_authorized: bool = False
    audit_run_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")


class AuditStartBody(BaseModel):
    label: str = Field(default="storyboard generation", max_length=160)
    scope: str = Field(default="all scenes", max_length=160)
    provider: str = Field(default="auto", max_length=40)
    target_count: int = Field(default=0, ge=0)


class AuditFinishBody(BaseModel):
    run_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
    status: str = Field(default="completed", pattern=r"^(completed|stopped|error)$")


class LookExtractBody(BaseModel):
    url: str = Field(..., min_length=8, max_length=500)
    movie_name: str = ""
    mood: str | None = None
    interval_seconds: float | None = Field(default=None, ge=0.5)


class LookExtractMoreBody(BaseModel):
    session_id: str = Field(..., min_length=16, max_length=64)


class LookApplySelectionBody(BaseModel):
    session_id: str = Field(..., min_length=16, max_length=64)
    ordered_frame_indices: list[int] = Field(..., min_length=1, max_length=12)
    movie_name: str = ""
    mood: str | None = None
    sequence_id: str | None = Field(default=None, max_length=128)


class LookConfirmBody(BaseModel):
    mood: str | None = None
    movie_name: str | None = None
    look_ref_paths: list[str] | None = None
    youtube_url: str | None = None
    sequence_id: str | None = Field(default=None, max_length=128)


class AssembleBody(BaseModel):
    sequence_id: str | None = None
    mode: str = Field(default="animatic", pattern=r"^(animatic|motion)$")
    subtitles: bool | None = None
    caption_mode: Literal["auto", "english", "silent"] = "auto"


class SyncCodexBody(BaseModel):
    source_dir: str = Field(..., min_length=1, max_length=512)
    mode: str = Field(default="hardlink")
    dry_run: bool = False


class SequenceUpdateBody(BaseModel):
    scene_heading: str | None = Field(default=None, max_length=400)
    look_feel: str | None = Field(default=None, max_length=2000)
    costume_by_character: dict[str, str] | None = None
    character_ids: list[str] | None = None


@router.put("/api/prepro/sequence")
@_serialize_project_mutation
def api_prepro_sequence_update(
    body: SequenceUpdateBody,
    project_id: str = Query(..., min_length=8, max_length=64),
    sequence_id: str = Query(..., min_length=1, max_length=128),
) -> dict[str, Any]:
    """Update scene heading, cast, look & feel, and/or per-character costume overrides."""
    pid = _require_project_id(project_id)
    from storyboard.prepro_compute import rebuild_all_prompts
    from storyboard.prepro_store import read_bundle, write_bundle

    bundle = read_bundle(pid)
    from storyboard.scene_wardrobe import synchronize_continued_wardrobe_on_bundle

    bundle = synchronize_continued_wardrobe_on_bundle(bundle)
    seqs = list((bundle.get("sequences") or {}).get("sequences") or [])
    seq = next((s for s in seqs if s.get("id") == sequence_id), None)
    if not seq:
        raise HTTPException(status_code=404, detail="Sequence not found.")
    if not seq.get("default_scene_heading"):
        seq["default_scene_heading"] = seq.get("scene_heading") or ""
    if not seq.get("source_scene_heading"):
        seq["source_scene_heading"] = seq.get("default_scene_heading") or seq.get("scene_heading") or ""

    bible_ids = {
        str(c.get("id") or "")
        for c in ((bundle.get("bible") or {}).get("characters") or [])
        if c.get("id")
    }

    touched = False
    if body.scene_heading is not None:
        heading = body.scene_heading.strip()
        if not heading:
            raise HTTPException(status_code=400, detail="Scene heading cannot be empty.")
        seq["scene_heading"] = heading
        touched = True
    if body.look_feel is not None:
        seq["look_feel"] = body.look_feel.strip()
        touched = True
    if body.character_ids is not None:
        cleaned_cast: list[str] = []
        seen: set[str] = set()
        unknown: list[str] = []
        for raw in body.character_ids:
            cid = str(raw or "").strip()
            if not cid or cid in seen:
                continue
            if cid not in bible_ids:
                unknown.append(cid)
                continue
            seen.add(cid)
            cleaned_cast.append(cid)
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown character id(s) — add them in Cast (step 3) first: {', '.join(unknown)}",
            )
        seq["character_ids"] = cleaned_cast
        seq["cast_count"] = len(cleaned_cast)
        # Drop costume overrides for characters no longer on this scene.
        costumes = {
            str(k): str(v)
            for k, v in dict(seq.get("costume_by_character") or {}).items()
            if str(k) in seen and str(v).strip()
        }
        seq["costume_by_character"] = costumes
        kit = dict(seq.get("wardrobe_kit") or {})
        if kit:
            seq["wardrobe_kit"] = {cid: kit[cid] for cid in cleaned_cast if cid in kit}
        assignments = dict(seq.get("wardrobe_assignments") or {})
        if assignments:
            seq["wardrobe_assignments"] = {
                cid: assignments[cid] for cid in cleaned_cast if cid in assignments
            }
        touched = True
    if body.costume_by_character is not None:
        cleaned: dict[str, str] = {}
        for key, val in body.costume_by_character.items():
            cid = str(key or "").strip()
            text = str(val or "").strip()
            if cid and text:
                cleaned[cid] = text[:1200]
        # If cast was also updated, keep costumes only for remaining cast.
        allowed = set(seq.get("character_ids") or [])
        if allowed:
            cleaned = {k: v for k, v in cleaned.items() if k in allowed}
        seq["costume_by_character"] = cleaned
        # Keep day-arc metadata if this scene belongs to a configured day arc.
        from storyboard.scene_wardrobe import (
            day_arc_for_sequence,
            day_arc_kits,
            scene_layer_key,
        )

        locs = {
            loc.get("id"): loc
            for loc in ((bundle.get("bible") or {}).get("locations") or [])
        }
        loc = locs.get(seq.get("location_id"))
        arc = day_arc_for_sequence(seq)
        if arc:
            kits = day_arc_kits(arc)
            seq["wardrobe_day_id"] = arc["id"]
            if not seq.get("wardrobe_kit"):
                seq["wardrobe_kit"] = {
                    cid: kits[cid]
                    for cid in (seq.get("character_ids") or cleaned)
                    if cid in kits
                }
            seq["scene_layer_key"] = scene_layer_key(seq, loc)
        touched = True
    if not touched:
        raise HTTPException(status_code=400, detail="No sequence fields to update.")

    continuity_id = seq.get("wardrobe_continuity_id") or sequence_id
    if body.costume_by_character is not None:
        # Editing any segment of a continued scene updates that character's exact
        # costume throughout the whole continuity group.
        for group_seq in seqs:
            group = group_seq.get("wardrobe_continuity_id") or group_seq.get("id")
            if group != continuity_id:
                continue
            present = set(group_seq.get("character_ids") or [])
            group_costumes = dict(group_seq.get("costume_by_character") or {})
            for cid, costume in cleaned.items():
                if cid in present:
                    group_costumes[cid] = costume
            group_seq["costume_by_character"] = group_costumes

    bundle["sequences"] = {"sequences": seqs}
    bundle = synchronize_continued_wardrobe_on_bundle(bundle)
    seqs = list((bundle.get("sequences") or {}).get("sequences") or [])
    affected_sequence_ids = {
        str(s.get("id"))
        for s in seqs
        if (s.get("wardrobe_continuity_id") or s.get("id")) == continuity_id
    }
    # Costumes/look/cast feed prompts for both UI and CLI generation.
    try:
        shots = [
            s
            for s in ((bundle.get("shot_plan") or {}).get("shots") or [])
            if s.get("sequence_id") in affected_sequence_ids
        ]
        if shots:
            from storyboard.prepro_compute import rebuild_shot_prompt

            for shot in shots:
                bundle = rebuild_shot_prompt(bundle, str(shot.get("id")))
        else:
            bundle = rebuild_all_prompts(bundle)
    except Exception:
        pass
    write_bundle(pid, bundle)
    return _ui_payload(pid, read_bundle(pid))


@router.post("/api/prepro/audit/start")
def api_prepro_audit_start(
    body: AuditStartBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.cost_audit import build_report, start_run

    run = start_run(
        pid,
        {
            "label": body.label,
            "scope": body.scope,
            "provider": body.provider,
            "target_count": body.target_count,
        },
    )
    report = build_report(pid, run["run_id"])
    dump_stage(pid, "audit_start", input={"request": body.model_dump()}, output={"audit": report})
    return {"ok": True, "run_id": run["run_id"], "audit": report}


@router.get("/api/prepro/audit")
def api_prepro_audit_report(
    project_id: str = Query(..., min_length=8, max_length=64),
    run_id: str = Query(..., pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$"),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.cost_audit import build_report

    return build_report(pid, run_id)


class GenerationOrderBody(BaseModel):
    shot_ids: list[str]


@router.post("/api/prepro/generation-order")
def api_generation_order(
    body: GenerationOrderBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    from storyboard.generation_pipeline import batch_shot_order

    return {"shot_ids": batch_shot_order(_require_project_id(project_id), body.shot_ids, two_wave=True)}


class ContinuityVerifyBody(BaseModel):
    sequence_id: str | None = Field(default=None, max_length=128)


class LocationMasterBody(BaseModel):
    sequence_id: str = Field(..., min_length=1, max_length=128)
    path: str = Field(..., min_length=1, max_length=512)
    camera_axis: str | None = Field(default=None, max_length=200)


@router.post("/api/prepro/continuity/verify")
def api_prepro_continuity_verify(
    body: ContinuityVerifyBody = ContinuityVerifyBody(),
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.prepro_store import read_bundle
    from storyboard.scene_continuity import verify_sequence_continuity

    seqs = (read_bundle(pid).get("sequences") or {}).get("sequences") or []
    if body.sequence_id:
        if not any(seq.get("id") == body.sequence_id for seq in seqs):
            raise HTTPException(status_code=404, detail="Sequence not found.")
        return verify_sequence_continuity(pid, body.sequence_id)
    results = [verify_sequence_continuity(pid, str(s.get("id"))) for s in seqs if s.get("id")]
    return {"ok": all(r.get("ok", True) for r in results), "sequences": results}


@router.post("/api/prepro/location/master")
@_serialize_project_mutation
def api_prepro_location_master(
    body: LocationMasterBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.prepro_store import assets_dir
    from storyboard.scene_continuity import set_sequence_master_plate

    rel = body.path.replace("\\", "/").lstrip("/")
    if "\x00" in rel or ".." in rel.split("/"):
        raise HTTPException(status_code=400, detail="Invalid master plate path.")
    root = assets_dir(pid).resolve()
    full = (root / rel).resolve()
    if not full.is_relative_to(root) or not full.is_file():
        raise HTTPException(status_code=400, detail="Master plate must be an existing project asset.")
    try:
        seq = set_sequence_master_plate(pid, body.sequence_id, rel, camera_axis=body.camera_axis or "")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "sequence": seq}


@router.get("/api/prepro/story-review")
def api_prepro_story_review(project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.story_analysis import story_review

    return {"ok": True, "story_review": story_review(pid)}


@router.post("/api/prepro/audit/finish")
def api_prepro_audit_finish(
    body: AuditFinishBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.cost_audit import finish_run

    report = finish_run(pid, body.run_id, body.status)
    dump_stage(pid, "audit_finish", input={"request": body.model_dump()}, output={"audit": report})
    return {"ok": True, "audit": report}


@router.post("/api/prepro/generate")
@_serialize_project_mutation
def api_prepro_generate(
    body: GenerateBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.image_providers import ImageProviderError
    from storyboard.generation_pipeline import generate_one_shot

    overrides = {
        "shot_size": body.shot_size,
        "angle": body.angle,
        "movement": body.movement,
        "coverage": body.coverage,
        "lens_mm": body.lens_mm,
        "content_safe_center_crop_authorized": body.content_safe_center_crop_authorized,
    }
    from storyboard.cost_audit import build_report, finish_run, start_run

    audit_run_id = body.audit_run_id
    owns_audit_run = not audit_run_id
    if not audit_run_id:
        audit_run_id = start_run(
            pid,
            {
                "label": f"single beat {body.shot_id}",
                "scope": body.shot_id,
                "provider": body.provider or "auto",
                "target_count": 1,
            },
        )["run_id"]
    try:
        report = generate_one_shot(
            pid,
            body.shot_id,
            provider=body.provider,
            max_attempts=body.max_attempts,
            auto_approve=body.auto_approve,
            shot_overrides=overrides,
            audit_run_id=audit_run_id,
            repair_from_existing=body.repair_from_existing,
            repair_instructions=body.repair_instructions,
            identity_anchor_shot_id=body.identity_anchor_shot_id,
            geography_anchor_shot_id=body.geography_anchor_shot_id,
            identity_only_references=body.identity_only_references,
        )
    except KeyError as exc:
        if owns_audit_run:
            finish_run(pid, audit_run_id, "error")
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        from storyboard.cursor_image_fallback import CursorGenerateImageNeeded, read_queue

        if isinstance(exc, CursorGenerateImageNeeded):
            from storyboard.prepro_store import read_bundle

            bundle = read_bundle(pid)
            shots = (bundle.get("shot_plan") or {}).get("shots") or []
            if owns_audit_run:
                finish_run(pid, audit_run_id, "stopped")
            return {
                "ok": False,
                "cursor_queued": True,
                "shot_id": body.shot_id,
                "job": exc.job,
                "queue": read_queue(pid),
                "assets": _list_assets(pid, shots),
                "shots": shots,
                "audit": build_report(pid, audit_run_id),
                "detail": (
                    "HTTP image providers failed; beat queued for Cursor GenerateImage. "
                    "Fulfill assets/cursor_generate_queue.json, then click Generate "
                    "again to install the staged image."
                ),
            }
        if owns_audit_run:
            finish_run(pid, audit_run_id, "error")
        if isinstance(exc, ImageProviderError):
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        raise
    from storyboard.prepro_store import read_bundle

    bundle = read_bundle(pid)
    shots = (bundle.get("shot_plan") or {}).get("shots") or []
    report["assets"] = _list_assets(pid, shots)
    report["shots"] = shots
    if owns_audit_run:
        finish_run(pid, audit_run_id, "completed")
    report["audit"] = build_report(pid, audit_run_id)
    return report


@router.post("/api/prepro/look/extract")
def api_prepro_look_extract(
    body: LookExtractBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    """Extract a batch of YouTube frames into a pickable session (webapp-style)."""
    pid = _require_project_id(project_id)
    from storyboard.prepro_store import assets_dir
    from storyboard.youtube_look_refs import start_look_extract_session

    try:
        meta = start_look_extract_session(
            assets_dir(pid),
            body.url,
            interval_seconds=body.interval_seconds,
            movie_name=body.movie_name.strip(),
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    sid = meta["session_id"]
    n = int(meta["frame_count"])
    frame_urls = [
        f"/api/prepro/look/session/{sid}/frame/{i}?project_id={pid}" for i in range(n)
    ]
    return {
        "ok": True,
        "session_id": sid,
        "duration_seconds": meta["duration_seconds"],
        "frame_count": n,
        "frame_urls": frame_urls,
        "title": meta.get("title"),
        "movie_name": meta.get("movie_name"),
        "mood": body.mood,
    }


@router.post("/api/prepro/look/extract-more")
def api_prepro_look_extract_more(
    body: LookExtractMoreBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.prepro_store import assets_dir
    from storyboard.youtube_look_refs import append_look_extract_session

    try:
        meta = append_look_extract_session(assets_dir(pid), body.session_id.strip())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    sid = meta["session_id"]
    n = int(meta["frame_count"])
    frame_urls = [
        f"/api/prepro/look/session/{sid}/frame/{i}?project_id={pid}" for i in range(n)
    ]
    return {"ok": True, "session_id": sid, "frame_count": n, "frame_urls": frame_urls}


@router.get("/api/prepro/look/session/{session_id}/frame/{index}")
def api_prepro_look_session_frame(
    session_id: str,
    index: int,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> FileResponse:
    pid = _require_project_id(project_id)
    from storyboard.prepro_store import assets_dir
    from storyboard.youtube_look_refs import look_sessions_dir, session_frame_count

    if not re.fullmatch(r"[a-f0-9]{16,64}", session_id):
        raise HTTPException(status_code=400, detail="Invalid session id")
    session_dir = look_sessions_dir(assets_dir(pid)) / session_id
    if not session_dir.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")
    n = session_frame_count(session_dir)
    if index < 0 or index >= n:
        raise HTTPException(status_code=404, detail="Invalid frame index")
    path = session_dir / f"raw_{index}.jpg"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Frame file not found")
    return FileResponse(path, media_type="image/jpeg")


@router.post("/api/prepro/look/apply-selection")
@_serialize_project_mutation
def api_prepro_look_apply_selection(
    body: LookApplySelectionBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    """Save picked frames as global or scene look references and rebuild prompts."""
    pid = _require_project_id(project_id)
    from storyboard.prepro_compute import rebuild_all_prompts
    from storyboard.prepro_store import assets_dir, list_style_templates, read_bundle, write_bundle
    from storyboard.youtube_look_refs import (
        apply_look_selection,
        refresh_look_details,
        resolve_look_package,
    )

    seq_id = (body.sequence_id or "").strip() or None
    folder_slug = f"scenes/{re.sub(r'[^a-zA-Z0-9_-]+', '-', seq_id)[:80]}" if seq_id else None
    try:
        applied = apply_look_selection(
            assets_dir(pid),
            body.session_id.strip(),
            list(body.ordered_frame_indices),
            movie_name=body.movie_name.strip(),
            folder_slug=folder_slug,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    bundle = read_bundle(pid)
    movie = body.movie_name.strip() or applied.get("movie_name") or ""
    if seq_id:
        seqs = list((bundle.get("sequences") or {}).get("sequences") or [])
        seq = next((s for s in seqs if s.get("id") == seq_id), None)
        if not seq:
            raise HTTPException(status_code=404, detail="Sequence not found.")
        existing = [p for p in (seq.get("look_ref_paths") or []) if isinstance(p, str)]
        merged = existing + [p for p in applied["paths"] if p not in existing]
        seq["look_ref_paths"] = merged
        seq["look_youtube_url"] = applied.get("youtube_url") or seq.get("look_youtube_url")
        seq["look_movie_name"] = movie or seq.get("look_movie_name") or ""
        if body.mood:
            seq["look_mood"] = body.mood
        refreshed = refresh_look_details(assets_dir(pid), seq)
        for key, value in refreshed.items():
            seq[key] = value
        bundle["sequences"] = {"sequences": seqs}
        look_details = {
            "summary": seq.get("look_detail_summary"),
            "clauses": seq.get("look_detail_clauses"),
            "status": seq.get("look_detail_status"),
            "error": seq.get("look_detail_error"),
            "scope": "scene",
            "sequence_id": seq_id,
        }
        style = None
    else:
        resolved = resolve_look_package(
            movie_name=movie,
            mood=body.mood,
            style_templates=list_style_templates(),
        )
        style = resolved["style"]
        aes = dict(bundle.get("aesthetic") or {})
        existing = [p for p in (aes.get("look_ref_paths") or []) if isinstance(p, str)]
        merged = existing + [p for p in applied["paths"] if p not in existing]
        aes["look_ref_paths"] = merged
        aes["look_youtube_url"] = applied.get("youtube_url") or aes.get("look_youtube_url")
        aes["look_movie_name"] = movie
        if body.mood:
            aes["look_mood"] = body.mood
        if resolved["kind"] == "preset":
            aes["style_template_id"] = style.get("id")
        else:
            aes["custom"] = style
            aes["style_template_id"] = style.get("id")
        aes = refresh_look_details(assets_dir(pid), aes)
        bundle["aesthetic"] = aes
        look_details = {
            "summary": aes.get("look_detail_summary"),
            "clauses": aes.get("look_detail_clauses"),
            "status": aes.get("look_detail_status"),
            "error": aes.get("look_detail_error"),
            "scope": "global",
        }

    bundle = rebuild_all_prompts(bundle)
    write_bundle(pid, bundle)
    return {
        "ok": True,
        "applied": applied,
        "style": style,
        "look_details": look_details,
        "payload": _ui_payload(pid, read_bundle(pid)),
    }


@router.post("/api/prepro/look/confirm")
@_serialize_project_mutation
def api_prepro_look_confirm(
    body: LookConfirmBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.prepro_compute import rebuild_all_prompts
    from storyboard.prepro_store import assets_dir, list_style_templates, read_bundle, write_bundle
    from storyboard.youtube_look_refs import refresh_look_details, resolve_look_package

    bundle = read_bundle(pid)
    before = snapshot(bundle)
    seq_id = (body.sequence_id or "").strip() or None
    if seq_id:
        seqs = list((bundle.get("sequences") or {}).get("sequences") or [])
        seq = next((s for s in seqs if s.get("id") == seq_id), None)
        if not seq:
            raise HTTPException(status_code=404, detail="Sequence not found.")
        if body.mood:
            seq["look_mood"] = body.mood
        if body.movie_name is not None:
            seq["look_movie_name"] = body.movie_name
        if body.youtube_url:
            seq["look_youtube_url"] = body.youtube_url
        if body.look_ref_paths is not None:
            seq["look_ref_paths"] = [
                p.replace("\\", "/").lstrip("/")
                for p in body.look_ref_paths
                if isinstance(p, str) and ".." not in p.split("/")
            ]
        if seq.get("look_ref_paths"):
            refreshed = refresh_look_details(assets_dir(pid), seq)
            for key, value in refreshed.items():
                seq[key] = value
        bundle["sequences"] = {"sequences": seqs}
    else:
        resolved = resolve_look_package(
            movie_name=body.movie_name,
            mood=body.mood,
            style_templates=list_style_templates(),
        )
        style = resolved["style"]
        aes = dict(bundle.get("aesthetic") or {})
        if body.look_ref_paths is not None:
            aes["look_ref_paths"] = [
                p.replace("\\", "/").lstrip("/")
                for p in body.look_ref_paths
                if isinstance(p, str) and ".." not in p.split("/")
            ]
        if body.youtube_url:
            aes["look_youtube_url"] = body.youtube_url
        if body.movie_name is not None:
            aes["look_movie_name"] = body.movie_name
        if body.mood:
            aes["look_mood"] = body.mood
        if resolved["kind"] == "preset":
            aes["style_template_id"] = style.get("id")
        else:
            aes["custom"] = style
            aes["style_template_id"] = style.get("id")
        if aes.get("look_ref_paths"):
            aes = refresh_look_details(assets_dir(pid), aes)
        bundle["aesthetic"] = aes
    bundle = rebuild_all_prompts(bundle)
    write_bundle(pid, bundle)
    dump_bundle_step(pid, "look_confirm", before, bundle, request=body.model_dump(), with_prompt_texts=True)
    return _ui_payload(pid, read_bundle(pid))


@router.post("/api/prepro/look/upload")
@_serialize_project_mutation
def api_prepro_look_upload(
    project_id: str = Query(..., min_length=8, max_length=64),
    sequence_id: str | None = Query(default=None, max_length=128),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from storyboard.prepro_compute import rebuild_all_prompts
    from storyboard.prepro_store import SAFE_NAME, assets_dir, read_bundle, write_bundle
    from storyboard.youtube_look_refs import refresh_look_details

    raw = file.file.read(12 * 1024 * 1024 + 1)
    if len(raw) < 32 or len(raw) > 12 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too small or too large.")
    name = (file.filename or "look.jpg").rsplit("/", 1)[-1]
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "-", name)[:80] or "look.jpg"
    if not SAFE_NAME.match(stem.split(".")[0]):
        stem = f"look_{len(raw)}.jpg"
    seq_id = (sequence_id or "").strip() or None
    if seq_id:
        folder = f"scenes/{re.sub(r'[^a-zA-Z0-9_-]+', '-', seq_id)[:80]}"
    else:
        folder = "uploads"
    out_dir = assets_dir(pid) / "look_refs" / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / stem
    dest.write_bytes(raw)
    rel = f"look_refs/{folder}/{dest.name}"
    bundle = read_bundle(pid)
    if seq_id:
        seqs = list((bundle.get("sequences") or {}).get("sequences") or [])
        seq = next((s for s in seqs if s.get("id") == seq_id), None)
        if not seq:
            raise HTTPException(status_code=404, detail="Sequence not found.")
        paths = list(seq.get("look_ref_paths") or [])
        if rel not in paths:
            paths.append(rel)
        seq["look_ref_paths"] = paths
        refreshed = refresh_look_details(assets_dir(pid), seq)
        for key, value in refreshed.items():
            seq[key] = value
        bundle["sequences"] = {"sequences": seqs}
        look_details = {
            "summary": seq.get("look_detail_summary"),
            "clauses": seq.get("look_detail_clauses"),
            "status": seq.get("look_detail_status"),
            "scope": "scene",
            "sequence_id": seq_id,
        }
    else:
        aes = dict(bundle.get("aesthetic") or {})
        paths = list(aes.get("look_ref_paths") or [])
        if rel not in paths:
            paths.append(rel)
        aes["look_ref_paths"] = paths
        aes = refresh_look_details(assets_dir(pid), aes)
        bundle["aesthetic"] = aes
        look_details = {
            "summary": aes.get("look_detail_summary"),
            "clauses": aes.get("look_detail_clauses"),
            "status": aes.get("look_detail_status"),
            "scope": "global",
        }
    bundle = rebuild_all_prompts(bundle)
    write_bundle(pid, bundle)
    return {
        "ok": True,
        "path": rel,
        "url": f"/api/prepro/asset?project_id={pid}&path={rel}",
        "look_details": look_details,
        "payload": _ui_payload(pid, read_bundle(pid)),
    }


@router.post("/api/prepro/sync-codex")
@_serialize_project_mutation
def api_prepro_sync_codex(
    body: SyncCodexBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    from pathlib import Path as P

    from storyboard.codex_sync import sync_codex_board

    mode = body.mode if body.mode in ("hardlink", "symlink", "copy") else "hardlink"
    source = P(body.source_dir)
    if not source.is_absolute():
        source = ROOT_DIR / source
    source = source.resolve()
    if not source.is_relative_to(CODEX_IMPORT_ROOT):
        raise HTTPException(
            status_code=400,
            detail="Codex boards can only be imported from the output/ folder.",
        )
    try:
        state = sync_codex_board(pid, source, mode=mode, dry_run=body.dry_run)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    from storyboard.prepro_store import read_bundle

    return {"ok": True, "sync": state, "payload": _ui_payload(pid, read_bundle(pid))}


@router.post("/api/prepro/bootstrap")
@_serialize_project_mutation
def api_prepro_bootstrap(
    project_id: str = Query(..., min_length=8, max_length=64),
    file: UploadFile = File(...),
    title: str = Query(default=""),
    author: str = Query(default=""),
) -> dict[str, Any]:
    """Upload a PDF script, save draft, compute beats — one-shot for the wizard."""
    pid = _require_project_id(project_id)
    name = (file.filename or "").lower()
    if not name.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file.")
    data = file.file.read(MAX_IMPORT_PDF_BYTES + 1)
    if len(data) > MAX_IMPORT_PDF_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"PDF too large (max {MAX_IMPORT_PDF_BYTES // (1024 * 1024)} MB).",
        )
    try:
        imported = import_pdf_bytes(data)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not read this PDF: {exc}") from exc
    import_stage = begin_stage(pid, "import_pdf", new_run=True)
    if import_stage:
        import_stage.input(
            upload={"filename": file.filename, "bytes": len(data), "title": title, "author": author},
            pdf=import_stage.file("source.pdf", data),
        )
        import_stage.output(import_result=imported)

    draft_title = title.strip() or str(imported.get("title") or "Untitled")
    write_draft(
        pid,
        {
            "title": draft_title,
            "author": author.strip(),
            "editorEntered": True,
            "beats": imported.get("beats") or [],
        },
    )
    from storyboard.prepro_compute import compute_from_draft
    from storyboard.prepro_store import merge_preserve_manual, read_bundle, write_bundle
    from storyboard.scene_summary import apply_scene_heading_summaries

    draft = read_draft(pid)
    if draft is None:
        raise HTTPException(status_code=500, detail="Draft save failed.")
    old = read_bundle(pid)
    _analyze_story(pid, draft)
    computed = compute_from_draft(draft, existing_cast=(old.get("bible") or {}).get("characters"))
    _dump_compute(pid, draft, computed)
    before = snapshot(computed)
    fresh = apply_scene_heading_summaries(computed, prior_bundle=old, use_ml=True)
    _dump_scene_summaries(pid, before, fresh)
    before = snapshot(fresh)
    bundle = merge_preserve_manual(old, fresh)
    _dump_merge(pid, old, before, bundle)
    from storyboard.likeness_registry import seed_known_likenesses
    from storyboard.prepro_compute import rebuild_all_prompts

    before_likeness = snapshot(bundle)
    bundle = seed_known_likenesses(pid, bundle)
    aesthetic = dict(bundle.get("aesthetic") or {})
    aesthetic["selected_image_model"] = (
        aesthetic.get("selected_image_model")
        or os.environ.get("PREPRO_DEFAULT_IMAGE_PROVIDER", "auto")
    )
    bundle["aesthetic"] = aesthetic
    dump_bundle_step(pid, "seed_likenesses_and_model", before_likeness, bundle)
    before_prompts = snapshot(bundle)
    bundle = rebuild_all_prompts(bundle)
    dump_bundle_step(pid, "rebuild_prompts", before_prompts, bundle, with_prompt_texts=True)
    write_bundle(pid, bundle)
    payload = _ui_payload(pid, bundle)
    payload["project_title"] = draft_title
    return payload


def _has_verified_drawn_dialogue(bundle: dict[str, Any], shot: dict[str, Any], path: Path | None = None) -> bool:
    from storyboard.generation_policy import selected_verification_items, still_has_drawn_dialogue

    entry = (((bundle.get("verify") or {}).get("by_shot") or {}).get(shot["id"]) or {})
    items = selected_verification_items(entry, path)
    return bool(
        still_has_drawn_dialogue(bundle, shot)
        and any(
            item.get("category") in ("dialogue_text", "text") and item.get("pass") is True
            for item in items
        )
    )


def _animatic_dialogue(bundle: dict[str, Any], shot: dict[str, Any], *, drawn: bool | None = None) -> list[tuple[str, str]]:
    if drawn is None:
        drawn = _has_verified_drawn_dialogue(bundle, shot)
    if drawn:
        return []

    turns = []
    for item in shot.get("dialogue_turns") or []:
        if isinstance(item, dict):
            speaker, text = item.get("speaker"), item.get("text")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            speaker, text = item[:2]
        else:
            continue
        if str(text or "").strip():
            turns.append((str(speaker or "").strip(), str(text).strip()))
    if not turns and str(shot.get("dialogue") or "").strip():
        turns.append((str(shot.get("speaker") or "").strip(), shot["dialogue"].strip()))
    return turns


@router.post("/api/prepro/assemble")
@_serialize_export
def api_prepro_assemble(
    project_id: str = Query(..., min_length=8, max_length=64),
    body: AssembleBody = AssembleBody(),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    sequence_id = body.sequence_id or None
    from storyboard.image_providers import is_stub_image_path
    from storyboard.prepro_store import assets_dir, list_project_assets, read_bundle
    from storyboard.prepro_video import compose_frame, compose_title_card, stitch_frames

    if body.mode == "motion":
        from storyboard.audio_mix import MediaError
        from storyboard.motion_pipeline import MotionError, assemble_motion

        try:
            result = assemble_motion(pid, sequence_id, subtitles=body.subtitles)
        except (MotionError, MediaError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with project_write_lock(pid):
            all_shots = (read_bundle(pid).get("shot_plan") or {}).get("shots") or []
        return {"ok": True, "mode": "motion", "sequence_id": sequence_id, "assets": list_project_assets(pid, all_shots), **result}

    with project_write_lock(pid):
        bundle = read_bundle(pid)
    shots = (bundle.get("shot_plan") or {}).get("shots") or []
    if sequence_id:
        shots = [s for s in shots if s.get("sequence_id") == sequence_id]
    aes = bundle.get("aesthetic") or {}
    lut = _lut_by_id(aes.get("lut_id"))
    frames_dir = assets_dir(pid) / "frames"
    if sequence_id:
        frames_dir = frames_dir / "scenes" / re.sub(r"[^a-zA-Z0-9_-]+", "-", sequence_id)[:80]
    frames_dir.mkdir(parents=True, exist_ok=True)

    seq_rows = list(((bundle.get("sequences") or {}).get("sequences") or []))
    seq_by_id = {str(row.get("id") or ""): row for row in seq_rows}
    seq_order = {str(row.get("id") or ""): i + 1 for i, row in enumerate(seq_rows)}

    project_title = pid.replace("-", " ").title()
    draft_path = Path(__file__).resolve().parents[1] / "drafts" / f"{pid}.json"
    if draft_path.is_file():
        try:
            draft_meta = json.loads(draft_path.read_text(encoding="utf-8"))
            if str(draft_meta.get("title") or "").strip():
                project_title = str(draft_meta["title"]).strip()
        except Exception:
            pass

    frame_paths: list[Path] = []
    durations: list[float] = []
    frame_plan: list[dict[str, Any]] = []
    skipped_stubs: list[str] = []
    stills: list[tuple[dict[str, Any], Path]] = []
    for shot in shots:
        folder = assets_dir(pid) / "shots" / shot["id"]
        selected = folder / "selected.png"
        if selected.is_file():
            candidates = [selected]
        else:
            candidates = sorted(
                (path for path in (folder / "candidates").glob("attempt_*.png") if path.is_file()),
                key=lambda path: (path.stat().st_mtime_ns, len(path.name), path.name),
                reverse=True,
            )
            if not candidates:
                continue
        selected = next((path for path in candidates if not is_stub_image_path(path)), None)
        if selected is None:
            skipped_stubs.append(shot["id"])
            continue
        stills.append((shot, selected))

    if not stills:
        raise HTTPException(
            status_code=400,
            detail="No selected/candidate images. Generate stills first."
            + (f" Skipped stubs: {', '.join(skipped_stubs)}." if skipped_stubs else ""),
        )

    total_shots = len(stills)
    shot_count = "1 Shot" if total_shots == 1 else f"{total_shots} Shots"
    if not sequence_id and shots:
        title_sub = (
            f"{shot_count}  ·  Silent Storyboard Animatic"
            if body.caption_mode == "silent"
            else f"{shot_count}  ·  English Storyboard Animatic"
        )
        title_card = frames_dir / "card_00_title.jpg"
        compose_title_card(
            project_title,
            title_sub,
            "ScriptBox Studio Pre-Visualization",
            title_card,
            eyebrow="STORYBOARD ANIMATIC",
        )
        frame_paths.append(title_card)
        durations.append(3.5)
        frame_plan.append({"shot_id": "_title_card", "frame": str(title_card), "duration_s": 3.5})

    prev_seq_id: str | None = None
    for shot_idx, (shot, selected) in enumerate(stills, start=1):
        cur_seq_id = str(shot.get("sequence_id") or "")
        scene_num = int(seq_order.get(cur_seq_id) or (seq_by_id.get(cur_seq_id) or {}).get("scene_index") or 1)
        if not sequence_id and cur_seq_id and cur_seq_id != prev_seq_id:
            seq_meta = seq_by_id.get(cur_seq_id) or {}
            slug_title = str(seq_meta.get("scene_heading") or f"Scene {scene_num}")
            slug_sub = str(seq_meta.get("source_scene_heading") or "")
            seq_times = [str(row.get("story_time") or "").strip() for row, _ in stills if str(row.get("sequence_id") or "") == cur_seq_id and str(row.get("story_time") or "").strip()]
            slug_detail = ""
            if seq_times:
                span = seq_times[0] if seq_times[0] == seq_times[-1] else f"{seq_times[0]}  –  {seq_times[-1]}"
                tod = str(seq_meta.get("tod") or "").strip()
                slug_detail = f"{span}  ·  {tod}" if tod and tod.lower() != span.lower() else span
            else:
                slug_detail = str(seq_meta.get("tod") or "")
                if slug_detail and slug_detail.lower() in slug_sub.lower():
                    slug_detail = ""
            scene_card = frames_dir / f"card_scene_{scene_num:02d}.jpg"
            compose_title_card(
                slug_title,
                slug_sub,
                slug_detail,
                scene_card,
                eyebrow=f"SCENE {scene_num}",
            )
            frame_paths.append(scene_card)
            durations.append(3.0)
            frame_plan.append({"shot_id": f"_scene_{scene_num}", "frame": str(scene_card), "duration_s": 3.0})
            prev_seq_id = cur_seq_id

        shot_size = str(shot.get("shot_size") or "").strip()
        lens = str(shot.get("lens_mm") or "").strip()
        story_time = str(shot.get("story_time") or "").strip()
        time_grade = str(shot.get("time_grade") or "").strip()
        cam_bits = " ".join(b for b in (shot_size, f"{lens}mm" if lens else "") if b)
        header_parts = [f"SCENE {scene_num}"]
        if story_time:
            header_parts.append(story_time)
        header_parts.append(f"SHOT {shot_idx:02d}/{total_shots:02d}")
        if cam_bits:
            header_parts.append(cam_bits)
        header_text = "  ·  ".join(header_parts)
        drawn_dialogue = body.caption_mode != "silent" and _has_verified_drawn_dialogue(bundle, shot, selected)
        action_text = "" if (body.caption_mode == "silent" or drawn_dialogue) else str(shot.get("action") or "").strip()

        turns = [] if body.caption_mode == "silent" else _animatic_dialogue(bundle, shot, drawn=drawn_dialogue)
        lines = [action_text] if action_text and not turns else []

        base_dur = float(shot.get("duration_s") or 3.5)
        if len(turns) > 2:
            chunks = [turns[i : i + 2] for i in range(0, len(turns), 2)]
            total_turns = float(len(turns))
            for ci, chunk in enumerate(chunks, start=1):
                min_chunk_dur = 3.0 if len(chunk) >= 2 else 2.5
                chunk_dur = max(min_chunk_dur, round(base_dur * (len(chunk) / total_turns), 2))
                out = frames_dir / f"{shot['id']}_p{ci}.jpg"
                badge_right = f"PART {ci}/{len(chunks)}"
                compose_frame(
                    selected,
                    [],
                    out,
                    lut=lut,
                    time_grade=time_grade,
                    header_text=header_text,
                    badge_right=badge_right,
                    action_text=action_text,
                    dialogue_turns=chunk,
                    silent=body.caption_mode == "silent",
                )
                frame_paths.append(out)
                durations.append(chunk_dur)
                frame_plan.append(
                    {
                        "shot_id": f"{shot['id']}_p{ci}",
                        "source_image": str(selected),
                        "frame": str(out),
                        "caption_lines": [f"{s}: {t}" for s, t in chunk],
                        "duration_s": chunk_dur,
                    }
                )
        else:
            out = frames_dir / f"{shot['id']}.jpg"
            compose_frame(
                selected,
                lines,
                out,
                lut=lut,
                time_grade=time_grade,
                header_text=header_text,
                action_text=action_text,
                dialogue_turns=turns or None,
                silent=body.caption_mode == "silent",
            )
            frame_paths.append(out)
            durations.append(base_dur)
            frame_plan.append(
                {
                    "shot_id": shot["id"],
                    "source_image": str(selected),
                    "frame": str(out),
                    "caption_lines": [f"{s}: {t}" for s, t in turns] if turns else lines,
                    "duration_s": base_dur,
                }
            )

    if not sequence_id and shots:
        total_secs = int(round(sum(durations) + 3.5))
        mm, ss = divmod(total_secs, 60)
        end_card = frames_dir / "card_99_end.jpg"
        compose_title_card(
            project_title,
            "End of Storyboard",
            f"{shot_count}  ·  {mm:02d}:{ss:02d}",
            end_card,
            eyebrow="CUT TO BLACK",
        )
        frame_paths.append(end_card)
        durations.append(3.5)
        frame_plan.append({"shot_id": "_end_card", "frame": str(end_card), "duration_s": 3.5})

    if sequence_id:
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "-", sequence_id)[:80]
        rel = f"exports/scenes/{safe}.mp4"
        mp4 = assets_dir(pid) / rel
    else:
        rel = "exports/screenplayed.mp4"
        mp4 = assets_dir(pid) / rel
    try:
        stitch_frames(frame_paths, mp4, durations)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    dump = begin_stage(pid, "assemble")
    if dump:
        dump.input(
            request=body.model_dump(),
            lut=lut or {},
            frame_plan=[{k: v for k, v in row.items() if k != "frame"} for row in frame_plan],
        )
        dump.output(
            frames=[dump.file(f"frames/{path.name}", path.read_bytes()) for path in frame_paths],
            video=dump.file(mp4.name, mp4.read_bytes()),
            skipped_stubs=skipped_stubs,
        )
    with project_write_lock(pid):
        all_shots = (read_bundle(pid).get("shot_plan") or {}).get("shots") or []
    assets = list_project_assets(pid, all_shots)
    return {
        "ok": True,
        "frames": [str(p) for p in frame_paths],
        "frame_count": len(frame_paths),
        "video": str(mp4),
        "url": f"/api/prepro/asset?project_id={pid}&path={rel}",
        "sequence_id": sequence_id,
        "assets": assets,
        "lut_id": (lut or {}).get("id") or "none",
        "skipped_stubs": skipped_stubs,
    }


@router.get("/api/prepro/asset")
def api_prepro_asset(
    project_id: str = Query(..., min_length=8, max_length=64),
    path: str = Query(..., min_length=1, max_length=512),
) -> FileResponse:
    pid = _require_project_id(project_id)
    from storyboard.prepro_store import assets_dir

    # prevent path escape
    rel = path.replace("\\", "/").lstrip("/")
    if ".." in rel.split("/"):
        raise HTTPException(status_code=400, detail="Invalid path")
    full = (assets_dir(pid) / rel).resolve()
    root = assets_dir(pid).resolve()
    if not full.is_relative_to(root) or not full.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(full)
