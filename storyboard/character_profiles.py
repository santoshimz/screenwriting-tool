"""Character profile generation: photo-anchored normalization and script-to-face casting.

Each character profile stores up to three clean studio headshot views
(``front``, ``three_quarter``, ``profile``) under ``profiles/<character_id>/``
alongside a structured visual identity spec and mandatory pixel verification.
Generated profiles stay ``pending_review`` until explicitly approved.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
from uuid import uuid4
from pathlib import Path
from typing import Any

from storyboard.cost_audit import AuditPersistenceError, audit_scope, record_call
from storyboard.generation_policy import atomic_bytes, sha256_bytes, utc_now
from storyboard.offline_mode import offline_mode
from storyboard.llm_client import build_chat_client, gemini_verifier_model, is_schema_bad_request, resolve_llm_provider
from storyboard.prepro_store import assets_dir

PROFILE_VIEWS = ("front", "three_quarter", "profile")
PROFILE_MODES = ("photo_anchored", "script_to_face")

_VIEW_LABELS = {
    "front": "direct straight-on eye-level frontal headshot",
    "three_quarter": "45-degree three-quarter turn headshot",
    "profile": "clean 90-degree side profile headshot",
}

_PROFILE_CUES = (
    "profile",
    "side view",
    "side-on",
    "side angle",
    "over-the-shoulder",
    "over the shoulder",
    "ots",
)

_FRONTAL_CUES = (
    "frontal",
    "face-on",
    "straight-on",
    "to camera",
    "direct to camera",
    "pov",
)


def _clean(value: Any, limit: int = 1000) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _usable_file(path: Path) -> bool:
    from storyboard.image_providers import is_stub_image_path

    try:
        return path.is_file() and path.stat().st_size > 1000 and not is_stub_image_path(path)
    except OSError:
        return False


def _image_mime(raw: bytes, path: str = "") -> str:
    suffix = Path(path).suffix.lower()
    if suffix in (".jpg", ".jpeg") or raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if suffix == ".webp" or (raw.startswith(b"RIFF") and raw[8:12] == b"WEBP"):
        return "image/webp"
    return "image/png"


def source_likeness_digest(project_id: str, character: dict[str, Any]) -> tuple[list[str], str]:
    """Return valid relative likeness paths (POSIX) and their combined SHA-256."""
    root = assets_dir(project_id).resolve()
    valid_paths: list[str] = []
    parts: list[str] = []
    for raw_rel in character.get("likeness_paths") or []:
        rel = str(raw_rel or "").replace("\\", "/").lstrip("/")
        if not rel or ".." in rel.split("/"):
            continue
        full = (root / rel).resolve()
        if not full.is_relative_to(root) or not full.is_file():
            continue
        try:
            raw = full.read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        posix = full.relative_to(root).as_posix()
        valid_paths.append(posix)
        parts.append(f"{posix}:{sha256_bytes(raw)}")
    if not valid_paths:
        return [], ""
    return valid_paths, sha256_bytes("|".join(parts).encode("utf-8"))


def _script_source_digest(character: dict[str, Any]) -> str:
    fields = ("name", "likeness_actor", "actor_name", "visual_desc", "script_desc", "notes")
    values = [str(character.get(key) or "").strip() for key in fields]
    return sha256_bytes(json.dumps(values, ensure_ascii=False).encode("utf-8"))


def is_profile_stale(project_id: str, character: dict[str, Any]) -> bool:
    """Detect changed photos and edits to the script behind a pending cast."""
    profile = character.get("profile")
    if not isinstance(profile, dict):
        return False
    # Approval can itself backfill visual_desc. Only pending casts must match
    # their original script inputs, and older profiles have no fingerprint.
    if (profile.get("status") == "pending_review" and profile.get("script_source_sha256")
            and profile["script_source_sha256"] != _script_source_digest(character)):
        return True
    _, current_digest = source_likeness_digest(project_id, character)
    recorded_digest = str(profile.get("source_likeness_sha256") or "")
    return current_digest != recorded_digest or (profile.get("mode") == "photo_anchored" and not recorded_digest)


def _valid_view_path(project_id: str, rel_path: Any, *, digest: str | None = None) -> str | None:
    rel = str(rel_path or "").replace("\\", "/").lstrip("/")
    if not rel or ".." in rel.split("/"):
        return None
    root = assets_dir(project_id).resolve()
    full = (root / rel).resolve()
    if not full.is_relative_to(root) or not _usable_file(full):
        return None
    # Legacy views may predate digest recording.
    if digest is not None:
        try:
            if sha256_bytes(full.read_bytes()) != digest:
                return None
        except OSError:
            return None
    return full.relative_to(root).as_posix()


def approved_profile_record(character: dict[str, Any]) -> dict[str, Any] | None:
    """Return approved metadata, including during review of a replacement."""
    profile = character.get("profile")
    if isinstance(profile, dict) and profile.get("status") == "pending_review":
        profile = profile.get("previous_approved")
    if not isinstance(profile, dict) or profile.get("status") != "approved":
        return None
    return profile


def _active_profile(project_id: str, character: dict[str, Any]) -> dict[str, Any] | None:
    profile = approved_profile_record(character)
    if not profile or is_profile_stale(project_id, {**character, "profile": profile}):
        return None
    return profile


def identity_reference_count(character: dict[str, Any], project_id: str | None = None) -> int:
    """Use the active approval, never the pending set, when compiling identity checks."""
    paths = list(character.get("likeness_paths") or [])
    if project_id:
        if has_approved_profile(project_id, character):
            return 1  # one angle is selected per shot
        return len(source_likeness_digest(project_id, character)[0]) if paths else 0
    # Draft compilation can run before a project directory is available.
    if paths:
        return len(paths)
    profile = approved_profile_record(character)
    if not profile or profile.get("mode") == "photo_anchored" or profile.get("source_likeness_paths"):
        return 0
    return sum(bool(isinstance(view, dict) and view.get("path")) for view in (profile.get("views") or {}).values())


def has_approved_profile(project_id: str, character: dict[str, Any]) -> bool:
    """True when the character has an approved profile with at least one usable view."""
    return approved_profile_primary_path(project_id, character) is not None


def approved_profile_primary_path(project_id: str, character: dict[str, Any]) -> str | None:
    """Return the first usable approved profile view path in front -> 3/4 -> profile order."""
    profile = _active_profile(project_id, character)
    if not profile:
        return None
    views = profile.get("views")
    if not isinstance(views, dict):
        return None
    for view in PROFILE_VIEWS:
        entry = views.get(view)
        if not isinstance(entry, dict):
            continue
        rel = _valid_view_path(project_id, entry.get("path"), digest=entry.get("sha256"))
        if rel:
            return rel
    return None


def select_character_profile_view(
    project_id: str,
    character: dict[str, Any],
    shot: dict[str, Any],
    semantic_plan: dict[str, Any] | None = None,
) -> tuple[str, str] | None:
    """Choose the best approved profile angle for the planned shot framing."""
    profile = _active_profile(project_id, character)
    if not profile:
        return None
    views = profile.get("views")
    if not isinstance(views, dict):
        return None

    blocking_parts = list((semantic_plan or {}).get("blocking") or [])
    text = " ".join(
        [
            str(shot.get("angle") or ""),
            str(shot.get("coverage") or ""),
            str(shot.get("shot_size") or ""),
            str(shot.get("blocking") or ""),
            str(shot.get("action") or ""),
            *(str(item) for item in blocking_parts),
        ]
    ).lower()

    if any(cue in text for cue in _PROFILE_CUES):
        order = ("profile", "three_quarter", "front")
    elif any(cue in text for cue in _FRONTAL_CUES) or (
        re.search(r"\b(?:e?cu)\b", text)
        and not any(token in text for token in ("3/4", "three-quarter", "three quarter", "profile"))
    ):
        order = ("front", "three_quarter", "profile")
    else:
        order = ("three_quarter", "front", "profile")

    for view in order:
        entry = views.get(view)
        if not isinstance(entry, dict):
            continue
        rel = _valid_view_path(project_id, entry.get("path"), digest=entry.get("sha256"))
        if rel:
            return rel, view
    return None


def _deterministic_profile_spec(character: dict[str, Any], mode: str) -> dict[str, str]:
    name = _clean(character.get("name") or character.get("id"), 120) or "Character"
    desc = _clean(
        character.get("visual_desc") or character.get("script_desc") or character.get("notes"),
        600,
    )
    summary = desc or f"Photorealistic film character portrait for {name} in neutral studio lighting."
    return {
        "age_range": "",
        "skin_tone": "",
        "facial_geometry": "",
        "hair": "",
        "facial_hair": "",
        "distinguishing_features": "",
        "build": "",
        "summary": summary,
        "source_mode": mode,
    }


def extract_character_profile_spec(
    project_id: str,
    character: dict[str, Any],
    *,
    mode: str,
    source_bytes: bytes | None = None,
    source_path: str = "",
) -> dict[str, str]:
    """Build an immutable physical-identity spec from reference photo and/or script notes."""
    fallback = _deterministic_profile_spec(character, mode)
    if offline_mode():
        return fallback
    provider = resolve_llm_provider()
    if provider == "unavailable":
        return fallback

    model = (
        os.environ.get("OPENAI_VERIFY_MODEL")
        or os.environ.get("OPENAI_LOOK_DESCRIBE_MODEL")
        or "gpt-4o-mini"
    ).strip() or "gpt-4o-mini"
    if provider == "gemini":
        model = gemini_verifier_model()
    name = _clean(character.get("name") or character.get("id"), 120)
    script_bits = [
        f"Character: {name}",
        f"Script description: {_clean(character.get('script_desc'), 400)}",
        f"Visual description: {_clean(character.get('visual_desc'), 400)}",
        f"Notes: {_clean(character.get('notes'), 400)}",
    ]
    instruction = (
        "Extract an immutable physical character-identity specification for film casting. "
        "Describe only permanent facial geometry, age range, skin tone, hair texture/color/length, "
        "facial hair, distinguishing features, and build. Exclude clothing, props, mood, expression, "
        "camera angle, and backdrop. When a reference photo is supplied, ground physical traits in "
        "the photo and do not contradict it."
    )
    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": instruction + "\n\n" + "\n".join(b for b in script_bits if not b.endswith(": "))}
    ]
    if source_bytes and mode == "photo_anchored":
        mime = _image_mime(source_bytes, source_path)
        user_content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime};base64," + base64.b64encode(source_bytes).decode("ascii"),
                    "detail": "high",
                },
            }
        )

    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "character_profile_spec",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "age_range": {"type": "string"},
                    "skin_tone": {"type": "string"},
                    "facial_geometry": {"type": "string"},
                    "hair": {"type": "string"},
                    "facial_hair": {"type": "string"},
                    "distinguishing_features": {"type": "string"},
                    "build": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": [
                    "age_range",
                    "skin_tone",
                    "facial_geometry",
                    "hair",
                    "facial_hair",
                    "distinguishing_features",
                    "build",
                    "summary",
                ],
                "additionalProperties": False,
            },
        },
    }
    request_meta = {
        "project_id": project_id,
        "character_id": character.get("id"),
        "mode": mode,
        "has_source_image": bool(source_bytes),
    }
    try:
        client = build_chat_client(provider)
        kwargs = {
            "model": model,
            "messages": [{"role": "user", "content": user_content}],
            "response_format": schema,
            "max_tokens": 700,
        }
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            if provider != "gemini" or not is_schema_bad_request(exc):
                raise
            kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
        record_call(
            provider=provider,
            endpoint="chat.completions",
            model=model,
            status="completed",
            response=resp,
            request=request_meta,
        )
        raw = resp.choices[0].message.content or "{}"
        parsed = json.loads(raw)
        return {
            "age_range": _clean(parsed.get("age_range"), 120),
            "skin_tone": _clean(parsed.get("skin_tone"), 120),
            "facial_geometry": _clean(parsed.get("facial_geometry"), 300),
            "hair": _clean(parsed.get("hair"), 200),
            "facial_hair": _clean(parsed.get("facial_hair"), 160),
            "distinguishing_features": _clean(parsed.get("distinguishing_features"), 240),
            "build": _clean(parsed.get("build"), 160),
            "summary": _clean(parsed.get("summary"), 500) or fallback["summary"],
            "source_mode": mode,
        }
    except AuditPersistenceError:
        raise
    except Exception as exc:  # noqa: BLE001 - fall back to deterministic spec on model failure
        record_call(
            provider=provider,
            endpoint="chat.completions",
            model=model,
            status="error",
            request=request_meta,
            error=f"{type(exc).__name__}: {exc}",
        )
        return fallback


def build_profile_view_prompt(
    character: dict[str, Any],
    view: str,
    mode: str,
    spec: dict[str, Any],
    ref_roles: list[str],
) -> str:
    """Build a focused single-headshot prompt for one canonical profile angle."""
    name = _clean(character.get("name") or character.get("id"), 120)
    view_desc = _VIEW_LABELS[view]
    spec_lines = [
        f"{label}: {spec[key]}"
        for key, label in (
            ("age_range", "Age"),
            ("skin_tone", "Complexion"),
            ("facial_geometry", "Facial structure"),
            ("hair", "Hair"),
            ("facial_hair", "Facial hair"),
            ("distinguishing_features", "Features"),
            ("build", "Build"),
        )
        if _clean(spec.get(key))
    ]
    summary = _clean(spec.get("summary"), 500)
    lines = [
        f"Photorealistic film casting studio reference portrait for {name}: {view_desc}.",
        f"Mode: {'canonical photo normalization' if mode == 'photo_anchored' else 'original character casting from screenplay'}.",
        "Framing & staging: single head-and-shoulders portrait only, natural unposed posture, "
        "neutral relaxed facial expression, eyes natural and mouth fully closed (no smile, no teeth, no smirk).",
        "Lighting & wardrobe: soft even neutral casting-studio light with natural skin texture, "
        "plain light-gray seamless backdrop, simple plain dark crew-neck top, no hats, no sunglasses, no jewelry, no props.",
        "Strict format: ONE single photograph only — no collage, no triptych, no split screen, no multiple angles in one image, no border, no text.",
    ]
    if summary:
        lines.append(f"Physical identity summary: {summary}")
    if spec_lines:
        lines.append("Physical traits: " + "; ".join(spec_lines))
    if ref_roles:
        lines.append("Ordered reference images:")
        for index, role in enumerate(ref_roles, start=1):
            lines.append(f"Image {index}: {role}")
    return "\n".join(lines)


def verify_profile_view(
    character: dict[str, Any],
    view: str,
    mode: str,
    candidate_bytes: bytes,
    anchor_records: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    """Run mandatory pixel verification on a generated profile view."""
    from storyboard.image_providers import vision_verify_with_receipt

    name = _clean(character.get("name") or character.get("id"), 120) or "character"
    view_desc = _VIEW_LABELS[view]
    checklist: list[dict[str, Any]] = []
    if anchor_records:
        checklist.append(
            {
                "id": "v_profile_likeness",
                "category": "likeness",
                "required": True,
                "criterion": (
                    f"The person in Image 1 matches the exact facial identity of {name} in the "
                    "authoritative face reference(s): bone structure, age, skin tone, eye shape, "
                    "nose, jawline, and hair match cleanly."
                ),
            }
        )
    checklist.extend(
        [
            {
                "id": "v_profile_angle",
                "category": "framing",
                "required": True,
                "criterion": f"The portrait shows a {view_desc}.",
            },
            {
                "id": "v_profile_neutral",
                "category": "identity_integration",
                "required": True,
                "criterion": (
                    "Expression is neutral and relaxed with mouth closed, even studio lighting, "
                    "plain light-gray seamless backdrop, simple plain top, and no unscripted glasses/hat/props."
                ),
            },
            {
                "id": "v_profile_single",
                "category": "framing",
                "required": True,
                "criterion": (
                    "The image is a single clean portrait with no collage, split screen, "
                    "multiple panels, border, watermark, or text."
                ),
            },
        ]
    )
    results, meta = vision_verify_with_receipt(
        checklist,
        f"Verify {view} character profile for {name} ({mode}).",
        candidate_bytes,
        reference_records=anchor_records,
    )
    status = str(meta.get("status") or "").strip().lower()
    verified = status == "completed" and all(
        (not item.get("required")) or item.get("pass") is True for item in results
    )
    return verified, {
        "status": status or "unavailable",
        "model": meta.get("model"),
        "items": results,
    }


def _build_view_anchors(
    root: Path,
    character: dict[str, Any],
    view: str,
    mode: str,
    source_bytes: bytes | None,
    source_rel: str,
    generated_views: dict[str, dict[str, Any]],
    staged: dict[str, bytes],
) -> list[dict[str, Any]]:
    name = _clean(character.get("name") or character.get("id"), 120) or "character"
    anchors: list[dict[str, Any]] = []
    if mode == "photo_anchored":
        if source_bytes is None:
            raise ValueError(f"Add a likeness image for {name} before photo-anchored profile generation.")
        anchors.append(
            {
                "bytes": source_bytes,
                "path": str(root / source_rel),
                "relative_path": source_rel,
                "role": (
                    f"authoritative exact face identity for {name}: preserve facial bone structure, "
                    "age, complexion, eyes, nose, jawline, and hair exactly; ignore source smile, "
                    "expression, lighting, backdrop, and clothing"
                ),
            }
        )
    for prior_view in ("front", "three_quarter"):
        if prior_view == view:
            continue
        prior = generated_views.get(prior_view)
        if not isinstance(prior, dict):
            continue
        prior_rel = str(prior.get("path") or "").strip()
        if not prior_rel:
            continue
        prior_path = root / prior_rel
        raw = staged.get(prior_rel)
        if raw is None:
            if not prior_path.resolve().is_relative_to(root.resolve()) or not _usable_file(prior_path):
                continue
            raw = prior_path.read_bytes()
        if "sha256" in prior and sha256_bytes(raw) != prior["sha256"]:
            raise ValueError("Profile anchor changed. Regenerate before continuing.")
        if mode == "script_to_face":
            role = (
                f"authoritative exact face identity for {name} ({prior_view} profile view): "
                "preserve exact facial geometry, age, complexion, hair, and studio look while "
                f"rotating cleanly to the {view} angle"
            )
        else:
            role = (
                f"studio consistency reference ({prior_view} view) for {name}: match studio light, "
                "gray backdrop, plain top, and hair consistency while Image 1 remains sole face authority"
            )
        anchors.append(
            {
                "bytes": raw,
                "path": str(prior_path),
                "relative_path": prior_rel,
                "role": role,
            }
        )
    if mode == "script_to_face" and view != "front" and not anchors:
        raise ValueError(
            f"Generate the front profile view for {name} before generating {view} in script-to-face mode."
        )
    return anchors


def generate_character_profile(
    project_id: str,
    bundle: dict[str, Any],
    character_id: str,
    *,
    mode: str = "auto",
    views: list[str] | None = None,
    provider: str | None = None,
    force: bool = False,
    staged_files: dict[str, bytes] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate one or more canonical headshot views for a cast member."""
    from storyboard.image_providers import generate_with_fallback

    out = dict(bundle)
    bible = dict(out.get("bible") or {})
    characters = [dict(row) for row in (bible.get("characters") or [])]
    character = next((row for row in characters if row.get("id") == character_id), None)
    if not character:
        raise KeyError("Character not found")

    requested_views = list(PROFILE_VIEWS if views is None else views)
    if not requested_views:
        raise ValueError("Select at least one profile view.")
    unknown_views = [v for v in requested_views if v not in PROFILE_VIEWS]
    if unknown_views:
        raise ValueError(f"Unsupported profile view(s): {', '.join(unknown_views)}")
    ordered_views = [v for v in PROFILE_VIEWS if v in set(requested_views)]

    valid_paths, digest = source_likeness_digest(project_id, character)
    requested_mode = str(mode or "auto").strip().lower()
    if requested_mode == "auto":
        resolved_mode = "photo_anchored" if valid_paths else "script_to_face"
    elif requested_mode in PROFILE_MODES:
        resolved_mode = requested_mode
    else:
        raise ValueError(f"Unsupported profile mode: {mode}")

    if resolved_mode == "photo_anchored" and not valid_paths:
        raise ValueError(
            f"Add a likeness image for {character.get('name') or character_id} before photo-anchored profile generation."
        )

    root = assets_dir(project_id).resolve()
    source_rel = valid_paths[0] if valid_paths else ""
    source_bytes = (root / source_rel).read_bytes() if source_rel else None

    existing_profile = dict(character.get("profile") or {})
    reset_views = is_profile_stale(project_id, character) or bool(existing_profile.get("mode") and existing_profile.get("mode") != resolved_mode)
    existing_views: dict[str, dict[str, Any]] = (
        {}
        if reset_views
        else {
            k: dict(v)
            for k, v in (existing_profile.get("views") or {}).items()
            if k in PROFILE_VIEWS and isinstance(v, dict)
        }
    )

    spec = existing_profile.get("spec")
    if force or reset_views or not isinstance(spec, dict) or not spec.get("summary"):
        with audit_scope(
            project_id=project_id,
            operation="character_profile_spec",
            attempt=1,
        ):
            spec = extract_character_profile_spec(
                project_id,
                character,
                mode=resolved_mode,
                source_bytes=source_bytes,
                source_path=source_rel,
            )

    generated_summary: dict[str, Any] = {}
    staged: dict[str, bytes] = {}
    revision = uuid4().hex
    for view in ordered_views:
        anchors = _build_view_anchors(
            root,
            character,
            view,
            resolved_mode,
            source_bytes,
            source_rel,
            existing_views,
            staged,
        )
        prompt = build_profile_view_prompt(
            character,
            view,
            resolved_mode,
            spec,
            [str(item["role"]) for item in anchors],
        )
        with audit_scope(
            project_id=project_id,
            operation="character_profile_generation",
            attempt=1,
        ):
            raw, used_provider, fallback_errors = generate_with_fallback(
                prompt,
                [item["bytes"] for item in anchors],
                preferred=provider or (bundle.get("aesthetic") or {}).get("selected_image_model") or os.environ.get("PREPRO_DEFAULT_IMAGE_PROVIDER", "auto"),
                project_id=project_id,
                shot_id=f"profile-{character_id}-{view}",
                allow_cursor=False,
                require_references=bool(anchors),
            )
        rel = f"profiles/{character_id}/{revision}/{view}.png"
        staged[rel] = raw

        with audit_scope(
            project_id=project_id,
            operation="character_profile_verification",
            attempt=1,
        ):
            verified, verification = verify_profile_view(
                character,
                view,
                resolved_mode,
                raw,
                anchors,
            )

        view_entry = {
            "view": view,
            "path": rel,
            "sha256": sha256_bytes(raw),
            "provider": used_provider,
            "fallback_errors": fallback_errors,
            "generated_at": utc_now(),
            "verified": verified,
            "verification": verification,
        }
        existing_views[view] = view_entry
        generated_summary[view] = {
            "path": rel,
            "provider": used_provider,
            "verified": verified,
            "verification_status": verification.get("status"),
        }

    # Publish immutable review files only after every provider call succeeds.
    if staged_files is None:
        for rel, raw in staged.items():
            atomic_bytes(root / rel, raw)
    else:
        staged_files.update(staged)

    profile_record = {
        "schema_version": "character-profile-v1",
        "revision": revision,
        "mode": resolved_mode,
        "status": "pending_review",
        "source_likeness_paths": valid_paths,
        "source_likeness_sha256": digest,
        "spec": spec,
        "views": existing_views,
        "generated_at": utc_now(),
        "approved_at": None,
    }
    if resolved_mode == "script_to_face":
        profile_record["script_source_sha256"] = _script_source_digest(character)
    previous = _active_profile(project_id, character)
    if previous:
        profile_record["previous_approved"] = previous
    character["profile"] = profile_record
    bible["characters"] = [
        character if row.get("id") == character_id else row for row in characters
    ]
    out["bible"] = bible
    return out, {
        "character_id": character_id,
        "mode": resolved_mode,
        "status": "pending_review",
        "generated_views": generated_summary,
        "profile": profile_record,
    }


def prune_profile_revisions(project_id: str, character: dict[str, Any]) -> None:
    """Remove only generated portraits no longer referenced after a successful save."""
    profile = character.get("profile") or {}
    keep = {
        entry.get("path")
        for record in (profile, profile.get("previous_approved") or {})
        for entry in (record.get("views") or {}).values()
        if isinstance(entry, dict)
    }
    root = assets_dir(project_id)
    directory = root / "profiles" / character["id"]
    if not directory.is_dir() or directory.is_symlink() or directory.parent.is_symlink():
        return
    for revision in directory.iterdir():
        if not re.fullmatch(r"[0-9a-f]{32}", revision.name) or revision.is_symlink() or not revision.is_dir():
            continue
        for view in PROFILE_VIEWS:
            path = revision / f"{view}.png"
            if path.relative_to(root).as_posix() not in keep:
                path.unlink(missing_ok=True)
        if not any(revision.iterdir()):
            revision.rmdir()


def approve_character_profile(
    project_id: str,
    bundle: dict[str, Any],
    character_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Mark a generated character profile approved for storyboard and try-on use."""
    out = dict(bundle)
    bible = dict(out.get("bible") or {})
    characters = [dict(row) for row in (bible.get("characters") or [])]
    character = next((row for row in characters if row.get("id") == character_id), None)
    if not character:
        raise KeyError("Character not found")
    from storyboard.wardrobe import invalidate_tryons_for_character

    previous_portrait = approved_profile_primary_path(project_id, character)
    profile = dict(character.get("profile") or {})
    views = dict(profile.get("views") or {})
    usable = [
        view
        for view in PROFILE_VIEWS
        if isinstance(views.get(view), dict)
        and _valid_view_path(project_id, views[view].get("path"), digest=views[view].get("sha256"))
    ]
    if any(view in views and view not in usable for view in PROFILE_VIEWS):
        raise ValueError("Profile view missing or changed. Regenerate before approval.")
    if not usable:
        raise ValueError("Generate at least one character profile view before approving.")

    if is_profile_stale(project_id, character):
        raise ValueError("Likeness changed or script inputs were edited. Regenerate the profile before approval.")
    profile.pop("previous_approved", None)
    profile["status"] = "approved"
    profile["approved_at"] = utc_now()
    character["profile"] = profile

    summary = _clean((profile.get("spec") or {}).get("summary"), 500)
    if not _clean(character.get("visual_desc")) or character.get("visual_desc") == character.get("profile_auto_desc"):
        character["visual_desc"] = summary
        character["profile_auto_desc"] = summary

    bible["characters"] = [
        character if row.get("id") == character_id else row for row in characters
    ]
    out["bible"] = bible
    if previous_portrait != approved_profile_primary_path(project_id, character):
        out = invalidate_tryons_for_character(out, character_id)
    return out, {"character_id": character_id, "status": "approved", "usable_views": usable, "profile": profile}


def delete_character_profile(
    project_id: str,
    bundle: dict[str, Any],
    character_id: str,
    *,
    defer_cleanup: bool = False,
) -> dict[str, Any]:
    """Remove stored profile metadata and disk assets for one character."""
    out = dict(bundle)
    bible = dict(out.get("bible") or {})
    characters = [dict(row) for row in (bible.get("characters") or [])]
    character = next((row for row in characters if row.get("id") == character_id), None)
    if not character:
        raise KeyError("Character not found")
    from storyboard.wardrobe import invalidate_tryons_for_character

    previous_portrait = approved_profile_primary_path(project_id, character)
    character.pop("profile", None)
    auto_desc = character.pop("profile_auto_desc", None)
    if auto_desc and character.get("visual_desc") == auto_desc:
        character["visual_desc"] = ""
    if previous_portrait != approved_profile_primary_path(project_id, character):
        out = invalidate_tryons_for_character(out, character_id)
    bible["characters"] = [
        character if row.get("id") == character_id else row for row in characters
    ]
    out["bible"] = bible

    if not defer_cleanup:
        remove_profile_assets(project_id, character_id)
    return out


def remove_profile_assets(project_id: str, character_id: str) -> None:
    """Delete only the character directory after its metadata is committed."""
    root = assets_dir(project_id).resolve()
    profiles_root = root / "profiles"
    if profiles_root.is_symlink() or (profiles_root / character_id).is_symlink():
        return
    safe_id = str(character_id or "")
    if (
        safe_id
        and ".." not in safe_id
        and "/" not in safe_id
        and "\\" not in safe_id
        and re.fullmatch(r"[A-Za-z0-9._-]+", safe_id)
    ):
        profile_dir = (profiles_root / safe_id).resolve()
        if profile_dir != profiles_root and profile_dir.is_relative_to(profiles_root) and profile_dir.is_dir():
            shutil.rmtree(profile_dir, ignore_errors=True)
