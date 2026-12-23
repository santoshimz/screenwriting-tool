"""Generation pipeline: one beat or a batch. Used by API and CLI."""
from __future__ import annotations

import io
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from storyboard.image_providers import (
    ImageProviderError,
    generate_with_fallback,
    is_stub_image_bytes,
    load_generation_reference_records,
    vision_verify_with_receipt,
)
from storyboard.cursor_image_fallback import (  # noqa: E402
    CursorGenerateImageNeeded,
    build_job,
    upsert_job,
)
from storyboard.prepro_compute import rebuild_shot_prompt
from storyboard.prepro_store import assets_dir, read_bundle, write_bundle
from storyboard.codex_prompt_compiler import (
    compile_codex_production_brief,
    resolve_active_character_ids,
)
from storyboard.cost_audit import audit_scope
from storyboard.execution_dump import begin_stage
from storyboard.llm_storyboard_planner import plan_storyboard_beat
from storyboard.generation_policy import (
    atomic_bytes,
    atomic_json,
    manifest_checklist,
    policy_block,
    provider_request,
    receipt,
    selected_verification_items,
    sha256_bytes,
    sha256_file,
    utc_now,
    verifier_request,
)
from storyboard.generation_repair import (
    build_generation_checkpoint,
    existing_repair_source,
    reconcile_generation_assets,
)


_CONVERSATION_CHECK_IDS = {
    "v_face_conversation_partners",
    "v_desk_cluster_facing",
    "v_office_conversation_facing",
}


def _image_dimensions(raw: bytes) -> tuple[int, int] | None:
    """Read raster dimensions without trusting provider response metadata."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            return image.size
    except Exception:  # noqa: BLE001 - normal validation reports unusable pixels
        return None


def _normalize_near_match_dimensions(
    raw: bytes,
    *,
    primary_reference: dict[str, Any] | None,
    provider_metadata: dict[str, Any],
    content_safe_crop_authorized: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Correct provider canvas drift without hiding unsafe framing changes.

    Image edits can return a frame one pixel wider or narrower than the repair
    source. That variance is safe to normalize. A modest aspect-ratio mismatch
    caused by surplus provider canvas may be center-cropped without scaling only
    after the crop has been explicitly judged safe for required heads, feet,
    anatomy, contacts, props, and action. The crop is recorded and the resulting
    pixels still go through the normal full visual verifier. Unauthorized or
    larger crops remain untouched for review/retry.
    """
    actual = _image_dimensions(raw)
    target: tuple[int, int] | None = None
    target_source = ""
    if primary_reference and isinstance(primary_reference.get("bytes"), bytes):
        target = _image_dimensions(primary_reference["bytes"])
        target_source = "primary_repair_source"
    if target is None:
        size = str(provider_metadata.get("size") or "")
        if "x" in size.lower():
            try:
                width, height = size.lower().split("x", 1)
                target = (int(width), int(height))
                target_source = "provider_request"
            except (TypeError, ValueError):
                target = None
        elif provider_metadata.get("width") and provider_metadata.get("height"):
            try:
                target = (
                    int(provider_metadata["width"]),
                    int(provider_metadata["height"]),
                )
                target_source = "provider_request"
            except (TypeError, ValueError):
                target = None

    info: dict[str, Any] = {
        "original_dimensions": list(actual) if actual else None,
        "target_dimensions": list(target) if target else None,
        "target_source": target_source or None,
        "normalized": False,
        "content_safe_crop_authorized": bool(content_safe_crop_authorized),
    }
    if actual is None or target is None or actual == target:
        return raw, info
    from PIL import Image

    if max(abs(actual[0] - target[0]), abs(actual[1] - target[1])) > 2:
        actual_ratio = actual[0] / actual[1]
        target_ratio = target[0] / target[1]
        if actual_ratio < target_ratio:
            crop_width = actual[0]
            crop_height = int(round(crop_width / target_ratio))
        else:
            crop_height = actual[1]
            crop_width = int(round(crop_height * target_ratio))
        crop_width = min(actual[0], max(2, crop_width - crop_width % 2))
        crop_height = min(actual[1], max(2, crop_height - crop_height % 2))
        removed_fraction = 1.0 - (
            (crop_width * crop_height) / (actual[0] * actual[1])
        )
        if removed_fraction > 0.20:
            info.update(
                {
                    "reason": "aspect_crop_exceeds_safe_twenty_percent_limit",
                    "proposed_crop_dimensions": [crop_width, crop_height],
                    "removed_area_fraction": round(removed_fraction, 6),
                }
            )
            return raw, info
        if not content_safe_crop_authorized:
            info.update(
                {
                    "reason": "aspect_crop_requires_content_safe_authorization",
                    "proposed_crop_dimensions": [crop_width, crop_height],
                    "removed_area_fraction": round(removed_fraction, 6),
                    "requires_crop_safety_review": True,
                }
            )
            return raw, info

        left = (actual[0] - crop_width) // 2
        top = (actual[1] - crop_height) // 2
        crop_box = (left, top, left + crop_width, top + crop_height)
        with Image.open(io.BytesIO(raw)) as image:
            output = io.BytesIO()
            image.convert("RGB").crop(crop_box).save(
                output, format="PNG", optimize=True
            )
        normalized = output.getvalue()
        info.update(
            {
                "normalized": True,
                "operation": "center_crop_to_target_aspect",
                "crop_box": list(crop_box),
                "removed_area_fraction": round(removed_fraction, 6),
                "normalized_dimensions": [crop_width, crop_height],
                "normalized_sha256": sha256_bytes(normalized),
                "requires_full_reverification": True,
            }
        )
        return normalized, info

    with Image.open(io.BytesIO(raw)) as image:
        output = io.BytesIO()
        image.convert("RGB").resize(target, Image.Resampling.LANCZOS).save(
            output, format="PNG", optimize=True
        )
    normalized = output.getvalue()
    info.update(
        {
            "normalized": True,
            "operation": "resize_near_match",
            "normalized_dimensions": list(target),
            "normalized_sha256": sha256_bytes(normalized),
        }
    )
    return normalized, info


def _dimension_validation_result(info: dict[str, Any]) -> dict[str, Any]:
    """Turn raster normalization metadata into an auditable required check."""
    actual = info.get("original_dimensions")
    target = info.get("target_dimensions")
    if not actual or not target or actual == target or info.get("normalized"):
        return {
            "id": "v_output_dimensions",
            "category": "framing",
            "required": True,
            "pass": True,
            "notes": "saved candidate dimensions match or were safely normalized",
        }
    return {
        "id": "v_output_dimensions",
        "category": "framing",
        "required": True,
        "pass": False,
        "criterion": "Output raster must match the required aspect without destructive cropping",
        "notes": (
            f"candidate dimensions {actual} do not match {target}; "
            f"{info.get('reason') or 'unsafe normalization'}"
        ),
    }


def _selected_fingerprint(path: Path) -> dict[str, Any] | None:
    """Return the accepted still identity used by the publish-time race guard."""
    try:
        if not path.is_file():
            return None
        return {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    except OSError:
        return None


@contextmanager
def _acceptance_lock(root: Path, shot_id: str):
    """Serialize the final compare-and-publish step across worker processes."""
    lock_path = root / "shots" / shot_id / ".accept.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - Windows keeps the in-process route lock
            fcntl = None  # type: ignore[assignment]
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _concurrent_acceptance(
    selected: Path, starting_fingerprint: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Describe a selected still published by another run since this run began."""
    current = _selected_fingerprint(selected)
    if current == starting_fingerprint:
        return None
    return {
        "reason": "selected_still_changed_since_run_started",
        "starting_selected": starting_fingerprint,
        "current_selected": current,
    }


def _prepare_checklist_for_shot(
    shot: dict[str, Any], checklist: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Remove redundant checks and mark conditional checks non-binding when inapplicable."""
    rows = [dict(item) for item in checklist]
    ids = {str(item.get("id") or "") for item in rows}
    drop: set[str] = set()
    if any(item_id.startswith("v_like_") for item_id in ids):
        drop.add("v_likeness")
    if "v_two_hands" in ids:
        drop.add("v_anatomy_global")
    if any(
        str(item.get("id") or "") != "v_beat_motivated_expression"
        and "expression:" in str(item.get("criterion") or "").lower()
        for item in rows
    ):
        drop.add("v_beat_motivated_expression")
    if any(
        str(item.get("category") or "").lower() == "physics"
        and str(item.get("id") or "") not in {"v_physics", "v_beat_motivated_expression"}
        for item in rows
    ):
        drop.add("v_physics")
    if any(
        str(item.get("category") or "").lower() == "continuity"
        and str(item.get("id") or "") != "v_continuity"
        for item in rows
    ):
        drop.add("v_continuity")
    rows = [item for item in rows if str(item.get("id") or "") not in drop]

    beat_text = " ".join(
        str(shot.get(field) or "")
        for field in ("action", "dialogue", "speaker", "parenthetical")
    ).lower()
    interaction_cues = (
        "talk",
        "speak",
        "say",
        "says",
        "ask",
        "reply",
        "answer",
        "tell",
        "address",
        "listen",
        "conversation",
    )
    is_conversation_beat = bool(shot.get("dialogue")) or any(
        cue in beat_text for cue in interaction_cues
    )
    if not is_conversation_beat:
        for item in rows:
            if str(item.get("id") or "") in _CONVERSATION_CHECK_IDS:
                item["required"] = False
                item["applicability"] = "advisory_only_not_a_conversation_beat"
    return rows


def _character_has_identity_ref(character: dict[str, Any], project_id: str | None = None) -> bool:
    from storyboard.character_profiles import identity_reference_count

    return identity_reference_count(character, project_id) > 0


def _scope_checklist_to_active_cast(
    checklist: list[dict[str, Any]], bundle: dict[str, Any], active_ids: list[str], project_id: str | None = None,
) -> list[dict[str, Any]]:
    """Keep per-character checks only for the cast actually drawn in this beat.

    Likeness checks also need a likeness photo or approved profile: without one there
    is nothing to verify against, so the check could only ever fail.
    """
    from storyboard.prepro_compute import _slug

    characters = {
        str(c.get("id")): c for c in ((bundle.get("bible") or {}).get("characters") or []) if c.get("id")
    }
    active = set(active_ids)
    with_photo = {cid for cid in active if _character_has_identity_ref(characters.get(cid) or {}, project_id)}
    by_like_id = {f"v_like_{_slug(c.get('name') or '')}": cid for cid, c in characters.items()}
    by_wardrobe_id = {f"v_wardrobe_{cid}": cid for cid in characters}
    kept = []
    for item in checklist:
        item_id = str(item.get("id") or "")
        # Saved pre-ID checklists used the character's ASCII name slug.
        cid = item.get("character_id") or by_like_id.get(item_id)
        if item_id.startswith("v_like_") and cid:
            if cid not in with_photo:
                continue
            item = {**item, "character_id": cid}
        if item_id in by_wardrobe_id and by_wardrobe_id[item_id] not in active:
            continue
        if item_id == "v_likeness" and not with_photo:
            continue
        kept.append(item)
    return kept


def _retryable_required_failures(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only defects serious and concrete enough to justify another paid image."""
    retryable: list[dict[str, Any]] = []
    for item in results:
        if not item.get("required") or item.get("pass") is True:
            continue
        item_id = str(item.get("id") or "").lower()
        category = str(item.get("category") or "").lower()
        criterion = str(item.get("criterion") or "").lower()
        critical = (
            category
            in {
                "likeness",
                "location",
                "location_fidelity",
                "dialogue_text",
                "action_text",
                "accessory",
                "beat_scope",
                "cast_scope",
                "performance_scope",
                "prop_continuity",
                "device_orientation",
                "text_free",
                "framing",
                "identity_integration",
                "duplicate",
            }
            or item_id.startswith("v_like_")
            or item_id.startswith("v_wardrobe_")
            or item_id
            in {
                "v_two_hands",
                "v_anatomy_global",
                "v_world_physics",
                "v_single_frame",
                "v_no_unscripted_glasses",
            }
            or criterion.startswith("prop:")
        )
        if critical:
            retryable.append(item)
    return retryable


def _requires_fresh_composition(
    findings: list[dict[str, Any]] | list[str],
) -> bool:
    """Return true when editing the failed pixels would preserve the defect.

    Local object/text defects benefit from an image edit. Holistic reuse of
    another beat's staging, pose, or composition needs a fresh generation so the
    previous candidate does not anchor the retry to the same visual solution.
    """
    for finding in findings:
        if isinstance(finding, dict):
            if not finding.get("required") or finding.get("pass") is True:
                continue
            category = str(finding.get("category") or "").lower()
            text = " ".join(
                str(finding.get(key) or "")
                for key in ("id", "criterion", "notes")
            ).lower()
            if category not in {"beat_scope", "duplicate"}:
                continue
        else:
            text = str(finding).lower()
            if not any(token in text for token in ("beat_scope", "duplicate")):
                continue
        if any(
            token in text
            for token in (
                "byte-identical",
                "composition",
                "compositionally",
                "too close",
                "too similar",
                "reuse",
                "reuses",
                "repeated staging",
                "same pose",
            )
        ):
            return True
    return False


def _requires_fresh_identity_source(findings: list[str]) -> bool:
    """Return true when a resumed edit source would re-anchor identity drift.

    A same-run verifier failure still gets one bounded localized edit. If that
    required identity or grooming defect survives into a later run, however,
    the rejected pixels are no longer a safe primary edit source: regenerate
    from mapped authority while continuity references carry staging and layout.
    """
    for finding in findings:
        text = str(finding).lower()
        if any(
            marker in text
            for marker in (
                "likeness:",
                "identity:",
                "grooming:",
                "face geometry",
                "facial hair",
                "hair drift",
            )
        ):
            return True
    return False


def _prior_verifier_repair_constraints(
    bundle: dict[str, Any], shot_id: str
) -> list[str]:
    """Recover the last required pixel defects when a repair resumes later.

    A beat may exhaust its bounded attempts and be retried in a new request.  The
    pending pixels alone do not explain *why* they were rejected, so carry the
    last verifier findings into the next edit prompt instead of starting a blind
    repair.  Keep this bounded and use only failed required checks.
    """
    row = (
        ((bundle.get("verify") or {}).get("by_shot") or {}).get(shot_id) or {}
    )
    attempts = [item for item in row.get("attempts") or [] if isinstance(item, dict)]
    latest = attempts[-1] if attempts else row
    items = latest.get("items") or row.get("items") or []
    constraints: list[str] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        if not isinstance(item, dict) or not item.get("required") or item.get("pass") is True:
            continue
        category = str(item.get("category") or "verification").strip()[:80]
        detail = str(item.get("notes") or item.get("criterion") or "required check failed")
        detail = " ".join(detail.split())[:500]
        key = (category.lower(), detail.lower())
        if key in seen:
            continue
        seen.add(key)
        constraints.append(f"- {category}: {detail}")
        if len(constraints) >= 12:
            break
    return constraints


def _cross_beat_duplicate_result(
    root: Path, shot_id: str, candidate: bytes
) -> dict[str, Any]:
    """Deterministically reject a byte-identical still already used by another beat."""
    digest = sha256_bytes(candidate)
    matches: list[str] = []
    shots_root = root / "shots"
    if shots_root.is_dir():
        for selected in shots_root.glob("*/selected.png"):
            other_id = selected.parent.name
            if other_id == shot_id:
                continue
            try:
                if selected.stat().st_size != len(candidate):
                    continue
                if sha256_bytes(selected.read_bytes()) == digest:
                    matches.append(other_id)
            except OSError:
                continue
    return {
        "id": "v_cross_beat_duplicate",
        "category": "duplicate",
        "criterion": "The still is not byte-identical to an accepted image for another beat",
        "required": True,
        "pass": not matches,
        "notes": (
            "unique across accepted beats"
            if not matches
            else "byte-identical to accepted beat(s): " + ", ".join(sorted(matches))
        ),
        "matching_beat_ids": sorted(matches),
        "sha256": digest,
    }


def _preserve_replaced_selected(
    root: Path, shot_id: str, selected: Path, replacement: bytes
) -> dict[str, Any] | None:
    """Content-address the prior accepted still before a repair replaces it."""
    if not selected.is_file():
        return None
    previous = selected.read_bytes()
    if not previous or previous == replacement:
        return None
    digest = sha256_bytes(previous)
    history = root / "shots" / shot_id / "history" / f"selected_{digest[:16]}.png"
    if history.is_file():
        if history.read_bytes() != previous:
            raise OSError(f"History hash collision for {history}")
    else:
        atomic_bytes(history, previous)
    return {"path": str(history), "bytes": len(previous), "sha256": digest}


def _automatic_attempt_limit(requested: int) -> int:
    cap = max(1, min(int(os.environ.get("PREPRO_MAX_AUTOMATIC_ATTEMPTS", "2")), 5))
    return max(1, min(int(requested), cap, 5))


def _verified_adjacent_edit_anchor(
    root: Path,
    bundle: dict[str, Any],
    shot: dict[str, Any],
    anchor_shot_id: str | None,
    active_character_ids: list[str],
    project_id: str | None = None,
) -> dict[str, Any] | None:
    """Load an explicitly selected adjacent accepted still as a bounded edit anchor.

    This is a recovery path for repeated fresh-generation identity failures. The
    accepted adjacent pixels may preserve an already verified face while the edit
    advances the action, but mapped likeness references remain the sole facial
    authority and the resulting beat still receives the complete verifier pass.
    """
    anchor_id = str(anchor_shot_id or "").strip()
    if not anchor_id:
        return None
    shots = list((bundle.get("shot_plan") or {}).get("shots") or [])
    indexes = {str(row.get("id") or ""): index for index, row in enumerate(shots)}
    shot_id = str(shot.get("id") or "")
    if shot_id not in indexes or anchor_id not in indexes:
        raise ValueError("identity edit anchor must name a storyboard beat")
    if abs(indexes[shot_id] - indexes[anchor_id]) != 1:
        raise ValueError("identity edit anchor must be immediately adjacent")
    anchor = shots[indexes[anchor_id]]
    if anchor.get("sequence_id") != shot.get("sequence_id"):
        raise ValueError("identity edit anchor must be in the same sequence")
    if str(anchor.get("status") or "").lower() not in ("accepted", "complete"):
        raise ValueError("identity edit anchor must already be accepted")

    mapped = _mapped_characters(bundle, project_id)
    shared = sorted(
        set(active_character_ids)
        & set(resolve_active_character_ids(bundle, anchor))
        & mapped
    )
    if not shared:
        raise ValueError(
            "identity edit anchor must share an active character with a mapped likeness"
        )
    path = root / "shots" / anchor_id / "selected.png"
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("identity edit anchor has no accepted selected image")
    raw = path.read_bytes()
    return {
        "bytes": raw,
        "role": (
            "PRIMARY VERIFIED ADJACENT PIXEL ANCHOR — preserve the already accepted "
            f"face, grooming, wardrobe, scale, and integration for {', '.join(shared)} "
            "while changing only the new beat action; authoritative mapped likeness "
            "references remain the sole facial authority and final verification must "
            "compare against them"
        ),
        "path": str(path),
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": sha256_bytes(raw),
        "size_bytes": len(raw),
        "order": 1,
        "kind": "repair_primary",
        "anchor_shot_id": anchor_id,
        "shared_mapped_character_ids": shared,
    }


def _verified_adjacent_geography_edit_anchor(
    root: Path,
    bundle: dict[str, Any],
    shot: dict[str, Any],
    anchor_shot_id: str | None,
) -> dict[str, Any] | None:
    """Load an explicit adjacent accepted still as a location-geometry edit anchor.

    This recovery path is for repeated fresh-generation failures that distort a
    recognizable landmark or architecturally locked location. It may preserve the
    accepted environment pixels while changing only the target beat action; it
    never relaxes cast identity, beat scope, or the complete verifier pass.
    """
    anchor_id = str(anchor_shot_id or "").strip()
    if not anchor_id:
        return None
    shots = list((bundle.get("shot_plan") or {}).get("shots") or [])
    indexes = {str(row.get("id") or ""): index for index, row in enumerate(shots)}
    shot_id = str(shot.get("id") or "")
    if shot_id not in indexes or anchor_id not in indexes:
        raise ValueError("geography edit anchor must name a storyboard beat")
    if abs(indexes[shot_id] - indexes[anchor_id]) != 1:
        raise ValueError("geography edit anchor must be immediately adjacent")
    anchor = shots[indexes[anchor_id]]
    if anchor.get("sequence_id") != shot.get("sequence_id"):
        raise ValueError("geography edit anchor must be in the same sequence")
    if str(anchor.get("status") or "").lower() not in ("accepted", "complete"):
        raise ValueError("geography edit anchor must already be accepted")
    target_location = str(shot.get("location_id") or shot.get("location") or "").strip()
    anchor_location = str(
        anchor.get("location_id") or anchor.get("location") or ""
    ).strip()
    if target_location and anchor_location and target_location != anchor_location:
        raise ValueError("geography edit anchor must depict the same location")
    path = root / "shots" / anchor_id / "selected.png"
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("geography edit anchor has no accepted selected image")
    raw = path.read_bytes()
    return {
        "bytes": raw,
        "role": (
            "PRIMARY VERIFIED ADJACENT GEOGRAPHY PIXEL ANCHOR — preserve the "
            "accepted landmark silhouette, signature structural-element counts, "
            "symmetry, layout, perspective, lighting, and environmental continuity "
            "while changing only the target beat action; do not carry over prior-beat "
            "people, props, gestures, or events, and run the complete verifier"
        ),
        "path": str(path),
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": sha256_bytes(raw),
        "size_bytes": len(raw),
        "order": 1,
        "kind": "repair_primary",
        "anchor_shot_id": anchor_id,
        "anchor_location": anchor_location or target_location,
    }


def _role_is_identity_authority(role: str) -> bool:
    """True only when a reference role declares positive facial identity authority."""
    text = str(role or "").lower()
    if not text:
        return False
    if "grooming calibration" in text:
        return False
    if "never use as face identity" in text or "use the separate likeness reference" in text:
        return False
    return any(
        marker in text
        for marker in (
            "authoritative exact face identity",
            "authoritative face identity",
            "authoritative likeness",
            "face identity",
            "character profile",
        )
    )


def _reference_kind(record: dict[str, Any]) -> str:
    """Return canonical reference category without being fooled by negative disclaimers."""
    explicit = str(record.get("kind") or "").strip().lower()
    if explicit:
        return explicit
    role = str(record.get("role") or "").lower()
    if "virtual try-on" in role or "wardrobe plate" in role:
        return "wardrobe"
    if "grooming calibration" in role:
        return "grooming"
    if (
        "never use as face identity" in role
        or "continuity-only" in role
        or "continuity frame" in role
        or "continuity anchor" in role
    ):
        return "continuity"
    if _role_is_identity_authority(role) or "likeness" in role:
        return "identity"
    return "other"


def _bounded_reference_records(
    base_records: list[dict[str, Any]],
    primary: dict[str, Any] | None,
    max_refs: int,
) -> list[dict[str, Any]]:
    """Fit edit and evidence inputs within the provider's hard image limit.

    The repair target is always first. Identity and wardrobe evidence normally
    outrank general continuity. When slots are tight in repair mode, authoritative
    face identity portraits outrank wardrobe try-ons so faces are never starved.
    For a crowded frame with four or more separate identity inputs, retain one
    accepted continuity anchor because it can carry several already-correct
    people plus geography/wardrobe in a single slot.
    """
    limit = max(1, min(int(max_refs), 10))
    if not primary:
        return list(base_records)[:limit]
    kinds = [_reference_kind(record) for record in base_records]
    identities = [record for record, kind in zip(base_records, kinds) if kind == "identity"]
    wardrobes = [record for record, kind in zip(base_records, kinds) if kind == "wardrobe"]
    groomings = [record for record, kind in zip(base_records, kinds) if kind == "grooming"]
    identity_and_wardrobe = [
        record
        for record, kind in zip(base_records, kinds)
        if kind in {"identity", "wardrobe", "grooming"}
    ]
    other_evidence = [
        record
        for record, kind in zip(base_records, kinds)
        if kind not in {"identity", "wardrobe", "grooming"}
    ]
    if len(identities) >= 4:
        continuity_anchor = next(
            (
                record
                for record in other_evidence
                if _reference_kind(record) == "continuity"
                or any(
                    marker in str(record.get("role") or "").lower()
                    for marker in (
                        "accepted continuity",
                        "continuity anchor",
                        "continuity frame",
                    )
                )
            ),
            None,
        )
        if continuity_anchor is not None:
            remaining = [record for record in other_evidence if record is not continuity_anchor]
            return [primary, continuity_anchor, *identities, *wardrobes, *groomings, *remaining][:limit]
    if len(identity_and_wardrobe) <= max(0, limit - 1):
        return [primary, *identity_and_wardrobe, *other_evidence][:limit]
    return [primary, *identities, *wardrobes, *groomings, *other_evidence][:limit]


def _identity_only_reference_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep only authoritative mapped portraits for an explicit isolation retry."""
    isolated = [
        record
        for record in records
        if "authoritative exact face identity" in str(record.get("role") or "").lower()
    ]
    if not isolated:
        raise ValueError(
            "identity-only reference mode requires an active mapped likeness"
        )
    return isolated


def generation_call_plan(requested_attempts: int = 2) -> dict[str, Any]:
    """Declare the model-call budget for the unified generate/verify/repair loop."""
    attempts = _automatic_attempt_limit(requested_attempts)
    return {
        "lifecycle": [
            "semantic_plan",
            "generate_or_edit",
            "verify_pixels",
            "targeted_edit_repair_if_critical",
            "verify_repair",
            "accept_or_stop",
        ],
        "planner_calls": "0 if cached/disabled, otherwise 1",
        "image_calls_without_repair": 1,
        "verifier_calls_without_repair": 1,
        "model_calls_without_repair": {"min": 2, "max": 3},
        "maximum_image_attempts": attempts,
        "maximum_image_calls": attempts,
        "maximum_verifier_calls": attempts,
        "maximum_model_calls": {"min": attempts * 2, "max": attempts * 2 + 1},
        "fallback_note": (
            "Each image attempt may contact additional configured providers only when an earlier "
            "provider fails; the audit ledger records those calls individually."
        ),
    }


def _mapped_characters(bundle: dict[str, Any], project_id: str | None = None) -> set[str]:
    return {
        str(character.get("id"))
        for character in ((bundle.get("bible") or {}).get("characters") or [])
        if _character_has_identity_ref(character, project_id)
    }


def _check_identity_evidence(results: list[dict[str, Any]], references: list[dict[str, Any]]) -> None:
    """A passing model response cannot establish identity without that actor's photo."""
    attached = {ref.get("character_id") for ref in references if ref.get("kind") == "identity" and ref.get("bytes")}
    for item in results:
        if (item.get("category") == "likeness" and item.get("character_id")
                and item["character_id"] not in attached):
            item.update({"pass": None, "missing_identity_reference": True,
                         "notes": "No portrait for this character fit in the reference set. Review manually."})


def _verification_non_retry_reason(
    results: list[dict[str, Any]], verifier_metadata: dict[str, Any]
) -> str | None:
    """Return why another paid image cannot repair the verification failure."""
    status = str(verifier_metadata.get("status") or "").strip().lower()
    if status != "completed":
        return f"verifier_{status or 'unavailable'}"
    failed_categories = {
        str(item.get("category") or "").strip().lower()
        for item in results
        if item.get("required") and item.get("pass") is not True
    }
    roles = [str(role) for role in verifier_metadata.get("reference_roles") or []]
    has_identity_reference = any(
        _role_is_identity_authority(role) for role in roles
    )
    if any(item.get("required") and item.get("missing_identity_reference") for item in results):
        return "likeness_reference_missing"
    if "likeness" in failed_categories and not has_identity_reference:
        return "likeness_reference_missing"
    return None


def _retain_selected_verification(previous: dict[str, Any], current: dict[str, Any], digest: str) -> None:
    """Keep legacy accepted evidence on the first retry and reject stale snapshots."""
    source = current if current.get("accepted") else previous
    if digest and (source.get("selected_verification") or {}).get("sha256", digest) == digest:
        current["selected_verification"] = {"sha256": digest, "items": selected_verification_items(source)}


def generate_one_shot(
    project_id: str,
    shot_id: str,
    *,
    provider: str | None = None,
    max_attempts: int = 5,
    auto_approve: bool = False,
    shot_overrides: dict[str, Any] | None = None,
    audit_run_id: str | None = None,
    repair_from_existing: bool = False,
    repair_instructions: str | None = None,
    identity_anchor_shot_id: str | None = None,
    geography_anchor_shot_id: str | None = None,
    identity_only_references: bool = False,
) -> dict[str, Any]:
    """Generate one shot; returns verify report and updates the project bundle."""
    bundle = read_bundle(project_id)
    cast_ids = [c["id"] for c in (bundle.get("bible") or {}).get("characters") or [] if c.get("id")]
    if len(set(cast_ids)) != len(cast_ids):
        raise ImageProviderError("Characters share an ID. Recompute the project and review cast mappings before generation.")
    shots = list((bundle.get("shot_plan") or {}).get("shots") or [])
    shot = next((s for s in shots if s.get("id") == shot_id), None)
    if not shot:
        raise KeyError(f"Shot not found: {shot_id}")
    root = assets_dir(project_id)
    selected_output = root / "shots" / shot_id / "selected.png"
    starting_selected_fingerprint = _selected_fingerprint(selected_output)

    overrides = shot_overrides or {}
    changed = False
    for field in ("shot_size", "angle", "movement", "coverage"):
        val = overrides.get(field)
        if val is not None and str(val).strip():
            shot[field] = str(val).strip()
            changed = True
    if overrides.get("lens_mm") is not None:
        shot["lens_mm"] = int(overrides["lens_mm"])
        changed = True
    # Always rebuild so scene costume / look overrides reach UI + CLI generation.
    if changed:
        bundle["shot_plan"] = {"shots": shots}
    from storyboard.scene_wardrobe import (
        seed_story_day_arcs_on_bundle,
        synchronize_continued_wardrobe_on_bundle,
    )

    bundle = seed_story_day_arcs_on_bundle(bundle, force=False)
    bundle = synchronize_continued_wardrobe_on_bundle(bundle)
    from storyboard.wardrobe import ensure_wardrobe_catalog

    bundle = ensure_wardrobe_catalog(bundle)
    bundle = rebuild_shot_prompt(bundle, shot_id)
    write_bundle(project_id, bundle)
    bundle, recovery = reconcile_generation_assets(project_id, read_bundle(project_id))
    write_bundle(project_id, bundle)
    shots = list((bundle.get("shot_plan") or {}).get("shots") or [])
    shot = next((s for s in shots if s.get("id") == shot_id), None)
    assert shot is not None

    prompts = (bundle.get("prompts") or {}).get("by_shot") or {}
    entry = prompts.get(shot_id) or {}
    prompt = str(entry.get("prompt") or "")
    checklist = list(entry.get("checklist") or [])
    mapped = _mapped_characters(bundle, project_id)
    existing_ids = {str(item.get("id")) for item in checklist}
    checklist.extend(
        item
        for item in manifest_checklist(shot, mapped)
        if str(item.get("id")) not in existing_ids
    )
    checklist = _prepare_checklist_for_shot(shot, checklist)

    provider_id = (
        provider
        or (bundle.get("aesthetic") or {}).get("selected_image_model")
        or os.environ.get("PREPRO_DEFAULT_IMAGE_PROVIDER", "auto")
    )
    dump = begin_stage(
        project_id,
        shot_id if shot_id.startswith("beat_") else f"beat_{int(shot.get('beat_order') or 0):03d}_{shot_id}",
        meta={"shot_id": shot_id, "audit_run_id": audit_run_id},
    )
    dump.input(
        shot=shot,
        settings={
            "preferred_provider": provider_id,
            "max_attempts_requested": max_attempts,
            "auto_approve": auto_approve,
            "shot_overrides": overrides,
            "repair_from_existing": repair_from_existing,
            "repair_instructions": repair_instructions,
            "identity_anchor_shot_id": identity_anchor_shot_id,
            "geography_anchor_shot_id": geography_anchor_shot_id,
            "identity_only_references": identity_only_references,
            "audit_run_id": audit_run_id,
        },
        asset_recovery=recovery,
        source_prompt=dump.file("source_prompt.txt", prompt),
    )
    with audit_scope(
        project_id=project_id,
        run_id=audit_run_id,
        beat_id=shot_id,
        beat_order=shot.get("beat_order"),
        attempt=0,
        operation="semantic_planner",
    ):
        planner_result = plan_storyboard_beat(project_id, bundle, shot, prompt)
    dump.input(semantic_planner=planner_result)
    semantic_plan = (
        dict(planner_result.get("plan") or {})
        if planner_result.get("status") in ("completed", "cached")
        else {}
    )
    active_ids = [
        str(cid) for cid in semantic_plan.get("active_character_ids") or [] if str(cid)
    ] or resolve_active_character_ids(bundle, shot)
    checklist = _scope_checklist_to_active_cast(checklist, bundle, active_ids, project_id)
    dump.input(active_character_ids=active_ids, checklist=checklist)
    base_reference_records = load_generation_reference_records(
        project_id, bundle, shot, semantic_plan=semantic_plan
    )
    if identity_only_references:
        base_reference_records = _identity_only_reference_records(
            base_reference_records
        )
    dump.input(references=base_reference_records)
    shot_dir = root / "shots" / shot_id / "candidates"
    shot_dir.mkdir(parents=True, exist_ok=True)

    attempts: list[dict[str, Any]] = []
    accepted = False
    superseded_by_concurrent_acceptance: dict[str, Any] | None = None
    last_path: str | None = None
    last_bytes: bytes | None = None
    explicit_repair_record: dict[str, Any] | None = None
    selected_primary_sources = sum(
        bool(value)
        for value in (
            identity_anchor_shot_id,
            geography_anchor_shot_id,
            repair_from_existing,
        )
    )
    if selected_primary_sources > 1:
        raise ValueError(
            "choose only one primary edit source: current still, adjacent identity anchor, or adjacent geography anchor"
        )
    if identity_only_references and selected_primary_sources:
        raise ValueError(
            "identity-only reference mode requires fresh generation without a pixel edit source"
        )
    adjacent_identity_anchor = _verified_adjacent_edit_anchor(
        root, bundle, shot, identity_anchor_shot_id, active_ids, project_id
    )
    adjacent_geography_anchor = _verified_adjacent_geography_edit_anchor(
        root, bundle, shot, geography_anchor_shot_id
    )
    if repair_from_existing:
        source = existing_repair_source(project_id, shot_id)
        if source:
            source_path, source_label = source
            raw = source_path.read_bytes()
            explicit_repair_record = {
                "bytes": raw,
                "role": (
                    f"PRIMARY REPAIR SOURCE — {source_label}; preserve everything not named "
                    "in the repair instructions, while fixing the requested defects"
                ),
                "path": str(source_path),
                "relative_path": source_path.relative_to(root).as_posix(),
                "sha256": sha256_bytes(raw),
                "size_bytes": len(raw),
                "order": 1,
                "kind": "repair_primary",
            }
    repair_constraints = (
        _prior_verifier_repair_constraints(bundle, shot_id)
        if explicit_repair_record is not None
        else []
    )
    fresh_identity_source_retry = _requires_fresh_identity_source(repair_constraints)
    fresh_composition_retry = _requires_fresh_composition(repair_constraints)
    max_attempts = _automatic_attempt_limit(max_attempts)
    used_provider_id = "auto"

    for attempt in range(1, max_attempts + 1):
        retry_record: dict[str, Any] | None = None
        if last_bytes is not None and last_path and not fresh_composition_retry:
            retry_path = Path(last_path)
            retry_record = {
                "bytes": last_bytes,
                "role": (
                    "PRIMARY REPAIR SOURCE — previous failed candidate; preserve its valid "
                    "composition, identity, wardrobe, geography, and lighting while fixing only "
                    "the verifier defects listed in Repair constraints"
                ),
                "path": str(retry_path),
                "relative_path": retry_path.relative_to(root).as_posix(),
                "sha256": sha256_bytes(last_bytes),
                "size_bytes": len(last_bytes),
                "order": 1,
                "kind": "repair_primary",
            }
        primary = adjacent_identity_anchor or adjacent_geography_anchor or (
            None
            if fresh_composition_retry or fresh_identity_source_retry
            else (retry_record or explicit_repair_record)
        )
        max_refs = max(1, min(int(os.environ.get("PREPRO_MAX_IMAGE_REFS", "5")), 10))
        reference_records = _bounded_reference_records(
            base_reference_records, primary, max_refs
        )
        for index, record in enumerate(reference_records, start=1):
            record["order"] = index
        reference_images = [record["bytes"] for record in reference_records]
        reference_roles = [str(record["role"]) for record in reference_records]
        prompt_plan = compile_codex_production_brief(
            bundle, shot, prompt, reference_records, semantic_plan=semantic_plan
        )
        prompt_plan["semantic_planner"] = planner_result
        base_prompt = str(prompt_plan["prompt"])
        repair_parts: list[str] = []
        if repair_instructions and str(repair_instructions).strip():
            repair_parts.append(
                "User-requested repair — change only this while preserving unrelated pixels and continuity:\n"
                + str(repair_instructions).strip()
            )
        if repair_constraints:
            repair_parts.append(
                "Verifier repair constraints — preserve unrelated composition and continuity:\n"
                + "\n".join(repair_constraints)
            )
        if adjacent_identity_anchor:
            repair_parts.append(
                "Verified-adjacent identity recovery — preserve the accepted shared face, "
                "grooming, scale, and cinematic integration from the primary pixel anchor "
                "while advancing only this beat's action. The mapped likeness references "
                "remain the sole identity authority; do not copy the anchor's expression or "
                "retain its prior-beat action, and re-verify the completed frame in full."
            )
        if adjacent_geography_anchor:
            repair_parts.append(
                "Verified-adjacent geography recovery — preserve the accepted landmark "
                "silhouette, exact signature-element counts, symmetry, layout, perspective, "
                "lighting, and environmental continuity from the primary pixel anchor while "
                "changing only this beat's action. Remove every person, prop, gesture, or "
                "event not required by the target beat and re-verify the completed frame in full."
            )
        if identity_only_references:
            repair_parts.append(
                "Identity-isolation reconstruction — repeated identity drift indicates visual "
                "reference contamination. Generate fresh using only the ordered authoritative "
                "mapped portrait input(s). Preserve staging, wardrobe, location, grooming, lens, "
                "and action from the text production brief; do not copy portrait expression, pose, "
                "wardrobe, lighting, or backdrop, and run the complete verifier before acceptance."
            )
        if fresh_identity_source_retry:
            repair_parts.append(
                "Fresh identity-source retry — do not use the rejected pixels as an edit target, "
                "because they can propagate the failed identity or grooming. Generate from the "
                "authoritative mapped likeness, current grooming lock, and continuity-only "
                "references while preserving the intended staging, geography, wardrobe, lens, "
                "and narrative instant from the production brief."
            )
        elif fresh_composition_retry:
            repair_parts.append(
                "Fresh-composition retry — do not edit or imitate the rejected candidate. "
                "Generate a materially distinct camera position, framing, body pose, gesture, "
                "and background arrangement while preserving the beat's identity, wardrobe, "
                "location, continuity, and exact narrative instant."
            )
        if primary and not repair_parts:
            repair_parts.append(
                "Use Image 1 as the existing still to repair. Preserve its correct identity, "
                "wardrobe, location, lighting, screen direction, and composition; update only "
                "what the current beat production brief requires."
            )
        if repair_parts:
            repair_section = "\n\nREPAIR MODE\n" + "\n\n".join(repair_parts)
            policy_marker = policy_block()
            if policy_marker and policy_marker in base_prompt:
                head, tail = base_prompt.split(policy_marker, 1)
                working_prompt = head + repair_section + policy_marker + tail
            else:
                working_prompt = base_prompt + repair_section
        else:
            working_prompt = base_prompt
        started_at = utc_now()
        verifier_metadata = verifier_request(checklist, reference_roles)
        receipt_path = root / "shots" / shot_id / "generation_receipts" / f"attempt_{attempt:02d}.json"
        fallback_notes: list[str] = []
        attempt_dump = dump.child(f"attempt_{attempt:02d}")
        attempt_dump.input(
            references=reference_records,
            prompt_plan={k: v for k, v in prompt_plan.items() if k not in ("semantic_planner", "prompt")},
            repair_constraints=repair_constraints,
            final_prompt=attempt_dump.file("final_prompt.txt", working_prompt),
            verifier_request=verifier_metadata,
        )
        try:
            with audit_scope(
                project_id=project_id,
                run_id=audit_run_id,
                beat_id=shot_id,
                beat_order=shot.get("beat_order"),
                attempt=attempt,
                operation="image_generation",
            ):
                img, used_provider_id, fallback_notes = generate_with_fallback(
                    working_prompt,
                    reference_images,
                    preferred=provider_id,
                    project_id=project_id,
                    shot_id=shot_id,
                    require_references=bool(
                        adjacent_identity_anchor or adjacent_geography_anchor or explicit_repair_record
                    ),
                )
        except CursorGenerateImageNeeded as exc:
            abs_refs: list[str] = []
            root_assets = assets_dir(project_id)
            for record in reference_records:
                rel = str(record.get("path") or "").strip()
                if not rel:
                    continue
                candidate = Path(rel)
                if not candidate.is_file():
                    candidate = root_assets / rel
                if candidate.is_file():
                    abs_refs.append(str(candidate.resolve()))
            job = build_job(
                project_id,
                shot,
                prompt=working_prompt,
                reference_paths=abs_refs,
                api_errors=list(exc.job.get("api_errors") or []),
            )
            upsert_job(project_id, job)
            provider_metadata = provider_request("cursor", working_prompt, len(reference_images))
            queued_receipt = receipt(
                beat=shot,
                attempt=attempt,
                base_prompt=prompt,
                final_prompt=working_prompt,
                references=reference_records,
                provider={**provider_metadata, "preferred": provider_id, "queued": True},
                checklist=checklist,
                verifier=verifier_metadata,
                repair_constraints=repair_constraints,
                status="cursor_generate_queued",
                error=str(exc),
                started_at=started_at,
                completed_at=utc_now(),
                prompt_plan=prompt_plan,
            )
            atomic_json(receipt_path, queued_receipt)
            attempt_dump.output(
                status="cursor_generate_queued",
                error=str(exc),
                cursor_job=job,
                receipt_path=str(receipt_path.relative_to(root)),
            )
            for s in shots:
                if s["id"] == shot_id:
                    s["status"] = "cursor_generate_queued"
            bundle["shot_plan"] = {"shots": shots}
            write_bundle(project_id, bundle)
            raise CursorGenerateImageNeeded(job) from exc
        except ImageProviderError as exc:
            provider_metadata = provider_request(
                (provider_id or "auto"), working_prompt, len(reference_images)
            )
            error_receipt = receipt(
                beat=shot,
                attempt=attempt,
                base_prompt=prompt,
                final_prompt=working_prompt,
                references=reference_records,
                provider=provider_metadata,
                checklist=checklist,
                verifier=verifier_metadata,
                repair_constraints=repair_constraints,
                status="generation_error",
                error=str(exc),
                started_at=started_at,
                completed_at=utc_now(),
                prompt_plan=prompt_plan,
            )
            error_receipt["provider_error"] = {
                "code": exc.code,
                "moderation": exc.moderation,
                "moderation_stage": exc.moderation_stage,
                "candidate_created": False,
                "selected_image_preserved": True,
                "retry_requires_prompt_revision": exc.moderation,
            }
            atomic_json(receipt_path, error_receipt)
            attempt_dump.output(
                status="generation_error",
                error=str(exc),
                provider_error=error_receipt["provider_error"],
                provider_request=provider_metadata,
                receipt_path=str(receipt_path.relative_to(root)),
            )
            raise
        provider_metadata = {
            **provider_request(used_provider_id, working_prompt, len(reference_images)),
            "preferred": provider_id,
            "fallback_skipped": fallback_notes,
        }
        img, dimension_normalization = _normalize_near_match_dimensions(
            img,
            primary_reference=primary,
            provider_metadata=provider_metadata,
            content_safe_crop_authorized=bool(
                overrides.get("content_safe_center_crop_authorized")
            ),
        )
        provider_metadata["output_dimensions"] = dimension_normalization
        attempt_dump.output(
            provider_request=provider_metadata,
            candidate=attempt_dump.file("candidate.png", img),
            dimension_normalization=dimension_normalization,
        )
        if is_stub_image_bytes(img):
            attempt_dump.output(status="invalid_placeholder", error="Image provider returned a stub placeholder")
            atomic_json(
                receipt_path,
                receipt(
                    beat=shot,
                    attempt=attempt,
                    base_prompt=prompt,
                    final_prompt=working_prompt,
                    references=reference_records,
                    provider=provider_metadata,
                    checklist=checklist,
                    verifier=verifier_metadata,
                    output_bytes=img,
                    repair_constraints=repair_constraints,
                    status="invalid_placeholder",
                    error="Image provider returned a stub placeholder",
                    started_at=started_at,
                    completed_at=utc_now(),
                    prompt_plan=prompt_plan,
                ),
            )
            raise ImageProviderError(
                "Image provider returned a stub placeholder. "
                "Configure OPENAI_API_KEY / XAI_API_KEY, or use Pollinations via auto fallback."
            )
        path = shot_dir / f"attempt_{attempt}.png"
        atomic_bytes(path, img)
        last_path = str(path)
        last_bytes = img
        with audit_scope(
            project_id=project_id,
            run_id=audit_run_id,
            beat_id=shot_id,
            beat_order=shot.get("beat_order"),
            attempt=attempt,
            operation="vision_verifier",
        ):
            results, verifier_metadata = vision_verify_with_receipt(
                checklist,
                working_prompt,
                img,
                reference_records=reference_records,
            )
        _check_identity_evidence(results, reference_records)
        results.append(_dimension_validation_result(dimension_normalization))
        results.append(_cross_beat_duplicate_result(root, shot_id, img))
        required_ok = all(
            (not it.get("required")) or it.get("pass") is True for it in results
        )
        non_retry_reason = (
            None if required_ok else _verification_non_retry_reason(results, verifier_metadata)
        )
        retryable_failures = _retryable_required_failures(results)
        if not required_ok and not non_retry_reason and not retryable_failures:
            non_retry_reason = "noncritical_failures_only"
        attempt_receipt = receipt(
            beat=shot,
            attempt=attempt,
            base_prompt=prompt,
            final_prompt=working_prompt,
            references=reference_records,
            provider=provider_metadata,
            checklist=checklist,
            verifier=verifier_metadata,
            validation=results,
            output_path=path,
            output_bytes=img,
            repair_constraints=repair_constraints,
            status=(
                "validated_pass"
                if required_ok
                else "verification_blocked"
                if non_retry_reason
                else "validated_fail"
            ),
            started_at=started_at,
            completed_at=utc_now(),
            prompt_plan=prompt_plan,
        )
        attempt_receipt["retry_policy"] = {
            "automatic_attempt_cap": max_attempts,
            "retryable_failure_ids": [
                str(item.get("id") or "") for item in retryable_failures
            ],
            "non_retry_reason": non_retry_reason,
            "decision": (
                "accepted"
                if required_ok
                else "stop_for_review"
                if non_retry_reason or attempt >= max_attempts
                else "retry_once"
            ),
            "repair_strategy": (
                "edit_verified_adjacent_identity_anchor"
                if adjacent_identity_anchor
                else "edit_verified_adjacent_geography_anchor"
                if adjacent_geography_anchor
                else "fresh_generation_identity_isolation"
                if identity_only_references
                else "fresh_generation_for_compositional_reuse"
                if fresh_composition_retry
                else "edit_primary_candidate"
                if primary
                else "generate"
            ),
        }
        atomic_json(receipt_path, attempt_receipt)
        attempt_dump.output(
            status=attempt_receipt.get("status"),
            verifier_result={"results": results, "metadata": verifier_metadata},
            decision=attempt_receipt["retry_policy"],
            receipt_path=str(receipt_path.relative_to(root)),
        )
        attempts.append(
            {
                "attempt": attempt,
                "provider": used_provider_id,
                "fallback_errors": list(fallback_notes),
                "path": last_path,
                "prompt": working_prompt,
                "reference_roles": reference_roles,
                "prompt_compiler": prompt_plan.get("compiler_id"),
                "active_character_ids": prompt_plan.get("active_character_ids"),
                "semantic_planner_status": planner_result.get("status"),
                "items": results,
                "non_retry_reason": non_retry_reason,
                "retryable_failure_ids": [
                    str(item.get("id") or "") for item in retryable_failures
                ],
            }
        )
        if required_ok:
            pending = root / "shots" / shot_id / "pending.png"
            with _acceptance_lock(root, shot_id):
                superseded_by_concurrent_acceptance = _concurrent_acceptance(
                    selected_output, starting_selected_fingerprint
                )
                if superseded_by_concurrent_acceptance is None:
                    atomic_bytes(pending, img)
                    if auto_approve:
                        replaced_output = _preserve_replaced_selected(
                            root, shot_id, selected_output, img
                        )
                        atomic_bytes(selected_output, img)
                        accepted = True
                        accepted_receipt_path = receipt_path.parent / "accepted.json"
                        atomic_json(
                            accepted_receipt_path,
                            {
                                **attempt_receipt,
                                "status": "accepted",
                                "accepted_at": utc_now(),
                                "output": {
                                    "path": str(selected_output),
                                    "bytes": len(img),
                                    "sha256": sha256_bytes(img),
                                },
                                "replaced_output": replaced_output,
                            },
                        )
                        for s in shots:
                            if s["id"] == shot_id:
                                s["status"] = "accepted"
                                s["generation_receipt"] = str(
                                    accepted_receipt_path.relative_to(root)
                                )
                    else:
                        for s in shots:
                            if s["id"] == shot_id:
                                s["status"] = "pending_review"
            if superseded_by_concurrent_acceptance is not None:
                attempt_receipt["status"] = "superseded_by_concurrent_acceptance"
                attempt_receipt["concurrency_guard"] = superseded_by_concurrent_acceptance
                attempt_receipt["retry_policy"]["decision"] = "skip_concurrent_acceptance"
                atomic_json(receipt_path, attempt_receipt)
            break
        if non_retry_reason:
            candidate_bytes = last_bytes if last_bytes else img
            if candidate_bytes:
                with _acceptance_lock(root, shot_id):
                    superseded_by_concurrent_acceptance = _concurrent_acceptance(
                        selected_output, starting_selected_fingerprint
                    )
                    if superseded_by_concurrent_acceptance is None:
                        pending = root / "shots" / shot_id / "pending.png"
                        atomic_bytes(pending, candidate_bytes)
                        for s in shots:
                            if s["id"] == shot_id:
                                s["status"] = "pending_review"
                if superseded_by_concurrent_acceptance is not None:
                    attempt_receipt["status"] = "superseded_by_concurrent_acceptance"
                    attempt_receipt["concurrency_guard"] = superseded_by_concurrent_acceptance
                    attempt_receipt["retry_policy"]["decision"] = "skip_concurrent_acceptance"
                    atomic_json(receipt_path, attempt_receipt)
            else:
                for s in shots:
                    if s["id"] == shot_id:
                        s["status"] = "pending_review"
            break
        repair_constraints = [
            f"- {it.get('category')}: {it.get('notes') or it.get('criterion')}"
            for it in results
            if it.get("required") and not it.get("pass")
        ]
        fresh_identity_source_retry = False
        fresh_composition_retry = _requires_fresh_composition(results)
        for s in shots:
            if s["id"] == shot_id:
                s["status"] = (
                    "verifying" if attempt < max_attempts else "failed_max_attempts"
                )

    if (
        superseded_by_concurrent_acceptance is None
        and last_bytes is not None
        and not any(
            s.get("id") == shot_id and s.get("status") in ("accepted", "pending_review")
            for s in shots
        )
    ):
        with _acceptance_lock(root, shot_id):
            superseded_by_concurrent_acceptance = _concurrent_acceptance(
                selected_output, starting_selected_fingerprint
            )
            if superseded_by_concurrent_acceptance is None:
                pending = root / "shots" / shot_id / "pending.png"
                atomic_bytes(pending, last_bytes)
                for s in shots:
                    if s["id"] == shot_id:
                        s["status"] = "pending_review"

    if superseded_by_concurrent_acceptance is not None:
        latest_bundle = read_bundle(project_id)
        latest_shots = list((latest_bundle.get("shot_plan") or {}).get("shots") or shots)
        checkpoint = build_generation_checkpoint(project_id, latest_shots)
        report = {
            "shot_id": shot_id,
            "attempt": len(attempts),
            "max_attempts": max_attempts,
            "model": used_provider_id,
            "preferred_provider": provider_id,
            "fallback_errors": (
                list(attempts[-1].get("fallback_errors") or []) if attempts else []
            ),
            "items": (attempts[-1]["items"] if attempts else checklist),
            "attempts": attempts,
            "accepted": True,
            "pending_review": False,
            "selected_path": str(selected_output),
            "superseded_by_concurrent_acceptance": superseded_by_concurrent_acceptance,
            "audit_run_id": audit_run_id,
            "recovery": recovery,
            "checkpoint": checkpoint,
            "call_plan": generation_call_plan(max_attempts),
            "selected_url": (
                f"/api/prepro/asset?project_id={project_id}&path=shots/{shot_id}/selected.png"
            ),
        }
        dump.output(
            result={k: v for k, v in report.items() if k != "attempts"},
            attempts=[f"attempt_{row['attempt']:02d}" for row in attempts],
        )
        return report

    verify = dict(bundle.get("verify") or {})
    by_shot = dict(verify.get("by_shot") or {})
    previous = by_shot.get(shot_id) or {}
    by_shot[shot_id] = {
        "shot_id": shot_id,
        "attempt": len(attempts),
        "max_attempts": max_attempts,
        "model": used_provider_id,
        "preferred_provider": provider_id,
        "fallback_errors": (
            list(attempts[-1].get("fallback_errors") or []) if attempts else []
        ),
        "items": (attempts[-1]["items"] if attempts else checklist),
        "attempts": attempts,
        "accepted": accepted,
        "pending_review": not accepted and last_bytes is not None,
        "selected_path": last_path if accepted else None,
    }
    selected_digest = (
        sha256_bytes(last_bytes) if accepted and last_bytes
        else (starting_selected_fingerprint or {}).get("sha256")
    )
    if selected_digest:
        _retain_selected_verification(previous, by_shot[shot_id], selected_digest)
    verify["by_shot"] = by_shot
    bundle["verify"] = verify
    bundle["shot_plan"] = {"shots": shots}
    aes = dict(bundle.get("aesthetic") or {})
    # Keep auto preference in the UI; record last successful provider separately.
    if (provider_id or "").strip().lower() in ("", "auto", "fallback"):
        aes["selected_image_model"] = "auto"
        aes["last_image_provider"] = used_provider_id
    else:
        aes["selected_image_model"] = provider_id
        aes["last_image_provider"] = used_provider_id
    bundle["aesthetic"] = aes
    write_bundle(project_id, bundle)
    checkpoint = build_generation_checkpoint(project_id, shots)

    report = dict(by_shot[shot_id])
    report["audit_run_id"] = audit_run_id
    report["recovery"] = recovery
    report["checkpoint"] = checkpoint
    report["call_plan"] = generation_call_plan(max_attempts)
    pending_rel = f"shots/{shot_id}/pending.png"
    selected_rel = f"shots/{shot_id}/selected.png"
    if (root / pending_rel).is_file():
        report["pending_url"] = f"/api/prepro/asset?project_id={project_id}&path={pending_rel}"
    if (root / selected_rel).is_file():
        report["selected_url"] = f"/api/prepro/asset?project_id={project_id}&path={selected_rel}"
    dump.output(
        result={k: v for k, v in report.items() if k != "attempts"},
        attempts=[f"attempt_{row['attempt']:02d}" for row in report.get("attempts") or []],
    )
    return report


def generate_batch(
    project_id: str,
    shot_ids: list[str] | None = None,
    *,
    two_wave: bool = False,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Generate several beats sequentially via ``generate_one_shot``.

    With ``two_wave=True`` anchors/milestones (wave 1) render before fill-in beats
    (wave 2) using ``plan_generation_waves``; otherwise script order is kept.
    """
    order = batch_shot_order(project_id, shot_ids, two_wave=two_wave)
    return [generate_one_shot(project_id, sid, **kwargs) for sid in order]


def batch_shot_order(project_id: str, shot_ids: list[str] | None, *, two_wave: bool) -> list[str]:
    """Only an omitted selection includes every shot."""
    if shot_ids == []:
        return []
    bundle = read_bundle(project_id)
    all_shots = list((bundle.get("shot_plan") or {}).get("shots") or [])
    wanted = set(shot_ids) if shot_ids is not None else None
    shots = [s for s in all_shots if wanted is None or s.get("id") in wanted]
    order = [str(s.get("id")) for s in shots]
    if two_wave and shots:
        from storyboard.scene_continuity import (
            build_scene_continuity_ledger,
            plan_generation_waves,
        )

        ledger: dict[str, Any] = {"silent_entities": [], "beats": {}}
        for seq_id in dict.fromkeys(str(s.get("sequence_id") or "") for s in shots):
            part = build_scene_continuity_ledger(bundle, seq_id)
            ledger["silent_entities"].extend(part.get("silent_entities") or [])
            ledger["beats"].update(part.get("beats") or {})
        waves = plan_generation_waves(shots, ledger)
        order = [*waves["wave_1"], *waves["wave_2"]]
    return order
