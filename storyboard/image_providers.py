"""Pluggable image providers. LLM/image APIs only — generation step."""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from storyboard.cost_audit import AuditPersistenceError, record_call
from storyboard.generation_policy import provider_request, sha256_bytes, verifier_request
from storyboard.http_client import HttpError, request_json
from storyboard.llm_client import (
    DEFAULT_GEMINI_API_BASE,
    build_chat_client,
    gemini_api_key,
    is_schema_bad_request,
)
from storyboard.offline_mode import offline_mode

try:
    from dotenv import load_dotenv

    # storyboard/image_providers.py → app root is parents[1] (screenplay/)
    _app = Path(__file__).resolve().parents[1]
    load_dotenv(_app / ".env")
except ImportError:
    pass


class ImageProviderError(RuntimeError):
    """Raised when a configured provider fails (do not silently stub)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "",
        moderation: bool = False,
        moderation_stage: str = "",
    ) -> None:
        super().__init__(message)
        self.code = code
        self.moderation = moderation
        self.moderation_stage = moderation_stage


def _openai_moderation_details(exc: Exception) -> tuple[bool, str, str]:
    """Extract stable moderation metadata without depending on one SDK shape."""
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) and isinstance(body.get("error"), dict) else body
    error = error if isinstance(error, dict) else {}
    code = str(error.get("code") or getattr(exc, "code", "") or "")
    stage = str(error.get("moderation_stage") or error.get("stage") or "")
    blob = " ".join(str(value) for value in (exc, body, code, stage) if value is not None).lower()
    markers = (
        "moderation_blocked",
        "moderation blocked",
        "safety system",
        "safety_violations",
        "safety violation",
        "content policy",
    )
    return any(marker in blob for marker in markers), code, stage


# StubProvider canvas fill — used to detect leftover placeholder stills on disk.
STUB_BG_RGB = (28, 32, 40)


def is_stub_image_bytes(data: bytes) -> bool:
    """True for Phase-A placeholder PNGs (small + stub canvas color)."""
    if not data or len(data) > 80_000:
        return False
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(data)) as im:
            rgb = im.convert("RGB")
            if rgb.size != (1280, 720):
                return False
            return rgb.getpixel((40, 40)) == STUB_BG_RGB
    except Exception:
        return False


def is_stub_image_path(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        if path.stat().st_size > 80_000:
            return False
        return is_stub_image_bytes(path.read_bytes())
    except Exception:
        return False


def _usable_still(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 1000 and not is_stub_image_path(path)
    except OSError:
        return False


def _latest_verification_passed(bundle: dict[str, Any], shot_id: str) -> bool:
    """True when the shot's latest attempt passed every required checklist item."""
    row = ((bundle.get("verify") or {}).get("by_shot") or {}).get(shot_id) or {}
    required = [item for item in row.get("items") or [] if item.get("required")]
    return bool(required) and all(item.get("pass") is True for item in required)


def continuity_still(root: Path, bundle: dict[str, Any], shot_id: str) -> tuple[str, str] | None:
    """Still usable as continuity evidence for later beats, with its trust level.

    ``selected.png`` is accepted. ``pending.png`` is also written for frames that failed
    verification, so it only counts when its latest verification passed; it wins over an
    older accepted still (regeneration after a wardrobe change). Returns
    ``(relative_path, "accepted" | "verified")`` or ``None``.
    """
    selected = root / "shots" / shot_id / "selected.png"
    pending = root / "shots" / shot_id / "pending.png"
    has_selected = _usable_still(selected)
    if _usable_still(pending) and _latest_verification_passed(bundle, shot_id):
        if not has_selected or pending.stat().st_mtime > selected.stat().st_mtime:
            return f"shots/{shot_id}/pending.png", "verified"
    if has_selected:
        return f"shots/{shot_id}/selected.png", "accepted"
    return None


def load_generation_reference_records(
    project_id: str,
    bundle: dict[str, Any],
    shot: dict[str, Any],
    semantic_plan: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Load ordered references with the exact provenance needed for receipts."""
    from storyboard.prepro_store import assets_dir

    root = assets_dir(project_id).resolve()
    max_refs = max(0, min(int(os.environ.get("PREPRO_MAX_IMAGE_REFS", "5")), 10))
    loaded: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(rel_or_path: str, role: str, kind: str = "other") -> None:
        if len(loaded) >= max_refs:
            return
        rel = str(rel_or_path or "").replace("\\", "/").lstrip("/")
        if not rel or ".." in rel.split("/"):
            return
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return
        key = str(path)
        if key in seen:
            return
        raw = path.read_bytes()
        if not raw:
            return
        seen.add(key)
        loaded.append(
            {
                "bytes": raw,
                "role": role,
                "kind": kind,
                "path": str(path),
                "relative_path": path.relative_to(root).as_posix(),
                "sha256": sha256_bytes(raw),
                "size_bytes": len(raw),
                "order": len(loaded) + 1,
            }
        )

    shots = list((bundle.get("shot_plan") or {}).get("shots") or [])
    sequences = {
        s.get("id"): s
        for s in ((bundle.get("sequences") or {}).get("sequences") or [])
    }
    current_seq = sequences.get(shot.get("sequence_id")) or {}
    current_index = next(
        (i for i, row in enumerate(shots) if row.get("id") == shot.get("id")), -1
    )
    current_sid = str(shot.get("id") or "")
    from storyboard.codex_prompt_compiler import resolve_active_character_ids

    planned_ids = [
        str(cid)
        for cid in ((semantic_plan or {}).get("active_character_ids") or [])
        if str(cid)
    ]
    active_character_ids = planned_ids or resolve_active_character_ids(bundle, shot)

    continuity_authority = (
        "use for staging, geography, wardrobe, screen direction, lighting, and performance continuity only; "
        "never use as face identity or grooming authority; authoritative likeness and text grooming locks win"
    )
    trust_label = {
        "accepted": (
            "binding accepted continuity frame "
            f"({continuity_authority}; never copy any caption or lettering it may contain)"
        ),
        "verified": (
            "verified continuity frame (passed checks, awaiting review; "
            f"{continuity_authority}; never copy any caption or lettering it may contain)"
        ),
    }

    from storyboard.character_profiles import has_approved_profile, select_character_profile_view

    chars = {
        c.get("id"): c
        for c in ((bundle.get("bible") or {}).get("characters") or [])
    }
    unmapped_active_ids = {
        cid
        for cid in active_character_ids
        if cid in chars
        and not list((chars.get(cid) or {}).get("likeness_paths") or [])
        and not has_approved_profile(project_id, chars.get(cid) or {})
    }

    # Reserve one identity slot for each actually visible mapped character.  The
    # imported manifest may contain the entire scene cast, so use discourse-aware
    # active-cast resolution rather than blindly attaching every scene character.
    max_likeness = int(os.environ.get("PREPRO_MAX_LIKENESS_REFS_PER_CHAR", "1"))
    limit_per_char = max(1, max_likeness)
    identity_candidates: list[tuple[str, dict[str, Any], list[tuple[str, str]]]] = []
    grooming_candidates: list[tuple[str, dict[str, Any], list[str]]] = []
    for cid in active_character_ids:
        character = chars.get(cid) or {}
        paths = list(character.get("likeness_paths") or [])
        selected_profile = select_character_profile_view(
            project_id, character, shot, semantic_plan=semantic_plan
        )
        chosen: list[tuple[str, str]] = []
        if selected_profile is not None:
            profile_rel, view_name = selected_profile
            chosen.append((profile_rel, f"profile:{view_name}"))
        for raw_rel in paths:
            chosen.append((raw_rel, "likeness"))
        if not chosen:
            continue
        identity_candidates.append((cid, character, chosen))
        grooming_paths = list(character.get("grooming_calibration_paths") or [])
        if grooming_paths:
            grooming_candidates.append((cid, character, grooming_paths[:1]))

    # Reserve slots for the preceding beat anchor and authoritative identities
    # BEFORE adding virtual try-on plates so try-ons never starve face portraits.
    anchor_reserved = int(
        current_index > 0
        and shots[current_index - 1].get("sequence_id") == shot.get("sequence_id")
        and bool(continuity_still(root, bundle, str(shots[current_index - 1].get("id") or "")))
    )
    identity_slots = min(
        sum(min(limit_per_char, len(paths)) for _, _, paths in identity_candidates),
        max(0, max_refs - anchor_reserved),
    )

    # The sequence's location master plate is the binding set/axis authority.  Pin one
    # slot for it after identities (never starving mapped face portraits) but before
    # try-ons and any shots[i-1] continuity chaining.
    from storyboard.scene_continuity import build_scene_continuity_ledger, get_sequence_master_plate

    master_rel = str(
        get_sequence_master_plate(bundle, str(shot.get("sequence_id") or "")) or ""
    ).strip()
    master_valid = False
    if master_rel and master_rel != f"shots/{current_sid}/pending.png":
        _clean_rel = master_rel.replace("\\", "/").lstrip("/")
        if _clean_rel and ".." not in _clean_rel.split("/"):
            _master_path = (root / _clean_rel).resolve()
            master_valid = _master_path.is_relative_to(root) and _master_path.is_file()
    master_reserved = int(master_valid and max_refs - anchor_reserved - identity_slots >= 1)

    # Order active characters so the scripted speaker (if any) keeps its try-on
    # plate first when slots are tight in multi-character scenes.
    speaker_name = " ".join(str(shot.get("speaker") or "").upper().split())
    speaker_cids = [
        cid
        for cid in active_character_ids
        if speaker_name
        and (
            " ".join(str((chars.get(cid) or {}).get("name") or "").upper().split()) == speaker_name
            or any(
                " ".join(str(alias or "").upper().split()) == speaker_name
                for alias in ((chars.get(cid) or {}).get("aliases") or [])
            )
        )
    ]
    tryon_order = [*speaker_cids, *[cid for cid in active_character_ids if cid not in speaker_cids]]

    # Per-character virtual try-ons are authoritative wardrobe plates and are
    # loaded before general continuity frames. They are scoped to visible cast,
    # capped by the budget left after reserving identity slots and anchor.
    plate_map = dict(current_seq.get("wardrobe_plate_paths_by_character") or {})
    tryon_budget = max(0, max_refs - anchor_reserved - identity_slots - master_reserved)
    tryon_added = 0
    for cid in tryon_order:
        if tryon_added >= tryon_budget:
            break
        rel = str(plate_map.get(cid) or "").strip()
        if not rel or rel == f"shots/{current_sid}/pending.png":
            continue
        character = chars.get(cid) or {}
        before = len(loaded)
        add(
            rel,
            f"authoritative virtual try-on wardrobe plate for {character.get('name') or cid}: "
            "match exact garments, accessories, colors, materials, and fit; use the separate "
            "likeness reference for face identity; ignore pose and expression",
            kind="wardrobe",
        )
        if len(loaded) > before:
            tryon_added += 1

    # Explicit legacy plates remain binding for backward compatibility. Unlike the earlier Cursor rule,
    # day-arc shots may also use accepted storyboard stills: this is how the live
    # Codex agent preserves exact geography, wardrobe, and performance momentum.
    plate_rel = (current_seq.get("wardrobe_plate_path") or "").strip()
    if plate_rel and plate_rel != f"shots/{current_sid}/pending.png" and not plate_map:
        if len(loaded) < max_refs - anchor_reserved - identity_slots - master_reserved:
            add(
                plate_rel,
                "authoritative wardrobe plate: match exact garments/accessories/colors; "
                "ignore facial expression and pose; text wardrobe lock wins on conflict",
                kind="wardrobe",
            )
    blocking_rel = master_rel if master_valid else ""
    if blocking_rel:
        if len(loaded) < max_refs - anchor_reserved - identity_slots:
            axis = str(current_seq.get("camera_axis") or "").strip()
            axis_text = f" (camera axis: {axis})" if axis else ""
            add(
                blocking_rel,
                "binding location master plate / authoritative geography-blocking plate"
                f"{axis_text}: match left-right laterality, approach direction, set layout, "
                "fixed furniture, background cast placement, and screen direction; "
                "ignore expression",
                kind="blocking",
            )

    available_authority_slots = max(0, max_refs - len(loaded) - anchor_reserved)
    identity_slots = min(
        sum(min(limit_per_char, len(paths)) for _, _, paths in identity_candidates),
        available_authority_slots,
    )
    grooming_slots = min(
        sum(len(paths) for _, _, paths in grooming_candidates),
        max(0, available_authority_slots - identity_slots),
    )

    continuity_budget = max(0, max_refs - identity_slots - grooming_slots - len(loaded))
    if current_index > 0 and continuity_budget:
        selected_by_planner: set[str] = set()
        continuity_used = 0
        planner_purpose = {
            str(sel.get("beat_id") or ""): str(sel.get("purpose") or "LLM-selected continuity evidence").strip()
            for sel in (semantic_plan or {}).get("reference_selection") or []
        }

        # A recurring named role may have no supplied likeness at all. Once an
        # accepted frame establishes that role, retain the earliest accepted
        # depiction as its visual-identity anchor instead of allowing each later
        # beat to invent a new face. This authority is deliberately narrow: it
        # applies only to currently visible unmapped roles and can never override
        # a mapped likeness or a text grooming lock.
        recurring_identity_anchors: dict[str, list[str]] = {}
        for cid in unmapped_active_ids:
            for previous in shots[:current_index]:
                if cid not in set(resolve_active_character_ids(bundle, previous)):
                    continue
                sid = str(previous.get("id") or "")
                selected = root / "shots" / sid / "selected.png"
                if not _usable_still(selected):
                    continue
                rel = f"shots/{sid}/selected.png"
                recurring_identity_anchors.setdefault(rel, []).append(cid)
                break
        for rel, cids in recurring_identity_anchors.items():
            if continuity_used >= continuity_budget:
                break
            names = ", ".join(
                str((chars.get(cid) or {}).get("name") or cid) for cid in cids
            )
            before = len(loaded)
            add(
                rel,
                "binding accepted project-wide recurring-character identity anchor for "
                f"{names}: no authoritative likeness is mapped for "
                f"{'this role' if len(cids) == 1 else 'these roles'}, so preserve only "
                "their established facial geometry, age, complexion, distinguishing features, "
                "and baseline grooming; current text grooming and wardrobe locks still win; "
                "do not copy expression, pose, gaze, lighting, or backdrop; for every character "
                "with a mapped likeness this frame remains continuity-only and never becomes "
                "face or grooming authority",
                kind="continuity",
            )
            if len(loaded) > before:
                continuity_used += 1

        # The preceding beat of the same scene is always the first continuity anchor.
        previous = shots[current_index - 1]
        previous_id = str(previous.get("id") or "")
        still = (
            continuity_still(root, bundle, previous_id)
            if previous.get("sequence_id") == shot.get("sequence_id")
            else None
        )
        if still and continuity_used < continuity_budget:
            why = (
                f"selected by semantic planner: {planner_purpose[previous_id]}"
                if previous_id in planner_purpose
                else "immediately preceding beat"
            )
            before = len(loaded)
            add(still[0], f"{trust_label[still[1]]} (continuity anchor) {why}", kind="continuity")
            if len(loaded) > before:
                continuity_used += 1
            selected_by_planner.add(previous_id)
        for selection in (semantic_plan or {}).get("reference_selection") or []:
            if continuity_used >= continuity_budget:
                break
            sid = str(selection.get("beat_id") or "")
            previous = next(
                (
                    row
                    for row in shots[:current_index]
                    if str(row.get("id") or "") == sid
                    and row.get("sequence_id") == shot.get("sequence_id")
                ),
                None,
            )
            still = continuity_still(root, bundle, sid) if previous else None
            if not still:
                continue
            purpose = str(selection.get("purpose") or "LLM-selected continuity evidence").strip()
            before = len(loaded)
            add(still[0], f"{trust_label[still[1]]} selected by semantic planner: {purpose}", kind="continuity")
            if len(loaded) > before:
                continuity_used += 1
            selected_by_planner.add(sid)

        # Recurring silent background entities (e.g. "waiter", "man in a blue shirt")
        # keep their established look: attach the first accepted still where each
        # currently-present silent entity first appeared.
        silent_anchors: dict[str, list[str]] = {}
        try:
            ledger = build_scene_continuity_ledger(bundle, str(shot.get("sequence_id") or ""))
        except Exception:
            ledger = {}
        beat_row = (ledger.get("beats") or {}).get(current_sid) or {}
        present_labels = set(beat_row.get("present_silent_entities") or [])
        seq_ids_before = [
            str(row.get("id") or "")
            for row in shots[:current_index]
            if row.get("sequence_id") == shot.get("sequence_id")
        ]
        for entity in ledger.get("silent_entities") or []:
            label = str(entity.get("label") or "")
            first_sid = str(entity.get("first_shot_id") or "")
            if label not in present_labels or not first_sid or first_sid == current_sid:
                continue
            if first_sid not in seq_ids_before:
                continue
            first_still = continuity_still(root, bundle, first_sid)
            if not first_still:
                continue
            silent_anchors.setdefault(first_still[0], []).append(label)
        for rel, labels in silent_anchors.items():
            if continuity_used >= continuity_budget:
                break
            before = len(loaded)
            add(
                rel,
                "binding silent recurring-entity first-appearance anchor for "
                f"{', '.join(labels)}: keep the same background person's face-free silhouette, "
                "wardrobe colors, age, and seating position as first established; "
                "continuity-only, never face or grooming authority for any named principal",
                kind="continuity",
            )
            if len(loaded) > before:
                continuity_used += 1

        scored: list[tuple[int, int, str, str]] = []
        active_set = set(active_character_ids)
        for index, previous in enumerate(shots[:current_index]):
            if previous.get("sequence_id") != shot.get("sequence_id"):
                continue
            sid = str(previous.get("id") or "")
            if sid in selected_by_planner:
                continue
            still = continuity_still(root, bundle, sid)
            if not still:
                continue
            previous_active = set(resolve_active_character_ids(bundle, previous))
            overlap = len(active_set & previous_active)
            distance = current_index - index
            establishing = str(previous.get("coverage") or "").lower() == "establishing"
            immediate = distance == 1
            score = overlap * 1000 + (300 if immediate else 0) + (120 if establishing else 0) - distance
            reasons = []
            if overlap:
                reasons.append("active-character staging/wardrobe/performance")
            if immediate:
                reasons.append("immediate action and screen-direction continuity")
            if establishing:
                reasons.append("sequence geography and lighting")
            if not reasons:
                reasons.append("recent sequence continuity")
            scored.append((score, index, still[0], f"{trust_label[still[1]]}: {', '.join(reasons)}"))
        remaining = max(0, continuity_budget - continuity_used)
        for _, _, rel, role in sorted(scored, reverse=True)[:remaining]:
            add(rel, role, kind="continuity")

    # Pitch-deck references follow continuity frames, matching the observed live
    # production briefs.  Their role is face identity only.
    identities_added = 0
    # Consume at most one usable angle per actor each round. Missing and
    # duplicate files do not count against an actor's allocation.
    remaining = [(cid, character, iter(entries)) for cid, character, entries in identity_candidates]
    for _ in range(min(limit_per_char, identity_slots)):
        for cid, character, entries in remaining:
            if identities_added >= identity_slots:
                break
            actor = (
                character.get("likeness_actor")
                or character.get("actor_name")
                or character.get("name")
                or cid
            )
            for rel, source_kind in entries:
                if source_kind.startswith("profile:"):
                    view_name = source_kind.split(":", 1)[1]
                    role_prefix = (
                        f"authoritative exact face identity for {character.get('name') or cid} "
                        f"(approved neutral {view_name} character profile, likeness of {actor})"
                    )
                else:
                    role_prefix = (
                        f"authoritative exact face identity for {character.get('name') or cid} "
                        f"(likeness of {actor})"
                    )
                before = len(loaded)
                add(
                    rel,
                    f"{role_prefix}; this is the sole facial authority when present; "
                    "match bone structure, age, and skin identity, apply the current text grooming lock, "
                    "or, when no explicit current grooming lock exists, preserve this canonical "
                    "reference's scalp and facial hair without inventing or removing either; "
                    "and never inherit generated face or hair drift from continuity frames — "
                    "do NOT copy smile, expression, gaze, head tilt, pose, jewelry, or wardrobe; "
                    "beat expression comes from EXPRESSION LOCK / action-dialogue only",
                    kind="identity",
                )
                if len(loaded) > before:
                    loaded[-1]["character_id"] = cid
                    identities_added += 1
                    break


    # A validated calibration can translate an authoritative likeness into a
    # different grooming state, but it never becomes a second identity source.
    # Keep the role explicit so the provider and receipt cannot silently treat a
    # generated calibration portrait as authority for underlying facial geometry.
    grooming_added = 0
    for cid, character, paths in grooming_candidates:
        for rel in paths:
            if grooming_added >= grooming_slots:
                break
            add(
                rel,
                f"validated grooming calibration for {character.get('name') or cid}: "
                "mutable scalp/facial-hair translation only; the mapped likeness remains the "
                "sole facial authority; never copy underlying face geometry, expression, pose, "
                "wardrobe, lighting, or backdrop; this calibration does not lower identity or "
                "grooming acceptance thresholds",
                kind="grooming",
            )
            grooming_added += 1

    aesthetic = bundle.get("aesthetic") or {}
    as_images = os.environ.get("PREPRO_LOOK_REFS_AS_IMAGES", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ) or bool(aesthetic.get("look_refs_as_images"))
    if as_images:
        for rel in aesthetic.get("look_ref_paths") or []:
            add(rel, "movie/look aesthetic reference only (not a frame copy)", kind="look")

    locations = {
        loc.get("id"): loc
        for loc in ((bundle.get("bible") or {}).get("locations") or [])
    }
    location = locations.get(shot.get("location_id")) or {}
    for rel in location.get("refs") or []:
        add(rel, f"location/world reference: {location.get('canonical_name') or 'location'}", kind="location")
    return loaded


class ImageProvider(ABC):
    id: str
    label: str

    @abstractmethod
    def generate(self, prompt: str, refs: list[bytes] | None = None) -> bytes:
        raise NotImplementedError


class StubProvider(ImageProvider):
    """Deterministic placeholder PNG — only when PREPRO_ALLOW_IMAGE_STUBS=1."""

    def __init__(self, provider_id: str, label: str):
        self.id = provider_id
        self.label = label

    def generate(self, prompt: str, refs: list[bytes] | None = None) -> bytes:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (1280, 720), STUB_BG_RGB)
        draw = ImageDraw.Draw(img)
        title = f"{self.label} stub"
        draw.text((40, 40), title, fill=(107, 159, 255))
        # wrap prompt preview
        y = 100
        line = ""
        for word in (prompt or "")[:800].split():
            trial = f"{line} {word}".strip()
            if len(trial) > 90:
                draw.text((40, y), line, fill=(200, 200, 210))
                y += 22
                line = word
                if y > 660:
                    break
            else:
                line = trial
        if line and y <= 660:
            draw.text((40, y), line, fill=(200, 200, 210))
        draw.text((40, 680), "Phase A: add API key for real images", fill=(140, 140, 150))
        import io

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


OFFLINE_BG_RGB = (236, 231, 220)


class OfflineProvider(ImageProvider):
    """Local placeholder render for ``SCRIPTBOX_OFFLINE=1`` dry runs (no network)."""

    id = "offline"
    label = "Offline dry run"

    def generate(self, prompt: str, refs: list[bytes] | None = None) -> bytes:
        import io
        import textwrap

        from PIL import Image, ImageDraw, ImageFont

        def font(size: int) -> ImageFont.ImageFont:
            try:
                return ImageFont.load_default(size=size)
            except TypeError:
                return ImageFont.load_default()

        img = Image.new("RGB", (1280, 720), OFFLINE_BG_RGB)
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, 1279, 719), outline=(60, 60, 60), width=6)
        draw.text((40, 30), "OFFLINE DRY RUN - no model call", fill=(150, 40, 30), font=font(30))
        draw.text((40, 72), f"{len(refs or [])} reference image(s) supplied", fill=(80, 80, 80), font=font(18))
        y = 110
        body = font(16)
        for line in textwrap.wrap(" ".join((prompt or "").split())[:2400], width=130):
            if y > 540:
                break
            draw.text((40, y), line, fill=(30, 30, 30), font=body)
            y += 20
        x = 40
        for raw in (refs or [])[:8]:
            try:
                with Image.open(io.BytesIO(raw)) as ref:
                    thumb = ref.convert("RGB")
                    thumb.thumbnail((140, 140))
                    img.paste(thumb, (x, 560))
                    x += thumb.width + 12
            except Exception:
                continue
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


OFFLINE_PROVIDER = OfflineProvider()


class OpenAIProvider(ImageProvider):
    id = "openai"
    label = "OpenAI"

    def generate(self, prompt: str, refs: list[bytes] | None = None) -> bytes:
        key = os.environ.get("OPENAI_API_KEY")
        allow_stub = os.environ.get("PREPRO_ALLOW_IMAGE_STUBS", "").lower() in (
            "1",
            "true",
            "yes",
        )
        if not key:
            if allow_stub:
                return StubProvider("openai", "OpenAI").generate(prompt, refs)
            raise ImageProviderError(
                "OPENAI_API_KEY is not set. Add it to .env or explicitly choose "
                "another configured image provider."
            )
        result = None
        request: dict[str, Any] = {}
        try:
            from openai import OpenAI

            client = OpenAI(api_key=key)
            request = provider_request("openai", prompt, len(refs or []))
            model = str(request["model"])
            kwargs: dict[str, Any] = {
                "model": model,
                "prompt": request["prompt"],
                "size": request["size"],
                "n": request["n"],
            }
            if model.startswith("gpt-image"):
                kwargs["quality"] = request["quality"]
                kwargs["output_format"] = request["output_format"]

            uploads = []
            if refs and model.startswith("gpt-image"):
                import io

                for index, raw in enumerate(refs):
                    stream = io.BytesIO(raw)
                    stream.name = f"reference_{index + 1}.png"
                    uploads.append(stream)
                edit_kwargs = {**kwargs, "image": uploads}
                if model.startswith("gpt-image") and "input_fidelity" in request:
                    edit_kwargs["input_fidelity"] = request["input_fidelity"]
                result = client.images.edit(**edit_kwargs)
            else:
                result = client.images.generate(**kwargs)
            record_call(
                provider="openai",
                endpoint=str(request.get("endpoint") or "images.generate"),
                model=model,
                status="completed",
                response=result,
                request=request,
            )
            import base64
            import urllib.request

            item = result.data[0]
            b64 = getattr(item, "b64_json", None)
            if b64:
                return base64.b64decode(b64)
            url = getattr(item, "url", None)
            if url:
                with urllib.request.urlopen(url, timeout=120) as resp:
                    return resp.read()
            raise ImageProviderError("OpenAI image response had no b64_json or url")
        except (ImageProviderError, AuditPersistenceError):
            raise
        except Exception as exc:
            if result is None:
                record_call(
                    provider="openai",
                    endpoint=str(request.get("endpoint") or "images.generate"),
                    model=str(request.get("model") or os.environ.get("OPENAI_IMAGE_MODEL") or "unknown"),
                    status="error",
                    request=request,
                    error=f"{type(exc).__name__}: {exc}",
                )
            if getattr(exc, "status_code", None) == 429:
                raise ImageProviderError(
                    "OpenAI returned 429. Check project credits, billing, and image-model "
                    "rate limits; an API key alone does not include generation credits.",
                    code="rate_limit",
                ) from exc
            moderation, code, stage = _openai_moderation_details(exc)
            if moderation:
                raise ImageProviderError(
                    "OpenAI blocked the image request during safety moderation; no candidate "
                    "was produced. Preserve the selected image and retry only with an explicitly "
                    "non-graphic, non-explicit prompt that keeps the story requirement.",
                    code=code or "moderation_blocked",
                    moderation=True,
                    moderation_stage=stage or "input",
                ) from exc
            raise ImageProviderError(f"OpenAI image generation failed: {exc}") from exc
        finally:
            for upload in locals().get("uploads", []):
                upload.close()


GEMINI_BLOCK_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "IMAGE_SAFETY",
        "PROHIBITED_CONTENT",
        "IMAGE_PROHIBITED_CONTENT",
        "SPII",
        "BLOCKLIST",
        "RECITATION",
        "IMAGE_RECITATION",
    }
)


def _gemini_usage_dict(raw_usage: Any) -> dict[str, Any]:
    """Normalize Gemini usageMetadata into cost_audit token keys."""
    if not isinstance(raw_usage, dict) or not raw_usage:
        return {}
    prompt_tokens = int(raw_usage.get("promptTokenCount") or 0)
    output_tokens = int(raw_usage.get("candidatesTokenCount") or 0)
    total_tokens = int(raw_usage.get("totalTokenCount") or (prompt_tokens + output_tokens))
    if total_tokens <= 0:
        return {}
    text_in = 0
    image_in = 0
    for row in raw_usage.get("promptTokensDetails") or []:
        if not isinstance(row, dict):
            continue
        modality = str(row.get("modality") or "").upper()
        count = int(row.get("tokenCount") or 0)
        if modality == "IMAGE":
            image_in += count
        elif modality == "TEXT":
            text_in += count
    image_out = 0
    for row in raw_usage.get("candidatesTokensDetails") or []:
        if not isinstance(row, dict):
            continue
        if str(row.get("modality") or "").upper() == "IMAGE":
            image_out += int(row.get("tokenCount") or 0)
    if image_out == 0 and output_tokens:
        image_out = output_tokens
    normalized: dict[str, Any] = {
        "input_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "raw_usage_metadata": raw_usage,
    }
    if text_in or image_in:
        normalized["input_tokens_details"] = {
            "text_tokens": text_in,
            "image_tokens": image_in,
        }
    if image_out:
        normalized["output_tokens_details"] = {"image_tokens": image_out}
    return normalized


def _gemini_moderation_block(data: dict[str, Any]) -> tuple[bool, str, str]:
    """Return (blocked, code, stage) when Gemini refuses generation for safety."""
    prompt_feedback = data.get("promptFeedback")
    if isinstance(prompt_feedback, dict):
        block_reason = str(prompt_feedback.get("blockReason") or "").strip()
        if block_reason:
            return True, block_reason.lower(), "input"
    for candidate in data.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        finish_reason = str(candidate.get("finishReason") or "").strip().upper()
        if finish_reason in GEMINI_BLOCK_FINISH_REASONS:
            return True, finish_reason.lower(), "output"
    return False, "", ""


def _gemini_error_moderation(err_json: dict[str, Any], message: str) -> tuple[bool, str]:
    err_obj = err_json.get("error") if isinstance(err_json.get("error"), dict) else {}
    status = str(err_obj.get("status") or "").upper()
    err_msg = str(err_obj.get("message") or message or "")
    haystack = f"{status} {err_msg}".upper()
    for token in ("IMAGE_SAFETY", "PROHIBITED_CONTENT", "SAFETY", "BLOCKLIST", "MODERATION"):
        if token in haystack:
            return True, token.lower()
    return False, ""


class GeminiProvider(ImageProvider):
    id = "gemini"
    label = "Gemini"

    def generate(self, prompt: str, refs: list[bytes] | None = None) -> bytes:
        import base64
        import io
        import urllib.parse

        from PIL import Image

        key = gemini_api_key()
        allow_stub = os.environ.get("PREPRO_ALLOW_IMAGE_STUBS", "").lower() in (
            "1",
            "true",
            "yes",
        )
        if not key:
            if allow_stub:
                return StubProvider("gemini", "Gemini").generate(prompt, refs)
            raise ImageProviderError(
                "Gemini image provider is not configured (set GEMINI_API_KEY). "
                "Add GEMINI_API_KEY to .env or choose another configured image provider."
            )

        ref_list = [raw for raw in (refs or []) if isinstance(raw, bytes) and raw]
        request = provider_request("gemini", prompt, len(ref_list))
        model = str(request["model"])
        base_url = (
            os.environ.get("GEMINI_API_BASE_URL") or DEFAULT_GEMINI_API_BASE
        ).strip() or DEFAULT_GEMINI_API_BASE
        url = (
            f"{base_url.rstrip('/')}/models/"
            f"{urllib.parse.quote(model, safe='')}:generateContent"
        )
        parts: list[dict[str, Any]] = [{"text": request["prompt"]}]
        for raw in ref_list:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": _image_mime(raw),
                        "data": base64.b64encode(raw).decode("ascii"),
                    }
                }
            )
        image_config: dict[str, Any] = {"aspectRatio": str(request["aspect_ratio"])}
        if request.get("image_size"):
            image_config["imageSize"] = str(request["image_size"])
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": image_config,
            },
        }
        timeout = float(os.environ.get("GEMINI_IMAGE_TIMEOUT_S", "120"))
        try:
            data = request_json(
                "POST",
                url,
                headers={"x-goog-api-key": key},
                payload=payload,
                timeout=timeout,
            )
        except HttpError as exc:
            err_json = exc.json()
            err_obj = err_json.get("error") if isinstance(err_json.get("error"), dict) else {}
            err_msg = str(err_obj.get("message") or str(exc))
            safe_msg = err_msg.replace(key, "[REDACTED]") if key else err_msg
            record_call(
                provider="gemini",
                endpoint=str(request["endpoint"]),
                model=model,
                status="error",
                request=request,
                error=f"HttpError {exc.status}: {safe_msg[:500]}",
            )
            if exc.status == 429:
                raise ImageProviderError(
                    "Gemini returned 429. Check API quota, billing, and image-model rate limits.",
                    code="rate_limit",
                ) from exc
            is_mod, mod_code = _gemini_error_moderation(err_json, safe_msg)
            if is_mod:
                raise ImageProviderError(
                    "Gemini blocked the image request during safety moderation; no candidate "
                    "was produced. Preserve the selected image and retry only with an explicitly "
                    "non-graphic, non-explicit prompt that keeps the story requirement.",
                    code=mod_code or "moderation_blocked",
                    moderation=True,
                    moderation_stage="input",
                ) from exc
            raise ImageProviderError(
                f"Gemini image generation failed (HTTP {exc.status}): {safe_msg[:400]}"
            ) from exc
        except AuditPersistenceError:
            raise
        except Exception as exc:
            safe_exc = str(exc).replace(key, "[REDACTED]") if key else str(exc)
            record_call(
                provider="gemini",
                endpoint=str(request["endpoint"]),
                model=model,
                status="error",
                request=request,
                error=f"{type(exc).__name__}: {safe_exc[:500]}",
            )
            raise ImageProviderError(
                f"Gemini image generation failed: {type(exc).__name__}: {safe_exc[:400]}"
            ) from exc

        usage = _gemini_usage_dict(data.get("usageMetadata"))
        blocked, block_code, block_stage = _gemini_moderation_block(data)
        if blocked:
            record_call(
                provider="gemini",
                endpoint=str(request["endpoint"]),
                model=model,
                status="error",
                usage=usage,
                request=request,
                error=f"moderation_blocked:{block_code}",
            )
            raise ImageProviderError(
                "Gemini blocked the image request during safety moderation; no candidate "
                "was produced. Preserve the selected image and retry only with an explicitly "
                "non-graphic, non-explicit prompt that keeps the story requirement.",
                code=block_code or "moderation_blocked",
                moderation=True,
                moderation_stage=block_stage or "output",
            )

        image_b64 = ""
        text_notes: list[str] = []
        for candidate in data.get("candidates") or []:
            if not isinstance(candidate, dict):
                continue
            content = candidate.get("content")
            if not isinstance(content, dict):
                continue
            for part in content.get("parts") or []:
                if not isinstance(part, dict):
                    continue
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict):
                    mime = str(inline.get("mimeType") or inline.get("mime_type") or "").lower()
                    b64 = str(inline.get("data") or "")
                    if b64 and (not mime or mime.startswith("image/")):
                        image_b64 = b64
                        break
                txt = part.get("text")
                if isinstance(txt, str) and txt.strip():
                    text_notes.append(txt.strip())
            if image_b64:
                break

        if not image_b64:
            note = " ".join(text_notes)[:300]
            detail = f" ({note})" if note else ""
            record_call(
                provider="gemini",
                endpoint=str(request["endpoint"]),
                model=model,
                status="error",
                usage=usage,
                request=request,
                error=f"Gemini response contained no image part{detail}",
            )
            raise ImageProviderError(f"Gemini response contained no image data{detail}")

        try:
            raw_img = base64.b64decode(image_b64)
            with Image.open(io.BytesIO(raw_img)) as img:
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                png_bytes = buf.getvalue()
        except Exception as exc:
            record_call(
                provider="gemini",
                endpoint=str(request["endpoint"]),
                model=model,
                status="error",
                usage=usage,
                request=request,
                error=f"Invalid image payload: {type(exc).__name__}: {exc}",
            )
            raise ImageProviderError(
                f"Gemini returned invalid image data: {type(exc).__name__}: {exc}"
            ) from exc

        record_call(
            provider="gemini",
            endpoint=str(request["endpoint"]),
            model=model,
            status="completed",
            usage=usage,
            request=request,
        )
        if is_stub_image_bytes(png_bytes):
            raise ImageProviderError("Gemini returned a stub-like placeholder")
        return png_bytes


class GrokProvider(ImageProvider):
    """xAI Grok Imagine via OpenAI-compatible Images API."""

    id = "grok"
    label = "Grok"

    def generate(self, prompt: str, refs: list[bytes] | None = None) -> bytes:
        key = os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY")
        allow_stub = os.environ.get("PREPRO_ALLOW_IMAGE_STUBS", "").lower() in (
            "1",
            "true",
            "yes",
        )
        if not key:
            if allow_stub:
                return StubProvider("grok", "Grok").generate(prompt, refs)
            raise ImageProviderError(
                "Grok is not configured (set XAI_API_KEY). "
                "Auto fallback will try the next provider."
            )
        try:
            import base64
            import urllib.request

            from openai import OpenAI

            request = provider_request("grok", prompt, len(refs or []))
            client = OpenAI(
                api_key=key,
                base_url=os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1"),
            )
            kwargs: dict[str, Any] = {
                "model": str(request["model"]),
                "prompt": request["prompt"],
                "n": int(request.get("n") or 1),
            }
            # Prefer b64 when supported; fall back to URL download.
            if request.get("response_format"):
                kwargs["response_format"] = request["response_format"]
            if request.get("aspect_ratio"):
                kwargs["aspect_ratio"] = request["aspect_ratio"]
            if request.get("resolution"):
                kwargs["resolution"] = request["resolution"]
            if request.get("quality"):
                kwargs["quality"] = request["quality"]

            result = client.images.generate(**kwargs)
            item = result.data[0]
            b64 = getattr(item, "b64_json", None)
            if b64:
                return base64.b64decode(b64)
            url = getattr(item, "url", None)
            if url:
                with urllib.request.urlopen(url, timeout=120) as resp:
                    raw = resp.read()
                if not raw:
                    raise ImageProviderError("Grok image URL returned empty body")
                return raw
            raise ImageProviderError("Grok image response had no b64_json or url")
        except ImageProviderError:
            raise
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status in (401, 403):
                raise ImageProviderError(
                    f"Grok auth failed ({status}). Check XAI_API_KEY."
                ) from exc
            if status == 429:
                raise ImageProviderError(
                    "Grok returned 429 (rate limit / credits). Trying next provider."
                ) from exc
            raise ImageProviderError(f"Grok image generation failed: {exc}") from exc


class PollinationsProvider(ImageProvider):
    """Public text-to-image HTTP API (no key). Used when OpenAI/Grok are unavailable."""

    id = "pollinations"
    label = "Pollinations"

    def generate(self, prompt: str, refs: list[bytes] | None = None) -> bytes:
        import io
        import urllib.error
        import urllib.parse
        import urllib.request

        from PIL import Image

        request = provider_request("pollinations", prompt, 0)
        text = str(request["prompt"])
        width = int(request["width"])
        height = int(request["height"])
        model = str(request["model"])
        seed = int(request["seed"])
        qs = urllib.parse.urlencode(
            {
                "width": width,
                "height": height,
                "nologo": "true",
                "model": model,
                "seed": seed,
            }
        )
        url = (
            "https://image.pollinations.ai/prompt/"
            + urllib.parse.quote(text, safe="")
            + "?"
            + qs
        )
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "ScriptBox-Prepro/1.0",
                "Accept": "image/*,*/*",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = resp.read()
                ctype = (resp.headers.get("Content-Type") or "").lower()
        except urllib.error.HTTPError as exc:
            raise ImageProviderError(
                f"Pollinations HTTP {exc.code}: {exc.reason}"
            ) from exc
        except Exception as exc:
            raise ImageProviderError(f"Pollinations image generation failed: {exc}") from exc

        if not raw or len(raw) < 1000:
            raise ImageProviderError("Pollinations returned an empty/invalid image")
        try:
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
                if rgb.size[0] < 64 or rgb.size[1] < 64:
                    raise ImageProviderError("Pollinations image too small")
                # Normalize to PNG for pipeline consistency
                buf = io.BytesIO()
                rgb.save(buf, format="PNG", optimize=True)
                out = buf.getvalue()
        except ImageProviderError:
            raise
        except Exception as exc:
            raise ImageProviderError(
                f"Pollinations response was not a usable image ({ctype}): {exc}"
            ) from exc
        if is_stub_image_bytes(out):
            raise ImageProviderError("Pollinations returned a stub-like placeholder")
        return out


PROVIDERS: dict[str, ImageProvider] = {
    "pollinations": PollinationsProvider(),
    "openai": OpenAIProvider(),
    "gemini": GeminiProvider(),
    "grok": GrokProvider(),
}

# OpenAI → Gemini → Grok → Pollinations → Cursor GenerateImage (agent-fulfilled staging).
DEFAULT_IMAGE_FALLBACK_CHAIN = ("openai", "gemini", "grok", "pollinations", "cursor")

# HTTP / local API providers (not the Cursor chat GenerateImage tool).
HTTP_IMAGE_PROVIDERS = frozenset({"openai", "grok", "pollinations", "gemini"})


def provider_fallback_chain(preferred: str | None = None) -> list[str]:
    """Ordered provider ids to try for generation.

    ``auto`` / empty → full chain from env or default.
    Explicit id → that provider first, then the rest of the chain (skipping duplicates).
    """
    if offline_mode():
        return ["offline"]
    raw = (
        os.environ.get("PREPRO_IMAGE_FALLBACK_CHAIN")
        or ",".join(DEFAULT_IMAGE_FALLBACK_CHAIN)
    )
    chain = [p.strip().lower() for p in raw.split(",") if p.strip()]
    # Keep ``cursor`` even though it is not an HTTP PROVIDERS entry.
    known = set(PROVIDERS) | HTTP_IMAGE_PROVIDERS | {"cursor"}
    chain = [p for p in chain if p in known] or list(DEFAULT_IMAGE_FALLBACK_CHAIN)

    pref = (preferred or "").strip().lower()
    if pref in ("", "auto", "fallback"):
        return chain
    if pref == "cursor":
        return ["cursor"]
    if pref not in PROVIDERS and pref not in HTTP_IMAGE_PROVIDERS:
        return chain
    rest = [p for p in chain if p != pref]
    return [pref, *rest]


def provider_available(provider_id: str) -> bool:
    """Cheap preflight: key present (Pollinations always available)."""
    pid = (provider_id or "").strip().lower()
    if offline_mode():
        return pid == "offline"
    if pid == "pollinations":
        return True
    if pid == "cursor":
        # Staging/handoff always possible; GenerateImage is fulfilled by Cursor agent.
        return True
    if pid == "openai":
        return bool(os.environ.get("OPENAI_API_KEY"))
    if pid == "grok":
        return bool(os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY"))
    if pid == "gemini":
        return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    return pid in PROVIDERS


def get_provider(provider_id: str) -> ImageProvider:
    if offline_mode():
        return OFFLINE_PROVIDER
    default_id = os.environ.get("PREPRO_DEFAULT_IMAGE_PROVIDER", "auto")
    pid = (provider_id or "").strip().lower() or default_id
    if pid in ("auto", "fallback"):
        pid = provider_fallback_chain("auto")[0]
    if pid == "cursor":
        raise ImageProviderError(
            "Cursor GenerateImage is not an HTTP provider; use generate_with_fallback "
            "with cursor context (staging / agent handoff)."
        )
    return PROVIDERS.get(pid) or PROVIDERS["openai"]


def generate_with_fallback(
    prompt: str,
    refs: list[bytes] | None = None,
    *,
    preferred: str | None = None,
    project_id: str | None = None,
    shot_id: str | None = None,
    allow_cursor: bool = True,
    require_references: bool = False,
) -> tuple[bytes, str, list[str]]:
    """Try providers in order until one returns image bytes.

    Returns ``(image_bytes, provider_id_used, errors_from_skipped)``.

    When HTTP providers fail and ``cursor`` is in the chain, loads a staged
    GenerateImage PNG if present; otherwise raises
    ``CursorGenerateImageNeeded`` (when project/shot context is provided).
    """
    from storyboard.cursor_image_fallback import (
        CursorGenerateImageNeeded,
        clear_staging,
        cursor_fallback_enabled,
        try_load_staging,
    )

    if offline_mode():
        img = OFFLINE_PROVIDER.generate(prompt, refs)
        meta = provider_request("offline", prompt, len(refs or []))
        record_call(
            provider="offline",
            endpoint=str(meta["endpoint"]),
            model=str(meta["model"]),
            status="completed",
            request=meta,
        )
        return img, "offline", []

    errors: list[str] = []
    chain = provider_fallback_chain(preferred)
    want_cursor = allow_cursor and "cursor" in chain and cursor_fallback_enabled(preferred)
    http_chain = [p for p in chain if p in HTTP_IMAGE_PROVIDERS or p in PROVIDERS]
    http_chain = [p for p in http_chain if p != "cursor"]

    ordered = [p for p in http_chain if provider_available(p)] or list(http_chain)
    for p in http_chain:
        if p not in ordered:
            ordered.append(p)

    # Explicit ``cursor`` provider skips HTTP and goes straight to staging/handoff.
    pref = (preferred or "").strip().lower()
    if pref == "cursor":
        ordered = []

    last_exc: Exception | None = None
    for pid in ordered:
        if require_references and refs and not provider_request(pid, prompt, len(refs)).get("references_supported"):
            errors.append(f"{pid}: cannot accept required image references")
            continue
        provider = get_provider(pid)
        try:
            img = provider.generate(prompt, refs)
            if pid not in ("openai", "gemini"):
                meta = provider_request(pid, prompt, len(refs or []))
                record_call(
                    provider=pid,
                    endpoint=str(meta.get("endpoint") or "image.generate"),
                    model=str(meta.get("model") or pid),
                    status="completed",
                    request=meta,
                )
            if is_stub_image_bytes(img):
                errors.append(f"{pid}: stub placeholder")
                continue
            return img, pid, errors
        except AuditPersistenceError:
            raise
        except ImageProviderError as exc:
            # A safety moderation decision is not a transport outage. Do not route the
            # same request around it through another provider or Cursor handoff.
            if exc.moderation:
                raise
            if pid not in ("openai", "gemini"):
                meta = provider_request(pid, prompt, len(refs or []))
                record_call(
                    provider=pid,
                    endpoint=str(meta.get("endpoint") or "image.generate"),
                    model=str(meta.get("model") or pid),
                    status="error",
                    request=meta,
                    error=str(exc),
                )
            errors.append(f"{pid}: {exc}")
            last_exc = exc
            continue
        except Exception as exc:
            errors.append(f"{pid}: {type(exc).__name__}: {exc}")
            last_exc = exc
            continue

    if want_cursor and project_id and shot_id:
        staged = try_load_staging(project_id, shot_id)
        if staged and not is_stub_image_bytes(staged):
            clear_staging(project_id, shot_id)
            return staged, "cursor", errors
        raise CursorGenerateImageNeeded(
            {
                "project_id": project_id,
                "shot_id": shot_id,
                "prompt": prompt,
                "api_errors": errors,
            }
        ) from last_exc

    detail = "; ".join(errors) if errors else "no providers configured"
    if require_references and refs:
        raise ImageProviderError(
            f"No provider could use the required references ({detail}). "
            "Configure GPT Image or Gemini image generation."
        ) from last_exc
    hint = (
        "Set OPENAI_API_KEY, GEMINI_API_KEY, and/or XAI_API_KEY, or run from Cursor agent "
        "so GenerateImage can fulfill the cursor fallback queue."
        if want_cursor
        else "Set OPENAI_API_KEY, GEMINI_API_KEY, and/or XAI_API_KEY, or rely on Pollinations."
    )
    raise ImageProviderError(
        f"All image providers failed ({detail}). {hint}"
    ) from last_exc


def heuristic_verify(checklist: list[dict[str, Any]], prompt: str) -> list[dict[str, Any]]:
    """Return an explicit unverified result; never auto-accept without looking at pixels."""
    out = []
    for item in checklist:
        row = dict(item)
        row["pass"] = False if row.get("required") else None
        row["notes"] = "Not visually verified — human review or OPENAI_API_KEY / GEMINI_API_KEY vision verification required"
        out.append(row)
    return out


def _image_mime(raw: bytes, path: str = "") -> str:
    suffix = Path(path).suffix.lower()
    if suffix in (".jpg", ".jpeg") or raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if suffix == ".webp" or raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def vision_verify_with_receipt(
    checklist: list[dict[str, Any]],
    prompt: str,
    image_bytes: bytes,
    reference_records: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify pixels and return both normalized results and exact verifier metadata."""
    references = [
        record
        for record in (reference_records or [])
        if isinstance(record.get("bytes"), bytes) and record.get("bytes")
    ]
    reference_roles = [str(record.get("role") or "unlabelled reference") for record in references]
    request = verifier_request(checklist, reference_roles)
    if offline_mode():
        results = heuristic_verify(checklist, prompt)
        return results, {**request, "status": "offline", "raw_response": None}
    verifier_provider = str(request.get("provider") or "unavailable")
    if verifier_provider not in ("openai", "gemini"):
        results = heuristic_verify(checklist, prompt)
        return results, {**request, "status": "unavailable", "raw_response": None}
    image_detail = (
        "high"
        if verifier_provider == "gemini" and request["image_detail"] == "original"
        else request["image_detail"]
    )
    try:
        import base64
        import json

        client = build_chat_client(verifier_provider)
        content: list[dict[str, Any]] = [
            {"type": "text", "text": request["prompt"]},
            {"type": "text", "text": "Image 1: generated candidate under evaluation."},
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(image_bytes).decode("ascii"),
                    "detail": image_detail,
                },
            },
        ]
        for index, record in enumerate(references, start=2):
            raw = record["bytes"]
            content.extend(
                [
                    {
                        "type": "text",
                        "text": f"Reference image {index}: {record.get('role') or 'unlabelled reference'}",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{_image_mime(raw, str(record.get('path') or ''))};base64,"
                            + base64.b64encode(raw).decode("ascii"),
                            "detail": image_detail,
                        },
                    },
                ]
            )
        create_kwargs: dict[str, Any] = {
            "model": request["model"],
            "messages": [
                {
                    "role": "user",
                    "content": content,
                }
            ],
            "response_format": request["response_format"],
            "max_tokens": request["max_tokens"],
        }
        try:
            resp = client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            if verifier_provider == "gemini" and is_schema_bad_request(exc):
                create_kwargs["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(**create_kwargs)
            else:
                raise
        record_call(
            provider=verifier_provider,
            endpoint="chat.completions",
            model=str(request["model"]),
            status="completed",
            response=resp,
            request={
                "checklist_items": len(checklist),
                "max_tokens": request["max_tokens"],
                "response_format": create_kwargs["response_format"],
                "image_bytes": len(image_bytes),
                "reference_count": len(references),
                "reference_bytes": sum(len(record["bytes"]) for record in references),
                "reference_roles": reference_roles,
                "image_detail": image_detail,
            },
        )
        raw = resp.choices[0].message.content or "{}"
        data = json.loads(raw)
        by_id = {i.get("id"): i for i in (data.get("items") or [])}
        expected_ids = [str(item.get("id") or "") for item in checklist]
        missing_ids = [item_id for item_id in expected_ids if item_id not in by_id]
        out = []
        for item in checklist:
            row = dict(item)
            hit = by_id.get(item.get("id"))
            if hit is None:
                row["pass"] = None
                row["notes"] = "Verifier omitted this criterion; result is unknown"
            else:
                row["pass"] = hit.get("pass") if isinstance(hit.get("pass"), bool) else None
                row["notes"] = str(hit.get("notes") or "")
            out.append(row)
        return out, {
            **request,
            "image_detail": image_detail,
            "response_format": create_kwargs["response_format"],
            "status": "incomplete" if missing_ids else "completed",
            "missing_criterion_ids": missing_ids,
            "raw_response": raw,
        }
    except AuditPersistenceError:
        raise
    except Exception as exc:
        record_call(
            provider=verifier_provider,
            endpoint="chat.completions",
            model=str(request["model"]),
            status="error",
            request={
                "checklist_items": len(checklist),
                "max_tokens": request["max_tokens"],
                "response_format": request["response_format"],
                "image_bytes": len(image_bytes),
                "reference_count": len(references),
                "reference_bytes": sum(len(record["bytes"]) for record in references),
                "reference_roles": reference_roles,
                "image_detail": image_detail,
            },
            error=f"{type(exc).__name__}: {exc}",
        )
        out = heuristic_verify(checklist, prompt)
        for row in out:
            row["notes"] = f"Vision verification failed: {type(exc).__name__}; human review required"
        return out, {
            **request,
            "image_detail": image_detail,
            "status": "error",
            "raw_response": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
