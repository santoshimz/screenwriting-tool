"""Generation policy, request description, and provenance.

Operational policy text lives in playbooks/storyboard_generation_rules.json.
Provider secrets and hidden platform instructions are deliberately absent.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from storyboard.llm_client import (
    DEFAULT_GEMINI_IMAGE_MODEL,
    gemini_verifier_model,
    resolve_llm_provider,
)
from storyboard.offline_mode import offline_mode

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
APP_DIR = ROOT_DIR  # inventory rooted at repo
RECEIPT_SCHEMA = 1


@lru_cache(maxsize=1)
def load_operational_policy() -> dict[str, Any]:
    from storyboard.prepro_store import load_playbook

    data = load_playbook("storyboard_generation_rules.json")
    if not isinstance(data, dict) or not data:
        raise RuntimeError("storyboard_generation_rules.json is missing or empty")
    return data


def policy_id() -> str:
    return str(load_operational_policy().get("id") or "storyboard-operational-policy")


def grooming_edit_invariant() -> str:
    return str(load_operational_policy().get("grooming_edit_invariant") or "").strip()


def surface_finish_repair_invariant() -> str:
    return str(load_operational_policy().get("surface_finish_repair_invariant") or (
        "Only when an explicitly authorized surface-finish repair targets waxy or over-smoothed "
        "skin, excessive local crispness or clipped highlight bloom, adjust the specified "
        "skin/material microtexture and highlight roll-off with restrained natural detail. "
        "Preserve exact facial geometry, age/complexion, expression, mouth and gaze, hair "
        "texture/curl pattern, intended focus hierarchy, staging, props, composition and the "
        "established overall grade, exposure and light direction. Softer highlight roll-off "
        "must retain motivated practical brightness and illumination; do not dim, relight, "
        "move lights or globally lower contrast/change grade unless separately explicitly "
        "authorized. Never turn this into universal pore enhancement, over-sharpened features "
        "or automatic retouching. Recheck current, baseline, candidate and both existing "
        "neighbors and disclose residual issues; this grants no extra image calls or "
        "verification waiver."
    ))


def framing_criterion(base: str = "") -> str:
    criterion = base or str(
        (load_operational_policy().get("checklist") or {}).get("framing")
        or "One coherent cinematic frame"
    )
    return criterion + "; " + surface_finish_repair_invariant()


def dialogue_delivery_invariant(speaker: str = "") -> str:
    template = str(load_operational_policy().get("dialogue_delivery_invariant") or (
        "For an on-camera dialogue speaker, {speaker} remains the clear dialogue focus with "
        "natural mid-line speech by default, including plausible phoneme variation. Only an "
        "explicit current screenplay direction, validated current shot plan or authorized local "
        "edit may instead specify a clipped line-end or just-finished delivery; preserve that "
        "exact authorized mouth shape (including near-closed tense lips) and performance rather "
        "than forcing mid-speech. Never infer this phase from punctuation, mood, a generic pause "
        "or a likeness reference, and never substitute an unrelated silent reaction. Only the "
        "scripted speaker owns the line; all others listen and react with fully closed mouths. "
        "An off-camera speaker stays off camera and every visible mouth stays closed. A still "
        "does not prove exact elapsed speech timing."
    ))
    return template.format(speaker=speaker.strip() or "the scripted speaker")


TEXT_FREE_CATEGORY = "text_free"


def text_free_criterion(speaker: str = "") -> str:
    template = str(
        (load_operational_policy().get("checklist") or {}).get("text_free")
        or "The image contains no text of any kind"
    )
    return template.format(speaker=speaker.strip() or "the speaker") + "; " + dialogue_delivery_invariant(speaker)


def selected_verification_items(entry: dict[str, Any], path: Path | None = None) -> list[dict[str, Any]]:
    """Read evidence for selected pixels, independently of the last attempted render."""
    snapshot = entry.get("selected_verification")
    if snapshot is not None:
        if path is not None and sha256_file(path) != snapshot.get("sha256"):
            return []
        return snapshot.get("items") or []
    if entry.get("accepted") is False:
        return []
    attempts = entry.get("attempts") or []
    return (attempts[-1].get("items") if attempts else None) or entry.get("items") or entry.get("checklist") or []


def still_has_drawn_dialogue(bundle: dict[str, Any], shot: dict[str, Any]) -> bool:
    """True when a dialogue beat's still was generated with the line drawn in as a lower-third.

    Stills generated under the text-free policy carry a ``text_free`` check; older stills
    (and imports without one) are assumed to have the caption painted into the pixels.
    """
    if not (shot.get("dialogue") or "").strip():
        return False
    entry = ((bundle.get("verify") or {}).get("by_shot") or {}).get(str(shot.get("id") or "")) or {}
    items = selected_verification_items(entry)
    return not any(str(item.get("category") or "") == TEXT_FREE_CATEGORY for item in items)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    from storyboard.atomic_store import publish_json

    publish_json(path, value)


def atomic_bytes(path: Path, value: bytes) -> None:
    """Publish bytes atomically and prove the installed copy matches the source.

    Image repair runs must never advance a checkpoint after a short or corrupted
    copy. Flush the temporary file before replacing the destination, then hash
    the installed file and compare it with the in-memory provider result.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    try:
        with temp.open("wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
        expected = sha256_bytes(value)
        actual = sha256_file(path)
        if path.stat().st_size != len(value) or actual != expected:
            raise OSError(
                f"Published file verification failed for {path}: "
                f"expected {len(value)} bytes/{expected}, "
                f"found {path.stat().st_size} bytes/{actual}"
            )
    finally:
        temp.unlink(missing_ok=True)


def reference_block(reference_records: list[dict[str, Any]]) -> str:
    if not reference_records:
        return ""
    policy = load_operational_policy()
    labels = "\n".join(
        f"Image {index}: {record['role']}"
        for index, record in enumerate(reference_records, start=1)
    )
    guidance = str(
        policy.get("reference_guidance")
        or "Use ordered reference images for continuity and face identity only."
    )
    return "\n\nOrdered reference images:\n" + labels + "\n" + guidance


def policy_block() -> str:
    policy = load_operational_policy()
    heading = str(policy.get("policy_heading") or "Canonical storyboard policy:")
    lines = [f"\n\n{heading}"]
    categories = list(
        policy.get("policy_prompt_categories")
        or (
            "beat_scope",
            "identity",
            "continuity",
            "physics",
            "framing",
            "text",
        )
    )
    for category in categories:
        instructions = policy.get(category) or []
        if not isinstance(instructions, list):
            continue
        label = str(category).replace("_", " ").upper()
        for instruction in instructions:
            lines.append(f"- {label}: {instruction}")
        if category == "identity" and grooming_edit_invariant():
            lines.append(f"- {label}: {grooming_edit_invariant()}")
        if category == "performance":
            lines.append(f"- {label}: {dialogue_delivery_invariant()}")
        if category == "framing":
            lines.append(f"- {label}: {surface_finish_repair_invariant()}")
    return "\n".join(lines)


def effective_prompt(base_prompt: str, reference_records: list[dict[str, Any]]) -> str:
    return base_prompt.strip() + policy_block() + reference_block(reference_records)


def manifest_checklist(
    beat: dict[str, Any], mapped_character_ids: set[str]
) -> list[dict[str, Any]]:
    criteria = dict(load_operational_policy().get("checklist") or {})
    rows: list[tuple[str, str]] = [
        (
            "beat_scope",
            str(
                criteria.get("beat_scope")
                or "Depicts this beat's action or dialogue performance, not an adjacent beat"
            ),
        ),
        (
            "prop_continuity",
            str(
                criteria.get("prop_continuity")
                or "Required props match their exact count, state, ownership, and physical placement; no duplicate or extra conflicting props are present; a multi-image prop preserves every required distinct inset in narrative order without near-duplicate panels replacing a story step"
            ),
        ),
        (
            "device_orientation",
            str(
                criteria.get("device_orientation")
                or "Every visible phone or display device has a physically verifiable front/back orientation and faces the direction required by the beat; it is not an ambiguous featureless slab"
            ),
        ),
        (
            "cast_scope",
            str(
                criteria.get("cast_scope")
                or "The candidate contains exactly the prompt-declared physical on-camera named principals; explicitly required flat depictions are allowed only as non-living images, while any other recognizable named principal is forbidden, and when anonymous people are not explicitly required there is no extra face, head, body, limb, silhouette, reflection, or cropped bystander"
            ),
        ),
        ("physics", str(criteria.get("physics") or "Plausible anatomy and physics")),
        ("continuity", str(criteria.get("continuity") or "Continuity matches locks")),
        (
            "location_fidelity",
            str(
                criteria.get("location_fidelity")
                or "Recognizable real landmarks and architecturally specific locations preserve their defining structure, geometry, and signature-element counts"
            ),
        ),
        ("framing", framing_criterion()),
    ]
    required_cast = [
        character_id
        for character_id in beat.get("character_ids") or []
        if character_id in mapped_character_ids
    ]
    if required_cast:
        rows.append(
            (
                "likeness",
                str(
                    criteria.get("likeness")
                    or "Named characters match facial identity references"
                ) + (f"; {grooming_edit_invariant()}" if grooming_edit_invariant() else ""),
            )
        )
        rows.append(
            (
                "identity_integration",
                str(
                    criteria.get("identity_integration")
                    or "Mapped facial identity remains recognizable independently of wardrobe while preserving the planned shot size, lens, perspective, depth of field, lighting, grain, and natural ensemble scale; no pasted-in portrait or cutout appearance"
                ),
            )
        )
    action_lower = str(beat.get("action") or "").lower()
    explicitly_silent = not beat.get("dialogue") and any(
        cue in action_lower
        for cue in (
            "nobody talks",
            "no one talks",
            "without speaking",
            "wordless",
            "in silence",
            "silent aftermath",
            "silent beat",
        )
    )
    if beat.get("dialogue") or explicitly_silent:
        rows.append(
            (
                "performance_scope",
                str(
                    criteria.get("performance_scope")
                    or "Mouth states match the prompt-declared performance: only the scripted on-camera speaker may have a natural speech-shaped mouth; visible listeners and bystanders keep fully closed mouths; on an explicitly silent or wordless beat every visible mouth is fully closed"
                ) + ("; " + dialogue_delivery_invariant(beat.get("speaker") or "") if beat.get("dialogue") else ""),
            )
        )
    if beat.get("dialogue"):
        rows.append((TEXT_FREE_CATEGORY, text_free_criterion(beat.get("speaker") or "")))
    else:
        rows.append(
            (
                "action_text",
                str(
                    criteria.get("action_text")
                    or "Action-only image contains no caption or unrelated text"
                ),
            )
        )
    return [
        {
            "id": f"v_{category}",
            "category": category,
            "required": True,
            "criterion": criterion,
            "pass": None,
            "notes": "",
        }
        for category, criterion in rows
    ]


def truncate_prompt_from_end(prompt: str, max_chars: int) -> str:
    """Truncate from the end so early WARDROBE LOCK / openers survive."""
    text = (prompt or "").strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    if "\n" in cut:
        cut = cut.rsplit("\n", 1)[0]
    elif " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut or text[:max_chars]


def provider_request(
    provider_id: str, prompt: str, reference_count: int
) -> dict[str, Any]:
    """Describe the exact non-secret provider request made by this application."""
    provider = (provider_id or "openai").strip().lower()
    if provider == "openai":
        model = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-2.5-sunburst")
        max_chars = int(os.environ.get("OPENAI_IMAGE_PROMPT_MAX_CHARS", "28000"))
        truncated = truncate_prompt_from_end(prompt, max_chars)
        request: dict[str, Any] = {
            "provider": "openai",
            "references_supported": model.startswith("gpt-image"),
            "endpoint": "images.edit" if reference_count and model.startswith("gpt-image") else "images.generate",
            "model": model,
            "prompt": truncated,
            "prompt_max_chars": max_chars,
            "prompt_was_truncated": len(prompt) > max_chars,
            "size": os.environ.get(
                "OPENAI_IMAGE_SIZE",
                "1536x1024" if model.startswith("gpt-image") else "1792x1024",
            ),
            "n": 1,
            "reference_count": reference_count,
        }
        if model.startswith("gpt-image"):
            request["quality"] = os.environ.get("OPENAI_IMAGE_QUALITY", "high")
            request["output_format"] = os.environ.get("OPENAI_IMAGE_OUTPUT_FORMAT", "png")
        if reference_count and model.startswith("gpt-image"):
            # High fidelity with smiling likeness portraits freezes expression every frame.
            # Default low so identity transfers without locking smile/pose; override via env.
            request["input_fidelity"] = os.environ.get(
                "OPENAI_IMAGE_INPUT_FIDELITY", "low"
            )
        return request
    if provider == "gemini":
        model = (os.environ.get("GEMINI_IMAGE_MODEL") or DEFAULT_GEMINI_IMAGE_MODEL).strip() or DEFAULT_GEMINI_IMAGE_MODEL
        max_chars = int(os.environ.get("GEMINI_IMAGE_PROMPT_MAX_CHARS", "28000"))
        truncated = truncate_prompt_from_end(prompt, max_chars)
        request = {
            "provider": "gemini",
            "endpoint": f"models/{model}:generateContent",
            "model": model,
            "prompt": truncated,
            "prompt_max_chars": max_chars,
            "prompt_was_truncated": len(prompt) > max_chars,
            "aspect_ratio": (os.environ.get("GEMINI_IMAGE_ASPECT_RATIO") or "16:9").strip() or "16:9",
            "reference_count": reference_count,
            "references_supported": True,
        }
        image_size = (os.environ.get("GEMINI_IMAGE_SIZE") or "").strip()
        if image_size:
            request["image_size"] = image_size
        return request
    if provider == "pollinations":
        text = (prompt or "cinematic film still").strip()
        truncated = truncate_prompt_from_end(text, 900)
        return {
            "provider": "pollinations",
            "endpoint": "https://image.pollinations.ai/prompt/{prompt}",
            "model": os.environ.get("PREPRO_POLLINATIONS_MODEL", "flux"),
            "prompt": truncated,
            "prompt_max_chars": 900,
            "prompt_was_truncated": truncated != text,
            "width": int(os.environ.get("PREPRO_IMAGE_WIDTH", "1280")),
            "height": int(os.environ.get("PREPRO_IMAGE_HEIGHT", "720")),
            "seed": int(sha256_text(truncated)[:12], 16) % 1_000_000,
            "nologo": True,
            "reference_count": 0,
            "references_supported": False,
        }
    if provider == "grok":
        max_chars = int(os.environ.get("GROK_IMAGE_PROMPT_MAX_CHARS", "4000"))
        truncated = truncate_prompt_from_end(prompt, max_chars)
        return {
            "provider": "grok",
            "endpoint": "https://api.x.ai/v1/images/generations",
            "model": os.environ.get("GROK_IMAGE_MODEL", "grok-imagine-image"),
            "prompt": truncated,
            "prompt_max_chars": max_chars,
            "prompt_was_truncated": len(prompt) > max_chars,
            "n": 1,
            "response_format": os.environ.get("GROK_IMAGE_RESPONSE_FORMAT", "b64_json"),
            "aspect_ratio": os.environ.get("GROK_IMAGE_ASPECT_RATIO", "16:9"),
            "resolution": os.environ.get("GROK_IMAGE_RESOLUTION", "1k"),
            "quality": os.environ.get("GROK_IMAGE_QUALITY") or None,
            "reference_count": reference_count,
            "references_supported": False,
        }
    if provider == "offline":
        return {
            "provider": "offline",
            "endpoint": "local.placeholder_render",
            "model": "offline-placeholder",
            "prompt": prompt,
            "prompt_was_truncated": False,
            "reference_count": reference_count,
            "references_supported": True,
            "network": False,
        }
    if provider == "cursor":
        max_chars = int(os.environ.get("CURSOR_IMAGE_PROMPT_MAX_CHARS", "6000"))
        truncated = truncate_prompt_from_end(prompt, max_chars)
        return {
            "provider": "cursor",
            "endpoint": "cursor_generate_image",
            "prompt": truncated,
            "prompt_max_chars": max_chars,
            "prompt_was_truncated": len(prompt) > max_chars,
            "reference_count": reference_count,
            "references_supported": True,
        }
    return {
        "provider": provider,
        "endpoint": "provider-specific",
        "prompt": prompt,
        "reference_count": reference_count,
    }


def verifier_request(
    checklist: list[dict[str, Any]], reference_roles: list[str] | None = None
) -> dict[str, Any]:
    criteria = [
        {
            "id": item.get("id"),
            "category": item.get("category"),
            "criterion": item.get("criterion"),
        }
        for item in checklist
    ]
    roles = [str(role).strip() for role in (reference_roles or []) if str(role).strip()]
    evidence = "\n".join(
        f"Reference image {index + 2}: {role}" for index, role in enumerate(roles)
    )
    prompt = (
        "Image 1 is the generated candidate to evaluate. "
        "Any following images are ordered evidence references, not additional candidates. "
        "Compare likeness, wardrobe, geography, and continuity only against references whose "
        "label states that role. Do not identify a person from an actor name alone. "
        "Evaluate the candidate against each criterion. Return exactly one result for every "
        "criterion ID supplied; never omit an ID, even when the result is uncertain. "
        'Return JSON {"items":[{"id":"...","pass":true/false,"notes":"..."}]} only.\n'
        + (evidence + "\n" if evidence else "No evidence reference images were supplied.\n")
        + json.dumps(criteria, ensure_ascii=False)
    )
    if offline_mode():
        verifier_provider = "offline"
    else:
        verifier_provider = resolve_llm_provider()
    if verifier_provider == "gemini":
        verifier_model = gemini_verifier_model()
    else:
        verifier_model = (os.environ.get("OPENAI_VERIFY_MODEL") or "gpt-4o-mini").strip() or "gpt-4o-mini"
    image_detail = (os.environ.get("OPENAI_VERIFY_IMAGE_DETAIL") or "high").strip().lower()
    if image_detail not in {"low", "high", "original", "auto"}:
        image_detail = "high"
    return {
        "provider": verifier_provider,
        "model": verifier_model,
        # Explicit high detail avoids an unstable provider default for anatomy,
        # small pseudo-text, and prop-contact checks. Projects using a vision
        # model that supports it can opt into original-resolution inspection.
        "image_detail": image_detail,
        "prompt": prompt,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "storyboard_verification",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "minItems": len(criteria),
                            "maxItems": len(criteria),
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {
                                        "type": "string",
                                        "enum": [str(item.get("id") or "") for item in criteria],
                                    },
                                    "pass": {"type": "boolean"},
                                    "notes": {"type": "string"},
                                },
                                "required": ["id", "pass", "notes"],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["items"],
                    "additionalProperties": False,
                },
            },
        },
        "max_tokens": 4096 if verifier_provider == "gemini" else 2500,
        "criteria": criteria,
        "reference_count": len(roles),
        "reference_roles": roles,
    }


def public_reference(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in record.items()
        if key != "bytes"
    }


def instruction_inventory(app_dir: Path = APP_DIR) -> dict[str, Any]:
    sb = app_dir / "storyboard"
    paths = [
        sb / "prepro_compute.py",
        sb / "prepro_store.py",
        sb / "image_providers.py",
        sb / "routes.py",
        sb / "generation_policy.py",
        sb / "generation_pipeline.py",
        sb / "codex_prompt_compiler.py",
        sb / "llm_storyboard_planner.py",
        sb / "youtube_look_refs.py",
        sb / "codex_sync.py",
        app_dir / "writing" / "routes.py",
    ]
    paths.extend(sorted((sb / "playbooks").rglob("*.json")))
    files = []
    for path in paths:
        if not path.is_file():
            continue
        files.append(
            {
                "path": str(path.relative_to(app_dir)),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    from storyboard.prepro_store import story_pack_files

    for layer, path in story_pack_files():
        files.append(
            {
                "path": f"story_pack/{layer}/{path.name}",
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    return {
        "policy": load_operational_policy(),
        "files": files,
        "inventory_sha256": sha256_text(
            json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        ),
    }


def receipt(
    *,
    beat: dict[str, Any],
    attempt: int,
    base_prompt: str,
    final_prompt: str,
    references: list[dict[str, Any]],
    provider: dict[str, Any],
    checklist: list[dict[str, Any]],
    verifier: dict[str, Any],
    validation: list[dict[str, Any]] | None = None,
    output_path: Path | None = None,
    output_bytes: bytes | None = None,
    repair_constraints: list[str] | None = None,
    status: str = "started",
    error: str | None = None,
    started_at: str | None = None,
    completed_at: str | None = None,
    prompt_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": RECEIPT_SCHEMA,
        "policy_id": policy_id(),
        "beat_id": beat.get("id"),
        "beat_order": beat.get("order") or beat.get("beat_order"),
        "attempt": attempt,
        "status": status,
        "started_at": started_at,
        "completed_at": completed_at,
        "base_manifest_prompt": base_prompt,
        "base_prompt_sha256": sha256_text(base_prompt),
        "effective_prompt": final_prompt,
        "effective_prompt_sha256": sha256_text(final_prompt),
        "prompt_plan": prompt_plan or {},
        "repair_constraints": repair_constraints or [],
        "references": [public_reference(record) for record in references],
        "provider_request": provider,
        "checklist": checklist,
        "verifier_request": verifier,
        "validation": validation or [],
        "output": {
            "path": str(output_path) if output_path else None,
            "bytes": len(output_bytes) if output_bytes is not None else None,
            "sha256": sha256_bytes(output_bytes) if output_bytes is not None else None,
        },
        "instruction_inventory": instruction_inventory(),
        "error": error,
        "limitations": [
            "API credentials are intentionally never recorded",
            "Hidden platform/system instructions are unavailable to application code and are not part of this provider request",
        ],
    }


class _OperationalPolicyProxy(dict):
    """Lazy module-level access for callers that still treat OPERATIONAL_POLICY as a dict."""

    def _sync(self) -> None:
        self.clear()
        self.update(load_operational_policy())

    def __getitem__(self, key: str) -> Any:  # type: ignore[override]
        self._sync()
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        self._sync()
        return super().get(key, default)

    def __iter__(self):  # type: ignore[override]
        self._sync()
        return super().__iter__()

    def keys(self):  # type: ignore[override]
        self._sync()
        return super().keys()

    def items(self):  # type: ignore[override]
        self._sync()
        return super().items()

    def values(self):  # type: ignore[override]
        self._sync()
        return super().values()


OPERATIONAL_POLICY = _OperationalPolicyProxy()
