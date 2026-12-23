"""Text-free first frames for dialogue beats.

Dialogue stills carry the line as a drawn lower-third; a video model would animate those
letters. The clean plate masks the bottom band and asks the image model to continue the
scene underneath, then a vision check confirms no text remains and faces are intact.
Offline, without a key, or when the check fails, the frame is cropped above the band
instead (same aspect ratio, slightly tighter framing).
"""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

from storyboard.cost_audit import AuditPersistenceError, record_call
from storyboard.generation_policy import atomic_bytes, atomic_json, sha256_bytes, utc_now
from storyboard.offline_mode import offline_mode


def _rules() -> dict[str, Any]:
    from storyboard.video_prompt_compiler import motion_rules

    return dict(motion_rules().get("clean_plate") or {})


def band_fraction() -> float:
    return min(0.45, max(0.1, float(_rules().get("band_fraction") or 0.27)))


def crop_above_band(image: bytes) -> bytes:
    from PIL import Image

    img = Image.open(io.BytesIO(image)).convert("RGB")
    w, h = img.size
    keep_h = max(1, int(h * (1 - band_fraction())))
    keep_w = max(1, min(w, int(keep_h * w / h)))
    left = (w - keep_w) // 2
    out = img.crop((left, 0, left + keep_w, keep_h)).resize((w, h), Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def _mask(size: tuple[int, int]) -> bytes:
    """Opaque everywhere except a transparent bottom band (the area to repaint)."""
    from PIL import Image, ImageDraw

    w, h = size
    mask = Image.new("RGBA", (w, h), (0, 0, 0, 255))
    ImageDraw.Draw(mask).rectangle((0, int(h * (1 - band_fraction())), w, h), fill=(0, 0, 0, 0))
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    return buf.getvalue()


def _edit_with_openai(image: bytes) -> bytes:
    from PIL import Image
    from openai import OpenAI

    model = (os.environ.get("OPENAI_CLEAN_PLATE_MODEL") or os.environ.get("OPENAI_IMAGE_MODEL") or "gpt-image-1").strip()
    size = Image.open(io.BytesIO(image)).size
    request = {"model": model, "prompt": _rules().get("edit_prompt") or "Remove all text.", "endpoint": "images.edit", "purpose": "clean_plate"}
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    src, mask = io.BytesIO(image), io.BytesIO(_mask(size))
    src.name, mask.name = "frame.png", "mask.png"
    try:
        result = client.images.edit(model=model, image=src, mask=mask, prompt=request["prompt"], size=os.environ.get("OPENAI_IMAGE_SIZE") or "1536x1024")
    except Exception as exc:
        record_call(provider="openai", endpoint="images.edit", model=model, status="error", request=request, error=f"{type(exc).__name__}: {exc}")
        raise
    record_call(provider="openai", endpoint="images.edit", model=model, status="completed", response=result, request=request)
    b64 = getattr(result.data[0], "b64_json", None)
    if not b64:
        raise RuntimeError("clean plate edit returned no image")
    return base64.b64decode(b64)


def _check_with_openai(image: bytes) -> dict[str, Any]:
    from openai import OpenAI

    model = (os.environ.get("OPENAI_VERIFY_MODEL") or "gpt-4o-mini").strip()
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": _rules().get("check_prompt") or "Is there text? JSON {\"text_present\": bool}"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode("ascii")}},
        ]}],
        response_format={"type": "json_object"},
        max_tokens=60,
    )
    record_call(provider="openai", endpoint="chat.completions", model=model, status="completed", response=resp, request={"purpose": "clean_plate_check"})
    try:
        return json.loads(resp.choices[0].message.content or "{}")
    except json.JSONDecodeError:
        return {}


def make_clean_plate(project_id: str, shot_id: str, still: Path) -> tuple[Path, dict[str, Any]]:
    """Cached clean plate for one still; returns (path, metadata)."""
    from storyboard.prepro_store import assets_dir

    folder = assets_dir(project_id) / "shots" / shot_id
    out, meta_path = folder / "clean.png", folder / "clean.json"
    raw = still.read_bytes()
    digest = sha256_bytes(raw)
    if out.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("source_sha256") == digest:
                return out, meta
        except (OSError, json.JSONDecodeError):
            pass
    meta: dict[str, Any] = {"source_sha256": digest, "source": str(still.name), "created_at": utc_now()}
    data = None
    if not offline_mode() and os.environ.get("OPENAI_API_KEY"):
        try:
            edited = _edit_with_openai(raw)
            check = _check_with_openai(edited)
            meta["check"] = check
            if check.get("text_present") is False and check.get("faces_intact") is True:
                data, meta["method"] = edited, "masked_edit"
            else:
                meta["edit_rejected"] = "text remained or faces changed"
        except AuditPersistenceError:
            raise
        except Exception as exc:  # noqa: BLE001 - fall back to the crop, record why
            meta["edit_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    if data is None:
        data, meta["method"] = crop_above_band(raw), "crop"
    atomic_bytes(out, data)
    atomic_json(meta_path, meta)
    return out, meta
