"""Voice casting and motion (video) APIs. Mounted beside the storyboard routes, same auth gate."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field

from storyboard.offline_mode import OfflineModeError

router = APIRouter(tags=["motion"])
BEAT_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
ASSET_ID = re.compile(r"^[A-Za-z0-9._:-]{4,128}$")
MAX_BEATS_PER_JOB = 400


def _pid(project_id: str) -> str:
    from storyboard.routes import _require_project_id

    return _require_project_id(project_id)


def _characters(pid: str) -> list[dict[str, Any]]:
    from storyboard.prepro_store import read_bundle
    from storyboard.routes import _enrich_characters

    return _enrich_characters(pid, (read_bundle(pid).get("bible") or {}).get("characters") or [])


def _character_payload(pid: str, character_id: str) -> dict[str, Any]:
    chars = _characters(pid)
    return {"ok": True, "character": next((c for c in chars if c.get("id") == character_id), None), "characters": chars}


def _voice_errors(exc: Exception) -> HTTPException:
    from storyboard.elevenlabs_client import ElevenLabsError
    from storyboard.voice_registry import VoiceError

    if isinstance(exc, LookupError):
        return HTTPException(status_code=404, detail=str(exc) or "Not found.")
    if isinstance(exc, (VoiceError, ValueError)):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, OfflineModeError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, ElevenLabsError):
        return HTTPException(status_code=502, detail=str(exc))
    return HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------- voices


@router.get("/api/prepro/voice/config")
def api_voice_config(project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    _pid(project_id)
    from storyboard import elevenlabs_client
    from storyboard.offline_mode import offline_mode
    from storyboard.video_providers import provider_available
    from storyboard.voice_registry import MAX_SAMPLE_BYTES, MAX_SAMPLE_S, MIN_SAMPLE_S, consent_statement

    return {
        "consent": consent_statement(),
        "elevenlabs_available": elevenlabs_client.available(),
        "video_available": provider_available(),
        "offline": offline_mode(),
        "limits": {"max_bytes": MAX_SAMPLE_BYTES, "min_s": MIN_SAMPLE_S, "max_s": MAX_SAMPLE_S},
    }


@router.get("/api/prepro/voice/stock")
def api_voice_stock(project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    _pid(project_id)
    from storyboard import elevenlabs_client

    try:
        return {"voices": elevenlabs_client.list_stock_voices()}
    except Exception as exc:  # noqa: BLE001
        raise _voice_errors(exc) from exc


@router.post("/api/prepro/character/voice/sample")
async def api_voice_sample_upload(
    request: Request,
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard import voice_registry

    declared = int(request.headers.get("content-length") or 0)
    if declared > voice_registry.MAX_SAMPLE_BYTES + 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio too large (max 25 MB).")

    async def chunks():
        while True:
            block = await file.read(1024 * 1024)
            if not block:
                break
            yield block

    collected: list[bytes] = []
    total = 0
    async for block in chunks():
        total += len(block)
        if total > voice_registry.MAX_SAMPLE_BYTES:
            raise HTTPException(status_code=413, detail="Audio too large (max 25 MB).")
        collected.append(block)
    tmp: Path | None = None
    try:
        tmp = voice_registry.stream_upload_to_temp(collected, suffix=Path(file.filename or "").suffix.lower()[:8])
        result = voice_registry.save_sample(pid, character_id, tmp, file.filename or "")
    except Exception as exc:  # noqa: BLE001
        raise _voice_errors(exc) from exc
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return {**_character_payload(pid, character_id), "sample": result}


@router.delete("/api/prepro/character/voice/sample")
def api_voice_sample_delete(
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
    path: str = Query(..., min_length=1, max_length=256),
) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard import voice_registry

    try:
        voice_registry.delete_sample(pid, character_id, path)
    except Exception as exc:  # noqa: BLE001
        raise _voice_errors(exc) from exc
    return _character_payload(pid, character_id)


class ConsentBody(BaseModel):
    confirmed: bool = False
    attested_name: str = Field(default="", max_length=120)


class VoiceCreateBody(BaseModel):
    source: str = Field(..., pattern=r"^(clone|designed|stock)$")
    consent: ConsentBody | None = None
    stock_voice_id: str | None = Field(default=None, max_length=64)
    language_code: str | None = Field(default=None, pattern=r"^[a-z]{2,3}$")
    settings: dict[str, float] | None = None


@router.post("/api/prepro/character/voice")
def api_voice_create(
    body: VoiceCreateBody,
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard import voice_registry

    settings = {k: max(0.0, min(1.0, float(v))) for k, v in (body.settings or {}).items()
                if k in ("stability", "similarity_boost", "style")}
    try:
        voice_registry.create_voice(pid, character_id, source=body.source,
                                    consent=body.consent.model_dump() if body.consent else None,
                                    stock_voice_id=body.stock_voice_id, settings=settings, language_code=body.language_code)
    except Exception as exc:  # noqa: BLE001
        raise _voice_errors(exc) from exc
    return _character_payload(pid, character_id)


@router.delete("/api/prepro/character/voice")
def api_voice_delete(
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
    remove_samples: bool = Query(default=False),
) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard import voice_registry

    try:
        voice_registry.delete_voice(pid, character_id, remove_samples=remove_samples)
    except Exception as exc:  # noqa: BLE001
        raise _voice_errors(exc) from exc
    return _character_payload(pid, character_id)


class VoicePreviewBody(BaseModel):
    text: str | None = Field(default=None, max_length=400)


@router.post("/api/prepro/character/voice/preview")
def api_voice_preview(
    body: VoicePreviewBody = VoicePreviewBody(),
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard import voice_registry

    try:
        result = voice_registry.preview(pid, character_id, body.text)
    except Exception as exc:  # noqa: BLE001
        raise _voice_errors(exc) from exc
    return {**_character_payload(pid, character_id), "preview": result}


@router.post("/api/prepro/character/voice/refresh")
def api_voice_refresh(
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard import voice_registry

    try:
        voice_registry.refresh_verification(pid, character_id)
    except Exception as exc:  # noqa: BLE001
        raise _voice_errors(exc) from exc
    return _character_payload(pid, character_id)


class SeedanceAssetsBody(BaseModel):
    face: list[str] = Field(default_factory=list, max_length=8)


@router.put("/api/prepro/character/seedance-assets")
def api_seedance_assets(
    body: SeedanceAssetsBody,
    project_id: str = Query(..., min_length=8, max_length=64),
    character_id: str = Query(..., min_length=1, max_length=128),
) -> dict[str, Any]:
    """Asset IDs of authorised real-person portraits registered in the BytePlus console."""
    pid = _pid(project_id)
    from storyboard.generation_policy import utc_now
    from storyboard.prepro_store import project_write_lock, read_bundle, write_bundle

    ids = []
    for raw in body.face:
        value = raw.strip().removeprefix("asset://")
        if value and not ASSET_ID.match(value):
            raise HTTPException(status_code=400, detail=f"Invalid asset id: {raw[:40]}")
        if value:
            ids.append(value)

    with project_write_lock(pid):
        bundle = read_bundle(pid)
        for c in (bundle.get("bible") or {}).get("characters") or []:
            if c.get("id") == character_id:
                c["seedance_assets"] = {"face": ids, "updated_at": utc_now()} if ids else {}
                break
        else:
            raise HTTPException(status_code=404, detail="Character not found.")
        write_bundle(pid, bundle)
    return _character_payload(pid, character_id)


# ---------------------------------------------------------------- motion


def _motion_payload(pid: str) -> dict[str, Any]:
    from storyboard import elevenlabs_client
    from storyboard.motion_jobs import active_job, env_max_usd, list_jobs
    from storyboard.motion_pipeline import public_records
    from storyboard.offline_mode import offline_mode
    from storyboard.video_prompt_compiler import language_options
    from storyboard.video_providers import provider_available

    return {
        **public_records(pid),
        "languages": language_options(),
        "jobs": list_jobs(pid, 10),
        "active_job": active_job(pid),
        "max_usd_per_run": env_max_usd(),
        "video_available": provider_available(),
        "elevenlabs_available": elevenlabs_client.available(),
        "offline": offline_mode(),
    }


def _beats(pid: str, sequence_id: str | None, beat_ids: list[str] | None) -> list[str]:
    from storyboard.prepro_store import read_bundle

    shots = (read_bundle(pid).get("shot_plan") or {}).get("shots") or []
    known = [s["id"] for s in shots if s.get("id")]
    if beat_ids:
        bad = [b for b in beat_ids if not BEAT_ID.match(b) or b not in known]
        if bad:
            raise HTTPException(status_code=400, detail=f"Unknown beats: {', '.join(bad[:5])}")
        chosen = [b for b in known if b in set(beat_ids)]
    elif sequence_id:
        chosen = [s["id"] for s in shots if s.get("sequence_id") == sequence_id]
    else:
        chosen = known
    if not chosen:
        raise HTTPException(status_code=400, detail="No beats selected.")
    if len(chosen) > MAX_BEATS_PER_JOB:
        raise HTTPException(status_code=400, detail=f"At most {MAX_BEATS_PER_JOB} beats per job; run scene by scene.")
    return chosen


@router.get("/api/prepro/motion")
def api_motion(project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    return _motion_payload(_pid(project_id))


class MotionSettingsBody(BaseModel):
    dialogue_language: str | None = Field(default=None, max_length=3)
    resolution: str | None = None
    default_audio_mode: str | None = None
    subtitles: bool | None = None


@router.put("/api/prepro/motion/settings")
def api_motion_settings(body: MotionSettingsBody, project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard.motion_store import update_settings

    try:
        update_settings(pid, body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _motion_payload(pid)


class MotionSelectBody(BaseModel):
    sequence_id: str | None = Field(default=None, max_length=160)
    beat_ids: list[str] | None = Field(default=None, max_length=MAX_BEATS_PER_JOB)


@router.post("/api/prepro/motion/estimate")
def api_motion_estimate(body: MotionSelectBody, project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard.motion_pipeline import estimate

    return estimate(pid, _beats(pid, body.sequence_id, body.beat_ids))


class MotionStartBody(MotionSelectBody):
    auto_approve: bool = False
    max_usd: float | None = Field(default=None, gt=0, le=1000)
    confirmed_estimate_usd: float | None = Field(default=None, ge=0)


@router.post("/api/prepro/motion/start")
def api_motion_start(body: MotionStartBody, project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard.motion_jobs import create_job, env_max_usd
    from storyboard.motion_pipeline import estimate
    from storyboard.video_providers import provider_available

    if not provider_available():
        raise HTTPException(status_code=409, detail="Video generation needs ARK_API_KEY, or SCRIPTBOX_OFFLINE=1 for a dry run.")
    beats = _beats(pid, body.sequence_id, body.beat_ids)
    est = estimate(pid, beats)
    runnable = [b["beat_id"] for b in est["beats"]]
    if not runnable:
        raise HTTPException(status_code=400, detail="None of these beats has an approved still yet.")
    cost = float(est["totals"]["estimated_usd"])
    if cost > 0 and (body.confirmed_estimate_usd is None or body.confirmed_estimate_usd + 0.01 < cost):
        raise HTTPException(status_code=409, detail={"message": "Confirm the estimated cost first.", "estimate": est})
    cap = min(body.max_usd or env_max_usd(), env_max_usd())
    try:
        job = create_job(pid, runnable, auto_approve=body.auto_approve, max_usd=cap, estimate_usd=cost)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"job": job, "estimate": est, **_motion_payload(pid)}


class MotionBeatBody(BaseModel):
    beat_id: str = Field(..., pattern=BEAT_ID.pattern)
    audio_mode: str | None = Field(default=None, pattern=r"^(auto|swap|overlay|native|lipsync)$")
    notes: str | None = Field(default=None, max_length=500)
    confirmed_estimate_usd: float | None = Field(default=None, ge=0)


@router.put("/api/prepro/motion/beat")
def api_motion_beat(body: MotionBeatBody, project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard.motion_store import update_shot

    _beats(pid, None, [body.beat_id])
    fields: dict[str, Any] = {}
    if body.audio_mode is not None:
        fields["audio_mode_override"] = None if body.audio_mode == "auto" else body.audio_mode
    if body.notes is not None:
        fields["notes"] = body.notes.strip()
    update_shot(pid, body.beat_id, **fields)
    return _motion_payload(pid)


@router.post("/api/prepro/motion/regenerate")
def api_motion_regenerate(body: MotionBeatBody, project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard.motion_jobs import create_job
    from storyboard.motion_pipeline import estimate
    from storyboard.motion_store import update_shot

    _beats(pid, None, [body.beat_id])
    fields: dict[str, Any] = {}
    if body.audio_mode is not None:
        fields["audio_mode_override"] = None if body.audio_mode == "auto" else body.audio_mode
    if body.notes is not None:
        fields["notes"] = body.notes.strip()
    if fields:
        update_shot(pid, body.beat_id, **fields)
    est = estimate(pid, [body.beat_id])
    if not est["beats"]:
        raise HTTPException(status_code=400, detail="This beat has no approved still yet.")
    cost = float(est["totals"]["estimated_usd"])
    if cost > 0 and (body.confirmed_estimate_usd is None or body.confirmed_estimate_usd + 0.01 < cost):
        raise HTTPException(status_code=409, detail={"message": "Confirm the estimated cost first.", "estimate": est})
    try:
        job = create_job(pid, [body.beat_id], estimate_usd=cost)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"job": job, **_motion_payload(pid)}


@router.get("/api/prepro/motion/job")
def api_motion_job(project_id: str = Query(..., min_length=8, max_length=64), job_id: str = Query(..., min_length=8, max_length=40)) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard.motion_jobs import read_job

    try:
        job = read_job(pid, job_id)
    except (LookupError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"job": job, **_motion_payload(pid)}


@router.post("/api/prepro/motion/cancel")
def api_motion_cancel(project_id: str = Query(..., min_length=8, max_length=64), job_id: str = Query(..., min_length=8, max_length=40)) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard.motion_jobs import cancel_job

    try:
        job = cancel_job(pid, job_id)
    except (LookupError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"job": job, **_motion_payload(pid)}


@router.get("/api/prepro/motion/timeline")
def api_motion_timeline(
    project_id: str = Query(..., min_length=8, max_length=64),
    sequence_id: str = Query(..., min_length=1, max_length=160),
) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard.motion_edit import timeline
    from storyboard.prepro_store import read_bundle

    seqs = {s.get("id") for s in ((read_bundle(pid).get("sequences") or {}).get("sequences") or [])}
    if sequence_id not in seqs:
        raise HTTPException(status_code=404, detail="Unknown scene.")
    return timeline(pid, sequence_id)


class MotionEditBody(BaseModel):
    beat_id: str = Field(..., pattern=BEAT_ID.pattern)
    reset: bool = False
    trim_in_s: float | None = None
    trim_out_s: float | None = None
    voice_offset_s: float | None = None
    voice_gain_db: float | None = None
    bed_gain_db: float | None = None
    duck: str | None = Field(default=None, max_length=10)
    subtitles: str | None = Field(default=None, max_length=10)
    sub_start_s: float | None = None
    sub_end_s: float | None = None


@router.put("/api/prepro/motion/edit")
def api_motion_edit(body: MotionEditBody, project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    """Save one beat's timeline edit and re-mix it locally (ffmpeg only, no paid calls)."""
    pid = _pid(project_id)
    from storyboard.audio_mix import MediaError
    from storyboard.motion_edit import EditError, save_edit

    _beats(pid, None, [body.beat_id])
    changes = body.model_dump(exclude={"beat_id", "reset"}, exclude_unset=True)
    try:
        record = save_edit(pid, body.beat_id, changes, reset=body.reset)
    except EditError as exc:
        raise HTTPException(status_code=409 if "being generated" in str(exc) else 400, detail=str(exc)) from exc
    except MediaError as exc:
        raise HTTPException(status_code=500, detail=f"Re-mix failed: {exc}") from exc
    return {"ok": True, "edit": record.get("edit") or {}}


class MotionApproveBody(BaseModel):
    beat_id: str = Field(..., pattern=BEAT_ID.pattern)
    clip_path: str | None = Field(default=None, max_length=200)


@router.post("/api/prepro/motion/approve")
def api_motion_approve(body: MotionApproveBody, project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _pid(project_id)
    from storyboard.motion_pipeline import MotionError, approve

    try:
        approve(pid, body.beat_id, body.clip_path)
    except MotionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _motion_payload(pid)
