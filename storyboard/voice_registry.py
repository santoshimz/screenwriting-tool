"""Per-character voices: consented samples, ElevenLabs clones, designed or stock voices.

Samples live under ``assets/voice/<character_id>/`` next to a consent record. A clone is
never created without an attestation, and removing a voice (or its character) deletes the
ElevenLabs voice as well so no biometric copy outlives the project's use of it.
"""
from __future__ import annotations

import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from storyboard import audio_mix, elevenlabs_client
from storyboard.generation_policy import atomic_json, utc_now
from storyboard.offline_mode import offline_mode
from storyboard.prepro_store import SAFE_NAME, assets_dir, project_write_lock, read_bundle, write_bundle

ALLOWED_SAMPLE_EXT = frozenset({".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".webm", ".flac"})
MAX_SAMPLE_BYTES = 25 * 1024 * 1024
MIN_SAMPLE_S, MAX_SAMPLE_S = 10.0, 300.0
MAX_SAMPLES_PER_CHARACTER = 5
CONSENT_STATEMENT_VERSION = "v1"
CONSENT_STATEMENT = (
    "I confirm that the person whose voice is in these recordings has given informed, "
    "documented consent for it to be cloned with ElevenLabs and used for this production, "
    "and that I may withdraw the clone at any time by deleting it here."
)
VOICE_SOURCES = ("clone", "designed", "stock")
OWNED_SOURCES = ("clone", "designed")


class VoiceError(ValueError):
    """User-facing validation or provider failure."""


def _require_character_id(character_id: str) -> None:
    if not SAFE_NAME.match(character_id or ""):
        raise VoiceError("Invalid character id.")


def voice_dir(project_id: str, character_id: str) -> Path:
    _require_character_id(character_id)
    return assets_dir(project_id) / "voice" / character_id


def _character(bundle: dict[str, Any], character_id: str) -> dict[str, Any]:
    for c in (bundle.get("bible") or {}).get("characters") or []:
        if c.get("id") == character_id:
            return c
    raise LookupError("Character not found.")


def _update_voice(project_id: str, character_id: str, mutate) -> dict[str, Any]:
    with project_write_lock(project_id):
        bundle = read_bundle(project_id)
        char = _character(bundle, character_id)
        voice = dict(char.get("voice") or {})
        result = mutate(voice)
        voice = voice if result is None else result
        char["voice"] = voice
        write_bundle(project_id, bundle)
        return voice


def character_voice(bundle: dict[str, Any], character_id: str) -> dict[str, Any]:
    try:
        return dict(_character(bundle, character_id).get("voice") or {})
    except LookupError:
        return {}


def voice_for_speaker(bundle: dict[str, Any], speaker: str) -> tuple[str | None, dict[str, Any]]:
    """(character_id, voice) for a dialogue speaker name, matching name or alias."""
    name = (speaker or "").strip().upper()
    if not name:
        return None, {}
    for c in (bundle.get("bible") or {}).get("characters") or []:
        names = {(c.get("name") or "").upper(), *((a or "").upper() for a in c.get("aliases") or [])}
        if name in names:
            return c.get("id"), dict(c.get("voice") or {})
    return None, {}


def usable_voice_id(voice: dict[str, Any]) -> str | None:
    if not voice.get("elevenlabs_voice_id") or voice.get("requires_verification"):
        return None
    return str(voice["elevenlabs_voice_id"])


def save_sample(project_id: str, character_id: str, upload_path: Path, filename: str) -> dict[str, Any]:
    """Validate an uploaded file with ffprobe, re-encode it, and attach it to the character."""
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_SAMPLE_EXT:
        raise VoiceError(f"Unsupported audio type {ext or '(none)'}; use mp3, wav, m4a, ogg, webm or flac.")
    size = upload_path.stat().st_size
    if size == 0:
        raise VoiceError("Empty file.")
    if size > MAX_SAMPLE_BYTES:
        raise VoiceError("Audio too large (max 25 MB).")
    bundle = read_bundle(project_id)
    char = _character(bundle, character_id)
    existing = list((char.get("voice") or {}).get("sample_paths") or [])
    if len(existing) >= MAX_SAMPLES_PER_CHARACTER:
        raise VoiceError(f"At most {MAX_SAMPLES_PER_CHARACTER} samples per character.")
    try:
        info = audio_mix.media_info(upload_path)
    except audio_mix.MediaError as exc:
        raise VoiceError(f"Unreadable audio: {exc}") from exc
    if not info["has_audio"]:
        raise VoiceError("The file has no audio stream.")
    if not (MIN_SAMPLE_S <= info["duration_s"] <= MAX_SAMPLE_S):
        raise VoiceError(f"Samples must be {int(MIN_SAMPLE_S)} s to {int(MAX_SAMPLE_S // 60)} min long.")
    dest_dir = voice_dir(project_id, character_id)
    name = f"{uuid.uuid4().hex[:12]}.mp3"
    try:
        audio_mix.normalize_voice_sample(upload_path, dest_dir / name)
    except audio_mix.MediaError as exc:
        raise VoiceError(f"Could not process audio: {exc}") from exc
    rel = f"voice/{character_id}/{name}"

    def add(voice: dict[str, Any]) -> dict[str, Any]:
        voice["sample_paths"] = [*(voice.get("sample_paths") or []), rel]
        return voice

    voice = _update_voice(project_id, character_id, add)
    return {"path": rel, "duration_s": round(info["duration_s"], 2), "voice": voice}


def delete_sample(project_id: str, character_id: str, rel: str) -> dict[str, Any]:
    rel = rel.replace("\\", "/").lstrip("/")
    if ".." in rel.split("/") or not re.fullmatch(rf"voice/{re.escape(character_id)}/[a-f0-9]{{12}}\.mp3", rel):
        raise VoiceError("Invalid sample path.")
    (assets_dir(project_id) / rel).unlink(missing_ok=True)

    def drop(voice: dict[str, Any]) -> dict[str, Any]:
        voice["sample_paths"] = [p for p in voice.get("sample_paths") or [] if p != rel]
        return voice

    return _update_voice(project_id, character_id, drop)


def _consent_record(consent: dict[str, Any] | None) -> dict[str, Any]:
    consent = consent or {}
    name = re.sub(r"\s+", " ", str(consent.get("attested_name") or "")).strip()
    if consent.get("confirmed") is not True or len(name) < 2:
        raise VoiceError("Cloning needs the consent box ticked and the name of the person attesting.")
    return {
        "attested_name": name[:120],
        "statement_version": CONSENT_STATEMENT_VERSION,
        "statement": CONSENT_STATEMENT,
        "at": utc_now(),
    }


def describe_character_voice(character: dict[str, Any]) -> str:
    """Voice-design prompt from what the script and bible say about the character."""
    parts = [str(character.get(k) or "").strip() for k in ("visual_desc", "script_desc", "notes")]
    detail = "; ".join(p for p in parts if p)[:700]
    base = f"Natural speaking voice for a film character named {character.get('name') or 'the character'}"
    return f"{base}. {detail}" if detail else f"{base}. Warm, clear, conversational, studio-quality recording."


def first_line(bundle: dict[str, Any], character: dict[str, Any]) -> str:
    names = {(character.get("name") or "").upper(), *((a or "").upper() for a in character.get("aliases") or [])}
    for shot in (bundle.get("shot_plan") or {}).get("shots") or []:
        if (shot.get("speaker") or "").upper() in names and (shot.get("dialogue") or "").strip():
            return str(shot["dialogue"]).strip()[:400]
    return "This is how I sound when I speak in this film."


def _delete_remote(voice: dict[str, Any]) -> None:
    """Delete an owned ElevenLabs voice; refuses rather than leaving a clone behind."""
    vid = voice.get("elevenlabs_voice_id")
    if not vid or voice.get("source") not in OWNED_SOURCES or str(vid).startswith("offline-"):
        return
    if not elevenlabs_client.available():
        raise VoiceError("This character's ElevenLabs voice must be deleted first: set ELEVENLABS_API_KEY "
                         "and turn off SCRIPTBOX_OFFLINE, then retry.")
    elevenlabs_client.delete_voice(str(vid))


def create_voice(
    project_id: str,
    character_id: str,
    *,
    source: str,
    consent: dict[str, Any] | None = None,
    stock_voice_id: str | None = None,
    settings: dict[str, Any] | None = None,
    language_code: str | None = None,
) -> dict[str, Any]:
    if source not in VOICE_SOURCES:
        raise VoiceError(f"source must be one of {', '.join(VOICE_SOURCES)}.")
    bundle = read_bundle(project_id)
    char = _character(bundle, character_id)
    current = dict(char.get("voice") or {})
    samples = [p for p in current.get("sample_paths") or [] if (assets_dir(project_id) / p).is_file()]
    record: dict[str, Any] = {"source": source, "sample_paths": samples, "settings": dict(settings or current.get("settings") or {}),
                              "language_code": language_code or current.get("language_code"), "created_at": utc_now()}
    preview_bytes = b""
    offline = offline_mode()

    if source == "clone":
        if not samples:
            raise VoiceError("Upload at least one voice sample first.")
        record["consent"] = _consent_record(consent)
        atomic_json(voice_dir(project_id, character_id) / "consent.json", {**record["consent"], "character_id": character_id, "samples": samples})
        if offline:
            record.update(elevenlabs_voice_id=f"offline-{character_id}", requires_verification=False)
        else:
            result = elevenlabs_client.create_ivc(
                f"{char.get('name') or character_id} ({project_id[:8]})",
                [(Path(p).name, (assets_dir(project_id) / p).read_bytes()) for p in samples],
                description=f"Character voice for {char.get('name') or character_id}",
            )
            record.update(elevenlabs_voice_id=result["voice_id"], requires_verification=result["requires_verification"])
    elif source == "designed":
        if offline:
            record.update(elevenlabs_voice_id=f"offline-{character_id}", requires_verification=False)
        else:
            designed = elevenlabs_client.design_voice(
                f"{char.get('name') or character_id} ({project_id[:8]})",
                describe_character_voice(char),
                first_line(bundle, char),
            )
            record.update(elevenlabs_voice_id=designed["voice_id"], requires_verification=False)
            preview_bytes = designed.get("preview_mp3") or b""
        record["design_description"] = describe_character_voice(char)
    else:
        vid = (stock_voice_id or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9]{8,64}", vid):
            raise VoiceError("Pick a stock voice id.")
        record.update(elevenlabs_voice_id=vid, requires_verification=False)

    if current.get("elevenlabs_voice_id") and current.get("elevenlabs_voice_id") != record.get("elevenlabs_voice_id"):
        try:
            _delete_remote(current)
        except (elevenlabs_client.ElevenLabsError, VoiceError):
            record["orphaned_voice_id"] = current.get("elevenlabs_voice_id")

    if preview_bytes:
        rel = f"voice/{character_id}/preview.mp3"
        (assets_dir(project_id) / rel).parent.mkdir(parents=True, exist_ok=True)
        (assets_dir(project_id) / rel).write_bytes(preview_bytes)
        record["preview_path"] = rel
    return _update_voice(project_id, character_id, lambda _v: record)


def refresh_verification(project_id: str, character_id: str) -> dict[str, Any]:
    voice = character_voice(read_bundle(project_id), character_id)
    vid = voice.get("elevenlabs_voice_id")
    if not vid or not voice.get("requires_verification") or not elevenlabs_client.available():
        return voice
    check = elevenlabs_client.get_voice(str(vid)).get("voice_verification") or {}
    pending = bool(check.get("requires_verification")) and not bool(check.get("is_verified"))
    return _update_voice(project_id, character_id, lambda v: {**v, "requires_verification": pending})


def delete_voice(project_id: str, character_id: str, *, remove_samples: bool = False) -> dict[str, Any]:
    voice = character_voice(read_bundle(project_id), character_id)
    _delete_remote(voice)
    if remove_samples:
        shutil.rmtree(voice_dir(project_id, character_id), ignore_errors=True)
        return _update_voice(project_id, character_id, lambda _v: {})
    keep = {"sample_paths": voice.get("sample_paths") or []}
    (voice_dir(project_id, character_id) / "consent.json").unlink(missing_ok=True)
    (voice_dir(project_id, character_id) / "preview.mp3").unlink(missing_ok=True)
    return _update_voice(project_id, character_id, lambda _v: keep)


def forget_character(project_id: str, character: dict[str, Any]) -> None:
    """Called before a character is deleted: remove the remote voice, then every local sample.

    Raises when the remote voice cannot be deleted so the caller keeps the character.
    """
    cid = str(character.get("id") or "")
    if not SAFE_NAME.match(cid):
        return
    _delete_remote(dict(character.get("voice") or {}))
    shutil.rmtree(voice_dir(project_id, cid), ignore_errors=True)


def speak(project_id: str, voice: dict[str, Any], text: str, dest: Path, *, language_code: str | None = None) -> float:
    """Text-to-speech in the character's voice; returns the spoken duration in seconds."""
    from storyboard.video_prompt_compiler import estimate_speech_seconds

    dest.parent.mkdir(parents=True, exist_ok=True)
    vid = usable_voice_id(voice)
    if offline_mode() or not vid or vid.startswith("offline-"):
        if not offline_mode() and not vid:
            raise VoiceError("This character has no usable voice yet.")
        audio_mix.placeholder_speech(dest, estimate_speech_seconds(text))
    else:
        dest.write_bytes(elevenlabs_client.tts(text, vid, language_code=language_code or voice.get("language_code"),
                                               voice_settings=voice.get("settings") or None))
    return audio_mix.media_info(dest)["duration_s"]


def preview(project_id: str, character_id: str, text: str | None = None) -> dict[str, Any]:
    bundle = read_bundle(project_id)
    char = _character(bundle, character_id)
    voice = dict(char.get("voice") or {})
    line = (text or "").strip()[:400] or first_line(bundle, char)
    rel = f"voice/{character_id}/preview.mp3"
    duration = speak(project_id, voice, line, assets_dir(project_id) / rel)
    _update_voice(project_id, character_id, lambda v: {**v, "preview_path": rel})
    return {"path": rel, "text": line, "duration_s": round(duration, 2)}


def stream_upload_to_temp(chunks, *, max_bytes: int = MAX_SAMPLE_BYTES, suffix: str = "") -> Path:
    """Write an iterable of byte chunks to a temp file, aborting past ``max_bytes``."""
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    total = 0
    try:
        for chunk in chunks:
            total += len(chunk)
            if total > max_bytes:
                raise VoiceError(f"Upload too large (max {max_bytes // (1024 * 1024)} MB).")
            handle.write(chunk)
    except Exception:
        handle.close()
        Path(handle.name).unlink(missing_ok=True)
        raise
    handle.close()
    return Path(handle.name)


def public_voice(project_id: str, voice: dict[str, Any]) -> dict[str, Any]:
    """Voice fields for the UI: asset URLs, readiness; consent statement text omitted."""
    out = {k: v for k, v in voice.items() if k != "consent"}
    if voice.get("consent"):
        out["consent"] = {k: voice["consent"].get(k) for k in ("attested_name", "statement_version", "at")}
    out["sample_urls"] = [f"/api/prepro/asset?project_id={project_id}&path={p}" for p in voice.get("sample_paths") or []]
    if voice.get("preview_path"):
        out["preview_url"] = f"/api/prepro/asset?project_id={project_id}&path={voice['preview_path']}"
    out["ready"] = bool(usable_voice_id(voice))
    return out


def consent_statement() -> dict[str, str]:
    return {"version": CONSENT_STATEMENT_VERSION, "text": CONSENT_STATEMENT}
