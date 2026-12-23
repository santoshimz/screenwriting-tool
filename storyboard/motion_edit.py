"""Scene timeline edits: per-beat trims, voice timing and levels, ambience ducking, subtitle windows.

Edits never call a paid API. Each take keeps the raw Seedance clip (``work_NN/raw.mp4``) and
its voice file, so changing an edit only re-runs the local ffmpeg mix.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from storyboard import audio_mix, motion_store
from storyboard.generation_policy import still_has_drawn_dialogue
from storyboard.prepro_store import assets_dir, read_bundle

DUCK_CHOICES = ("none", "light", "medium", "strong", "mute")
SUBTITLE_CHOICES = ("auto", "custom", "off")
BUSY = ("plating", "voicing", "rendering", "mixing")
VOICE_MODES = ("overlay", "swap")
EDIT_DEFAULTS: dict[str, Any] = {
    "trim_in_s": 0.0,
    "trim_out_s": 0.0,
    "voice_offset_s": None,
    "voice_gain_db": 0.0,
    "bed_gain_db": 0.0,
    "duck": "medium",
    "subtitles": "auto",
    "sub_start_s": None,
    "sub_end_s": None,
}
RANGES = {
    "trim_in_s": (0.0, 30.0),
    "trim_out_s": (0.0, 30.0),
    "voice_offset_s": (0.0, 20.0),
    "voice_gain_db": (-18.0, 12.0),
    "bed_gain_db": (-30.0, 6.0),
    "sub_start_s": (0.0, 30.0),
    "sub_end_s": (0.0, 30.0),
}


class EditError(ValueError):
    """The edit is invalid or the beat cannot be re-mixed right now."""


def default_offset() -> float:
    from storyboard.video_prompt_compiler import motion_rules

    return float(motion_rules().get("overlay_offset_s") or 0.4)


def effective_edit(record: dict[str, Any]) -> dict[str, Any]:
    edit = {**EDIT_DEFAULTS, **(record.get("edit") or {})}
    if edit["voice_offset_s"] is None:
        edit["voice_offset_s"] = default_offset()
    return edit


def clean_edit(changes: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in changes.items():
        if key not in EDIT_DEFAULTS:
            continue
        if key == "duck":
            if value not in DUCK_CHOICES:
                raise EditError(f"duck must be one of {', '.join(DUCK_CHOICES)}")
        elif key == "subtitles":
            if value not in SUBTITLE_CHOICES:
                raise EditError(f"subtitles must be one of {', '.join(SUBTITLE_CHOICES)}")
        elif value is not None:
            if isinstance(value, bool):
                raise EditError(f"{key} must be a number")
            try:
                value = round(float(value), 2)
            except (TypeError, ValueError):
                raise EditError(f"{key} must be a number") from None
            low, high = RANGES[key]
            if not low <= value <= high:
                raise EditError(f"{key} must be between {low:g} and {high:g}")
        clean[key] = value
    return clean


def _attempt_of(rel: str | None) -> int | None:
    match = re.search(r"/attempt_(\d+)\.mp4$", rel or "")
    return int(match.group(1)) if match else None


def take_attempt(record: dict[str, Any]) -> int | None:
    """The take the beat currently uses: the approved one, else the latest ready one."""
    if record.get("status") == "approved" or record.get("approved_from"):
        found = _attempt_of(record.get("approved_from"))
        if found:
            return found
    if record.get("status") in ("ready", "approved"):
        return _attempt_of(record.get("clip_path"))
    return None


def take_sources(project_id: str, shot_id: str, attempt: int) -> dict[str, Any]:
    vdir = assets_dir(project_id) / "shots" / shot_id / "video"
    work = vdir / f"work_{attempt:02d}"
    receipt: dict[str, Any] = {}
    receipt_path = vdir / "receipts" / f"attempt_{attempt:02d}.json"
    if receipt_path.is_file():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            receipt = {}
    mode = str((receipt.get("plan") or {}).get("audio_mode") or "")
    voice = None
    if mode in VOICE_MODES:
        candidates = [work / "voice.mp3", work / "converted.mp3"] if mode == "swap" else [work / "voice.mp3", vdir / "speech.mp3"]
        voice = next((p for p in candidates if p.is_file()), None)
    raw = work / "raw.mp4"
    return {"raw": raw if raw.is_file() else None, "voice": voice, "mode": mode, "final": vdir / f"attempt_{attempt}.mp4"}


def speech_window(voice: Path | None, offset_s: float) -> tuple[float, float] | None:
    if voice is None:
        return None
    spans = audio_mix.speech_spans(voice)
    if not spans:
        return None
    return round(spans[0][0] + offset_s, 2), round(spans[-1][1] + offset_s, 2)


def mix_take(raw: Path, voice: Path | None, dest: Path, mode: str, edit: dict[str, Any]) -> dict[str, Any]:
    """Build the take's final audio from its raw clip and voice; returns timing facts for the timeline."""
    info = audio_mix.media_info(raw)
    voice = voice if mode in VOICE_MODES else None
    offset = float(edit["voice_offset_s"]) if mode == "overlay" else 0.0
    spans = [(round(a + offset, 2), round(b + offset, 2)) for a, b in audio_mix.speech_spans(voice)] if voice else []
    audio_mix.mix_edit(raw, voice, dest, offset_s=offset, voice_gain_db=float(edit["voice_gain_db"]),
                       bed_gain_db=float(edit["bed_gain_db"]), duck=str(edit["duck"]), mute_windows=spans,
                       has_bed=info["has_audio"])
    window = (spans[0][0], spans[-1][1]) if spans else None
    return {
        "duration_s": round(audio_mix.media_info(dest)["duration_s"], 2),
        "speech_window": list(window) if window else None,
        "voice_duration_s": round(audio_mix.media_info(voice)["duration_s"], 2) if voice else None,
    }


def remix_beat(project_id: str, shot_id: str) -> dict[str, Any]:
    record = motion_store.shot_record(project_id, shot_id)
    if record.get("status") in BUSY:
        raise EditError("This beat is being generated; edit it when it finishes.")
    attempt = take_attempt(record)
    if not attempt:
        return record
    src = take_sources(project_id, shot_id, attempt)
    if src["raw"] is None:
        return record  # trims and subtitles still apply at assembly; the sound stays as rendered
    edit = effective_edit(record)
    staging = src["final"].with_suffix(".mix.mp4")
    facts = mix_take(src["raw"], src["voice"], staging, src["mode"], edit)
    staging.replace(src["final"])
    fields: dict[str, Any] = {**facts, "mixed_with": edit}
    approved_from = _attempt_of(record.get("approved_from"))
    if approved_from == attempt and record.get("approved_path"):
        shutil.copyfile(src["final"], assets_dir(project_id) / record["approved_path"])
    return motion_store.update_shot(project_id, shot_id, **fields)


def save_edit(project_id: str, shot_id: str, changes: dict[str, Any], *, reset: bool = False) -> dict[str, Any]:
    clean = clean_edit(changes)
    with motion_store.project_lock(project_id):
        record = motion_store.shot_record(project_id, shot_id)
        if record.get("status") in BUSY:
            raise EditError("This beat is being generated; edit it when it finishes.")
        edit = {} if reset else {**(record.get("edit") or {}), **clean}
        motion_store.update_shot(project_id, shot_id, edit=edit)
        return remix_beat(project_id, shot_id)


def subtitle_window(record: dict[str, Any], duration_s: float) -> tuple[float, float] | None:
    """When the subtitle shows, in source-clip seconds; None hides it."""
    edit = effective_edit(record)
    if edit["subtitles"] == "off":
        return None
    trim_in = min(max(0.0, float(edit["trim_in_s"])), max(0.0, duration_s - 0.5))
    trim_out = min(max(0.0, float(edit["trim_out_s"])), max(0.0, duration_s - trim_in - 0.5))
    start_floor = trim_in
    end_cap = max(start_floor, min(duration_s, duration_s - trim_out))
    if edit["subtitles"] == "custom" and edit["sub_start_s"] is not None and edit["sub_end_s"] is not None:
        start, end = float(edit["sub_start_s"]), float(edit["sub_end_s"])
    elif record.get("speech_window"):
        start, end = float(record["speech_window"][0]) - 0.1, float(record["speech_window"][1]) + 0.4
    else:
        start, end = start_floor + 0.2, end_cap - 0.2
    start, end = max(start_floor, start), min(end_cap, end)
    return (round(start, 2), round(end, 2)) if end - start >= 0.3 else None


def timeline(project_id: str, sequence_id: str) -> dict[str, Any]:
    from storyboard.motion_pipeline import approved_still, asset_url

    bundle = read_bundle(project_id)
    data = motion_store.read_motion(project_id)
    shots = [s for s in (bundle.get("shot_plan") or {}).get("shots") or [] if s.get("sequence_id") == sequence_id]
    shots.sort(key=lambda s: s.get("beat_order") or 0)
    root = assets_dir(project_id)
    rows, cursor = [], 0.0
    for shot in shots:
        sid = shot["id"]
        rec = dict(data["by_shot"].get(sid) or {})
        edit = effective_edit(rec)
        attempt = take_attempt(rec)
        clip_rel = rec.get("approved_path") if rec.get("approved_path") and (root / rec["approved_path"]).is_file() else None
        if not clip_rel and attempt and rec.get("clip_path") and (root / rec["clip_path"]).is_file():
            clip_rel = rec["clip_path"]
        still = approved_still(project_id, sid)
        row: dict[str, Any] = {
            "beat_id": sid, "order": shot.get("beat_order"), "speaker": shot.get("speaker") or "",
            "dialogue": shot.get("dialogue") or "", "action": shot.get("action") or "",
            "status": rec.get("status") or "", "busy": rec.get("status") in BUSY, "edit": edit,
            "still_url": asset_url(project_id, still.relative_to(root).as_posix()) if still else None,
        }
        if clip_rel:
            src = take_sources(project_id, sid, attempt) if attempt else {"raw": None, "voice": None, "mode": ""}
            duration = float(rec.get("duration_s") or audio_mix.media_info(root / clip_rel)["duration_s"])
            trim_in = min(float(edit["trim_in_s"]), max(0.0, duration - 0.5))
            trim_out = min(float(edit["trim_out_s"]), max(0.0, duration - trim_in - 0.5))
            voice_rel = src["voice"].relative_to(root).as_posix() if src["voice"] else None
            sub = subtitle_window(rec, duration) if shot.get("dialogue") else None
            row.update({
                "kind": "clip", "video_url": asset_url(project_id, clip_rel), "duration_s": round(duration, 2),
                "trim_in_s": trim_in, "trim_out_s": trim_out, "mode": src["mode"] or rec.get("audio_mode") or "",
                "remixable": src["raw"] is not None, "voice_url": asset_url(project_id, voice_rel) if voice_rel else None,
                "voice_duration_s": rec.get("voice_duration_s"), "speech_window": rec.get("speech_window"),
                "subtitle_window": list(sub) if sub else None,
            })
            length = duration - trim_in - trim_out
        elif still:
            length = float(shot.get("duration_s") or 3.5)
            drawn = still_has_drawn_dialogue(bundle, shot)
            row.update({"kind": "still", "duration_s": round(length, 2), "trim_in_s": 0.0, "trim_out_s": 0.0, "mode": "",
                        "caption_in_still": drawn,
                        "subtitle_window": [0.2, round(length - 0.2, 2)] if shot.get("dialogue") and not drawn else None})
        else:
            row.update({"kind": "empty", "duration_s": 0.0})
            length = 0.0
        row["start_s"] = round(cursor, 2)
        row["length_s"] = round(length, 2)
        cursor += length
        rows.append(row)
    return {"sequence_id": sequence_id, "beats": rows, "total_s": round(cursor, 2),
            "subtitles": bool(data["settings"].get("subtitles", True))}
