"""Motion prompts and audio routing for turning an approved still into a video clip.

Audio modes per beat:
- ``ambient``: no dialogue; the video model makes ambience and effects only.
- ``swap``: the video model speaks the quoted line (native lip sync); the voice is then
  converted to the character's ElevenLabs voice.
- ``overlay``: ElevenLabs speaks the exact line first; the clip carries ambience only and
  the speech is laid on top (off-screen speakers, wide shots, voice-changer languages).
- ``native``: dialogue with no usable character voice; the model's own voice is kept.
- ``lipsync`` (experimental, per-beat opt-in): the character's speech goes to the video model
  as reference audio and the model speaks the line in that voice; the still becomes a
  reference image rather than the exact first frame.
"""
from __future__ import annotations

import math
import re
from typing import Any

from storyboard.prepro_store import load_playbook_shared

AUDIO_MODES = ("ambient", "swap", "overlay", "native", "lipsync")
DEFAULT_MODE_CHOICES = ("swap", "overlay", "native")
LANGUAGE_NAMES = {
    "en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam",
    "bn": "Bengali", "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi", "ur": "Urdu",
    "es": "Spanish", "fr": "French", "de": "German", "ja": "Japanese", "ko": "Korean", "zh": "Mandarin Chinese",
    "pt": "Portuguese", "it": "Italian", "ar": "Arabic", "id": "Indonesian", "ms": "Malay", "th": "Thai",
    "vi": "Vietnamese", "nl": "Dutch", "tr": "Turkish", "fil": "Filipino", "pl": "Polish", "sv": "Swedish",
    "bg": "Bulgarian", "ro": "Romanian", "cs": "Czech", "el": "Greek", "fi": "Finnish", "hr": "Croatian",
    "sk": "Slovak", "da": "Danish", "uk": "Ukrainian", "ru": "Russian",
}
DEFAULT_SETTINGS = {
    "dialogue_language": "en",
    "resolution": "720p",
    "default_audio_mode": "auto",
    "subtitles": True,
}


def motion_rules() -> dict[str, Any]:
    return load_playbook_shared("video_motion.json")


def estimate_speech_seconds(text: str) -> float:
    rate = float(motion_rules().get("speech_words_per_second") or 2.5)
    words = len(re.findall(r"\S+", text or ""))
    return max(1.0, words / rate)


def clip_duration(shot: dict[str, Any], mode: str, tts_seconds: float | None = None) -> int:
    rules = motion_rules()
    lo, hi = int(rules.get("min_duration_s") or 4), int(rules.get("max_duration_s") or 30)
    if mode in ("overlay", "lipsync") and tts_seconds and math.isfinite(tts_seconds):
        raw = float(rules.get("overlay_offset_s") or 0.4) + float(tts_seconds) + float(rules.get("overlay_tail_s") or 0.6)
    elif shot.get("dialogue"):
        raw = estimate_speech_seconds(shot["dialogue"]) + float(rules.get("speech_padding_s") or 1.0)
    else:
        try:
            raw_dur = float(shot.get("duration_s") or 0.0)
        except (TypeError, ValueError):
            raw_dur = 0.0
        raw = raw_dur if raw_dur and math.isfinite(raw_dur) else float(rules.get("action_default_s") or 4)
    if not math.isfinite(raw):
        raw = float(lo)
    return int(min(hi, max(lo, math.ceil(raw))))


def _norm_marker(text: str) -> str:
    return re.sub(r"[^A-Z/]", "", (text or "").upper())


def is_off_screen_line(shot: dict[str, Any]) -> bool:
    markers = {_norm_marker(m) for m in motion_rules().get("overlay_extensions") or []}
    ext = _norm_marker(shot.get("speaker_extension") or "")
    if ext and ext in markers:
        return True
    paren = _norm_marker(str(shot.get("parenthetical") or ""))
    return bool(paren) and paren in markers


def is_wide(shot: dict[str, Any]) -> bool:
    sizes = {str(s).upper() for s in motion_rules().get("wide_shot_sizes") or []}
    return str(shot.get("shot_size") or "").upper() in sizes


def sts_supports(language: str) -> bool:
    return (language or "en").lower() in {str(x).lower() for x in motion_rules().get("sts_languages") or []}


def seedance_speaks(language: str) -> bool:
    return (language or "en").lower() in {str(x).lower() for x in motion_rules().get("seedance_speech_languages") or []}


def swap_supported(language: str) -> bool:
    """Swap needs the video model to speak the line and the voice changer to convert it."""
    return sts_supports(language) and seedance_speaks(language)


def language_name(language: str) -> str:
    lang = (language or "en").lower()
    return LANGUAGE_NAMES.get(lang, lang)


def language_options() -> list[dict[str, Any]]:
    """Dialogue languages for the UI with what each supports (overlay works for all)."""
    return sorted(
        ({"code": code, "name": name, "swap": swap_supported(code), "lipsync": seedance_speaks(code)}
         for code, name in LANGUAGE_NAMES.items()),
        key=lambda row: row["name"],
    )


def select_audio_mode(
    bundle: dict[str, Any],
    shot: dict[str, Any],
    settings: dict[str, Any] | None = None,
    override: str | None = None,
) -> tuple[str, str]:
    """(mode, reason) for one beat. Overrides apply only when the beat can honour them."""
    from storyboard.codex_prompt_compiler import resolve_active_character_ids
    from storyboard.voice_registry import usable_voice_id, voice_for_speaker

    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    if not (shot.get("dialogue") or "").strip():
        return "ambient", "no dialogue"
    cid, voice = voice_for_speaker(bundle, shot.get("speaker") or "")
    has_voice = bool(usable_voice_id(voice))
    language = settings.get("dialogue_language") or "en"
    requested = override if override in AUDIO_MODES else None
    if not requested and settings.get("default_audio_mode") in DEFAULT_MODE_CHOICES:
        requested = settings["default_audio_mode"]
    speaks = seedance_speaks(language)
    if requested == "native" and speaks:
        return "native", "requested"
    if not has_voice:
        if not speaks:
            return "ambient", "speaker has no ready voice and the video model cannot speak this language"
        return "native", "speaker has no ready voice"
    if requested == "native":
        return "overlay", "the video model cannot speak this language"
    if requested == "lipsync":
        if not seedance_speaks(language):
            return "overlay", "the video model cannot speak this language"
        if is_off_screen_line(shot) or (cid and cid not in resolve_active_character_ids(bundle, shot)):
            return "overlay", "speaker is not on screen to lip-sync"
        return "lipsync", "requested (experimental)"
    if requested in ("swap", "overlay"):
        if requested == "swap":
            if not swap_supported(language):
                return "overlay", "voice swap does not support this language"
            if is_off_screen_line(shot) or (cid and cid not in resolve_active_character_ids(bundle, shot)):
                return "overlay", "speaker is not on screen to lip-sync"
        return requested, "requested"
    if is_off_screen_line(shot):
        return "overlay", "off-screen or voice-over line"
    if cid and cid not in resolve_active_character_ids(bundle, shot):
        return "overlay", "speaker is not in frame"
    if is_wide(shot):
        return "overlay", "wide shot; lips are not readable"
    if not swap_supported(language):
        return "overlay", "voice swap does not support this language"
    return "swap", "speaker on screen"


def _character(bundle: dict[str, Any], cid: str | None) -> dict[str, Any]:
    for c in (bundle.get("bible") or {}).get("characters") or []:
        if c.get("id") == cid:
            return c
    return {}


def speaker_description(bundle: dict[str, Any], shot: dict[str, Any]) -> str:
    """Who speaks, described by what is visible (costume, look) rather than by name."""
    from storyboard.voice_registry import voice_for_speaker

    cid, _voice = voice_for_speaker(bundle, shot.get("speaker") or "")
    char = _character(bundle, cid)
    seq_costume = {}
    for seq in (bundle.get("sequences") or {}).get("sequences") or []:
        if seq.get("id") == shot.get("sequence_id"):
            seq_costume = seq.get("costume_by_character") or {}
            break
    look = str(seq_costume.get(cid) or char.get("costume_lock") or char.get("visual_desc") or "").strip()
    look = re.split(r"[.;\n]", look)[0].strip()[:120]
    return f"The person in {look}" if look else "The person speaking"


def _scene(bundle: dict[str, Any], shot: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    seq = next((s for s in (bundle.get("sequences") or {}).get("sequences") or [] if s.get("id") == shot.get("sequence_id")), {})
    loc = next((l for l in (bundle.get("bible") or {}).get("locations") or [] if l.get("id") == shot.get("location_id")), {})
    return seq, loc


def _ambience(seq: dict[str, Any], loc: dict[str, Any]) -> str:
    from storyboard.prepro_compute import scene_space_tags

    rules = motion_rules()
    by_tag = rules.get("ambience_by_tag") or {}
    tags = scene_space_tags(loc, seq)
    specific = [by_tag[t] for t in tags if t in by_tag and t not in ("interior", "exterior")]
    general = [by_tag[t] for t in tags if t in ("interior", "exterior") and t in by_tag]
    parts = (specific[:1] or general[:1])
    tod = str(seq.get("tod") or "").upper()
    if (rules.get("ambience_by_tod") or {}).get(tod):
        parts.append(rules["ambience_by_tod"][tod])
    return ", ".join(parts)


def _camera(shot: dict[str, Any]) -> str:
    rules = motion_rules()
    moves = {k.lower(): v for k, v in (rules.get("camera_moves") or {}).items()}
    move = moves.get(str(shot.get("movement") or "").lower(), rules.get("default_camera_move") or "")
    angle = (rules.get("angle_phrases") or {}).get(str(shot.get("angle") or "").lower())
    size = str(shot.get("shot_size") or "").upper()
    framing = f"Keep the {size} framing of the first frame" if size else "Keep the framing of the first frame"
    return "; ".join(p for p in (f"{framing}, {angle}" if angle else framing, move) if p)


def _visual_action(shot: dict[str, Any]) -> str:
    action = str(shot.get("action") or "").strip()
    if action.startswith("(") and action.endswith(")"):
        action = ""
    plan = shot.get("beat_plan") or {}
    return action or str(plan.get("visual") or plan.get("action") or "").strip()


def compile_video_prompt(
    bundle: dict[str, Any],
    shot: dict[str, Any],
    mode: str,
    duration_s: int,
    *,
    settings: dict[str, Any] | None = None,
    notes: str = "",
    reference_faces: int = 0,
) -> dict[str, Any]:
    """``reference_faces`` counts portrait assets sent after the still in lipsync mode."""
    rules = motion_rules()
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    seq, loc = _scene(bundle, shot)
    clauses: list[str] = []
    if mode == "lipsync":
        clauses.append(rules.get("lipsync_reference_clause") or "")
        if reference_faces:
            refs = ", ".join(f"@Image{i}" for i in range(2, 2 + reference_faces))
            clauses.append((rules.get("lipsync_faces_clause") or "{refs} show the faces of the people in the scene.").format(refs=refs))
    action = _visual_action(shot)
    if action:
        clauses.append(action.rstrip(".") + ".")
    clauses.append(_camera(shot) + ".")
    dialogue = (shot.get("dialogue") or "").strip()
    if dialogue and mode in ("swap", "native", "lipsync"):
        paren = str(shot.get("parenthetical") or "").strip().strip("()")
        delivery = f"{paren}, " if paren and not is_off_screen_line(shot) else ""
        line = re.sub(r"\s+", " ", dialogue).replace("{", "(").replace("}", ")")
        clauses.append(rules.get("dialogue_template", "{who} speaks in {language}, {delivery}{{{line}}}").format(
            who=speaker_description(bundle, shot), language=language_name(settings.get("dialogue_language") or "en"),
            delivery=delivery, line=line) + ".")
        if mode == "lipsync":
            clauses.append(rules.get("lipsync_audio_clause") or "")
    elif dialogue and mode == "overlay" and not is_off_screen_line(shot):
        clauses.append(rules.get("silent_speaker_clause") or "")
    else:
        clauses.append(rules.get("no_speech_clause") or "")
    ambience = _ambience(seq, loc)
    if ambience:
        clauses.append(f"Ambient sound: {ambience}.")
    clauses.append(rules.get("identity_clause") or "")
    clauses.append(rules.get("no_text_clause") or "")
    if notes.strip():
        clauses.append(f"Director note: {notes.strip()[:500]}")
    prompt = " ".join(c for c in clauses if c)
    return {"prompt": prompt, "duration_s": duration_s, "mode": mode, "generate_audio": True}
