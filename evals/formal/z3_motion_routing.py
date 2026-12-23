"""Z3 symbolic model checks for motion audio routing, clip duration, subtitle windows, and clean plates.

Covers (READ-ONLY target modules):
  - storyboard/video_prompt_compiler.py:
      select_audio_mode, clip_duration, is_off_screen_line, swap_supported
  - storyboard/motion_edit.py:
      clean_edit, effective_edit, subtitle_window, timeline
  - storyboard/clean_plate.py:
      band_fraction, crop_above_band, make_clean_plate
"""
from __future__ import annotations

from typing import Any

from z3 import (
    And,
    Bool,
    If,
    Implies,
    Int,
    Not,
    Or,
    Real,
    Solver,
    ToReal,
    sat,
)

# Symbolic audio modes matching storyboard/video_prompt_compiler.py:AUDIO_MODES
MODE_NONE = -1
MODE_AMBIENT = 0
MODE_SWAP = 1
MODE_OVERLAY = 2
MODE_NATIVE = 3
MODE_LIPSYNC = 4

# Symbolic default_audio_mode settings (DEFAULT_MODE_CHOICES + "auto" + invalid "lipsync")
DEF_AUTO = 0
DEF_SWAP = 1
DEF_OVERLAY = 2
DEF_NATIVE = 3
DEF_LIPSYNC = 4  # rejected by DEFAULT_MODE_CHOICES in select_audio_mode:125

# Symbolic verifier JSON field states for clean_plate.make_clean_plate:124
CHK_MISSING = 0
CHK_FALSE = 1
CHK_TRUE = 2
CHK_OTHER = 3  # e.g., None, 0, "false"

# Playbook constants from storyboard/playbooks/video_motion.json
MIN_DURATION_S = 4
MAX_DURATION_S = 30
OVERLAY_OFFSET_S = 0.4
OVERLAY_TAIL_S = 0.6
SPEECH_PADDING_S = 1.0
ACTION_DEFAULT_S = 4.0

MODE_NAMES = {
    MODE_NONE: "none",
    MODE_AMBIENT: "ambient",
    MODE_SWAP: "swap",
    MODE_OVERLAY: "overlay",
    MODE_NATIVE: "native",
    MODE_LIPSYNC: "lipsync",
}
DEF_NAMES = {
    DEF_AUTO: "auto",
    DEF_SWAP: "swap",
    DEF_OVERLAY: "overlay",
    DEF_NATIVE: "native",
    DEF_LIPSYNC: "lipsync",
}
CHK_NAMES = {
    CHK_MISSING: "missing",
    CHK_FALSE: "False",
    CHK_TRUE: "True",
    CHK_OTHER: "other/malformed",
}


def _extract_model_dict(model: Any, variables: list[Any], *, enum_maps: dict[str, dict[int, str]] | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    for v in variables:
        name = str(v)
        val = str(model.eval(v, model_completion=True))
        if enum_maps and name in enum_maps:
            try:
                val = enum_maps[name].get(int(val), val)
            except ValueError:
                pass
        out[name] = val
    return out


def _build_select_audio_mode_model(
    s: Solver,
    *,
    allow_offscreen_swap: bool = False,
    mutate_drop_swap_lang_gate: bool = False,
) -> dict[str, Any]:
    """Exact symbolic encoding of storyboard/video_prompt_compiler.py:select_audio_mode (lines 118-154)."""
    has_dialogue = Bool("has_dialogue")
    has_voice = Bool("has_voice")
    sts_ok = Bool("sts_ok")
    speaks_ok = Bool("speaks_ok")
    is_off_screen = Bool("is_off_screen")
    speaker_known = Bool("speaker_known")
    speaker_in_frame = Bool("speaker_in_frame")
    is_wide_shot = Bool("is_wide_shot")
    override_mode = Int("override_mode")
    default_mode = Int("default_mode")

    s.add(override_mode >= MODE_NONE, override_mode <= MODE_LIPSYNC)
    s.add(default_mode >= DEF_AUTO, default_mode <= DEF_LIPSYNC)

    # lines 124-126: requested resolution
    override_valid = And(override_mode >= MODE_AMBIENT, override_mode <= MODE_LIPSYNC)
    default_valid = Or(default_mode == DEF_SWAP, default_mode == DEF_OVERLAY, default_mode == DEF_NATIVE)
    requested = If(
        override_valid,
        override_mode,
        If(
            default_valid,
            If(default_mode == DEF_SWAP, MODE_SWAP, If(default_mode == DEF_OVERLAY, MODE_OVERLAY, MODE_NATIVE)),
            MODE_NONE,
        ),
    )

    swap_ok = And(sts_ok, speaks_ok)
    not_on_screen = Or(is_off_screen, And(speaker_known, Not(speaker_in_frame)))

    # line 142-145: requested in ("swap", "overlay")
    req_swap_branch = (
        MODE_SWAP
        if mutate_drop_swap_lang_gate
        else If(And(swap_ok, Or(allow_offscreen_swap, Not(not_on_screen))), MODE_SWAP, MODE_OVERLAY)
    )

    # Exact branch order of select_audio_mode lines 119-154
    selected = If(
        Not(has_dialogue),
        MODE_AMBIENT,
        If(
            And(requested == MODE_NATIVE, speaks_ok),
            MODE_NATIVE,
            If(
                Not(has_voice),
                If(Not(speaks_ok), MODE_AMBIENT, MODE_NATIVE),
                If(
                    requested == MODE_NATIVE,
                    MODE_OVERLAY,
                    If(
                        requested == MODE_LIPSYNC,
                        If(Not(speaks_ok), MODE_OVERLAY, If(not_on_screen, MODE_OVERLAY, MODE_LIPSYNC)),
                        If(
                            requested == MODE_SWAP,
                            req_swap_branch,
                            If(
                                requested == MODE_OVERLAY,
                                MODE_OVERLAY,
                                If(
                                    is_off_screen,
                                    MODE_OVERLAY,
                                    If(
                                        And(speaker_known, Not(speaker_in_frame)),
                                        MODE_OVERLAY,
                                        If(
                                            is_wide_shot,
                                            MODE_OVERLAY,
                                            If(Not(swap_ok), MODE_OVERLAY, MODE_SWAP),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    mode = Int("selected_mode")
    s.add(mode == selected)

    return {
        "has_dialogue": has_dialogue,
        "has_voice": has_voice,
        "sts_ok": sts_ok,
        "speaks_ok": speaks_ok,
        "swap_ok": swap_ok,
        "is_off_screen": is_off_screen,
        "speaker_known": speaker_known,
        "speaker_in_frame": speaker_in_frame,
        "not_on_screen": not_on_screen,
        "is_wide_shot": is_wide_shot,
        "override_mode": override_mode,
        "default_mode": default_mode,
        "mode": mode,
    }


def _audio_enum_maps() -> dict[str, dict[int, str]]:
    return {
        "override_mode": MODE_NAMES,
        "default_mode": DEF_NAMES,
        "selected_mode": MODE_NAMES,
    }


def _check_v1_audio_mode_language_and_ambient_gates(
    *,
    mutate_drop_swap_lang_gate: bool = False,
) -> dict[str, Any]:
    """V1: select_audio_mode guarantees ambient on empty dialogue, mode in AUDIO_MODES,
    swap requires swap_supported(lang), and lipsync requires explicit opt-in, voice,
    seedance_speaks(lang), and speaker on screen."""
    s = Solver()
    v = _build_select_audio_mode_model(s, mutate_drop_swap_lang_gate=mutate_drop_swap_lang_gate)

    viol_no_dialogue = And(Not(v["has_dialogue"]), v["mode"] != MODE_AMBIENT)
    viol_domain = Or(v["mode"] < MODE_AMBIENT, v["mode"] > MODE_LIPSYNC)
    viol_swap_lang = And(v["mode"] == MODE_SWAP, Not(v["swap_ok"]))
    viol_lipsync = And(
        v["mode"] == MODE_LIPSYNC,
        Or(
            Not(v["speaks_ok"]),
            Not(v["has_voice"]),
            v["not_on_screen"],
            v["override_mode"] != MODE_LIPSYNC,
        ),
    )

    s.add(Or(viol_no_dialogue, viol_domain, viol_swap_lang, viol_lipsync))
    witness_vars = [
        v["has_dialogue"], v["has_voice"], v["sts_ok"], v["speaks_ok"],
        v["is_off_screen"], v["speaker_known"], v["speaker_in_frame"],
        v["is_wide_shot"], v["override_mode"], v["default_mode"], v["mode"],
    ]
    res = s.check()
    if res == sat:
        return {
            "id": "V1",
            "title": "audio_mode_language_and_ambient_gates",
            "tool": "z3",
            "target": "storyboard/video_prompt_compiler.py:select_audio_mode",
            "harm": "Empty dialogue could receive speech routing, or swap/lipsync could run in an unsupported language or off-screen lipsync state.",
            "scope": "Exhaustive over all boolean beat/voice/language predicates, all override modes, and all default_audio_mode choices",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(s.model(), witness_vars, enum_maps=_audio_enum_maps()),
        }
    return {
        "id": "V1",
        "title": "audio_mode_language_and_ambient_gates",
        "tool": "z3",
        "target": "storyboard/video_prompt_compiler.py:select_audio_mode",
        "harm": "Empty dialogue could receive speech routing, or swap/lipsync could run in an unsupported language or off-screen lipsync state.",
        "scope": "Exhaustive over all boolean beat/voice/language predicates, all override modes, and all default_audio_mode choices",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_v2_audio_mode_swap_onscreen_guard(*, regress: bool = False) -> dict[str, Any]:
    """Explicit and default swap require an on-screen speaker."""
    s = Solver()
    v = _build_select_audio_mode_model(s, allow_offscreen_swap=regress)

    s.add(And(v["mode"] == MODE_SWAP, v["not_on_screen"]))
    witness_vars = [
        v["has_dialogue"], v["has_voice"], v["sts_ok"], v["speaks_ok"],
        v["is_off_screen"], v["speaker_known"], v["speaker_in_frame"],
        v["is_wide_shot"], v["override_mode"], v["default_mode"], v["mode"],
    ]
    res = s.check()
    if res == sat:
        cx = _extract_model_dict(s.model(), witness_vars, enum_maps=_audio_enum_maps())
        cx["steps"] = (
            "1. Beat has dialogue, speaker has a usable voice, and language supports swap (e.g., en). "
            f"2. Speaker is off-screen={cx['is_off_screen']} or in-frame={cx['speaker_in_frame']} (known={cx['speaker_known']}). "
            f"3. Caller passes override={cx['override_mode']} or default_audio_mode={cx['default_mode']}. "
            "4. select_audio_mode (lines 142-145) only checks swap_supported(language) and returns 'swap', "
            "bypassing the off-screen and in-frame checks at lines 146-149."
        )
        return {
            "id": "V2",
            "title": "audio_mode_swap_onscreen_guard",
            "tool": "z3",
            "target": "storyboard/video_prompt_compiler.py:select_audio_mode:142-145",
            "harm": "override='swap' or scene-wide default_audio_mode='swap' tells the video model to lip-sync an off-screen or out-of-frame speaker, risking mouth animation on the wrong person.",
            "scope": "Exhaustive over all boolean beat/voice/language predicates, all override modes, and all default_audio_mode choices",
            "passed": False,
            "finding": True,
            "counterexample": cx,
        }
    return {
        "id": "V2",
        "title": "audio_mode_swap_onscreen_guard",
        "tool": "z3",
        "target": "storyboard/video_prompt_compiler.py:select_audio_mode:142-145",
        "harm": "override='swap' or scene-wide default_audio_mode='swap' tells the video model to lip-sync an off-screen or out-of-frame speaker, risking mouth animation on the wrong person.",
        "scope": "Exhaustive over all boolean beat/voice/language predicates, all override modes, and all default_audio_mode choices",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_v3_clip_duration_and_timeline_clip_bounds(
    *,
    mutate_drop_upper_clamp: bool = False,
    mutate_drop_trim_out_clamp: bool = False,
) -> dict[str, Any]:
    """V3: For finite inputs, clip_duration yields an integer in [4, 30]; and in
    motion_edit.timeline (clip branch) with non-negative duration_s and clean_edit trims,
    played clip length_s >= 0 and cursor start_s is monotonically non-decreasing."""
    s = Solver()
    # --- Part A: clip_duration (video_prompt_compiler.py:51-60) ---
    is_overlay_or_lipsync = Bool("is_overlay_or_lipsync")
    has_tts = Bool("has_tts")
    has_dialogue = Bool("has_dialogue")
    tts_s = Real("tts_s")
    speech_words = Int("speech_words")
    shot_dur_s = Real("shot_dur_s")

    s.add(tts_s >= -1000, tts_s <= 1000)
    s.add(speech_words >= 0, speech_words <= 2000)
    s.add(shot_dur_s >= -1000, shot_dur_s <= 1000)

    # estimate_speech_seconds = max(1.0, words / 2.5)
    est_words = ToReal(speech_words) / Real(1)
    est_words = est_words / 2.5
    est_speech = If(est_words >= 1.0, est_words, 1.0)
    action_raw = If(shot_dur_s == 0, ACTION_DEFAULT_S, shot_dur_s)

    raw = If(
        And(is_overlay_or_lipsync, has_tts, tts_s != 0),
        OVERLAY_OFFSET_S + tts_s + OVERLAY_TAIL_S,
        If(has_dialogue, est_speech + SPEECH_PADDING_S, action_raw),
    )

    ceil_raw = Int("ceil_raw")
    s.add(ToReal(ceil_raw) >= raw, ToReal(ceil_raw) < raw + 1)

    dur_out = Int("dur_out")
    if mutate_drop_upper_clamp:
        s.add(dur_out == If(ceil_raw < MIN_DURATION_S, MIN_DURATION_S, ceil_raw))
    else:
        s.add(dur_out == If(
            ceil_raw < MIN_DURATION_S,
            MIN_DURATION_S,
            If(ceil_raw > MAX_DURATION_S, MAX_DURATION_S, ceil_raw),
        ))

    # --- Part B: timeline clip branch (motion_edit.py:220-221, 231, 241-243) ---
    clip_dur = Real("clip_dur")
    edit_trim_in = Real("edit_trim_in")
    edit_trim_out = Real("edit_trim_out")
    cursor = Real("cursor")
    s.add(clip_dur >= 0, clip_dur <= 60)
    s.add(edit_trim_in >= 0, edit_trim_in <= 30)
    s.add(edit_trim_out >= 0, edit_trim_out <= 30)
    s.add(cursor >= 0, cursor <= 600)

    max_in = If(clip_dur - 0.5 > 0, clip_dur - 0.5, 0)
    eff_trim_in = Real("eff_trim_in")
    s.add(eff_trim_in == If(edit_trim_in <= max_in, edit_trim_in, max_in))
    max_out = If(clip_dur - eff_trim_in - 0.5 > 0, clip_dur - eff_trim_in - 0.5, 0)
    eff_trim_out = Real("eff_trim_out")
    if mutate_drop_trim_out_clamp:
        s.add(eff_trim_out == edit_trim_out)
    else:
        s.add(eff_trim_out == If(edit_trim_out <= max_out, edit_trim_out, max_out))

    clip_length = Real("clip_length")
    s.add(clip_length == clip_dur - eff_trim_in - eff_trim_out)
    next_cursor = cursor + clip_length

    viol_dur_bounds = Or(dur_out < MIN_DURATION_S, dur_out > MAX_DURATION_S)
    viol_clip_len = clip_length < 0
    viol_monotonic = next_cursor < cursor

    s.add(Or(viol_dur_bounds, viol_clip_len, viol_monotonic))
    witness_vars = [
        is_overlay_or_lipsync, has_tts, has_dialogue, tts_s, speech_words, shot_dur_s,
        ceil_raw, dur_out, clip_dur, edit_trim_in, edit_trim_out, eff_trim_in, eff_trim_out,
        clip_length,
    ]
    res = s.check()
    if res == sat:
        return {
            "id": "V3",
            "title": "clip_duration_and_timeline_clip_bounds",
            "tool": "z3",
            "target": "storyboard/video_prompt_compiler.py:clip_duration + storyboard/motion_edit.py:timeline",
            "harm": "Clips could request out-of-range durations from the video provider or produce negative lengths / backwards timeline start_s.",
            "scope": "Finite real inputs (tts_s/shot_dur_s in [-1000,1000], words in [0,2000], clip_dur in [0,60], clean_edit trims in [0,30]); excludes NaN/inf (checked in Hypothesis)",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(s.model(), witness_vars),
        }
    return {
        "id": "V3",
        "title": "clip_duration_and_timeline_clip_bounds",
        "tool": "z3",
        "target": "storyboard/video_prompt_compiler.py:clip_duration + storyboard/motion_edit.py:timeline",
        "harm": "Clips could request out-of-range durations from the video provider or produce negative lengths / backwards timeline start_s.",
        "scope": "Finite real inputs (tts_s/shot_dur_s in [-1000,1000], words in [0,2000], clip_dur in [0,60], clean_edit trims in [0,30]); excludes NaN/inf (checked in Hypothesis)",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_v4_subtitle_window_bounds_and_trim_agreement(*, regress: bool = False) -> dict[str, Any]:
    """Displayed subtitles stay within both duration and effective timeline trims."""
    s = Solver()
    duration_s = Real("duration_s")
    trim_in_s = Real("trim_in_s")
    trim_out_s = Real("trim_out_s")
    sub_start_in = Real("sub_start_in")
    sub_end_in = Real("sub_end_in")

    # Ranges from motion_edit.py:RANGES
    s.add(duration_s > 0, duration_s <= 30)
    s.add(trim_in_s >= 0, trim_in_s <= 30)
    s.add(trim_out_s >= 0, trim_out_s <= 30)
    s.add(sub_start_in >= 0, sub_start_in <= 30)
    s.add(sub_end_in >= 0, sub_end_in <= 30)

    # Exact encoding of subtitle_window lines 182-190 (custom mode)
    start_floor = If(trim_in_s <= duration_s - 0.5, trim_in_s, If(duration_s > 0.5, duration_s - 0.5, 0))
    end_cap = Real("end_cap")
    start = Real("start")
    end = Real("end")
    available = duration_s - start_floor - 0.5
    trim_out = If(available <= 0, 0, If(trim_out_s <= available, trim_out_s, available))
    legacy_end = If(duration_s - trim_out_s >= 0.5, duration_s - trim_out_s, 0.5)
    s.add(end_cap == (legacy_end if regress else duration_s - trim_out))
    s.add(start == If(sub_start_in >= start_floor, sub_start_in, start_floor))
    s.add(end == If(sub_end_in <= end_cap, sub_end_in, end_cap))
    shown = end - start >= 0.3

    # Exact encoding of timeline lines 220-221
    max_in = If(duration_s - 0.5 > 0, duration_s - 0.5, 0)
    tl_trim_in = Real("tl_trim_in")
    s.add(tl_trim_in == If(trim_in_s <= max_in, trim_in_s, max_in))
    max_out = If(duration_s - tl_trim_in - 0.5 > 0, duration_s - tl_trim_in - 0.5, 0)
    tl_trim_out = Real("tl_trim_out")
    s.add(tl_trim_out == If(trim_out_s <= max_out, trim_out_s, max_out))

    viol_exceeds_dur = And(shown, end > duration_s)
    viol_exceeds_trimmed_end = And(shown, end > duration_s - trim_out)
    viol_exceeds_tl_end = And(shown, end > duration_s - tl_trim_out)
    viol_before_trim_in = And(shown, start < tl_trim_in)

    s.add(Or(viol_exceeds_dur, viol_exceeds_trimmed_end, viol_exceeds_tl_end, viol_before_trim_in))
    witness_vars = [
        duration_s, trim_in_s, trim_out_s, sub_start_in, sub_end_in,
        end_cap, start, end, tl_trim_in, tl_trim_out,
    ]
    res = s.check()
    if res == sat:
        cx = _extract_model_dict(s.model(), witness_vars)
        cx["steps"] = (
            f"1. Clip has duration_s={cx['duration_s']} with trim_in_s={cx['trim_in_s']}, trim_out_s={cx['trim_out_s']}. "
            f"2. subtitle_window (line 182) computes end_cap = max(0.5, duration_s - trim_out_s) = {cx['end_cap']}. "
            f"3. With custom subtitles [{cx['sub_start_in']}, {cx['sub_end_in']}], clamped window is "
            f"[{cx['start']}, {cx['end']}], which exceeds duration_s - trim_out_s (and/or duration_s itself when duration_s < 0.5)."
        )
        return {
            "id": "V4",
            "title": "subtitle_window_bounds_and_trim_agreement",
            "tool": "z3",
            "target": "storyboard/motion_edit.py:subtitle_window:182, timeline:220-221",
            "harm": "Subtitles can be scheduled past the trimmed out-point or past the end of short clips (<0.5s), and diverge from timeline's clamped trims.",
            "scope": "Real arithmetic over duration_s in (0, 30] and clean_edit ranges in [0, 30] (custom subtitles mode)",
            "passed": False,
            "finding": True,
            "counterexample": cx,
        }
    return {
        "id": "V4",
        "title": "subtitle_window_bounds_and_trim_agreement",
        "tool": "z3",
        "target": "storyboard/motion_edit.py:subtitle_window:182, timeline:220-221",
        "harm": "Subtitles can be scheduled past the trimmed out-point or past the end of short clips (<0.5s), and diverge from timeline's clamped trims.",
        "scope": "Real arithmetic over duration_s in (0, 30] and clean_edit ranges in [0, 30] (custom subtitles mode)",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_v5_clean_plate_geometry_and_verification_gate(
    *,
    regress: bool = False,
    mutate_drop_text_check: bool = False,
) -> dict[str, Any]:
    """Accept a masked edit only with explicit text absence and face integrity."""
    s = Solver()
    # --- Part A: band_fraction clamp (clean_plate.py:29-30) ---
    raw_frac = Real("raw_frac")
    s.add(raw_frac >= -10, raw_frac <= 10)
    eff_in = If(raw_frac == 0, 0.27, raw_frac)
    frac_clamped = Real("frac_clamped")
    s.add(frac_clamped == If(eff_in < 0.1, 0.1, If(eff_in > 0.45, 0.45, eff_in)))

    # --- Part B: make_clean_plate verification gate (clean_plate.py:124) ---
    offline = Bool("offline")
    has_key = Bool("has_key")
    api_err = Bool("api_err")
    text_present = Int("text_present")
    faces_intact = Int("faces_intact")
    s.add(text_present >= CHK_MISSING, text_present <= CHK_OTHER)
    s.add(faces_intact >= CHK_MISSING, faces_intact <= CHK_OTHER)

    text_ok = (text_present == CHK_FALSE) if not mutate_drop_text_check else Bool("text_ignored")
    if mutate_drop_text_check:
        s.add(text_ok == True)  # noqa: E712

    # Missing verification fields fail closed.
    faces_ok_code = (faces_intact != CHK_FALSE) if regress else (faces_intact == CHK_TRUE)
    accepted_masked_edit = Bool("accepted_masked_edit")
    s.add(accepted_masked_edit == And(Not(offline), has_key, Not(api_err), text_ok, faces_ok_code))

    # Required invariant:
    # 1. band_fraction strictly in [0.1, 0.45]
    # 2. masked_edit only accepted when text_present is False AND faces_intact is True
    viol_frac = Or(frac_clamped < 0.1, frac_clamped > 0.45)
    viol_gate = And(
        accepted_masked_edit,
        Or(text_present != CHK_FALSE, faces_intact != CHK_TRUE),
    )

    s.add(Or(viol_frac, viol_gate))
    witness_vars = [raw_frac, frac_clamped, offline, has_key, api_err, text_present, faces_intact, accepted_masked_edit]
    enum_maps = {"text_present": CHK_NAMES, "faces_intact": CHK_NAMES}
    res = s.check()
    if res == sat:
        cx = _extract_model_dict(s.model(), witness_vars, enum_maps=enum_maps)
        cx["steps"] = (
            "1. Online mode with OPENAI_API_KEY set; _edit_with_openai succeeds. "
            f"2. _check_with_openai returns text_present={cx['text_present']}, faces_intact={cx['faces_intact']}. "
            "3. clean_plate.py:124 evaluates `check.get('faces_intact', True) is not False`, "
            "which is True for missing, None, or malformed values (e.g., 'false'), "
            "so the edited plate is accepted as method='masked_edit' without a verified face check."
        )
        return {
            "id": "V5",
            "title": "clean_plate_band_and_verification_gate",
            "tool": "z3",
            "target": "storyboard/clean_plate.py:band_fraction:29-30, make_clean_plate:124",
            "harm": "An edited clean plate with distorted or missing face verification could be silently accepted instead of falling back to the safe crop.",
            "scope": "raw_frac in [-10, 10] and exhaustive 4-state verifier JSON fields (missing, False, True, other/malformed)",
            "passed": False,
            "finding": True,
            "counterexample": cx,
        }
    return {
        "id": "V5",
        "title": "clean_plate_band_and_verification_gate",
        "tool": "z3",
        "target": "storyboard/clean_plate.py:band_fraction:29-30, make_clean_plate:124",
        "harm": "An edited clean plate with distorted or missing face verification could be silently accepted instead of falling back to the safe crop.",
        "scope": "raw_frac in [-10, 10] and exhaustive 4-state verifier JSON fields (missing, False, True, other/malformed)",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def run_all() -> list[dict[str, Any]]:
    return [
        _check_v1_audio_mode_language_and_ambient_gates(),
        _check_v2_audio_mode_swap_onscreen_guard(),
        _check_v3_clip_duration_and_timeline_clip_bounds(),
        _check_v4_subtitle_window_bounds_and_trim_agreement(),
        _check_v5_clean_plate_geometry_and_verification_gate(),
    ]


def run_mutation_self_checks() -> list[dict[str, Any]]:
    """Prove every passing Z3 check fails when its guarded invariant is broken."""
    cases = [
        ("V2_regression", "swap_offscreen", _check_v2_audio_mode_swap_onscreen_guard(regress=True)),
        ("V4_regression", "unclamped_end_floor", _check_v4_subtitle_window_bounds_and_trim_agreement(regress=True)),
        ("V5_regression", "accept_missing_face_check", _check_v5_clean_plate_geometry_and_verification_gate(regress=True)),
        ("V1_mut", "drop_swap_lang_gate_on_requested_swap", _check_v1_audio_mode_language_and_ambient_gates(mutate_drop_swap_lang_gate=True)),
        ("V3_mut_dur", "drop_clip_duration_upper_clamp", _check_v3_clip_duration_and_timeline_clip_bounds(mutate_drop_upper_clamp=True)),
        ("V3_mut_trim", "drop_timeline_trim_out_clamp", _check_v3_clip_duration_and_timeline_clip_bounds(mutate_drop_trim_out_clamp=True)),
    ]
    out = []
    for mid, label, result in cases:
        caught = not result["passed"]
        out.append(
            {
                "id": mid,
                "mutation": label,
                "caught": caught,
                "counterexample": result["counterexample"],
            }
        )
    return out


if __name__ == "__main__":
    for row in run_all():
        status = "PASS" if row["passed"] else "FINDING"
        detail = row["counterexample"].get("steps", row["counterexample"]) if row["counterexample"] else "unsat (holds)"
        print(f"[{status}] {row['id']} {row['title']}: {detail}")
    print("\nMutation self-checks:")
    for mut in run_mutation_self_checks():
        status = "CAUGHT" if mut["caught"] else "MISSED"
        print(f"[{status}] {mut['id']} {mut['mutation']}")
