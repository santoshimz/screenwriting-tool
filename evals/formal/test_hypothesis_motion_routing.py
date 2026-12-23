"""Hypothesis property-based and edge-case tests against real motion routing modules.

Covers:
  - storyboard/video_prompt_compiler.py
  - storyboard/motion_edit.py
  - storyboard/clean_plate.py

Runs 100% offline with temp directories patching both storyboard.prepro_store.DRAFT_DIR
and writing.draft_store.DRAFT_DIR. Zero network calls, zero API spend, never touches drafts/.
"""
from __future__ import annotations

import io
import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from hypothesis import HealthCheck, given, settings, strategies as st
from PIL import Image

from storyboard import clean_plate, motion_edit, motion_store
from storyboard.cost_audit import AuditPersistenceError
from storyboard.prepro_store import assets_dir, write_bundle
from storyboard.video_prompt_compiler import (
    AUDIO_MODES,
    DEFAULT_MODE_CHOICES,
    LANGUAGE_NAMES,
    clip_duration,
    compile_video_prompt,
    estimate_speech_seconds,
    is_off_screen_line,
    is_wide,
    motion_rules,
    seedance_speaks,
    select_audio_mode,
    swap_supported,
)

PROJECT_ID = "formal-motion-eval"
STOCK_VOICE = {"source": "stock", "elevenlabs_voice_id": "voice_demo_123"}
ALL_LANGS = tuple(sorted(LANGUAGE_NAMES.keys()))
EXTENSIONS = ("", "O.S.", "V.O.", "O.C.", "V/O", "PHONE", "ON PHONE", "o.s.", "PRE-LAP")
PARENTHETICALS = ("", "(V.O.)", "(O.S.)", "(whispering)", "(quietly)")
SHOT_SIZES = ("CU", "MCU", "MS", "WS", "EWS", "LS", "ELS", "WIDE", "")
OVERRIDES = (None, *AUDIO_MODES, "auto", "invalid_mode")
DEFAULTS = ("auto", *DEFAULT_MODE_CHOICES, "lipsync")


def _make_bundle(*, has_voice: bool = True, speaker_in_frame: bool = True) -> dict[str, Any]:
    maya: dict[str, Any] = {
        "id": "maya",
        "name": "MAYA",
        "aliases": ["M."],
        "costume_lock": "a yellow rain slicker",
    }
    leo: dict[str, Any] = {
        "id": "leo",
        "name": "LEO",
        "aliases": [],
        "costume_lock": "a grey wool overcoat",
    }
    if has_voice:
        maya["voice"] = dict(STOCK_VOICE)
        leo["voice"] = dict(STOCK_VOICE)
    return {
        "bible": {
            "characters": [maya, leo],
            "locations": [{"id": "loc_diner", "name": "ALL-NIGHT DINER", "int_ext": "INT"}],
        },
        "sequences": {
            "sequences": [
                {
                    "id": "seq_01",
                    "scene_heading": "INT. ALL-NIGHT DINER - NIGHT",
                    "tod": "NIGHT",
                    "location_id": "loc_diner",
                    "character_ids": ["maya", "leo"],
                }
            ]
        },
        "shot_plan": {
            "shots": [
                {
                    "id": "beat_001",
                    "beat_order": 1,
                    "sequence_id": "seq_01",
                    "location_id": "loc_diner",
                    "character_ids": ["maya"] if speaker_in_frame else ["leo"],
                    "speaker": "MAYA",
                    "dialogue": "You came back.",
                    "shot_size": "CU",
                }
            ]
        },
    }


def _two_tone_png(w: int, h: int, band_frac: float) -> bytes:
    """Top region pure blue (0, 0, 255), bottom band pure red (255, 0, 0)."""
    img = Image.new("RGB", (w, h), (0, 0, 255))
    cut = int(h * (1 - band_frac))
    for y in range(cut, h):
        for x in range(w):
            img.putpixel((x, y), (255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class VideoPromptCompilerPropertyTests(unittest.TestCase):
    @settings(max_examples=120, suppress_health_check=[HealthCheck.too_slow])
    @given(
        dialogue=st.sampled_from(["", "   ", "\n\t", "You came back.", "Hello there!"]),
        has_voice=st.booleans(),
        speaker_known=st.booleans(),
        speaker_in_frame=st.booleans(),
        ext=st.sampled_from(EXTENSIONS),
        paren=st.sampled_from(PARENTHETICALS),
        shot_size=st.sampled_from(SHOT_SIZES),
        lang=st.sampled_from(ALL_LANGS),
        default_mode=st.sampled_from(DEFAULTS),
        override=st.sampled_from(OVERRIDES),
    )
    def test_select_audio_mode_core_invariants(
        self,
        dialogue: str,
        has_voice: bool,
        speaker_known: bool,
        speaker_in_frame: bool,
        ext: str,
        paren: str,
        shot_size: str,
        lang: str,
        default_mode: str,
        override: str | None,
    ) -> None:
        bundle = _make_bundle(has_voice=has_voice, speaker_in_frame=speaker_in_frame)
        shot = {
            "id": "beat_001",
            "sequence_id": "seq_01",
            "location_id": "loc_diner",
            "speaker": "MAYA" if speaker_known else "STRANGER",
            "speaker_extension": ext,
            "parenthetical": paren,
            "dialogue": dialogue,
            "shot_size": shot_size,
            "character_ids": ["maya"] if speaker_in_frame else ["leo"],
        }
        bundle["shot_plan"]["shots"] = [shot]
        mode, reason = select_audio_mode(
            bundle,
            shot,
            settings={"dialogue_language": lang, "default_audio_mode": default_mode},
            override=override,
        )
        self.assertIn(mode, AUDIO_MODES)
        self.assertIsInstance(reason, str)
        self.assertTrue(reason)

        if not dialogue.strip():
            self.assertEqual(mode, "ambient")
            return

        from storyboard.codex_prompt_compiler import resolve_active_character_ids

        effective_has_voice = has_voice and speaker_known
        speaks = seedance_speaks(lang)
        off_screen = is_off_screen_line(shot)
        in_frame = (not speaker_known) or ("maya" in resolve_active_character_ids(bundle, shot))

        if mode == "swap":
            self.assertTrue(swap_supported(lang))
            self.assertTrue(effective_has_voice)
        if mode == "lipsync":
            self.assertTrue(speaks)
            self.assertTrue(effective_has_voice)
            self.assertFalse(off_screen)
            self.assertTrue(in_frame)
            self.assertEqual(override, "lipsync")
        if mode == "ambient":
            self.assertFalse(effective_has_voice)
            self.assertFalse(speaks)

        # In auto mode (neither valid override nor valid default_audio_mode), all guards hold.
        if override not in AUDIO_MODES and default_mode not in DEFAULT_MODE_CHOICES:
            if mode == "swap":
                self.assertFalse(off_screen)
                self.assertTrue(in_frame)
                self.assertFalse(is_wide(shot))

    def test_finding_swap_override_bypasses_onscreen_and_inframe_guards(self) -> None:
        """Confirms Z3 finding V2 at storyboard/video_prompt_compiler.py:142-145."""
        bundle = _make_bundle(has_voice=True, speaker_in_frame=True)
        os_shot = {
            "id": "beat_os",
            "sequence_id": "seq_01",
            "location_id": "loc_diner",
            "speaker": "MAYA",
            "speaker_extension": "O.S.",
            "dialogue": "I never left.",
            "shot_size": "CU",
            "character_ids": ["maya"],
        }
        out_of_frame_shot = {
            "id": "beat_oof",
            "sequence_id": "seq_01",
            "location_id": "loc_diner",
            "speaker": "MAYA",
            "dialogue": "I never left.",
            "shot_size": "CU",
            "character_ids": ["leo"],
        }
        from storyboard.codex_prompt_compiler import resolve_active_character_ids

        self.assertNotIn("maya", resolve_active_character_ids(bundle, out_of_frame_shot))
        self.assertEqual(select_audio_mode(bundle, os_shot, override="swap")[0], "overlay")
        self.assertEqual(
            select_audio_mode(bundle, os_shot, settings={"default_audio_mode": "swap"})[0],
            "overlay",
        )
        self.assertEqual(select_audio_mode(bundle, out_of_frame_shot, override="swap")[0], "overlay")
        # Contrast: lipsync enforces the on-screen guard on the exact same shots.
        self.assertEqual(select_audio_mode(bundle, os_shot, override="lipsync")[0], "overlay")
        self.assertEqual(select_audio_mode(bundle, out_of_frame_shot, override="lipsync")[0], "overlay")

    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
    @given(
        mode=st.sampled_from(AUDIO_MODES),
        dialogue=st.text(alphabet=st.characters(whitelist_categories=("L", "Zs")), min_size=0, max_size=220),
        tts_seconds=st.one_of(
            st.none(),
            st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        ),
        shot_duration_s=st.one_of(
            st.none(),
            st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        ),
    )
    def test_clip_duration_finite_bounds(
        self,
        mode: str,
        dialogue: str,
        tts_seconds: float | None,
        shot_duration_s: float | None,
    ) -> None:
        rules = motion_rules()
        lo, hi = int(rules["min_duration_s"]), int(rules["max_duration_s"])
        shot: dict[str, Any] = {"dialogue": dialogue, "duration_s": shot_duration_s}
        dur = clip_duration(shot, mode, tts_seconds=tts_seconds)
        self.assertIs(type(dur), int)
        self.assertGreaterEqual(dur, lo)
        self.assertLessEqual(dur, hi)

    def test_clip_duration_edge_cases_and_speech_estimate(self) -> None:
        # tts_seconds=0.0 is falsy so falls back to dialogue/action default
        self.assertEqual(clip_duration({"dialogue": "word " * 10}, "overlay", tts_seconds=0.0), 5)
        self.assertEqual(clip_duration({"action": "walk", "duration_s": -100.0}, "ambient"), 4)
        self.assertEqual(clip_duration({"action": "walk", "duration_s": 9999.0}, "ambient"), 30)
        self.assertGreaterEqual(estimate_speech_seconds(""), 1.0)

    def test_finding_clip_duration_crashes_on_nan_and_inf(self) -> None:
        """Verifies clip_duration now guards safely against NaN/inf inputs (E1 fixed)."""
        for kwargs in (
            {"shot": {"dialogue": "Hi."}, "mode": "overlay", "tts_seconds": float("nan")},
            {"shot": {"dialogue": "Hi."}, "mode": "overlay", "tts_seconds": float("inf")},
            {"shot": {"duration_s": float("nan")}, "mode": "ambient"},
            {"shot": {"duration_s": float("inf")}, "mode": "ambient"},
        ):
            dur = clip_duration(**kwargs)
            self.assertIs(type(dur), int)
            self.assertGreaterEqual(dur, 4)
            self.assertLessEqual(dur, 30)

    @settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
    @given(
        mode=st.sampled_from(AUDIO_MODES),
        duration_s=st.integers(min_value=4, max_value=30),
        dialogue=st.sampled_from(["", "Hello {friend}\nnow.", "Stop right there."]),
        ref_faces=st.integers(min_value=0, max_value=3),
    )
    def test_compile_video_prompt_contract(
        self,
        mode: str,
        duration_s: int,
        dialogue: str,
        ref_faces: int,
    ) -> None:
        bundle = _make_bundle()
        shot = {
            "id": "beat_001",
            "sequence_id": "seq_01",
            "location_id": "loc_diner",
            "speaker": "MAYA",
            "dialogue": dialogue,
            "shot_size": "CU",
            "action": "MAYA turns.",
        }
        out = compile_video_prompt(bundle, shot, mode, duration_s, reference_faces=ref_faces)
        self.assertEqual(out["duration_s"], duration_s)
        self.assertEqual(out["mode"], mode)
        self.assertTrue(out["generate_audio"])
        prompt = out["prompt"]
        self.assertIn(motion_rules()["no_text_clause"], prompt)
        if dialogue and mode in ("swap", "native", "lipsync"):
            self.assertIn("speaks in English,", prompt)
            self.assertNotIn("{friend}", prompt)
        elif dialogue:
            self.assertNotIn("Stop right there.", prompt)


class MotionEditPropertyTests(unittest.TestCase):
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
    @given(
        key=st.sampled_from(tuple(motion_edit.RANGES.keys())),
        val=st.one_of(
            st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([float("nan"), float("inf"), float("-inf")]),
        ),
    )
    def test_clean_edit_numeric_ranges_and_special_floats(self, key: str, val: float) -> None:
        low, high = motion_edit.RANGES[key]
        if math.isnan(val) or math.isinf(val):
            with self.assertRaises(motion_edit.EditError):
                motion_edit.clean_edit({key: val})
            return
        rounded = round(float(val), 2)
        if low <= rounded <= high:
            cleaned = motion_edit.clean_edit({key: val})
            self.assertEqual(cleaned[key], rounded)
        else:
            with self.assertRaises(motion_edit.EditError):
                motion_edit.clean_edit({key: val})

    def test_clean_edit_choices_nulls_and_unknown_keys(self) -> None:
        self.assertEqual(motion_edit.clean_edit({"unknown_key": 123, "voice_offset_s": None}), {"voice_offset_s": None})
        with self.assertRaises(motion_edit.EditError):
            motion_edit.clean_edit({"duck": "extreme"})
        with self.assertRaises(motion_edit.EditError):
            motion_edit.clean_edit({"subtitles": "always"})
        with self.assertRaises(motion_edit.EditError):
            motion_edit.clean_edit({"trim_in_s": "abc"})

    def test_finding_clean_edit_accepts_booleans(self) -> None:
        """Verifies clean_edit now rejects bool values for numeric fields (E2 fixed)."""
        with self.assertRaises(motion_edit.EditError):
            motion_edit.clean_edit({"trim_in_s": True})
        with self.assertRaises(motion_edit.EditError):
            motion_edit.clean_edit({"trim_in_s": False})

    @settings(max_examples=120, suppress_health_check=[HealthCheck.too_slow])
    @given(
        duration_s=st.floats(min_value=0.5, max_value=30.0, allow_nan=False, allow_infinity=False),
        trim_in_s=st.floats(min_value=0.0, max_value=15.0, allow_nan=False, allow_infinity=False),
        trim_out_s=st.floats(min_value=0.0, max_value=15.0, allow_nan=False, allow_infinity=False),
        sub_mode=st.sampled_from(motion_edit.SUBTITLE_CHOICES),
        sub_start=st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False),
        sub_end=st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    )
    def test_subtitle_window_within_trimmed_bounds_when_margin_holds(
        self,
        duration_s: float,
        trim_in_s: float,
        trim_out_s: float,
        sub_mode: str,
        sub_start: float,
        sub_end: float,
    ) -> None:
        # Restrict to the non-degenerate region where duration_s - trim_out_s >= 0.5
        if duration_s - trim_out_s < 0.5:
            return
        record = {
            "edit": {
                "trim_in_s": trim_in_s,
                "trim_out_s": trim_out_s,
                "subtitles": sub_mode,
                "sub_start_s": sub_start,
                "sub_end_s": sub_end,
            }
        }
        win = motion_edit.subtitle_window(record, duration_s)
        if sub_mode == "off":
            self.assertIsNone(win)
            return
        if win is not None:
            start, end = win
            clamped_in = min(trim_in_s, max(0.0, duration_s - 0.5))
            clamped_out = min(trim_out_s, max(0.0, duration_s - clamped_in - 0.5))
            self.assertGreaterEqual(start, round(clamped_in, 2))
            self.assertLessEqual(end, round(duration_s - clamped_out, 2))
            self.assertLessEqual(end, round(duration_s, 2))
            self.assertGreaterEqual(round(end - start, 2), 0.29)

    def test_finding_subtitle_window_exceeds_duration_and_diverges_from_timeline(self) -> None:
        """Verifies V4 fix: subtitle_window clamps to kept clip bounds and matches timeline."""
        short_rec = {"edit": {"trim_in_s": 0.0, "trim_out_s": 0.0, "subtitles": "custom", "sub_start_s": 0.0, "sub_end_s": 0.5}}
        win = motion_edit.subtitle_window(short_rec, duration_s=0.3)
        self.assertEqual(win, (0.0, 0.3))
        self.assertLessEqual(win[1], 0.3)

        trimmed_rec = {"edit": {"trim_in_s": 0.0, "trim_out_s": 3.8, "subtitles": "custom", "sub_start_s": 0.0, "sub_end_s": 4.0}}
        win2 = motion_edit.subtitle_window(trimmed_rec, duration_s=4.0)
        self.assertLessEqual(win2[1], 4.0)
        self.assertLessEqual(win2[1] - win2[0], 0.5)

        with tempfile.TemporaryDirectory() as tmp, \
                patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)), \
                patch("writing.draft_store.DRAFT_DIR", Path(tmp)):
            bundle = _make_bundle()
            write_bundle(PROJECT_ID, bundle)
            clip_rel = "shots/beat_001/video/attempt_1.mp4"
            clip_path = assets_dir(PROJECT_ID) / clip_rel
            clip_path.parent.mkdir(parents=True, exist_ok=True)
            clip_path.write_bytes(b"fake-mp4")
            motion_store.update_shot(
                PROJECT_ID,
                "beat_001",
                status="ready",
                clip_path=clip_rel,
                duration_s=4.0,
                edit={"trim_in_s": 3.9, "trim_out_s": 0.0, "subtitles": "auto"},
            )
            tl = motion_edit.timeline(PROJECT_ID, "seq_01")
            row = tl["beats"][0]
            self.assertEqual(row["trim_in_s"], 3.5)
            self.assertEqual(row["length_s"], 0.5)
            # 0.5s kept clip leaves 0.1s after default 0.2s head/tail margins (< 0.3s min -> hidden).
            self.assertIsNone(row["subtitle_window"])

    @settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        beats=st.lists(
            st.tuples(
                st.floats(min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False),
                st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False),
                st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False),
            ),
            min_size=1,
            max_size=5,
        )
    )
    def test_timeline_clip_length_non_negative_and_monotonic(
        self,
        beats: list[tuple[float, float, float]],
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)), \
                patch("writing.draft_store.DRAFT_DIR", Path(tmp)):
            shots = []
            for idx, _ in enumerate(beats, start=1):
                sid = f"beat_{idx:03d}"
                shots.append({
                    "id": sid,
                    "beat_order": idx,
                    "sequence_id": "seq_01",
                    "location_id": "loc_diner",
                    "character_ids": ["maya"],
                    "speaker": "MAYA",
                    "dialogue": "Line.",
                })
            bundle = _make_bundle()
            bundle["shot_plan"]["shots"] = shots
            write_bundle(PROJECT_ID, bundle)
            by_shot: dict[str, Any] = {}
            for idx, (dur, t_in, t_out) in enumerate(beats, start=1):
                sid = f"beat_{idx:03d}"
                clip_rel = f"shots/{sid}/video/attempt_1.mp4"
                clip_path = assets_dir(PROJECT_ID) / clip_rel
                clip_path.parent.mkdir(parents=True, exist_ok=True)
                clip_path.write_bytes(b"fake-mp4")
                by_shot[sid] = {
                    "status": "ready",
                    "clip_path": clip_rel,
                    "duration_s": dur,
                    "edit": {"trim_in_s": round(t_in, 2), "trim_out_s": round(t_out, 2)},
                }

            def _seed(data: dict[str, Any]) -> None:
                data["by_shot"] = by_shot

            motion_store.update_motion(PROJECT_ID, _seed)
            tl = motion_edit.timeline(PROJECT_ID, "seq_01")
            prev_start = -1.0
            for row in tl["beats"]:
                self.assertEqual(row["kind"], "clip")
                self.assertGreaterEqual(row["length_s"], 0.0)
                self.assertGreaterEqual(row["trim_in_s"], 0.0)
                self.assertGreaterEqual(row["trim_out_s"], 0.0)
                self.assertGreaterEqual(row["start_s"], prev_start)
                prev_start = row["start_s"]

    @settings(max_examples=60, suppress_health_check=[HealthCheck.too_slow])
    @given(
        status=st.sampled_from(["", "rendering", "ready", "approved", "failed"]),
        approved_from=st.sampled_from([None, "", "shots/b/video/attempt_2.mp4", "bad/path.mp4"]),
        clip_path=st.sampled_from([None, "", "shots/b/video/attempt_3.mp4"]),
    )
    def test_take_attempt_contract(
        self,
        status: str,
        approved_from: str | None,
        clip_path: str | None,
    ) -> None:
        rec = {"status": status, "approved_from": approved_from, "clip_path": clip_path}
        got = motion_edit.take_attempt(rec)
        if approved_from == "shots/b/video/attempt_2.mp4":
            self.assertEqual(got, 2)
        elif status in ("ready", "approved") and clip_path == "shots/b/video/attempt_3.mp4":
            self.assertEqual(got, 3)
        else:
            self.assertIsNone(got)


class CleanPlatePropertyTests(unittest.TestCase):
    @settings(max_examples=60, suppress_health_check=[HealthCheck.too_slow])
    @given(
        raw_frac=st.floats(allow_nan=True, allow_infinity=True),
    )
    def test_band_fraction_always_clamped(self, raw_frac: float) -> None:
        with patch.object(clean_plate, "_rules", return_value={"band_fraction": raw_frac}):
            frac = clean_plate.band_fraction()
            self.assertGreaterEqual(frac, 0.1)
            self.assertLessEqual(frac, 0.45)

    @settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        w=st.integers(min_value=2, max_value=120),
        h=st.integers(min_value=2, max_value=120),
        frac=st.floats(min_value=0.1, max_value=0.45, allow_nan=False, allow_infinity=False),
    )
    def test_crop_above_band_preserves_size_and_removes_bottom_band(
        self,
        w: int,
        h: int,
        frac: float,
    ) -> None:
        src = _two_tone_png(w, h, frac)
        with patch.object(clean_plate, "_rules", return_value={"band_fraction": frac}):
            out_bytes = clean_plate.crop_above_band(src)
        out = Image.open(io.BytesIO(out_bytes)).convert("RGB")
        self.assertEqual(out.size, (w, h))
        # No red pixels from the masked bottom band survive anywhere in the cropped image.
        reds = out.tobytes()[0::3]
        self.assertEqual(max(reds), 0)

    def test_finding_crop_above_band_tiny_image_turns_black(self) -> None:
        """Verifies E3 fix: tiny images keep valid dimensions and do not turn black."""
        for size in ((1, 10), (1, 1)):
            buf = io.BytesIO()
            Image.new("RGB", size, (255, 0, 0)).save(buf, format="PNG")
            out = Image.open(io.BytesIO(clean_plate.crop_above_band(buf.getvalue()))).convert("RGB")
            self.assertEqual(out.size, size)
            self.assertEqual(out.getpixel((0, 0)), (255, 0, 0))

    def test_make_clean_plate_offline_rejections_and_audit_error(self) -> None:
        src = _two_tone_png(32, 32, 0.27)
        edited_fake = _two_tone_png(32, 32, 0.1)
        with tempfile.TemporaryDirectory() as tmp, \
                patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)), \
                patch("writing.draft_store.DRAFT_DIR", Path(tmp)):
            still = assets_dir(PROJECT_ID) / "shots" / "beat_001" / "selected.png"
            still.parent.mkdir(parents=True, exist_ok=True)
            still.write_bytes(src)

            # Offline falls back to crop without calling OpenAI
            with patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1", "OPENAI_API_KEY": "fake"}), \
                    patch.object(clean_plate, "_edit_with_openai") as mock_edit:
                _, meta = clean_plate.make_clean_plate(PROJECT_ID, "beat_001", still)
                self.assertEqual(meta["method"], "crop")
                mock_edit.assert_not_called()

            # Remove cached plate before testing online rejection cases
            for bad_check in (
                {"text_present": True, "faces_intact": True},
                {"text_present": False, "faces_intact": False},
                {"text_present": None, "faces_intact": True},
                {},
            ):
                for name in ("clean.png", "clean.json"):
                    (still.parent / name).unlink(missing_ok=True)
                with patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "", "OPENAI_API_KEY": "fake"}), \
                        patch.object(clean_plate, "_edit_with_openai", return_value=edited_fake), \
                        patch.object(clean_plate, "_check_with_openai", return_value=bad_check):
                    _, meta = clean_plate.make_clean_plate(PROJECT_ID, "beat_001", still)
                    self.assertEqual(meta["method"], "crop")
                    self.assertIn("edit_rejected", meta)

            # Strict pass accepts masked_edit
            for name in ("clean.png", "clean.json"):
                (still.parent / name).unlink(missing_ok=True)
            with patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "", "OPENAI_API_KEY": "fake"}), \
                    patch.object(clean_plate, "_edit_with_openai", return_value=edited_fake), \
                    patch.object(clean_plate, "_check_with_openai", return_value={"text_present": False, "faces_intact": True}):
                _, meta = clean_plate.make_clean_plate(PROJECT_ID, "beat_001", still)
                self.assertEqual(meta["method"], "masked_edit")

            # AuditPersistenceError must propagate, never silently fall back
            for name in ("clean.png", "clean.json"):
                (still.parent / name).unlink(missing_ok=True)
            with patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "", "OPENAI_API_KEY": "fake"}), \
                    patch.object(clean_plate, "_edit_with_openai", side_effect=AuditPersistenceError("disk full")):
                with self.assertRaises(AuditPersistenceError):
                    clean_plate.make_clean_plate(PROJECT_ID, "beat_001", still)

    def test_finding_make_clean_plate_accepts_missing_or_malformed_faces_intact(self) -> None:
        """Confirms Z3 finding V5 at storyboard/clean_plate.py:124."""
        src = _two_tone_png(32, 32, 0.27)
        edited_fake = _two_tone_png(32, 32, 0.1)
        with tempfile.TemporaryDirectory() as tmp, \
                patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)), \
                patch("writing.draft_store.DRAFT_DIR", Path(tmp)):
            still = assets_dir(PROJECT_ID) / "shots" / "beat_001" / "selected.png"
            still.parent.mkdir(parents=True, exist_ok=True)
            still.write_bytes(src)
            for check_payload in (
                {"text_present": False},
                {"text_present": False, "faces_intact": None},
                {"text_present": False, "faces_intact": "false"},
            ):
                for name in ("clean.png", "clean.json"):
                    (still.parent / name).unlink(missing_ok=True)
                with patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "", "OPENAI_API_KEY": "fake"}), \
                        patch.object(clean_plate, "_edit_with_openai", return_value=edited_fake), \
                        patch.object(clean_plate, "_check_with_openai", return_value=check_payload):
                    _, meta = clean_plate.make_clean_plate(PROJECT_ID, "beat_001", still)
                    self.assertEqual(meta["method"], "crop")


if __name__ == "__main__":
    unittest.main()
