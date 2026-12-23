from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from storyboard import image_providers, prepro_store, scene_continuity as sc
from storyboard.codex_prompt_compiler import (
    compile_codex_production_brief,
    is_unpopulated_establishing,
    resolve_active_character_ids,
)
from writing import draft_store

PROJECT = "cont-proj"


def _shots() -> list[dict]:
    return [
        {
            "id": "s1_01", "sequence_id": "s1", "coverage": "establishing",
            "action": "A man in a blue shirt reads at a corner table. Elderly men argue quietly.",
        },
        {"id": "s1_02", "sequence_id": "s1", "coverage": "MS", "action": "The waiter sets down two chai cups on the table."},
        {"id": "s1_03", "sequence_id": "s1", "coverage": "MS", "action": "RAJESH finishes the chai. A woman in a white kurti enters."},
        {
            "id": "s1_04", "sequence_id": "s1", "coverage": "OTS",
            "action": "The man in a blue shirt leaves the cafe. The waiter clears the cups.",
        },
        {"id": "s1_05", "sequence_id": "s1", "coverage": "CU", "action": "Nitya stares at the empty table."},
    ]


def _bundle(shots: list[dict] | None = None, **seq_extra) -> dict:
    return {
        "bible": {"characters": [], "locations": []},
        "sequences": {"sequences": [{"id": "s1", "scene_heading": "INT. CAFE - DAY", **seq_extra}]},
        "shot_plan": {"shots": shots if shots is not None else _shots()},
        "aesthetic": {"style_template_id": "96"},
    }


def _png(path: Path, color: tuple[int, int, int], size=(640, 360), noise: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    if noise:
        px = img.load()
        for x in range(0, size[0], 3):
            for y in range(0, size[1], 3):
                px[x, y] = ((x * 7 + color[0]) % 256, (y * 5 + color[1]) % 256, (x + y + color[2]) % 256)
    img.save(path, format="PNG")


class _TempProject(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        root = Path(self._td.name)
        self._patches = [
            patch.object(prepro_store, "DRAFT_DIR", root),
            patch.object(draft_store, "DRAFT_DIR", root),
        ]
        for p in self._patches:
            p.start()
        self.assets = prepro_store.assets_dir(PROJECT)

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        self._td.cleanup()

    def write(self, bundle: dict) -> None:
        prepro_store.write_bundle(PROJECT, bundle)


class LedgerTests(unittest.TestCase):
    def test_silent_entities_with_enter_and_exit(self) -> None:
        ledger = sc.build_scene_continuity_ledger(_bundle(), "s1")
        by_label = {e["label"]: e for e in ledger["silent_entities"]}
        self.assertEqual(by_label["man in a blue shirt"]["enter_beat_index"], 0)
        self.assertEqual(by_label["man in a blue shirt"]["exit_beat_index"], 3)
        self.assertEqual(by_label["waiter"]["enter_beat_index"], 1)
        self.assertEqual(by_label["woman in a white kurti"]["enter_beat_index"], 2)
        self.assertIn("elderly men", by_label)
        beats = ledger["beats"]
        self.assertIn("waiter", beats["s1_01"]["absent_silent_entities"])
        self.assertIn("man in a blue shirt", beats["s1_04"]["present_silent_entities"])
        self.assertIn("man in a blue shirt", beats["s1_05"]["absent_silent_entities"])
        self.assertEqual(set(ledger), {"sequence_id", "location_master_plate", "camera_axis", "silent_entities", "beats"})

    def test_exit_cue_variants(self) -> None:
        for cue in ("walks out", "exits", "departs", "follows her out", "leaves"):
            shots = [
                {"id": "a", "sequence_id": "s1", "action": "A man in a grey jacket sits."},
                {"id": "b", "sequence_id": "s1", "action": f"The man in a grey jacket {cue}."},
                {"id": "c", "sequence_id": "s1", "action": "Silence."},
            ]
            ledger = sc.build_scene_continuity_ledger(_bundle(shots), "s1")
            ent = ledger["silent_entities"][0]
            self.assertEqual(ent["exit_beat_index"], 1, cue)
            self.assertIn(ent["label"], ledger["beats"]["c"]["absent_silent_entities"], cue)

    def test_leaves_behind_is_not_an_exit(self) -> None:
        shots = [
            {"id": "a", "sequence_id": "s1", "action": "A man in a grey jacket sits."},
            {"id": "b", "sequence_id": "s1", "action": "The man in a grey jacket leaves behind his umbrella."},
        ]
        ent = sc.build_scene_continuity_ledger(_bundle(shots), "s1")["silent_entities"][0]
        self.assertIsNone(ent["exit_beat_index"])

    def test_prop_folding_must_show_and_must_not_show(self) -> None:
        beats = sc.build_scene_continuity_ledger(_bundle(), "s1")["beats"]
        self.assertIn("chai cups", beats["s1_01"]["must_not_show"])
        self.assertEqual(beats["s1_01"]["must_show"], [])
        self.assertIn("chai cups", beats["s1_02"]["must_show"])
        self.assertIn("empty/used chai cups", beats["s1_03"]["must_show"])
        self.assertIn("full/untouched chai cups", beats["s1_03"]["must_not_show"])
        self.assertIn("chai cups", beats["s1_05"]["must_not_show"])

    def test_lighting_follows_scene_time_and_resolves_to_video_grade(self) -> None:
        from storyboard.prepro_video import TIME_OF_DAY_GRADES

        for heading, expected in (("INT. ROOM - NIGHT", "night"), ("EXT. STREET - DAY", "day")):
            bundle = _bundle()
            bundle["sequences"]["sequences"][0]["scene_heading"] = heading
            beats = sc.build_scene_continuity_ledger(bundle, "s1")["beats"]
            self.assertEqual({b["story_time"] for b in beats.values()}, {expected})
            for beat in beats.values():
                self.assertIn(sc.video_grade_id(beat["time_grade"]), TIME_OF_DAY_GRADES)

    def test_auto_grade_changes_rendered_pixels(self) -> None:
        from storyboard.prepro_video import compose_frame

        beats = sc.build_scene_continuity_ledger(_bundle(), "s1")["beats"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.png"
            Image.new("RGB", (160, 90), (110, 110, 110)).save(source)
            pixels = []
            for i, grade in enumerate(("", beats["s1_01"]["time_grade"])):
                frame = compose_frame(source, [], root / f"{i}.jpg", width=160, height=90, silent=True, time_grade=grade)
                with Image.open(frame) as image:
                    pixels.append(image.getpixel((80, 45)))
            self.assertNotEqual(*pixels)

    def test_explicit_lighting_keys_match_descriptions(self) -> None:
        for label, (description, preset) in sc._SCENE_LIGHTING.items():
            self.assertEqual(sc.video_grade_id(" " + label.upper() + " "), preset)
            self.assertEqual(sc.video_grade_id(description), preset)
            self.assertEqual(sc.video_grade_id(preset), preset)

    def test_drawn_dialogue_suppresses_structured_captions(self) -> None:
        from storyboard.routes import _animatic_dialogue

        shot = {"id": "b", "dialogue": "Hello", "dialogue_turns": [{"speaker": "Maya", "text": "Hello"}]}
        entry = {"items": [{"category": "dialogue_text", "pass": True}]}
        bundle = {"verify": {"by_shot": {"b": entry}}}
        self.assertEqual(_animatic_dialogue(bundle, shot), [])
        entry["items"][0]["pass"] = False
        self.assertEqual(_animatic_dialogue(bundle, shot), [("Maya", "Hello")])

    def test_complex_action_and_dialogue_use_libass(self) -> None:
        from storyboard.prepro_video import compose_frame

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_video._resolve_ffmpeg", return_value="ffmpeg"),
            patch("storyboard.prepro_video._burn_caption_with_libass", return_value=True) as burn,
        ):
            source = Path(tmp) / "source.png"
            Image.new("RGB", (100, 100)).save(source)
            for action, text in (("Waves", "नमस्ते"), ("تبتسم", "Hello")):
                compose_frame(source, [], Path(tmp) / "out.jpg", action_text=action, dialogue_turns=[("Maya", text)])
                self.assertEqual(burn.call_args.args[1], [action, f"Maya: {text}"])
            self.assertEqual(burn.call_count, 2)

    def test_recompute_preserves_manual_continuity(self) -> None:
        from storyboard.prepro_store import merge_preserve_manual

        old = _bundle()
        old["sequences"]["sequences"][0].update(location_master_plate_path="master.png", camera_axis="east")
        seq = merge_preserve_manual(old, _bundle())["sequences"]["sequences"][0]
        self.assertEqual((seq["location_master_plate_path"], seq["camera_axis"]), ("master.png", "east"))

    def test_title_card_alone_cannot_be_exported(self) -> None:
        from fastapi import HTTPException
        from storyboard.routes import api_prepro_assemble

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.routes._require_project_id", return_value="empty-test"),
            patch("storyboard.prepro_store.assets_dir", return_value=Path(tmp)),
            patch("storyboard.prepro_store.read_bundle", return_value=_bundle()),
            patch("storyboard.prepro_video.compose_title_card"),
            patch("storyboard.prepro_video.stitch_frames") as stitch,
            self.assertRaises(HTTPException) as error,
        ):
            api_prepro_assemble(project_id="empty-test")
        self.assertEqual(error.exception.status_code, 400)
        stitch.assert_not_called()

    def test_partial_export_counts_rendered_shots_and_picks_latest_attempt(self) -> None:
        from storyboard.routes import api_prepro_assemble

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.routes._require_project_id", return_value="partial-test"),
            patch("storyboard.routes.begin_stage", return_value=None),
            patch("storyboard.prepro_store.assets_dir", return_value=Path(tmp)),
            patch("storyboard.prepro_store.read_bundle", return_value=_bundle()),
            patch("storyboard.prepro_video.compose_title_card") as cards,
            patch("storyboard.prepro_video.compose_frame") as frame,
            patch("storyboard.prepro_video.stitch_frames"),
        ):
            folder = Path(tmp) / "shots" / "s1_01" / "candidates"
            folder.mkdir(parents=True)
            for number in (9, 10):
                path = folder / f"attempt_{number}.png"
                Image.new("RGB", (160, 90)).save(path)
                os.utime(path, (100, 100))
            api_prepro_assemble(project_id="partial-test")
            self.assertEqual(frame.call_args.args[0], folder / "attempt_10.png")
            self.assertTrue(cards.call_args_list[0].args[1].startswith("1 Shot  "))
            self.assertTrue(cards.call_args_list[-1].args[2].startswith("1 Shot  "))

    def test_explicit_story_time_and_grade_preserved(self) -> None:
        shots = _shots()
        shots[1]["story_time"] = "custom_noon"
        shots[1]["time_grade"] = "hard noon sun"
        beat = sc.build_scene_continuity_ledger(_bundle(shots), "s1")["beats"]["s1_02"]
        self.assertEqual((beat["story_time"], beat["time_grade"]), ("custom_noon", "hard noon sun"))

    def test_unknown_sequence_and_empty_inputs_do_not_raise(self) -> None:
        ledger = sc.build_scene_continuity_ledger({}, "nope")
        self.assertEqual(ledger["beats"], {})
        self.assertEqual(ledger["silent_entities"], [])

    def test_ledger_reports_master_plate_and_axis(self) -> None:
        bundle = _bundle(blocking_plate_path="shots/s1_01/selected.png", camera_axis="cashier left, door right")
        ledger = sc.build_scene_continuity_ledger(bundle, "s1")
        self.assertEqual(ledger["location_master_plate"], "shots/s1_01/selected.png")
        self.assertEqual(ledger["camera_axis"], "cashier left, door right")
        self.assertIn("two-shot-rack-focus", ledger["beats"]["s1_04"]["camera_compatibility_note"])


class MasterPlateTests(_TempProject):
    def test_set_and_get_roundtrip_with_axis(self) -> None:
        self.write(_bundle())
        row = sc.set_sequence_master_plate(PROJECT, "s1", "shots/s1_01/selected.png", camera_axis="door stage right")
        self.assertEqual(row["location_master_plate_path"], "shots/s1_01/selected.png")
        bundle = prepro_store.read_bundle(PROJECT)
        self.assertEqual(sc.get_sequence_master_plate(bundle, "s1"), "shots/s1_01/selected.png")
        self.assertEqual(bundle["sequences"]["sequences"][0]["camera_axis"], "door stage right")

    def test_get_falls_back_to_blocking_plate_and_prefers_master(self) -> None:
        bundle = _bundle(blocking_plate_path="b.png")
        self.assertEqual(sc.get_sequence_master_plate(bundle, "s1"), "b.png")
        bundle["sequences"]["sequences"][0]["location_master_plate_path"] = "m.png"
        self.assertEqual(sc.get_sequence_master_plate(bundle, "s1"), "m.png")
        self.assertEqual(sc.get_sequence_master_plate(bundle, "missing"), "")

    def test_rejects_escapes_and_unknown_sequence(self) -> None:
        self.write(_bundle())
        for bad in ("../x.png", "shots/../../x.png", "/etc/passwd", "C:\\x.png", "\\\\host\\share\\x.png", ""):
            with self.assertRaises(ValueError, msg=bad):
                sc.set_sequence_master_plate(PROJECT, "s1", bad)
        with self.assertRaises(KeyError):
            sc.set_sequence_master_plate(PROJECT, "nope", "shots/a.png")
        self.assertNotIn(
            "location_master_plate_path", prepro_store.read_bundle(PROJECT)["sequences"]["sequences"][0]
        )


class WavesAndFramingTests(unittest.TestCase):
    def test_batch_selection_and_generation_order(self):
        from storyboard import generation_pipeline as pipeline
        shots = [{"id": sid, "sequence_id": "s1", "coverage": coverage}
                 for sid, coverage in zip("abcd", ["MS", "CU", "master", "CU"])]
        with patch.object(pipeline, "read_bundle", return_value=_bundle(shots)), \
                patch.object(pipeline, "generate_one_shot", side_effect=lambda pid, sid: sid) as generate:
            self.assertEqual(pipeline.generate_batch(PROJECT, []), [])
            generate.assert_not_called()
            self.assertEqual(pipeline.generate_batch(PROJECT), list("abcd"))
            self.assertEqual(pipeline.generate_batch(PROJECT, list("abc"), two_wave=True), list("acb"))


    def test_waves_partition_preserves_order_without_loss(self) -> None:
        shots = _shots() + [{"id": "s1_06", "sequence_id": "s1", "coverage": "MS", "action": "Nitya sighs."}]
        for ledger in (None, sc.build_scene_continuity_ledger(_bundle(shots), "s1")):
            waves = sc.plan_generation_waves(shots, ledger)
            merged = waves["wave_1"] + waves["wave_2"]
            self.assertEqual(sorted(merged), sorted(s["id"] for s in shots))
            self.assertEqual(len(merged), len(set(merged)))
            self.assertEqual(waves["wave_1"], sorted(waves["wave_1"]))
            self.assertEqual(waves["wave_2"], sorted(waves["wave_2"]))
            self.assertEqual(waves["wave_1"][0], "s1_01")
            self.assertIn("s1_02", waves["wave_1"])  # waiter first appearance / chai arrival
            self.assertIn("s1_04", waves["wave_1"])  # exit milestone
            self.assertIn("s1_06", waves["wave_2"])

    def test_each_sequence_opening_is_anchor_and_empty_input(self) -> None:
        shots = [
            {"id": "a1", "sequence_id": "A", "action": "x"},
            {"id": "a2", "sequence_id": "A", "action": "y"},
            {"id": "b1", "sequence_id": "B", "action": "z"},
        ]
        self.assertEqual(sc.plan_generation_waves(shots), {"wave_1": ["a1", "b1"], "wave_2": ["a2"]})
        self.assertEqual(sc.plan_generation_waves([]), {"wave_1": [], "wave_2": []})

    def test_fake_ots_guard(self) -> None:
        for cov in ("over-the-shoulder", "OTS", "Over The Shoulder", "over_the_shoulder"):
            out = sc.resolve_safe_camera_framing({"coverage": cov}, True, False)
            self.assertTrue(out["adjusted"], cov)
            self.assertEqual(out["safe_coverage"], "two-shot-rack-focus")
            self.assertIn("fake-OTS", out["guidance"])
        self.assertEqual(
            sc.resolve_safe_camera_framing({"coverage": "OTS"}, True, True),
            {"safe_coverage": "OTS", "adjusted": False, "guidance": ""},
        )
        self.assertFalse(sc.resolve_safe_camera_framing({"coverage": "OTS"}, False, False)["adjusted"])
        self.assertEqual(
            sc.resolve_safe_camera_framing({"coverage": "CU"}, True, False),
            {"safe_coverage": "CU", "adjusted": False, "guidance": ""},
        )
        self.assertFalse(sc.resolve_safe_camera_framing({}, True, False)["adjusted"])


class ContactSheetTests(_TempProject):
    def _seed(self) -> None:
        shots = [{"id": f"c{i}", "sequence_id": "s1", "action": "x"} for i in range(1, 5)]
        self.write(_bundle(shots))
        _png(self.assets / "shots" / "c1" / "selected.png", (200, 40, 40))
        _png(self.assets / "shots" / "c2" / "selected.png", (200, 40, 40))  # identical to c1
        _png(self.assets / "shots" / "c3" / "pending.png", (20, 40, 220), size=(320, 180))  # pending, new dims
        # c4 missing

    def test_contact_sheet_and_adjacent_diffs(self) -> None:
        self._seed()
        sheet = sc.build_sequence_contact_sheet(PROJECT, "s1", cols=2)
        out = Path(sheet["contact_sheet_path"])
        self.assertTrue(out.is_file())
        self.assertEqual(out.suffix, ".jpg")
        self.assertEqual(sheet["relative_path"], "continuity/s1_contact.jpg")
        self.assertEqual(sheet["missing_shots"], ["c4"])
        self.assertEqual(sheet["present_count"], 3)
        with Image.open(out) as im:
            self.assertEqual(im.width, 2 * 320)
            self.assertEqual(im.height, 2 * (180 + 28))
        pairs = [(d["from_shot"], d["to_shot"]) for d in sheet["adjacent_diffs"]]
        self.assertEqual(pairs, [("c1", "c2"), ("c2", "c3")])
        self.assertEqual(sheet["adjacent_diffs"][0]["mae"], 0.0)
        self.assertGreater(sheet["adjacent_diffs"][1]["mae"], 10)

    def test_custom_out_path(self) -> None:
        self._seed()
        target = self.assets / "custom" / "sheet.jpg"
        sheet = sc.build_sequence_contact_sheet(PROJECT, "s1", out_path=target)
        self.assertTrue(target.is_file())
        self.assertEqual(sheet["contact_sheet_path"], str(target))

    def test_unknown_sequence_rejected_before_creating_sheet(self):
        from fastapi import HTTPException
        from storyboard.routes import api_prepro_continuity_verify, ContinuityVerifyBody

        self._seed()
        with self.assertRaises(HTTPException) as error:
            api_prepro_continuity_verify(ContinuityVerifyBody(sequence_id="unknown"), project_id=PROJECT)
        self.assertEqual(error.exception.status_code, 404)
        self.assertFalse((self.assets / "continuity" / "unknown_contact.jpg").exists())

    def test_audit_persistence_failure_propagates(self):
        self._seed()
        with (
            patch.object(sc, "offline_mode", return_value=False),
            patch.object(sc, "resolve_llm_provider", return_value="gemini"),
            patch.object(sc, "_vision_audit_contact_sheet", side_effect=sc.cost_audit.AuditPersistenceError("disk full")),
            patch.object(sc.cost_audit, "finish_run") as finish,
            self.assertRaises(sc.cost_audit.AuditPersistenceError),
        ):
            sc.verify_sequence_continuity(PROJECT, "s1")
        self.assertEqual(finish.call_args.args[-1], "error")

    def test_vision_audit_success_and_error(self):
        from types import SimpleNamespace
        from storyboard import cost_audit

        self._seed()
        env = {"GEMINI_VERIFY_MODEL": "custom", "GEMINI_API_KEY": "fake-private-key"}
        with patch.dict(os.environ, env), patch.object(sc, "offline_mode", return_value=False), \
                patch.object(sc, "resolve_llm_provider", return_value="gemini"), \
                patch.object(sc, "build_chat_client") as build:
            call = build.return_value.chat.completions.create
            response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
                                       usage={"prompt_tokens": 17, "completion_tokens": 5})
            call.side_effect = [response, RuntimeError("fake-private-key")]
            for status in ("completed", "error"):
                result = sc.verify_sequence_continuity(PROJECT, "s1")
                self.assertEqual(result["vision_status"], status)
                events = cost_audit.read_events(PROJECT, result["audit_run_id"])
                self.assertEqual(len(events), 1)
                event = events[0]
                self.assertEqual(event["model"], "custom")
                self.assertEqual(event["provider"], "gemini")
                self.assertEqual(event["status"], status)
                if status == "completed":
                    self.assertEqual(event["usage"]["prompt_tokens"], 17)
                self.assertNotIn("fake-private-key", str((event, result)))

    def test_verify_offline_deterministic_checks_never_raise(self) -> None:
        self._seed()
        with patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1"}), patch.object(
            sc, "_vision_audit_contact_sheet", side_effect=AssertionError("vision must not run offline")
        ):
            result = sc.verify_sequence_continuity(PROJECT, "s1")
        codes = {(i["code"], i["shot_id"]) for i in result["issues"]}
        self.assertIn(("missing_frame", "c4"), codes)
        self.assertIn(("near_duplicate_pose", "c2"), codes)
        self.assertIn(("missing_master_plate", ""), codes)
        self.assertIn(("dimension_mismatch", ""), codes)
        self.assertFalse(result["ok"])
        self.assertEqual(result["vision_status"], "skipped_offline")

    def test_verify_missing_everything_is_clean(self) -> None:
        self.write(_bundle([]))
        with patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1"}):
            result = sc.verify_sequence_continuity(PROJECT, "s1")
        self.assertEqual([i["code"] for i in result["issues"]], ["missing_master_plate"])
        self.assertTrue(result["ok"])

    def test_verify_extreme_jump_flag(self) -> None:
        shots = [{"id": f"j{i}", "sequence_id": "s1", "action": "x"} for i in (1, 2)]
        self.write(_bundle(shots, location_master_plate_path="shots/j1/selected.png"))
        _png(self.assets / "shots" / "j1" / "selected.png", (0, 0, 0), noise=False)
        _png(self.assets / "shots" / "j2" / "selected.png", (255, 255, 255), noise=False)
        with patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1"}):
            result = sc.verify_sequence_continuity(PROJECT, "s1")
        self.assertEqual([i["code"] for i in result["issues"]], ["extreme_adjacent_jump"])

    def test_verify_online_vision_findings_and_errors_are_captured(self) -> None:
        self._seed()
        finding = {"shot_id": "c3", "code": "fake_ots", "severity": "warning", "message": "chair slide"}
        env = {"SCRIPTBOX_OFFLINE": "0", "OPENAI_API_KEY": "test-key", "PREPRO_LLM_PROVIDER": "openai"}
        with patch.dict(os.environ, env), patch.object(sc, "_vision_audit_contact_sheet", return_value=[finding]) as mocked:
            result = sc.verify_sequence_continuity(PROJECT, "s1")
        mocked.assert_called_once()
        self.assertEqual(result["vision_status"], "completed")
        self.assertIn(finding, result["issues"])
        with patch.dict(os.environ, env), patch.object(sc, "_vision_audit_contact_sheet", side_effect=RuntimeError("boom")):
            result = sc.verify_sequence_continuity(PROJECT, "s1")
        self.assertEqual(result["vision_status"], "error")
        self.assertIn("boom", result["vision_error"])


class CompilerIntegrationTests(unittest.TestCase):
    def test_w5_unpopulated_establishing_after_populated_beat(self) -> None:
        char = {"id": "m", "name": "MAYA", "scene_count": 5, "dialogue_count": 5, "likeness_paths": []}
        b1 = {"id": "b1", "sequence_id": "s1", "coverage": "MS", "action": "MAYA walks down the street.", "character_ids": ["m"]}
        b2 = {
            "id": "b2", "sequence_id": "s1", "coverage": "establishing",
            "action": "Rain falls on the empty neon street.", "character_ids": ["m"],
        }
        bundle = {
            "bible": {"characters": [char], "locations": []},
            "sequences": {"sequences": [{"id": "s1", "scene_heading": "EXT. STREET - NIGHT"}]},
            "shot_plan": {"shots": [b1, b2]},
        }
        self.assertTrue(is_unpopulated_establishing(b2))
        self.assertEqual(resolve_active_character_ids(bundle, b1), ["m"])
        self.assertEqual(resolve_active_character_ids(bundle, b2), [])

    def test_prompt_carries_ledger_locks(self) -> None:
        bundle = _bundle(camera_axis="door screen-right")
        shot = bundle["shot_plan"]["shots"][0]
        shot["story_time"], shot["time_grade"] = "s1_early", "soft morning window light"
        brief = compile_codex_production_brief(bundle, shot, "", [])
        section = {s["label"]: s["value"] for s in brief["sections"]}["Scene continuity ledger"]
        self.assertIn("MUST NOT SHOW: chai cups", section)
        self.assertIn("man in a blue shirt", section)
        self.assertIn("NOT yet present or already gone: waiter", section)
        self.assertIn("Camera axis: door screen-right", section)
        self.assertIn("soft morning window light", section)

    def test_prompt_stays_clean_when_ledger_is_empty(self) -> None:
        shots = [{"id": "q1", "sequence_id": "s1", "coverage": "CU", "action": "Nitya stares at the table."}]
        bundle = _bundle(shots)
        brief = compile_codex_production_brief(bundle, shots[0], "", [])
        self.assertNotIn("Scene continuity ledger", {s["label"] for s in brief["sections"]})

    def test_fake_ots_downgraded_in_composition(self) -> None:
        bundle = _bundle(location_master_plate_path="shots/s1_01/selected.png")
        shot = bundle["shot_plan"]["shots"][3]
        shot["coverage"] = "over-the-shoulder"
        brief = compile_codex_production_brief(bundle, shot, "", [])
        composition = {s["label"]: s["value"] for s in brief["sections"]}["Composition/framing"]
        self.assertIn("two-shot-rack-focus", composition)
        self.assertNotIn("over-the-shoulder /", composition)
        # Without a master plate nothing changes.
        plain = _bundle()
        plain["shot_plan"]["shots"][3]["coverage"] = "over-the-shoulder"
        brief = compile_codex_production_brief(plain, plain["shot_plan"]["shots"][3], "", [])
        composition = {s["label"]: s["value"] for s in brief["sections"]}["Composition/framing"]
        self.assertIn("over-the-shoulder", composition)


class ReferencePinningTests(_TempProject):
    def _env(self, refs: str = "2"):
        return patch.dict(os.environ, {"PREPRO_MAX_IMAGE_REFS": refs})

    def test_master_plate_is_pinned_before_tryons_and_chaining(self) -> None:
        chars = [
            {"id": "a", "name": "ANNA", "scene_count": 5, "dialogue_count": 5},
            {"id": "b", "name": "BOB", "scene_count": 5, "dialogue_count": 5},
        ]
        shots = [{
            "id": "m1", "sequence_id": "s1", "coverage": "master", "action": "ANNA and BOB sit.",
            "character_ids": ["a", "b"],
        }]
        bundle = _bundle(
            shots,
            location_master_plate_path="plates/master.png",
            wardrobe_plate_paths_by_character={"a": "plates/a.png", "b": "plates/b.png"},
        )
        bundle["bible"]["characters"] = chars
        for name, color in (("master", (10, 10, 200)), ("a", (200, 10, 10)), ("b", (10, 200, 10))):
            _png(self.assets / "plates" / f"{name}.png", color)
        with self._env("2"):
            records = image_providers.load_generation_reference_records(PROJECT, bundle, shots[0])
        roles = [r["relative_path"] for r in records]
        self.assertEqual(len(records), 2)
        self.assertIn("plates/master.png", roles)
        self.assertEqual(roles.count("plates/a.png") + roles.count("plates/b.png"), 1)
        master = next(r for r in records if r["relative_path"] == "plates/master.png")
        self.assertEqual(master["kind"], "blocking")
        self.assertIn("master plate", master["role"])

    def test_master_plate_never_starves_mapped_face_portrait(self) -> None:
        shots = [{"id": "m1", "sequence_id": "s1", "coverage": "master", "action": "ANNA sits.", "character_ids": ["a"]}]
        bundle = _bundle(shots, location_master_plate_path="plates/master.png")
        bundle["bible"]["characters"] = [
            {"id": "a", "name": "ANNA", "scene_count": 5, "dialogue_count": 5, "likeness_paths": ["likeness/a.png"]}
        ]
        _png(self.assets / "plates" / "master.png", (10, 10, 200))
        _png(self.assets / "likeness" / "a.png", (200, 10, 10))
        with self._env("1"):
            records = image_providers.load_generation_reference_records(PROJECT, bundle, shots[0])
        self.assertEqual([r["kind"] for r in records], ["identity"])

    def test_blocking_plate_still_works_as_fallback_and_escape_is_ignored(self) -> None:
        shots = [{"id": "m1", "sequence_id": "s1", "coverage": "master", "action": "x"}]
        bundle = _bundle(shots, blocking_plate_path="plates/block.png")
        _png(self.assets / "plates" / "block.png", (1, 2, 3))
        with self._env("3"):
            records = image_providers.load_generation_reference_records(PROJECT, bundle, shots[0])
        self.assertEqual([r["relative_path"] for r in records], ["plates/block.png"])
        bundle = _bundle(shots, location_master_plate_path="../outside.png")
        with self._env("3"):
            self.assertEqual(image_providers.load_generation_reference_records(PROJECT, bundle, shots[0]), [])

    def test_silent_entity_first_appearance_anchor(self) -> None:
        shots = [
            {"id": "s1_01", "sequence_id": "s1", "coverage": "establishing", "action": "A man in a blue shirt reads at a corner table."},
            {"id": "s1_02", "sequence_id": "s1", "coverage": "MS", "action": "Rain taps the window."},
            {"id": "s1_03", "sequence_id": "s1", "coverage": "MS", "action": "Steam rises from the counter."},
        ]
        bundle = _bundle(shots)
        _png(self.assets / "shots" / "s1_01" / "selected.png", (90, 30, 30))
        _png(self.assets / "shots" / "s1_02" / "selected.png", (30, 90, 30))
        with self._env("5"):
            records = image_providers.load_generation_reference_records(PROJECT, bundle, shots[2])
        paths = [r["relative_path"] for r in records]
        self.assertEqual(paths[0], "shots/s1_02/selected.png")  # preceding beat stays first
        self.assertIn("immediately preceding beat", records[0]["role"])
        self.assertEqual(paths[1], "shots/s1_01/selected.png")
        self.assertIn("silent recurring-entity first-appearance anchor for man in a blue shirt", records[1]["role"])

    def test_no_silent_anchor_after_entity_exits(self) -> None:
        shots = [
            {"id": "s1_01", "sequence_id": "s1", "coverage": "establishing", "action": "A man in a blue shirt reads."},
            {"id": "s1_02", "sequence_id": "s1", "coverage": "MS", "action": "The man in a blue shirt leaves."},
            {"id": "s1_03", "sequence_id": "s1", "coverage": "MS", "action": "Steam rises."},
        ]
        _png(self.assets / "shots" / "s1_01" / "selected.png", (90, 30, 30))
        with self._env("5"):
            records = image_providers.load_generation_reference_records(PROJECT, _bundle(shots), shots[2])
        self.assertFalse(any("silent recurring-entity" in r["role"] for r in records))


if __name__ == "__main__":
    unittest.main()
