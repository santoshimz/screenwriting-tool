"""Regression coverage for storyboard, motion and export workflows."""
from __future__ import annotations

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from storyboard import character_profiles as profiles, cost_audit
from storyboard import generation_pipeline as pipeline, prepro_compute as compute
from storyboard import image_providers, motion_jobs, motion_pipeline, prepro_store as store
from storyboard import prepro_video, routes, wardrobe

PID = "review-project"


def portrait(root: Path, revision: str, summary: str) -> dict:
    rel = f"profiles/a/{revision}/front.png"
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.effect_noise((160, 160), 50).save(path)
    return {
        "mode": "script_to_face",
        "status": "pending_review",
        "revision": revision,
        "views": {"front": {"path": rel, "sha256": sha256(path.read_bytes()).hexdigest()}},
        "spec": {"summary": summary},
    }


def cast(profile: dict) -> dict:
    return {"bible": {"characters": [{"id": "a", "name": "ANNA", "profile": profile}]}}


class StoryboardWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        draft_patch = patch.object(store, "DRAFT_DIR", Path(self._tmp.name))
        draft_patch.start()
        self.addCleanup(draft_patch.stop)
        env_patch = patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1"})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        self.root = store.assets_dir(PID)
        self.root.mkdir(parents=True, exist_ok=True)

    def test_unpriced_video_stops_next_beat(self) -> None:
        def render(*args, **kwargs):
            cost_audit.record_call(provider="seedance", endpoint="contents.generations.tasks",
                                   model="seedance", status="completed", usage={})

        with (
            patch.object(motion_jobs, "enqueue"),
            patch.object(motion_pipeline, "estimate", return_value={"totals": {"estimated_usd": 1}}),
            patch.object(motion_pipeline, "render_beat", side_effect=render) as paid,
        ):
            job = motion_jobs.create_job(PID, ["a", "b"], max_usd=1)
            result = motion_jobs.run_job(PID, job["job_id"])
        self.assertEqual(paid.call_count, 1)
        self.assertEqual(result["status"], "budget_stopped")
        self.assertEqual(result["done"], ["a"])

    def test_multilingual_cast_has_distinct_checks(self) -> None:
        names = ["राम", "सीता", "రాము", "సీత", "A-B", "A B"]
        chars = [{"id": "char_" + routes._character_slug(name), "name": name,
                  "likeness_paths": ["image.png"]} for name in names]
        self.assertEqual(len({c["id"] for c in chars}), len(names))
        items = compute.build_verify_checklist({"id": "sh1"}, None, chars, [])
        self.assertEqual(len({i["id"] for i in items if i["id"].startswith("v_like_")}), len(names))

    def test_recompute_preserves_unique_cast_ids_and_separates_legacy_collisions(self) -> None:
        draft = {"beats": [{"elements": [
            {"type": "scene", "text": "INT. CAFE - DAY"},
            {"type": "character", "text": "राम"}, {"type": "dialogue", "text": "Hello"},
            {"type": "character", "text": "सीता"}, {"type": "dialogue", "text": "Bye"},
        ]}]}
        old = [{"name": "राम", "id": "char_x"}]
        stable = compute.compute_from_draft(draft, existing_cast=old)
        ids = {c["name"]: c["id"] for c in stable["bible"]["characters"]}
        self.assertEqual(ids["राम"], "char_x")
        self.assertNotEqual(ids["सीता"], "char_x")
        old.append({"name": "सीता", "id": "char_x"})
        with patch.object(pipeline, "read_bundle", return_value={"bible": {"characters": old}}):
            with self.assertRaisesRegex(image_providers.ImageProviderError, "Recompute"):
                pipeline.generate_one_shot(PID, "sh1")
        repaired = compute.compute_from_draft(draft, existing_cast=old)
        repaired_ids = {c["id"] for c in repaired["bible"]["characters"]}
        self.assertNotIn("char_x", repaired_ids)
        self.assertEqual(len(repaired_ids), 2)
        self.assertEqual(set(repaired["sequences"]["sequences"][0]["character_ids"]), repaired_ids)

    def test_missing_actor_authority_blocks_pass_and_retry(self) -> None:
        chars = [{"id": cid, "name": name, "likeness_paths": [cid + ".png"]}
                 for cid, name in zip("ab", ["ANNA", "BOB"])]
        for cid in "ab":
            Image.effect_noise((160, 160), 50).save(self.root / (cid + ".png"))
        shot = {"id": "sh1", "sequence_id": "s1", "coverage": "master",
                "action": "ANNA and BOB sit.", "character_ids": ["a", "b"]}
        bundle = {"bible": {"characters": chars}, "sequences": {"sequences": [{"id": "s1"}]},
                  "shot_plan": {"shots": [shot]}}
        checks = pipeline._scope_checklist_to_active_cast(
            compute.build_verify_checklist(shot, None, chars, []), bundle, ["a", "b"], PID
        )
        with patch.dict(os.environ, {"PREPRO_MAX_IMAGE_REFS": "1"}):
            refs = image_providers.load_generation_reference_records(
                PID, bundle, shot, {"active_character_ids": ["a", "b"]}
            )
        self.assertEqual([r["character_id"] for r in refs], ["a"])
        results = [{**i, "pass": True} for i in checks if i.get("character_id")]
        pipeline._check_identity_evidence(results, refs)
        self.assertEqual({i["character_id"]: i["pass"] for i in results}, {"a": True, "b": None})
        meta = {"status": "completed", "reference_roles": [r["role"] for r in refs]}
        self.assertEqual(pipeline._verification_non_retry_reason(results, meta), "likeness_reference_missing")

    def test_rejected_retry_retains_caption_evidence_for_selected_pixels_only(self) -> None:
        bundle = compute.compute_from_draft({"beats": [{"elements": [
            {"type": "scene", "text": "INT. CAFE - DAY"},
            {"type": "character", "text": "ANNA"}, {"type": "dialogue", "text": "Hello"},
        ]}]})
        shot = bundle["shot_plan"]["shots"][0]
        sid = shot["id"]
        selected = self.root / "shots" / sid / "selected.png"
        selected.parent.mkdir(parents=True)
        Image.effect_noise((320, 180), 40).save(selected)
        bundle["verify"]["by_shot"][sid] = {
            "accepted": True, "items": [{"category": "dialogue_text", "pass": True}]
        }
        store.write_bundle(PID, bundle)
        candidate = self.root / "candidate.png"
        Image.effect_noise((320, 180), 50).save(candidate)
        with patch.object(pipeline, "generate_with_fallback", return_value=(candidate.read_bytes(), "openai", [])):
            for _ in range(2):
                report = pipeline.generate_one_shot(PID, sid, max_attempts=1)
                self.assertFalse(report["accepted"])
                bundle = store.read_bundle(PID)
                self.assertEqual(routes._animatic_dialogue(bundle, shot), [])
                self.assertTrue(routes._has_verified_drawn_dialogue(bundle, shot, selected))
        selected.write_bytes(b"replacement")
        self.assertFalse(routes._has_verified_drawn_dialogue(bundle, shot, selected))

    def test_script_changes_block_pending_approval(self) -> None:
        bundle = {"bible": {"characters": [{"name": "ANNA", "id": "a", "notes": "blue eyes"}]}}
        with patch.object(profiles, "verify_profile_view", return_value=(True, {"status": "completed"})):
            bundle, _ = profiles.generate_character_profile(PID, bundle, "a", views=["front"])
        character = bundle["bible"]["characters"][0]
        character["notes"] = "brown eyes"
        with self.assertRaisesRegex(ValueError, "script inputs"):
            profiles.approve_character_profile(PID, bundle, "a")
        character["notes"] = "blue eyes"
        approved, _ = profiles.approve_character_profile(PID, bundle, "a")
        self.assertTrue(profiles.has_approved_profile(PID, approved["bible"]["characters"][0]))

    def test_motion_stops_when_spending_cannot_be_recorded(self) -> None:
        with (
            patch.object(motion_jobs, "enqueue"),
            patch.object(motion_pipeline, "estimate", return_value={"totals": {"estimated_usd": 1}}),
            patch.object(
                motion_pipeline,
                "render_beat",
                side_effect=[cost_audit.AuditPersistenceError("disk"), {}],
            ) as render,
        ):
            job = motion_jobs.create_job(PID, ["a", "b"], max_usd=1)
            motion_jobs.run_job(PID, job["job_id"])
            saved = motion_jobs.read_job(PID, job["job_id"])
            self.assertEqual(saved["status"], "failed")
            self.assertIn("a", saved["failed"])
            self.assertEqual(render.call_count, 1)

    def test_delete_failure_keeps_approved_pixels(self) -> None:
        profile = portrait(self.root, "a" * 32, "First")
        bundle, _ = profiles.approve_character_profile(PID, cast(profile), "a")
        store.write_bundle(PID, bundle)
        with (
            patch.object(routes, "_require_project_id", return_value=PID),
            patch.object(store, "write_bundle", side_effect=OSError("simulated write failure")),
            self.assertRaises(OSError),
        ):
            routes.api_prepro_character_profile_delete(project_id=PID, character_id="a")
        saved = store.read_bundle(PID)["bible"]["characters"][0]
        self.assertTrue(profiles.has_approved_profile(PID, saved))

    def test_auto_description_tracks_new_approval(self) -> None:
        bundle = cast(portrait(self.root, "a" * 32, "Blue eyes"))
        bundle, _ = profiles.approve_character_profile(PID, bundle, "a")
        replacement = portrait(self.root, "b" * 32, "Brown eyes")
        replacement["previous_approved"] = bundle["bible"]["characters"][0]["profile"]
        bundle["bible"]["characters"][0]["profile"] = replacement
        bundle, _ = profiles.approve_character_profile(PID, bundle, "a")
        self.assertEqual(bundle["bible"]["characters"][0].get("visual_desc"), "Brown eyes")

    def test_changed_portrait_is_not_approved_as_reviewed(self) -> None:
        profile = portrait(self.root, "a" * 32, "Portrait")
        path = self.root / profile["views"]["front"]["path"]
        Image.effect_noise((160, 160), 100).save(path)
        with self.assertRaisesRegex(ValueError, "changed"):
            profiles.approve_character_profile(PID, cast(profile), "a")

    def test_one_face_each_before_second_angles(self) -> None:
        with patch.dict(
            os.environ,
            {"PREPRO_MAX_IMAGE_REFS": "2", "PREPRO_MAX_LIKENESS_REFS_PER_CHAR": "2"},
        ):
            for name in ("a1", "a2", "b1"):
                Image.effect_noise((128, 128), 40).save(self.root / f"{name}.png")
            shot = {
                "id": "sh1",
                "sequence_id": "s1",
                "coverage": "master",
                "action": "ANNA and BOB sit.",
                "character_ids": ["a", "b"],
            }
            bundle = {
                "bible": {
                    "characters": [
                        {"id": "a", "name": "ANNA", "likeness_paths": ["missing.png", "a1.png", "a2.png"]},
                        {"id": "b", "name": "BOB", "likeness_paths": ["b1.png"]},
                    ]
                },
                "sequences": {"sequences": [{"id": "s1"}]},
                "shot_plan": {"shots": [shot]},
            }
            refs = image_providers.load_generation_reference_records(
                PID, bundle, shot, {"active_character_ids": ["a", "b"]}
            )
            self.assertEqual({r["relative_path"] for r in refs}, {"a1.png", "b1.png"})

    def test_gemini_empty_usage_is_not_exact(self) -> None:
        usage = image_providers._gemini_usage_dict({})
        cost = cost_audit._image_cost("gemini-2.5-flash-image", usage, {})
        self.assertFalse(cost["exact"])

    def test_gemini_mixed_output_cost_is_partial(self) -> None:
        usage = image_providers._gemini_usage_dict(
            {
                "promptTokenCount": 10,
                "candidatesTokenCount": 100,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}],
                "candidatesTokensDetails": [
                    {"modality": "IMAGE", "tokenCount": 90},
                    {"modality": "TEXT", "tokenCount": 10},
                ],
            }
        )
        self.assertFalse(cost_audit._image_cost("gemini-2.5-flash-image", usage, {})["exact"])

    def test_gemini_cached_tokens_not_exact_and_lowercase_modality_accepted(self) -> None:
        cached_usage = image_providers._gemini_usage_dict(
            {
                "promptTokenCount": 100,
                "cachedContentTokenCount": 50,
                "candidatesTokenCount": 200,
                "totalTokenCount": 300,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 100}],
                "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 200}],
            }
        )
        self.assertFalse(cost_audit._image_cost("gemini-2.5-flash-image", cached_usage, {})["exact"])

        lower_modality_usage = image_providers._gemini_usage_dict(
            {
                "promptTokenCount": 100,
                "candidatesTokenCount": 200,
                "totalTokenCount": 300,
                "promptTokensDetails": [{"modality": "text", "tokenCount": 100}],
                "candidatesTokensDetails": [{"modality": "image", "tokenCount": 200}],
            }
        )
        self.assertTrue(cost_audit._image_cost("gemini-2.5-flash-image", lower_modality_usage, {})["exact"])

    def test_no_photo_anchoring_claim_when_provider_cannot_receive_photos(self) -> None:
        photo = self.root / "face.png"
        Image.effect_noise((160, 160), 50).save(photo)
        bundle = {"bible": {"characters": [{"id": "a", "name": "ANNA", "likeness_paths": ["face.png"]}]}}
        env = {"PREPRO_IMAGE_FALLBACK_CHAIN": "pollinations", "SCRIPTBOX_OFFLINE": "0", "PREPRO_LLM_PROVIDER": "openai"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch("urllib.request.urlopen") as fetch,
            patch.object(profiles, "verify_profile_view", return_value=(False, {"status": "unavailable"})),
        ):
            fetch.return_value.__enter__.return_value.read.return_value = photo.read_bytes()
            with self.assertRaisesRegex(image_providers.ImageProviderError, "required references"):
                profiles.generate_character_profile(PID, bundle, "a", views=["front"], provider="pollinations")
            fetch.assert_not_called()

    def test_text_only_fallback_still_works_when_references_are_optional(self) -> None:
        photo = self.root / "still.png"
        Image.effect_noise((160, 160), 50).save(photo)
        png_bytes = photo.read_bytes()
        env = {"PREPRO_IMAGE_FALLBACK_CHAIN": "pollinations", "SCRIPTBOX_OFFLINE": "0"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(image_providers.PollinationsProvider, "generate", return_value=png_bytes) as gen,
            patch.object(image_providers, "record_call"),
        ):
            out, used, _ = image_providers.generate_with_fallback(
                "A rainy street", [png_bytes], preferred="pollinations", allow_cursor=False
            )
            self.assertEqual(used, "pollinations")
            self.assertEqual(out, png_bytes)
            gen.assert_called_once()

            with self.assertRaisesRegex(image_providers.ImageProviderError, "required references"):
                image_providers.generate_with_fallback(
                    "A rainy street",
                    [png_bytes],
                    preferred="pollinations",
                    allow_cursor=False,
                    require_references=True,
                )

    def test_wardrobe_tryon_requires_references_and_honors_selected_model(self) -> None:
        photo = self.root / "face.png"
        garment = self.root / "shirt.png"
        Image.effect_noise((160, 160), 50).save(photo)
        Image.effect_noise((160, 160), 70).save(garment)
        bundle = {
            "aesthetic": {"selected_image_model": "gemini"},
            "bible": {"characters": [{"id": "a", "name": "ANNA", "likeness_paths": ["face.png"]}]},
            "sequences": {
                "sequences": [
                    {
                        "id": "s1",
                        "character_ids": ["a"],
                        "wardrobe_assignments": {"a": {"wardrobe_id": "w1", "layer_variation": ""}},
                    }
                ]
            },
            "wardrobe": {
                "schema_version": "screenplay-wardrobe-v1",
                "items": [{"id": "w1", "name": "Blue Shirt", "garment_description": "blue shirt", "image_path": "shirt.png"}],
                "tryons": [],
            },
        }
        with patch.object(
            image_providers, "generate_with_fallback", return_value=(garment.read_bytes(), "gemini", [])
        ) as gen:
            wardrobe.generate_item_image(PID, bundle, "w1", force=True)
            self.assertEqual(gen.call_args.kwargs["preferred"], "gemini")

            wardrobe.generate_tryon_image(PID, bundle, "s1", "a", force=True)
            self.assertEqual(gen.call_args.kwargs["preferred"], "gemini")
            self.assertTrue(gen.call_args.kwargs["require_references"])

    def test_concurrent_scene_exports_keep_separate_lists(self) -> None:
        first_ready, second_ready = Event(), Event()
        inputs: dict[str, str] = {}

        def capture(cmd, **kwargs):
            manifest = Path(cmd[cmd.index("-i") + 1])
            output = Path(cmd[-1])
            if output.stem == "A":
                first_ready.set()
                self.assertTrue(second_ready.wait(5))
            else:
                second_ready.set()
            inputs[output.stem] = manifest.read_text().splitlines()[0]
            output.touch()
            return SimpleNamespace(returncode=0)

        with (
            patch.object(prepro_video.subprocess, "run", side_effect=capture),
            patch.object(prepro_video, "_resolve_ffmpeg", return_value="ffmpeg"),
            ThreadPoolExecutor(2) as pool,
        ):
            first = pool.submit(prepro_video.stitch_frames, [self.root / "A.jpg"], self.root / "A.mp4", [1])
            self.assertTrue(first_ready.wait(5))
            prepro_video.stitch_frames([self.root / "B.jpg"], self.root / "B.mp4", [1])
            first.result()
        self.assertIn("A.jpg", inputs["A"])
        self.assertIn("B.jpg", inputs["B"])

    def test_failed_export_keeps_previous_video(self) -> None:
        output = self.root / "existing.mp4"
        output.write_bytes(b"previous export")

        def fail(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"partial")
            return SimpleNamespace(returncode=1, stderr="encoding failed")

        with (
            patch.object(prepro_video.subprocess, "run", side_effect=fail),
            patch.object(prepro_video, "_resolve_ffmpeg", return_value="ffmpeg"),
            self.assertRaisesRegex(RuntimeError, "encoding failed"),
        ):
            prepro_video.stitch_frames([self.root / "frame.jpg"], output, [1])
        self.assertEqual(output.read_bytes(), b"previous export")

    def test_verified_drawn_dialogue_skips_action_silent_beat_strip(self) -> None:
        still = self.root / "shots" / "sh1" / "selected.png"
        still.parent.mkdir(parents=True, exist_ok=True)
        Image.effect_noise((320, 180), 40).save(still)
        bundle = {
            "aesthetic": {"style_template_id": "96"},
            "sequences": {"sequences": [{"id": "s1", "scene_heading": "INT. CAFE - DAY"}]},
            "shot_plan": {
                "shots": [
                    {
                        "id": "sh1",
                        "sequence_id": "s1",
                        "action": "Anna leans forward.",
                        "speaker": "ANNA",
                        "dialogue": "Hello there.",
                        "dialogue_turns": [{"speaker": "ANNA", "text": "Hello there."}],
                        "duration_s": 3.0,
                    }
                ]
            },
            "verify": {
                "by_shot": {
                    "sh1": {
                        "accepted": True,
                        "items": [{"id": "v_text", "category": "dialogue_text", "pass": True}],
                    }
                }
            },
        }
        store.write_bundle(PID, bundle)
        recorded: dict[str, object] = {}

        def fake_compose(image_path, script_lines, out_path, **kwargs):
            recorded["script_lines"] = list(script_lines)
            recorded["action_text"] = kwargs.get("action_text")
            recorded["dialogue_turns"] = kwargs.get("dialogue_turns")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"jpg")
            return out_path

        def fake_stitch(frames, out_mp4, durations):
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            out_mp4.write_bytes(b"mp4")
            return out_mp4

        with (
            patch.object(routes, "_require_project_id", return_value=PID),
            patch("storyboard.generation_policy.still_has_drawn_dialogue", return_value=True),
            patch.object(prepro_video, "compose_frame", side_effect=fake_compose),
            patch.object(prepro_video, "stitch_frames", side_effect=fake_stitch),
        ):
            routes.api_prepro_assemble(project_id=PID, body=routes.AssembleBody(sequence_id="s1"))
        self.assertEqual(recorded["script_lines"], [])
        self.assertEqual(recorded["action_text"], "")
        self.assertIsNone(recorded["dialogue_turns"])

    def test_libass_caption_styles_action_and_speaker_separately(self) -> None:
        bg = self.root / "bg.jpg"
        out = self.root / "out.jpg"
        Image.new("RGB", (320, 180), (10, 12, 16)).save(bg)
        captured_ass: list[str] = []

        def fake_run(cmd, cwd=None, **kwargs):
            captured_ass.append((Path(cwd) / "caption.ass").read_text(encoding="utf-8"))
            Path(cmd[-1]).write_bytes(b"jpg")
            return SimpleNamespace(returncode=0)

        with (
            patch.object(prepro_video, "_resolve_ffmpeg", return_value="ffmpeg"),
            patch.object(prepro_video.subprocess, "run", side_effect=fake_run),
        ):
            ok = prepro_video._burn_caption_with_libass(
                bg,
                ["Short action", "ANNA: నమస్కారం"],
                out,
                width=1280,
                height=720,
                image_height=536,
                action_text="Short action",
                dialogue_turns=[("ANNA", "నమస్కారం")],
            )
        self.assertTrue(ok)
        self.assertEqual(len(captured_ass), 1)
        self.assertIn(r"{\c&HC2AA9A&\i1}Short action{\r}", captured_ass[0])
        self.assertIn(r"{\c&H7BCFF0&\b1}ANNA:{\r} నమస్కారం", captured_ass[0])

    def test_assemble_does_not_hold_project_write_lock_during_ffmpeg(self) -> None:
        still = self.root / "shots" / "sh1" / "selected.png"
        still.parent.mkdir(parents=True, exist_ok=True)
        Image.effect_noise((320, 180), 40).save(still)
        bundle = {
            "aesthetic": {},
            "sequences": {"sequences": [{"id": "s1", "scene_heading": "INT. CAFE - DAY"}]},
            "shot_plan": {"shots": [{"id": "sh1", "sequence_id": "s1", "action": "Anna enters.", "duration_s": 2.0}]},
        }
        store.write_bundle(PID, bundle)
        in_stitch, release_stitch = Event(), Event()

        def slow_stitch(frames, out_mp4, durations):
            in_stitch.set()
            self.assertTrue(release_stitch.wait(5))
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            out_mp4.write_bytes(b"mp4")
            return out_mp4

        with (
            patch.object(routes, "_require_project_id", return_value=PID),
            patch.object(prepro_video, "stitch_frames", side_effect=slow_stitch),
            ThreadPoolExecutor(1) as pool,
        ):
            future = pool.submit(
                routes.api_prepro_assemble,
                project_id=PID,
                body=routes.AssembleBody(sequence_id="s1"),
            )
            self.assertTrue(in_stitch.wait(5))
            acquired = store.project_write_lock(PID).acquire(blocking=False)
            if acquired:
                store.project_write_lock(PID).release()
            release_stitch.set()
            result = future.result()
        self.assertTrue(acquired)
        self.assertTrue(result["ok"])

    def test_changed_approved_portrait_is_excluded(self) -> None:
        profile = portrait(self.root, "a" * 32, "First")
        bundle, _ = profiles.approve_character_profile(PID, cast(profile), "a")
        path = self.root / profile["views"]["front"]["path"]
        Image.effect_noise((160, 160), 100).save(path)
        character = bundle["bible"]["characters"][0]
        self.assertFalse(profiles.has_approved_profile(PID, character))
        self.assertIsNone(profiles.select_character_profile_view(PID, character, {}))

    def test_deletion_preserves_only_manual_description(self) -> None:
        for manual in (False, True):
            with self.subTest(manual=manual):
                bundle, _ = profiles.approve_character_profile(
                    PID, cast(portrait(self.root, "a" * 32, "Auto")), "a"
                )
                if manual:
                    bundle["bible"]["characters"][0]["visual_desc"] = "Manual"
                bundle = profiles.delete_character_profile(PID, bundle, "a")
                self.assertEqual(bundle["bible"]["characters"][0]["visual_desc"], "Manual" if manual else "")


if __name__ == "__main__":
    unittest.main()
