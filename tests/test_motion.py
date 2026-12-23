from __future__ import annotations

import io
import json
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from storyboard import audio_mix, motion_jobs, motion_pipeline, motion_store
from storyboard.cost_audit import audit_scope, build_report, start_run
from storyboard.http_client import HttpError, HttpResponse
from storyboard.prepro_store import assets_dir, write_bundle
from storyboard.video_prompt_compiler import clip_duration, compile_video_prompt, motion_rules, select_audio_mode
from storyboard.video_providers import SeedanceArkProvider, VideoProviderError, VideoRequest

PID = "midnight-run-motion"
HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
STOCK = {"source": "stock", "elevenlabs_voice_id": "stockVoice123"}


def demo_bundle(with_voices: bool = True) -> dict:
    maya = {"id": "maya", "name": "MAYA", "aliases": [], "costume_lock": "a yellow rain slicker. Hood down."}
    leo = {"id": "leo", "name": "LEO", "aliases": [], "costume_lock": "a grey wool overcoat"}
    if with_voices:
        maya["voice"], leo["voice"] = dict(STOCK), dict(STOCK)
    beat = {"sequence_id": "seq_01", "location_id": "loc_diner"}
    return {
        "bible": {"characters": [maya, leo], "locations": [{"id": "loc_diner", "name": "ALL-NIGHT DINER", "int_ext": "INT"}]},
        "sequences": {"sequences": [{"id": "seq_01", "scene_heading": "INT. ALL-NIGHT DINER - NIGHT", "tod": "NIGHT",
                                     "location_id": "loc_diner", "character_ids": ["maya", "leo"]}]},
        "shot_plan": {"shots": [
            {**beat, "id": "beat_001", "action": "MAYA slides into the corner booth.", "shot_size": "MS", "character_ids": ["maya"]},
            {**beat, "id": "beat_002", "action": "", "speaker": "MAYA", "dialogue": "You came back.", "shot_size": "CU",
             "character_ids": ["maya"]},
            {**beat, "id": "beat_003", "action": "", "speaker": "LEO", "speaker_extension": "O.S.", "dialogue": "I never left.",
             "shot_size": "CU", "character_ids": ["maya"]},
            {**beat, "id": "beat_004", "action": "", "speaker": "LEO", "dialogue": "Order the pie.", "shot_size": "WS",
             "character_ids": ["maya", "leo"]},
        ]},
    }


def shot(bundle: dict, sid: str) -> dict:
    return next(s for s in bundle["shot_plan"]["shots"] if s["id"] == sid)


def noise_png(path: Path, size=(640, 360)) -> None:
    rng = random.Random(7)
    img = Image.frombytes("RGB", size, bytes(rng.getrandbits(8) for _ in range(size[0] * size[1] * 3)))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


class PromptCompilerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = demo_bundle()

    def test_audio_mode_routing(self) -> None:
        b = self.bundle
        self.assertEqual(select_audio_mode(b, shot(b, "beat_001"))[0], "ambient")
        self.assertEqual(select_audio_mode(b, shot(b, "beat_002")), ("swap", "speaker on screen"))
        self.assertEqual(select_audio_mode(b, shot(b, "beat_003"))[0], "overlay")
        self.assertEqual(select_audio_mode(b, shot(b, "beat_004"))[0], "overlay")
        self.assertEqual(select_audio_mode(b, shot(b, "beat_002"), {"dialogue_language": "te"})[0], "overlay")
        self.assertEqual(select_audio_mode(b, shot(b, "beat_002"), override="native")[0], "native")
        self.assertEqual(select_audio_mode(b, shot(b, "beat_002"), {"dialogue_language": "te"}, override="swap")[0], "overlay")
        # Hindi is supported by the voice changer but not spoken by the video model, so swap cannot work.
        self.assertEqual(select_audio_mode(b, shot(b, "beat_002"), {"dialogue_language": "hi"})[0], "overlay")

    def test_lipsync_is_opt_in_and_limited_to_languages_the_video_model_speaks(self) -> None:
        b = self.bundle
        self.assertEqual(select_audio_mode(b, shot(b, "beat_002"), override="lipsync")[0], "lipsync")
        self.assertEqual(select_audio_mode(b, shot(b, "beat_003"), override="lipsync"),
                         ("overlay", "speaker is not on screen to lip-sync"))
        self.assertEqual(select_audio_mode(b, shot(b, "beat_002"), {"dialogue_language": "te"}, override="lipsync"),
                         ("overlay", "the video model cannot speak this language"))
        self.assertEqual(select_audio_mode(b, shot(b, "beat_002"), {"default_audio_mode": "lipsync"})[0], "swap")
        no_voice = demo_bundle(with_voices=False)
        self.assertEqual(select_audio_mode(no_voice, shot(no_voice, "beat_002"), override="lipsync")[0], "native")

    def test_lipsync_prompt_names_reference_assets(self) -> None:
        b = self.bundle
        prompt = compile_video_prompt(b, shot(b, "beat_002"), "lipsync", 4, reference_faces=2)["prompt"]
        self.assertTrue(prompt.startswith(motion_rules()["lipsync_reference_clause"]))
        self.assertIn("@Image2, @Image3 show the faces", prompt)
        self.assertIn("speaks in English, {You came back.}", prompt)
        self.assertIn("@Audio1", prompt)

    def test_speaker_without_voice_keeps_model_voice(self) -> None:
        b = demo_bundle(with_voices=False)
        self.assertEqual(select_audio_mode(b, shot(b, "beat_002")), ("native", "speaker has no ready voice"))

    def test_model_voice_needs_a_language_seedance_speaks(self) -> None:
        te = {"dialogue_language": "te"}
        b = demo_bundle()
        self.assertEqual(select_audio_mode(b, shot(b, "beat_002"), te, override="native")[0], "overlay")
        no_voice = demo_bundle(with_voices=False)
        self.assertEqual(select_audio_mode(no_voice, shot(no_voice, "beat_002"), te)[0], "ambient")

    def test_clean_plate_only_for_stills_with_drawn_captions(self) -> None:
        from storyboard.generation_policy import TEXT_FREE_CATEGORY, still_has_drawn_dialogue
        from storyboard.prepro_compute import build_verify_checklist

        b = demo_bundle()
        line, action = shot(b, "beat_002"), shot(b, "beat_001")
        self.assertFalse(still_has_drawn_dialogue(b, action))
        self.assertTrue(still_has_drawn_dialogue(b, line))
        legacy = {"items": [{"category": "text", "pass": True}]}
        b["verify"] = {"by_shot": {"beat_002": legacy}}
        self.assertTrue(motion_pipeline.plan_beat(b, line, {})["clean_plate"])
        checklist = build_verify_checklist(line, None, [], [])
        self.assertIn(TEXT_FREE_CATEGORY, [item["category"] for item in checklist])
        b["verify"] = {"by_shot": {"beat_002": {"items": checklist, "attempts": [{"items": checklist}], "accepted": True}}}
        self.assertFalse(motion_pipeline.plan_beat(b, line, {})["clean_plate"])
        b["verify"]["by_shot"]["beat_002"]["accepted"] = False
        self.assertTrue(motion_pipeline.plan_beat(b, line, {})["clean_plate"])

    def test_language_options_describe_support(self) -> None:
        from storyboard.video_prompt_compiler import language_options

        by_code = {row["code"]: row for row in language_options()}
        self.assertEqual((by_code["en"]["swap"], by_code["en"]["lipsync"]), (True, True))
        self.assertEqual((by_code["te"]["swap"], by_code["te"]["lipsync"]), (False, False))
        self.assertEqual((by_code["vi"]["swap"], by_code["vi"]["lipsync"]), (False, True))
        self.assertEqual(by_code["te"]["name"], "Telugu")

    def test_line_is_quoted_only_when_the_model_speaks(self) -> None:
        b = self.bundle
        swap = compile_video_prompt(b, shot(b, "beat_002"), "swap", 4)["prompt"]
        overlay = compile_video_prompt(b, shot(b, "beat_002"), "overlay", 4)["prompt"]
        self.assertIn("The person in a yellow rain slicker speaks in English, {You came back.}", swap)
        self.assertNotIn("MAYA", swap)
        self.assertNotIn("You came back", overlay)
        self.assertIn(motion_rules()["silent_speaker_clause"], overlay)
        for prompt in (swap, overlay):
            self.assertIn(motion_rules()["no_text_clause"], prompt)
            self.assertNotIn("@Audio1", prompt)
        telugu = compile_video_prompt(b, shot(b, "beat_002"), "native", 4, settings={"dialogue_language": "te"})["prompt"]
        self.assertIn("speaks in Telugu, {You came back.}", telugu)
        braces = demo_bundle()
        shot(braces, "beat_002")["dialogue"] = "Read the {note}\nnow."
        self.assertIn("{Read the (note) now.}", compile_video_prompt(braces, shot(braces, "beat_002"), "swap", 4)["prompt"])

    def test_duration_is_clamped(self) -> None:
        self.assertEqual(clip_duration({"dialogue": "Hi."}, "swap"), 4)
        self.assertEqual(clip_duration({"dialogue": "word " * 200}, "swap"), 30)
        self.assertEqual(clip_duration({"dialogue": "Hi."}, "overlay", tts_seconds=6.2), 8)
        self.assertEqual(clip_duration({"action": "x"}, "ambient"), 4)


class SeedanceProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (64, 36), "navy").save(buf, format="PNG")
        self.frame = buf.getvalue()
        self.env = patch.dict(os.environ, {"ARK_API_KEY": "test-only-key", "SCRIPTBOX_OFFLINE": ""})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()

    def test_first_frame_payload(self) -> None:
        body = SeedanceArkProvider().payload(VideoRequest(prompt="p", first_frame=self.frame, duration_s=5, safety_identifier="abc"))
        self.assertEqual(body["ratio"], "adaptive")
        self.assertEqual(body["duration"], 5)
        self.assertTrue(body["generate_audio"])
        self.assertEqual(body["content"][1]["role"], "first_frame")
        self.assertTrue(body["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_reference_payload_uses_authorised_assets(self) -> None:
        req = VideoRequest(prompt="p", first_frame=self.frame, duration_s=5, mode="reference", reference_assets=["asset-demo-01"])
        body = SeedanceArkProvider().payload(req)
        self.assertEqual(body["ratio"], "16:9")
        self.assertEqual([c["role"] for c in body["content"][1:]], ["reference_image", "reference_image"])
        self.assertEqual(body["content"][2]["image_url"]["url"], "asset://asset-demo-01")
        self.assertNotIn("audio_url", json.dumps(body))

    def test_reference_payload_carries_reference_audio(self) -> None:
        req = VideoRequest(prompt="p", first_frame=self.frame, duration_s=5, mode="reference", reference_audio=b"ID3demo")
        last = SeedanceArkProvider().payload(req)["content"][-1]
        self.assertEqual(last["role"], "reference_audio")
        self.assertEqual(last["type"], "audio_url")
        self.assertTrue(last["audio_url"]["url"].startswith("data:audio/mp3;base64,"))
        self.assertNotIn("safety_identifier", SeedanceArkProvider().payload(req))

    def test_submit_flags_moderation_errors(self) -> None:
        def reject(method, url, **_kw):
            raise HttpError(400, "Bad Request", json.dumps(
                {"error": {"code": "InputImageSensitiveContentDetected.PrivacyInformation", "message": "real person"}}).encode())

        with tempfile.TemporaryDirectory() as tmp, patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)), \
                patch("storyboard.http_client.send", reject):
            with self.assertRaises(VideoProviderError) as ctx:
                SeedanceArkProvider().submit(VideoRequest(prompt="p", first_frame=self.frame, duration_s=5))
        self.assertTrue(ctx.exception.moderation)

    def test_poll_treats_server_errors_as_running_and_reads_usage(self) -> None:
        def busy(method, url, **_kw):
            raise HttpError(503, "busy")

        with patch("storyboard.http_client.send", busy):
            self.assertEqual(SeedanceArkProvider().poll("cgt-1").status, "running")

        def done(method, url, **kw):
            self.assertEqual(kw["headers"]["Authorization"], "Bearer test-only-key")
            return HttpResponse(200, json.dumps({"id": "cgt-1", "status": "succeeded", "content": {"video_url": "https://cdn.example/v.mp4"},
                                                 "usage": {"completion_tokens": 100000}}).encode())

        with patch("storyboard.http_client.send", done):
            task = SeedanceArkProvider().poll("cgt-1")
        self.assertTrue(task.done)
        self.assertEqual(task.video_url, "https://cdn.example/v.mp4")
        self.assertEqual(task.usage["completion_tokens"], 100000)

    def test_cost_comes_from_returned_tokens(self) -> None:
        from storyboard.cost_audit import record_call

        with tempfile.TemporaryDirectory() as tmp, patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)):
            run_id = start_run(PID)["run_id"]
            with audit_scope(project_id=PID, run_id=run_id, operation="motion_video"):
                record_call(provider="seedance", endpoint="contents.generations.tasks", model="seedance", status="completed",
                            usage={"completion_tokens": 100000})
                record_call(provider="seedance", endpoint="contents.generations.tasks", model="seedance", status="error",
                            error="failed")
            totals = build_report(PID, run_id)["totals"]
        self.assertAlmostEqual(totals["reported_usd"], 1.07, places=4)


class MotionProjectCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [
            patch("storyboard.prepro_store.DRAFT_DIR", Path(self.tmp.name)),
            patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1", "SCRIPTBOX_EXECUTION_DUMPS": ""}),
            patch.object(motion_pipeline, "_sleep", lambda _s: None),
            patch.object(motion_jobs, "enqueue", lambda *_a: None),
        ]
        for p in self.patches:
            p.start()
        write_bundle(PID, demo_bundle())
        for sid in ("beat_001", "beat_002", "beat_003"):
            noise_png(assets_dir(PID) / "shots" / sid / "selected.png")

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()


class MotionEstimateTests(MotionProjectCase):
    def test_estimate_skips_beats_without_stills_and_is_free_offline(self) -> None:
        est = motion_pipeline.estimate(PID, ["beat_001", "beat_002", "beat_003", "beat_004"])
        self.assertEqual(est["missing_stills"], ["beat_004"])
        self.assertEqual([b["audio_mode"] for b in est["beats"]], ["ambient", "swap", "overlay"])
        self.assertEqual(est["totals"]["estimated_usd"], 0.0)
        with patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "", "SEEDANCE_USD_PER_SECOND_720P": "0.5"}):
            paid = motion_pipeline.estimate(PID, ["beat_001"])
        self.assertAlmostEqual(paid["totals"]["video_usd"], 0.5 * paid["totals"]["seconds"])


class MotionJobTests(MotionProjectCase):
    def test_concurrent_requests_reserve_only_one_job(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        start = Barrier(6)

        def submit(_):
            start.wait(timeout=5)
            try:
                return motion_jobs.create_job(PID, ["beat_001"])
            except RuntimeError as exc:
                self.assertIn("already running", str(exc))
                return None

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(submit, range(6)))
        self.assertEqual(sum(job is not None for job in results), 1)
        self.assertEqual(len(motion_jobs.list_jobs(PID)), 1)

    def test_malformed_environment_budget_does_not_enable_spending(self) -> None:
        with patch.dict(os.environ, {"PREPRO_MOTION_MAX_USD_PER_RUN": "invalid"}):
            self.assertEqual(motion_jobs.env_max_usd(), 0.0)

    def test_invalid_estimates_stop_before_render(self) -> None:
        for cost in (RuntimeError("unavailable"), -1.0, float("nan"), float("inf")):
            with self.subTest(cost=cost), patch.object(motion_pipeline, "estimate") as estimate, \
                    patch.object(motion_pipeline, "render_beat") as render:
                job = motion_jobs.create_job(PID, ["beat_001"], max_usd=1.0)
                if isinstance(cost, Exception):
                    estimate.side_effect = cost
                else:
                    estimate.return_value = {"totals": {"estimated_usd": cost}}
                out = motion_jobs.run_job(PID, job["job_id"])
                self.assertEqual(out["status"], "budget_stopped")
                render.assert_not_called()

    def test_invalid_caps_are_rejected_before_enqueue(self) -> None:
        for cap in (-1.0, float("nan"), float("inf")):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                motion_jobs.create_job(PID, ["beat_001"], max_usd=cap)


    def test_budget_stops_before_overspending(self) -> None:
        job = motion_jobs.create_job(PID, ["beat_001", "beat_002"], max_usd=1.0, estimate_usd=2.0)
        with patch.object(motion_pipeline, "estimate", lambda _p, _b: {"totals": {"estimated_usd": 5.0}}), \
                patch.object(motion_pipeline, "render_beat") as render:
            out = motion_jobs.run_job(PID, job["job_id"])
        self.assertEqual(out["status"], "budget_stopped")
        render.assert_not_called()

    def test_cancel_before_start_renders_nothing(self) -> None:
        job = motion_jobs.create_job(PID, ["beat_001"])
        motion_jobs.cancel_job(PID, job["job_id"])
        with patch.object(motion_pipeline, "render_beat") as render:
            out = motion_jobs.run_job(PID, job["job_id"])
        self.assertEqual(out["status"], "cancelled")
        render.assert_not_called()

    def test_one_active_job_per_project_and_failures_do_not_stop_the_scene(self) -> None:
        job = motion_jobs.create_job(PID, ["beat_001", "beat_002"])
        with self.assertRaises(RuntimeError):
            motion_jobs.create_job(PID, ["beat_003"])

        def render(_pid, beat_id, **_kw):
            if beat_id == "beat_001":
                raise motion_pipeline.MotionError("provider said no")
            return {}

        with patch.object(motion_pipeline, "render_beat", render):
            out = motion_jobs.run_job(PID, job["job_id"])
        self.assertEqual(out["status"], "completed_with_errors")
        self.assertEqual(out["done"], ["beat_002"])
        self.assertIn("beat_001", out["failed"])
        self.assertIsNone(motion_jobs.active_job(PID))


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
class TimelineEditTests(MotionProjectCase):
    def test_speech_spans_find_the_spoken_part(self) -> None:
        path = Path(self.tmp.name) / "tone.wav"
        audio_mix.ffmpeg("-f", "lavfi", "-i", "aevalsrc='if(between(t,1,2),0.3*sin(2*PI*220*t),0)':s=44100:d=3", str(path))
        spans = audio_mix.speech_spans(path)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 1.0, delta=0.1)
        self.assertAlmostEqual(spans[0][1], 2.0, delta=0.1)

    def test_edits_remix_locally_and_drive_the_cut(self) -> None:
        from storyboard import motion_edit

        motion_pipeline.render_beat(PID, "beat_002", auto_approve=True)
        motion_pipeline.render_beat(PID, "beat_003")
        rows = {r["beat_id"]: r for r in motion_edit.timeline(PID, "seq_01")["beats"]}
        overlay = rows["beat_003"]
        self.assertEqual((overlay["kind"], overlay["mode"], overlay["remixable"]), ("clip", "overlay", True))
        self.assertTrue(overlay["voice_url"])
        self.assertAlmostEqual(overlay["speech_window"][0], 0.4, delta=0.1)
        self.assertEqual(rows["beat_004"]["kind"], "empty")
        self.assertEqual(rows["beat_002"]["start_s"], rows["beat_001"]["start_s"] + rows["beat_001"]["length_s"])

        record = motion_edit.save_edit(PID, "beat_003", {"voice_offset_s": 1.0, "duck": "mute", "trim_in_s": 0.3,
                                                         "subtitles": "custom", "sub_start_s": 1.0, "sub_end_s": 2.5})
        self.assertAlmostEqual(record["speech_window"][0], 1.0, delta=0.1)
        self.assertEqual(record["mixed_with"]["duck"], "mute")

        approved = assets_dir(PID) / "shots" / "beat_002" / "video" / "selected.mp4"
        before = approved.read_bytes()
        motion_edit.save_edit(PID, "beat_002", {"voice_gain_db": -6})
        self.assertNotEqual(approved.read_bytes(), before)

        with self.assertRaises(motion_edit.EditError):
            motion_edit.save_edit(PID, "beat_003", {"duck": "loud"})
        with self.assertRaises(motion_edit.EditError):
            motion_edit.save_edit(PID, "beat_003", {"trim_in_s": 99})
        motion_store.update_shot(PID, "beat_001", status="rendering")
        with self.assertRaises(motion_edit.EditError):
            motion_edit.save_edit(PID, "beat_001", {"trim_in_s": 0.5})
        motion_store.update_shot(PID, "beat_001", status="")

        out = motion_pipeline.assemble_motion(PID, "seq_01")
        part = next(p for p in out["parts"] if p["beat_id"] == "beat_003")
        self.assertEqual(part["trim"], [0.3, 0.0])
        self.assertEqual(part["subtitle_window"], [1.0, 2.5])

        motion_edit.save_edit(PID, "beat_003", {}, reset=True)
        self.assertEqual(motion_store.shot_record(PID, "beat_003")["edit"], {})


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
class OfflineRenderTests(MotionProjectCase):
    def test_render_each_mode_and_assemble_with_audio(self) -> None:
        for sid in ("beat_001", "beat_002", "beat_003"):
            record = motion_pipeline.render_beat(PID, sid, auto_approve=(sid == "beat_002"))
            self.assertIn(record["status"], ("ready", "approved"))
            clip = assets_dir(PID) / record["clip_path"]
            info = audio_mix.media_info(clip)
            self.assertTrue(info["has_video"] and info["has_audio"], sid)
            self.assertGreaterEqual(info["duration_s"], 3.9, sid)
            receipt = json.loads((motion_pipeline.video_dir(PID, sid) / "receipts" / "attempt_01.json").read_text())
            self.assertEqual(receipt["plan"]["audio_mode"], record["audio_mode"])
        records = motion_store.read_motion(PID)["by_shot"]
        self.assertEqual(records["beat_002"]["status"], "approved")
        self.assertEqual(records["beat_003"]["audio_mode"], "overlay")
        self.assertTrue((assets_dir(PID) / "shots" / "beat_003" / "video" / "speech.mp3").is_file())
        self.assertTrue((assets_dir(PID) / "shots" / "beat_002" / "clean.png").is_file())

        out = motion_pipeline.assemble_motion(PID, "seq_01")
        self.assertEqual((out["clips"], out["stills"]), (3, 0))
        final = audio_mix.media_info(assets_dir(PID) / out["video"])
        self.assertTrue(final["has_audio"])
        self.assertGreater(final["duration_s"], 11.5)

    def test_moderation_rejection_retries_with_authorised_assets(self) -> None:
        from storyboard.prepro_store import read_bundle
        from storyboard.video_providers import OfflineVideoProvider

        bundle = read_bundle(PID)
        bundle["bible"]["characters"][0]["seedance_assets"] = {"face": ["asset-demo-01"]}
        write_bundle(PID, bundle)
        seen: list[tuple[str, list[str]]] = []

        class Picky(OfflineVideoProvider):
            def submit(self, req):
                seen.append((req.mode, list(req.reference_assets)))
                if req.mode == "first_frame":
                    raise VideoProviderError("real person detected", moderation=True)
                return super().submit(req)

        record = motion_pipeline.render_beat(PID, "beat_002", provider=Picky())
        self.assertEqual(record["request_mode"], "reference")
        self.assertEqual(seen, [("first_frame", []), ("reference", ["asset-demo-01"])])

    def test_moderation_rejection_without_assets_fails_the_beat(self) -> None:
        from storyboard.video_providers import OfflineVideoProvider

        class Picky(OfflineVideoProvider):
            def submit(self, req):
                raise VideoProviderError("real person detected", moderation=True)

        with self.assertRaises(VideoProviderError):
            motion_pipeline.render_beat(PID, "beat_002", provider=Picky())
        rec = motion_store.shot_record(PID, "beat_002")
        self.assertEqual(rec["status"], "failed")
        self.assertIn("real person", rec["error"])

    def test_lipsync_sends_the_character_speech_as_reference_audio(self) -> None:
        from storyboard.video_providers import OfflineVideoProvider

        seen: list = []

        class Recording(OfflineVideoProvider):
            def submit(self, req):
                seen.append(req)
                return super().submit(req)

        motion_store.update_shot(PID, "beat_002", audio_mode_override="lipsync")
        record = motion_pipeline.render_beat(PID, "beat_002", provider=Recording())
        self.assertEqual((record["audio_mode"], record["request_mode"]), ("lipsync", "reference"))
        self.assertEqual(seen[0].mode, "reference")
        ref = motion_pipeline.video_dir(PID, "beat_002") / "work_01" / "reference_audio.mp3"
        self.assertEqual(seen[0].reference_audio, ref.read_bytes())
        self.assertGreaterEqual(audio_mix.media_info(ref)["duration_s"], 1.95)
        self.assertTrue(audio_mix.media_info(assets_dir(PID) / record["clip_path"])["has_audio"])
        with self.assertRaises(ValueError):
            motion_store.update_settings(PID, {"default_audio_mode": "lipsync"})

    def test_approve_rejects_paths_outside_the_beat(self) -> None:
        with self.assertRaises(motion_pipeline.MotionError):
            motion_pipeline.approve(PID, "beat_001", "shots/beat_002/video/attempt_1.mp4")
        with self.assertRaises(motion_pipeline.MotionError):
            motion_pipeline.approve(PID, "beat_001", "../../prepro/bible.json")


if __name__ == "__main__":
    unittest.main()
