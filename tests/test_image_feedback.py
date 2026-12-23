from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from storyboard import image_feedback
from storyboard.prepro_store import assets_dir, write_bundle

PID = "midnight-run-feedback"


def demo_bundle() -> dict:
    beat = {"location_id": "loc_diner"}
    return {
        "bible": {"characters": [{"id": "maya", "name": "MAYA"}, {"id": "leo", "name": "LEO"}]},
        "sequences": {"sequences": [
            {"id": "seq_01", "scene_heading": "INT. ALL-NIGHT DINER - NIGHT"},
            {"id": "seq_02", "scene_heading": "EXT. PARKING LOT - NIGHT"},
        ]},
        "shot_plan": {"shots": [
            {**beat, "id": "beat_001", "beat_order": 1, "sequence_id": "seq_01", "action": "MAYA slides into the booth.", "character_ids": ["maya"]},
            {**beat, "id": "beat_002", "beat_order": 2, "sequence_id": "seq_01", "speaker": "MAYA", "dialogue": "You came back.", "character_ids": ["maya"]},
            {**beat, "id": "beat_003", "beat_order": 3, "sequence_id": "seq_01", "action": "LEO sits across from her.", "character_ids": ["leo"]},
            {**beat, "id": "beat_004", "beat_order": 4, "sequence_id": "seq_02", "action": "Rain on the windshield.", "character_ids": []},
        ]},
        "prompts": {"by_shot": {"beat_002": {"prompt": "MCU of MAYA in the booth"}}},
    }


class ImageFeedbackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = patch("storyboard.prepro_store.DRAFT_DIR", Path(self.tmp.name))
        self.patch.start()
        write_bundle(PID, demo_bundle())
        for sid in ("beat_001", "beat_002", "beat_003"):
            path = assets_dir(PID) / "shots" / sid / "selected.png"
            path.parent.mkdir(parents=True)
            Image.new("RGB", (1600, 900), (40, 60, 80)).save(path)

    def tearDown(self) -> None:
        self.patch.stop()
        self.tmp.cleanup()

    def test_save_validates_and_clears(self) -> None:
        entry = image_feedback.save_feedback(PID, "beat_002", "fix", ["wardrobe", "anatomy"], "  six fingers  ")
        self.assertEqual(entry["categories"], ["wardrobe", "anatomy"])
        self.assertEqual(entry["note"], "six fingers")
        with self.assertRaises(ValueError):
            image_feedback.save_feedback(PID, "beat_002", "fix", ["bogus"], "")
        with self.assertRaises(ValueError):
            image_feedback.save_feedback(PID, "beat_002", "maybe", [], "")
        with self.assertRaises(ValueError):
            image_feedback.save_feedback(PID, "../etc", "ok", [], "")
        with self.assertRaises(LookupError):
            image_feedback.save_feedback(PID, "beat_999", "ok", [], "")
        self.assertEqual(image_feedback.save_feedback(PID, "beat_002", "unreviewed", [], ""), {})
        self.assertEqual(image_feedback.read_feedback(PID), {})

    def test_mark_unreviewed_ok_keeps_existing_verdicts(self) -> None:
        image_feedback.save_feedback(PID, "beat_001", "fix", ["likeness"], "wrong face")
        changed = image_feedback.mark_unreviewed_ok(PID, ["beat_001", "beat_002", "beat_003", "nope"])
        self.assertEqual(changed, 2)
        fb = image_feedback.read_feedback(PID)
        self.assertEqual(fb["beat_001"]["status"], "fix")
        self.assertEqual(fb["beat_003"]["status"], "ok")

    def test_brief_lists_only_fix_beats_with_context(self) -> None:
        source = Path(self.tmp.name) / "board"
        source.mkdir()
        for sid in ("beat_001", "beat_002"):
            (source / f"{sid}.png").write_bytes(b"png")
        (assets_dir(PID) / "STORYBOARD_REPAIR_SYNC.json").write_text(json.dumps({"source": str(source)}))
        image_feedback.save_feedback(PID, "beat_001", "ok", [], "")
        image_feedback.save_feedback(PID, "beat_002", "fix", ["continuity"], "match the jacket from beat 1")

        brief, path = image_feedback.build_brief(PID, "The Midnight Run")

        self.assertTrue(path.is_file())
        self.assertTrue((path.parent / "codex_repair_brief.json").is_file())
        self.assertEqual(brief["review_summary"], {"total": 4, "ok": 1, "fix": 1, "unreviewed": 2, "reviewed": 2})
        [beat] = brief["beats"]
        self.assertEqual(beat["id"], "beat_002")
        self.assertEqual(beat["scene"]["heading"], "INT. ALL-NIGHT DINER - NIGHT")
        self.assertEqual(beat["screenplay"], {"speaker": "MAYA", "dialogue": "You came back."})
        self.assertEqual(beat["characters"], ["MAYA"])
        self.assertEqual(beat["image_path"], str(source / "beat_002.png"))
        self.assertEqual(beat["original_prompt"], "MCU of MAYA in the booth")
        self.assertEqual(beat["feedback"]["note"], "match the jacket from beat 1")
        self.assertEqual(beat["feedback"]["categories"][0]["id"], "continuity")
        self.assertEqual(beat["neighbours"]["previous"]["id"], "beat_001")
        self.assertEqual(beat["neighbours"]["previous"]["image_path"], str(source / "beat_001.png"))
        self.assertEqual(beat["neighbours"]["next"]["id"], "beat_003")
        self.assertTrue(Path(beat["neighbours"]["next"]["image_path"]).as_posix().endswith("shots/beat_003/selected.png"))

    def test_refresh_brief_tracks_saved_feedback(self) -> None:
        image_feedback.save_feedback(PID, "beat_001", "fix", ["likeness"], "wrong face")
        path = image_feedback.refresh_brief(PID, "The Midnight Run")
        self.assertEqual([b["id"] for b in json.loads(path.read_text())["beats"]], ["beat_001"])
        image_feedback.save_feedback(PID, "beat_001", "ok", [], "")
        image_feedback.refresh_brief(PID, "The Midnight Run")
        self.assertEqual(json.loads(path.read_text())["beats"], [])
        self.assertEqual(list(path.parent.glob("codex_repair_brief_*.json")), [])

    def test_pull_adopts_newer_source_images_and_flags_them(self) -> None:
        import os

        source = Path(self.tmp.name) / "board"
        source.mkdir()
        for sid in ("beat_001", "beat_002"):
            os.link(assets_dir(PID) / "shots" / sid / "selected.png", source / f"{sid}.png")
        (assets_dir(PID) / "STORYBOARD_SYNC.json").write_text(json.dumps({"source": str(source)}))
        image_feedback.save_feedback(PID, "beat_002", "fix", ["anatomy"], "six fingers")
        image_feedback.thumbnail(PID, "beat_002", 320)
        self.assertEqual(image_feedback.pull_repaired_stills(PID), [])

        repaired = source / "beat_002.png.tmp.png"
        Image.new("RGB", (1600, 900), (200, 10, 10)).save(repaired)
        os.replace(repaired, source / "beat_002.png")
        later = (assets_dir(PID) / "shots" / "beat_002" / "selected.png").stat().st_mtime + 3600
        os.utime(source / "beat_002.png", (later, later))

        self.assertEqual(image_feedback.pull_repaired_stills(PID), ["beat_002"])
        still = assets_dir(PID) / "shots" / "beat_002" / "selected.png"
        self.assertTrue(os.path.samefile(still, source / "beat_002.png"))
        self.assertTrue((assets_dir(PID) / "_pre_repair_stash" / "beat_002.png").is_file())
        self.assertEqual(list((image_feedback.review_dir(PID) / "thumbs").glob("beat_002_*")), [])
        beat = next(b for b in image_feedback.review_payload(PID, "The Midnight Run")["beats"] if b["id"] == "beat_002")
        self.assertTrue(beat["repaired_since_feedback"])
        self.assertEqual(image_feedback.compose_brief(PID, "The Midnight Run")["beats"], [])
        self.assertEqual(image_feedback.pull_repaired_stills(PID), [])

    def test_neighbours_stop_at_scene_boundary(self) -> None:
        image_feedback.save_feedback(PID, "beat_003", "fix", ["framing"], "")
        brief, _ = image_feedback.build_brief(PID, "The Midnight Run")
        self.assertIsNone(brief["beats"][0]["neighbours"]["next"])

    def test_thumbnail_is_cached_and_validated(self) -> None:
        thumb = image_feedback.thumbnail(PID, "beat_001", 640)
        with Image.open(thumb) as im:
            self.assertEqual(im.size, (640, 360))
        self.assertEqual(image_feedback.thumbnail(PID, "beat_001", 640), thumb)
        with self.assertRaises(ValueError):
            image_feedback.thumbnail(PID, "beat_001", 5000)
        with self.assertRaises(LookupError):
            image_feedback.thumbnail(PID, "beat_004", 640)

    def test_payload_marks_missing_stills(self) -> None:
        payload = image_feedback.review_payload(PID, "The Midnight Run")
        by_id = {b["id"]: b for b in payload["beats"]}
        self.assertTrue(by_id["beat_001"]["has_still"])
        self.assertFalse(by_id["beat_004"]["has_still"])
        self.assertEqual([s["number"] for s in payload["scenes"]], [1, 2])


if __name__ == "__main__":
    unittest.main()
