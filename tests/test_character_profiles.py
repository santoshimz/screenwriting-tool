"""Offline unit tests for Character Profile Generation and pipeline integration."""
from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import app
from storyboard.character_profiles import (
    approve_character_profile,
    delete_character_profile,
    generate_character_profile,
    is_profile_stale,
    select_character_profile_view,
)
from storyboard.generation_pipeline import _mapped_characters, _scope_checklist_to_active_cast
from storyboard.image_providers import load_generation_reference_records
from storyboard.prepro_store import merge_preserve_manual, write_bundle
from storyboard.wardrobe import ensure_wardrobe_catalog, generate_tryon_image
from writing.draft_store import write_draft


def _png_bytes(color: tuple[int, int, int] = (90, 120, 150)) -> bytes:
    img = Image.new("RGB", (64, 64), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    # Pad image payload safely past the 1 KB _usable_file threshold while remaining valid PNG.
    data = buf.getvalue()
    if len(data) <= 1024:
        img = Image.new("RGB", (512, 512), color)
        # Add subtle pixel variation so PNG compression stays > 1 KB.
        for i in range(0, 512, 4):
            img.putpixel((i, i), ((color[0] + i) % 255, (color[1] + i * 3) % 255, color[2]))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        data = buf.getvalue()
    return data


def _sample_bundle(*, with_likeness: bool = True) -> dict:
    return {
        "bible": {
            "characters": [
                {
                    "id": "char_maya",
                    "name": "MAYA",
                    "likeness_paths": ["likeness/char_maya/source.png"] if with_likeness else [],
                    "likeness_actor": "Actor Maya",
                    "visual_desc": "",
                    "script_desc": "Early 30s detective with dark wavy hair.",
                    "notes": "Calm, observant",
                }
            ],
            "locations": [],
        },
        "sequences": {
            "sequences": [
                {
                    "id": "seq_1",
                    "scene_heading": "INT. DINER - DAY",
                    "character_ids": ["char_maya"],
                    "costume_lock": {"char_maya": "Olive coat"},
                }
            ]
        },
        "shot_plan": {
            "shots": [
                {
                    "id": "beat_001",
                    "sequence_id": "seq_1",
                    "beat_order": 1,
                    "character_ids": ["char_maya"],
                    "shot_size": "MS",
                    "angle": "eye-level",
                    "coverage": "single",
                    "action": "MAYA enters the diner.",
                }
            ]
        },
        "aesthetic": {},
    }


def _fake_verify_pass(checklist, prompt, image_bytes, reference_records=None):
    return (
        [{**row, "pass": True, "notes": "ok"} for row in checklist],
        {"status": "completed", "model": "gpt-4o-mini"},
    )


class CharacterProfileUnitTests(unittest.TestCase):
    def test_photo_anchored_generates_three_views_and_stays_pending_review(self) -> None:
        bundle = _sample_bundle(with_likeness=True)
        raw_src = _png_bytes((40, 80, 120))
        gen_calls: list[tuple[str, int]] = []

        def fake_gen(prompt, refs=None, *, preferred=None, project_id=None, shot_id=None, allow_cursor=True, require_references=False):
            gen_calls.append((str(shot_id), len(refs or [])))
            return _png_bytes((120, 140, 160)), "openai", []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "likeness/char_maya").mkdir(parents=True)
            (root / "likeness/char_maya/source.png").write_bytes(raw_src)

            with (
                patch("storyboard.character_profiles.assets_dir", return_value=root),
                patch("storyboard.character_profiles.offline_mode", return_value=False),
                patch("storyboard.image_providers.generate_with_fallback", side_effect=fake_gen),
                patch("storyboard.image_providers.vision_verify_with_receipt", side_effect=_fake_verify_pass),
                patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False),
            ):
                updated, result = generate_character_profile("proj_1", bundle, "char_maya", mode="auto")

                self.assertEqual(result["mode"], "photo_anchored")
                self.assertEqual(result["status"], "pending_review")
                self.assertEqual(len(gen_calls), 3)
                # front gets source photo (1 ref); three_quarter gets source+front (2); profile gets source+front+3/4 (3)
                self.assertEqual([c[1] for c in gen_calls], [1, 2, 3])
                char = updated["bible"]["characters"][0]
                profile = char["profile"]
                self.assertEqual(profile["status"], "pending_review")
                self.assertIsNone(profile["approved_at"])
                for view in ("front", "three_quarter", "profile"):
                    self.assertTrue((root / profile["views"][view]["path"]).is_file())
                    self.assertTrue(profile["views"][view]["verified"])
                self.assertFalse(is_profile_stale("proj_1", char))

                approved, _ = approve_character_profile("proj_1", updated, "char_maya")
                char = approved["bible"]["characters"][0]
                front = root / profile["views"]["front"]["path"]
                original = front.read_bytes()
                with patch("storyboard.image_providers.generate_with_fallback", side_effect=[
                    (_png_bytes(), "openai", []), RuntimeError("failed second view")
                ]), self.assertRaises(RuntimeError):
                    generate_character_profile("proj_1", approved, "char_maya")
                self.assertEqual(front.read_bytes(), original)
                pending, _ = generate_character_profile("proj_1", approved, "char_maya", views=["front"])
                pending_char = pending["bible"]["characters"][0]
                self.assertEqual(
                    select_character_profile_view("proj_1", pending_char, {"angle": "frontal"}),
                    (profile["views"]["front"]["path"], "front"),
                )

                # Changing the likeness photo marks the photo-anchored profile stale.
                (root / "likeness/char_maya/source.png").write_bytes(_png_bytes((200, 30, 30)))
                self.assertTrue(is_profile_stale("proj_1", char))
                self.assertIsNone(select_character_profile_view("proj_1", char, {}))
                refreshed, _ = generate_character_profile("proj_1", approved, "char_maya", views=["front"])
                self.assertEqual(list(refreshed["bible"]["characters"][0]["profile"]["views"]), ["front"])

    def test_script_to_face_chains_views_and_requires_front_first(self) -> None:
        bundle = _sample_bundle(with_likeness=False)
        gen_calls: list[tuple[str, int]] = []

        def fake_gen(prompt, refs=None, *, preferred=None, project_id=None, shot_id=None, allow_cursor=True, require_references=False):
            gen_calls.append((str(shot_id), len(refs or [])))
            return _png_bytes((150, 110, 90)), "openai", []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch("storyboard.character_profiles.assets_dir", return_value=root),
                patch("storyboard.character_profiles.offline_mode", return_value=False),
                patch("storyboard.image_providers.generate_with_fallback", side_effect=fake_gen),
                patch("storyboard.image_providers.vision_verify_with_receipt", side_effect=_fake_verify_pass),
                patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False),
            ):
                with self.assertRaises(ValueError):
                    generate_character_profile(
                        "proj_1", bundle, "char_maya", mode="script_to_face", views=["profile"]
                    )
                updated, result = generate_character_profile("proj_1", bundle, "char_maya", mode="auto")
                self.assertEqual(result["mode"], "script_to_face")
                self.assertEqual([c[1] for c in gen_calls], [0, 1, 2])
                # Unapproved profile is not selected for storyboard generation yet.
                self.assertIsNone(
                    select_character_profile_view(
                        "proj_1",
                        updated["bible"]["characters"][0],
                        updated["shot_plan"]["shots"][0],
                    )
                )

    def test_single_view_regen_preserves_other_views_and_approval_backfills_visual_desc(self) -> None:
        bundle = _sample_bundle(with_likeness=False)
        img_a = _png_bytes((10, 120, 40))
        img_b = _png_bytes((20, 140, 200))
        counter = {"n": 0}

        def fake_gen(prompt, refs=None, *, preferred=None, project_id=None, shot_id=None, allow_cursor=True, require_references=False):
            counter["n"] += 1
            return (img_b if "profile" in str(shot_id) and counter["n"] > 3 else img_a), "openai", []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch("storyboard.character_profiles.assets_dir", return_value=root),
                patch("storyboard.character_profiles.offline_mode", return_value=False),
                patch("storyboard.image_providers.generate_with_fallback", side_effect=fake_gen),
                patch("storyboard.image_providers.vision_verify_with_receipt", side_effect=_fake_verify_pass),
                patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False),
            ):
                b1, _ = generate_character_profile("proj_1", bundle, "char_maya", mode="script_to_face")
                front_sha = b1["bible"]["characters"][0]["profile"]["views"]["front"]["sha256"]
                b2, _ = generate_character_profile(
                    "proj_1", b1, "char_maya", mode="script_to_face", views=["profile"]
                )
                self.assertEqual(
                    b2["bible"]["characters"][0]["profile"]["views"]["front"]["sha256"],
                    front_sha,
                )
                self.assertEqual(
                    set(b2["bible"]["characters"][0]["profile"]["views"].keys()),
                    {"front", "three_quarter", "profile"},
                )

                b3, approved = approve_character_profile("proj_1", b2, "char_maya")
                self.assertEqual(approved["status"], "approved")
                char = b3["bible"]["characters"][0]
                self.assertEqual(char["profile"]["status"], "approved")
                self.assertTrue(char["visual_desc"])

                # Survives recompute merge_preserve_manual.
                recomputed = _sample_bundle(with_likeness=False)
                merged = merge_preserve_manual(b3, recomputed)
                self.assertEqual(merged["bible"]["characters"][0]["profile"]["status"], "approved")

    def test_angle_matched_selection_and_pipeline_integration(self) -> None:
        bundle = _sample_bundle(with_likeness=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch("storyboard.character_profiles.assets_dir", return_value=root),
                patch("storyboard.prepro_store.assets_dir", return_value=root),
                patch("storyboard.character_profiles.offline_mode", return_value=False),
                patch("storyboard.image_providers.generate_with_fallback", return_value=(_png_bytes(), "openai", [])),
                patch("storyboard.image_providers.vision_verify_with_receipt", side_effect=_fake_verify_pass),
                patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False),
            ):
                b1, _ = generate_character_profile("proj_1", bundle, "char_maya", mode="script_to_face")
                b2, _ = approve_character_profile("proj_1", b1, "char_maya")
                char = b2["bible"]["characters"][0]

                (root / "new.png").write_bytes(_png_bytes())
                recast = {**char, "likeness_paths": ["new.png"]}
                self.assertTrue(is_profile_stale("proj_1", recast))
                self.assertIsNone(select_character_profile_view("proj_1", recast, {}))

                views = char["profile"]["views"]
                # Angle routing
                self.assertEqual(
                    select_character_profile_view("proj_1", char, {"angle": "profile", "shot_size": "MS"}),
                    (views["profile"]["path"], "profile"),
                )
                self.assertEqual(
                    select_character_profile_view("proj_1", char, {"angle": "eye-level", "shot_size": "CU"}),
                    (views["front"]["path"], "front"),
                )
                self.assertEqual(
                    select_character_profile_view("proj_1", char, {"angle": "eye-level", "shot_size": "MS"}),
                    (views["three_quarter"]["path"], "three_quarter"),
                )

                # Integrated into reference loader, mapped check, checklist scoping, and wardrobe try-on
                refs = load_generation_reference_records(
                    "proj_1",
                    b2,
                    {"id": "beat_001", "sequence_id": "seq_1", "shot_size": "MS", "angle": "eye-level", "character_ids": ["char_maya"]},
                    semantic_plan={"active_character_ids": ["char_maya"]},
                )
                self.assertEqual(len(refs), 1)
                self.assertEqual(refs[0]["relative_path"], views["three_quarter"]["path"])
                self.assertIn("approved neutral three_quarter character profile", refs[0]["role"])
                self.assertIn("char_maya", _mapped_characters(b2))

                scoped = _scope_checklist_to_active_cast(
                    [{"id": "v_like_MAYA", "category": "likeness", "required": True}],
                    b2,
                    ["char_maya"],
                )
                self.assertEqual(len(scoped), 1)

                # Wardrobe try-on uses approved front profile even with no likeness_paths
                b_ward = ensure_wardrobe_catalog(b2)
                b_ward["wardrobe"]["items"][0]["image_path"] = "wardrobe/items/w1.png"
                (root / "wardrobe/items").mkdir(parents=True)
                (root / "wardrobe/items/w1.png").write_bytes(_png_bytes((30, 30, 30)))
                b_ward, tryon_res = generate_tryon_image("proj_1", b_ward, "seq_1", "char_maya")
                self.assertEqual(tryon_res["status"], "ready")

                # Delete clears metadata & files
                b_del = delete_character_profile("proj_1", b2, "char_maya")
                self.assertNotIn("profile", b_del["bible"]["characters"][0])
                self.assertFalse((root / "profiles/char_maya").exists())

    def test_fitting_follows_approved_portrait_across_review_and_reload(self) -> None:
        from storyboard.routes import _enrich_characters
        from storyboard.wardrobe import reconcile_generated_assets

        pid = "profile-fitting-01"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.assets_dir", return_value=Path(tmp)),
            patch("storyboard.character_profiles.assets_dir", return_value=Path(tmp)),
            patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1"}),
            patch("storyboard.image_providers.generate_with_fallback", return_value=(_png_bytes(), "openai", [])) as provider,
        ):
            bundle = ensure_wardrobe_catalog(_sample_bundle(with_likeness=False))
            bundle["wardrobe"]["items"][0]["image_path"] = "shirt.png"
            (Path(tmp) / "shirt.png").write_bytes(_png_bytes())
            bundle, _ = generate_character_profile(pid, bundle, "char_maya", views=["front"])
            bundle, approved = approve_character_profile(pid, bundle, "char_maya")
            bundle, fitting = generate_tryon_image(pid, bundle, "seq_1", "char_maya")
            pending, _ = generate_character_profile(pid, bundle, "char_maya", views=["front"])
            preview = _enrich_characters(pid, pending["bible"]["characters"])[0]
            self.assertTrue(preview["tryon_portrait_url"].endswith(approved["profile"]["views"]["front"]["path"]))
            provider.reset_mock()
            pending, cached = generate_tryon_image(pid, pending, "seq_1", "char_maya")
            provider.assert_not_called()
            self.assertEqual(cached["status"], "cached")
            replacement, _ = approve_character_profile(pid, pending, "char_maya")
            replacement = reconcile_generated_assets(pid, replacement)
            self.assertFalse(replacement["wardrobe"]["tryons"])
            self.assertFalse(replacement["sequences"]["sequences"][0]["wardrobe_plate_paths_by_character"])
            replacement, updated = generate_tryon_image(pid, replacement, "seq_1", "char_maya")
            provider.assert_called_once()
            self.assertNotEqual(updated["path"], fitting["path"])
            cleared = delete_character_profile(pid, replacement, "char_maya")
            self.assertFalse(reconcile_generated_assets(pid, cleared)["wardrobe"]["tryons"])
            with self.assertRaisesRegex(ValueError, "likeness"):
                generate_tryon_image(pid, cleared, "seq_1", "char_maya")

    def test_corrupt_wardrobe_replacement_preserves_previous_image_and_fitting(self) -> None:
        from storyboard.prepro_store import assets_dir, read_bundle

        pid = "fitting-upload-01"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1"}),
        ):
            bundle = ensure_wardrobe_catalog(_sample_bundle(with_likeness=True))
            wid = bundle["wardrobe"]["items"][0]["id"]
            face = assets_dir(pid) / "likeness/char_maya/source.png"
            face.parent.mkdir(parents=True)
            face.write_bytes(_png_bytes())
            write_bundle(pid, bundle)
            client = TestClient(app)
            url = f"/api/prepro/wardrobe/item/upload?project_id={pid}&wardrobe_id={wid}"
            raw = _png_bytes()
            uploaded = client.post(url, files={"file": ("coat.jpg", raw, "image/jpeg")})
            self.assertEqual(uploaded.status_code, 200, uploaded.text)
            garment = assets_dir(pid) / uploaded.json()["wardrobe"]["items"][0]["image_path"]
            self.assertEqual(garment.suffix, ".png")
            fitting = client.post(
                f"/api/prepro/wardrobe/try-on?project_id={pid}",
                json={"sequence_id": "seq_1", "character_id": "char_maya"},
            )
            self.assertEqual(fitting.status_code, 200, fitting.text)
            old = read_bundle(pid)["wardrobe"]
            self.assertTrue(old["tryons"])
            failed = client.post(url, files={"file": ("coat.png", raw[:50], "image/png")})
            self.assertEqual(failed.status_code, 400)
            self.assertEqual(garment.read_bytes(), raw)
            self.assertEqual(read_bundle(pid)["wardrobe"], old)
            replaced = client.post(url, files={"file": ("coat.png", _png_bytes((40, 50, 60)), "image/png")})
            self.assertEqual(replaced.status_code, 200, replaced.text)
            self.assertFalse(replaced.json()["sequences"][0]["wardrobe_plate_paths_by_character"])
            refreshed = client.get(f"/api/prepro/wardrobe?project_id={pid}")
            self.assertFalse(refreshed.json()["wardrobe"]["tryons"])

    def test_uploads_read_at_most_one_byte_past_limit(self) -> None:
        from fastapi import HTTPException
        from unittest.mock import Mock
        from storyboard import routes

        with patch.object(routes, "_require_project_id", return_value="upload-test"):
            for handler, limit in (
                (routes.api_prepro_character_likeness_upload, 12 * 1024 * 1024),
                (routes.api_prepro_look_upload, 12 * 1024 * 1024),
                (routes.api_prepro_bootstrap, routes.MAX_IMPORT_PDF_BYTES),
            ):
                upload = Mock(filename="draft.pdf", content_type="image/png")
                upload.file.read.return_value = bytes(limit + 1)
                with self.assertRaises(HTTPException) as error:
                    kwargs = {"character_id": "maya"} if handler is routes.api_prepro_character_likeness_upload else {}
                    handler(project_id="upload-test", file=upload, **kwargs)
                self.assertEqual(error.exception.status_code, 400)
                upload.file.read.assert_called_once_with(limit + 1)

    def test_removed_photo_drops_profile_from_prompt_and_verification(self) -> None:
        from storyboard.character_profiles import identity_reference_count
        from storyboard.prepro_compute import _has_identity_reference

        char = {"id": "maya", "name": "MAYA", "likeness_paths": [], "profile": {
            "status": "approved", "mode": "photo_anchored", "source_likeness_sha256": "old",
            "views": {"front": {"path": "old.png"}},
        }}
        bundle = {"bible": {"characters": [char]}}
        with tempfile.TemporaryDirectory() as tmp, patch("storyboard.character_profiles.assets_dir", return_value=Path(tmp)):
            self.assertFalse(_has_identity_reference(char))
            self.assertEqual(_mapped_characters(bundle, "profile-test"), set())
            self.assertEqual(_scope_checklist_to_active_cast(
                [{"id": "v_like_MAYA"}, {"id": "v_likeness"}], bundle, ["maya"], "profile-test"
            ), [])
            char["profile"] = {"status": "pending_review", "views": {"front": {}, "profile": {}},
                               "previous_approved": {"status": "approved", "mode": "script_to_face",
                                                     "views": {"front": {"path": "missing.png"}}}}
            self.assertEqual(identity_reference_count(char), 1)
            self.assertEqual(identity_reference_count(char, "profile-test"), 0)

    def test_gemini_profile_spec_and_default_image_provider(self) -> None:
        env = {"SCRIPTBOX_OFFLINE": "0", "PREPRO_LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "mock",
               "OPENAI_API_KEY": "mock", "GEMINI_VERIFY_MODEL": "gemini-test", "PREPRO_DEFAULT_IMAGE_PROVIDER": "gemini"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, env),
            patch("storyboard.character_profiles.assets_dir", return_value=Path(tmp)),
            patch("storyboard.character_profiles.build_chat_client") as client,
            patch("storyboard.character_profiles.record_call") as audit,
            patch("storyboard.character_profiles.verify_profile_view", return_value=(True, {})),
            patch("storyboard.image_providers.generate_with_fallback", return_value=(_png_bytes(), "gemini", [])) as image,
        ):
            create = client.return_value.chat.completions.create
            create.return_value.choices[0].message.content = '{"summary": "Studio portrait"}'
            _, result = generate_character_profile("profile-test", _sample_bundle(with_likeness=False), "char_maya", views=["front"])
            client.assert_called_once_with("gemini")
            self.assertEqual(create.call_args.kwargs["model"], "gemini-test")
            self.assertEqual(audit.call_args.kwargs["provider"], "gemini")
            self.assertEqual(result["profile"]["spec"]["summary"], "Studio portrait")
            self.assertEqual(image.call_args.kwargs["preferred"], "gemini")

    def test_profile_audit_and_interleaved_project_edit(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from storyboard.cost_audit import record_call
        from storyboard.prepro_store import read_bundle
        from storyboard.motion_routes import SeedanceAssetsBody, api_seedance_assets

        pid = "profile-edit-01"

        def generate(*args, **kwargs):
            edit = pool.submit(
                api_seedance_assets,
                SeedanceAssetsBody(face=["asset123"]),
                project_id=pid,
                character_id="char_maya",
            )
            edit.result(timeout=5)
            record_call(provider="openai", endpoint="images.generate", model="gpt-image-1", status="ok")
            return _png_bytes(), "openai", []

        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            tempfile.TemporaryDirectory() as tmp,
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1"}),
            patch("storyboard.image_providers.generate_with_fallback", side_effect=generate),
        ):
            write_bundle(pid, _sample_bundle(with_likeness=False))
            response = TestClient(app).post(
                f"/api/prepro/character/profile/generate?project_id={pid}&character_id=char_maya",
                json={"views": ["front"]},
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIn("character_profile_generation", response.json()["audit"]["by_operation"])
            character = read_bundle(pid)["bible"]["characters"][0]
            self.assertEqual(character["seedance_assets"]["face"], ["asset123"])
            self.assertIn("front", character["profile"]["views"])

    def test_recast_during_generation_rejects_result_and_closes_audit(self) -> None:
        from storyboard.cost_audit import latest_report
        from storyboard.prepro_store import read_bundle

        pid = "profile-recast-01"

        def recast(*args, **kwargs):
            latest = read_bundle(pid)
            latest["bible"]["characters"][0][field] = "Changed " + field
            write_bundle(pid, latest)
            return _png_bytes(), "openai", []

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1"}),
            patch("storyboard.image_providers.generate_with_fallback", side_effect=recast),
        ):
            for field in ("likeness_actor", "notes", "visual_desc"):
                with self.subTest(field=field):
                    write_bundle(pid, _sample_bundle(with_likeness=False))
                    response = TestClient(app).post(
                        f"/api/prepro/character/profile/generate?project_id={pid}&character_id=char_maya",
                        json={"views": ["front"]},
                    )
                    self.assertEqual(response.status_code, 409, response.text)
                    self.assertNotIn("profile", read_bundle(pid)["bible"]["characters"][0])
                    self.assertEqual(latest_report(pid)["run"]["status"], "error")
                    self.assertFalse(list(Path(tmp).rglob("*.png")))

    def test_offline_mode_and_api_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            pid = "profile-test-01"
            with (
                patch("writing.draft_store.DRAFT_DIR", data_dir),
                patch("storyboard.prepro_store.DRAFT_DIR", data_dir),
                patch.dict("os.environ", {"SCRIPTBOX_OFFLINE": "1"}, clear=False),
            ):
                write_draft(
                    pid,
                    {
                        "title": "Profile Test",
                        "beats": [
                            {"type": "scene", "text": "INT. OFFICE - DAY"},
                            {"type": "action", "text": "MAYA waits at the desk."},
                        ],
                    },
                )
                bundle = _sample_bundle(with_likeness=False)
                write_bundle(pid, bundle)

                client = TestClient(app)
                gen = client.post(
                    f"/api/prepro/character/profile/generate?project_id={pid}&character_id=char_maya",
                    json={"mode": "auto"},
                )
                self.assertEqual(gen.status_code, 200, gen.text)
                payload = gen.json()
                self.assertEqual(payload["profile"]["status"], "pending_review")
                self.assertEqual(payload["profile"]["mode"], "script_to_face")
                self.assertEqual(set(payload["profile"]["view_urls"].keys()), {"front", "three_quarter", "profile"})
                self.assertFalse(payload["profile"]["views"]["front"]["verified"])

                approve = f"/api/prepro/character/profile/approve?project_id={pid}&character_id=char_maya"
                replacement = client.post(
                    f"/api/prepro/character/profile/generate?project_id={pid}&character_id=char_maya",
                    json={"views": ["front"]},
                ).json()["profile"]
                from storyboard.prepro_store import assets_dir

                root = assets_dir(pid)
                self.assertFalse((root / payload["profile"]["views"]["front"]["path"]).exists())
                self.assertTrue((root / payload["profile"]["views"]["profile"]["path"]).exists())
                self.assertEqual(client.post(approve).status_code, 409)
                stale = client.post(
                    approve + "&revision=" + payload["profile"]["revision"]
                )
                self.assertEqual(stale.status_code, 409)
                app_res = client.post(approve + "&revision=" + replacement["revision"])
                self.assertEqual(app_res.status_code, 200, app_res.text)
                self.assertEqual(app_res.json()["profile"]["status"], "approved")

                new_set = client.post(
                    f"/api/prepro/character/profile/generate?project_id={pid}&character_id=char_maya",
                    json={"force": True},
                ).json()["profile"]
                old_path = root / replacement["views"]["front"]["path"]
                self.assertTrue(old_path.exists())
                self.assertEqual(client.post(approve + "&revision=" + new_set["revision"]).status_code, 200)
                self.assertFalse(old_path.exists())
                self.assertTrue((root / new_set["views"]["front"]["path"]).exists())

                del_res = client.delete(
                    f"/api/prepro/character/profile?project_id={pid}&character_id=char_maya",
                )
                self.assertEqual(del_res.status_code, 200, del_res.text)
                self.assertIsNone(del_res.json()["character"].get("profile"))


if __name__ == "__main__":
    unittest.main()
