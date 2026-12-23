"""Hypothesis and unittest verification suite for voice-cloning consent, SSRF,
path containment, character profile approval, and image feedback invariants.

Runs 100% offline with temporary DRAFT_DIR roots and mocked DNS/HTTP/ffprobe/ElevenLabs.
Zero real network calls, zero API spend, and never touches drafts/.
"""
from __future__ import annotations

import email.message
import io
import os
import random
import socket
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

from hypothesis import given, settings, strategies as st
from PIL import Image

from storyboard import (
    character_profiles,
    image_feedback,
    image_search,
    prepro_store,
    routes,
    voice_registry,
)

PROJECT_ID = "sec-voice-eval"


def _make_valid_png(seed: int = 1, size: tuple[int, int] = (200, 120)) -> bytes:
    """Create a >1KB non-stub PNG image for offline tests."""
    rng = random.Random(seed)
    w, h = size
    raw = bytearray(w * h * 3)
    for i in range(0, len(raw), 3):
        raw[i] = (40 + rng.getrandbits(6)) % 256
        raw[i + 1] = (90 + rng.getrandbits(6)) % 256
        raw[i + 2] = (140 + rng.getrandbits(6)) % 256
    buf = io.BytesIO()
    Image.frombytes("RGB", size, bytes(raw)).save(buf, format="PNG")
    data = buf.getvalue()
    assert len(data) > 1000
    return data


def _voice_bundle(voice: dict[str, Any] | None = None, cid: str = "char_maya") -> dict[str, Any]:
    return {
        "bible": {
            "characters": [
                {
                    "id": cid,
                    "name": "MAYA",
                    "aliases": [],
                    "voice": dict(voice or {}),
                }
            ]
        },
        "sequences": {"sequences": []},
        "shot_plan": {"shots": []},
    }


def _fake_addrinfo(ip: str):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    addr = (ip, 0, 0, 0) if family == socket.AF_INET6 else (ip, 0)
    return [(family, socket.SOCK_STREAM, 6, "", addr)]


class _FakeHTTPResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None, url: str = "") -> None:
        super().__init__(body)
        self.status = status
        self.code = status
        self.msg = "OK" if status == 200 else "Redirect"
        msg = email.message.Message()
        for k, v in (headers or {}).items():
            msg[k] = v
        self.headers = msg
        self.url = url

    def info(self) -> email.message.Message:
        return self.headers

    def geturl(self) -> str:
        return self.url

    def getcode(self) -> int:
        return self.status


class VoiceRegistrySecurityTests(unittest.TestCase):
    def test_finding_s1_consent_rejects_non_bool_truthy_values(self) -> None:
        """Confirms finding S1 against voice_registry._consent_record.

        Because voice_registry.py:147 checks `if not consent.get("confirmed")`,
        non-boolean truthy inputs like "false", "0", "no", 1, or [False] pass
        the biometric consent gate.
        """
        for bad_confirmed in ("false", "0", "no", 1, [False]):
            with self.subTest(confirmed=bad_confirmed):
                with self.assertRaises(
                    voice_registry.VoiceError,
                    msg=f"FINDING S1: _consent_record accepted non-boolean confirmed={bad_confirmed!r}",
                ):
                    voice_registry._consent_record(
                        {"confirmed": bad_confirmed, "attested_name": "Jane Doe"}
                    )

    @given(
        bad_name=st.sampled_from(["", " ", "A", "  X  "]),
        confirmed=st.sampled_from([False, None, "", 0, []]),
    )
    @settings(max_examples=25, deadline=None)
    def test_consent_rejects_falsy_or_short_name(self, bad_name: str, confirmed: Any) -> None:
        with self.assertRaises(voice_registry.VoiceError):
            voice_registry._consent_record({"confirmed": confirmed, "attested_name": "Jane Doe"})
        with self.assertRaises(voice_registry.VoiceError):
            voice_registry._consent_record({"confirmed": True, "attested_name": bad_name})

    def test_consent_accepts_strict_true_and_create_voice_finding_s1(self) -> None:
        rec = voice_registry._consent_record({"confirmed": True, "attested_name": "  Jane   Doe  "})
        self.assertEqual(rec["attested_name"], "Jane Doe")
        self.assertEqual(rec["statement_version"], voice_registry.CONSENT_STATEMENT_VERSION)

        # End-to-end confirmation that create_voice(..., source="clone") accepts confirmed="false"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
            patch("storyboard.voice_registry.offline_mode", return_value=True),
        ):
            rel = "voice/char_maya/abcdef012345.mp3"
            sample_file = prepro_store.assets_dir(PROJECT_ID) / rel
            sample_file.parent.mkdir(parents=True, exist_ok=True)
            sample_file.write_bytes(b"fake-mp3-data")
            prepro_store.write_bundle(PROJECT_ID, _voice_bundle({"sample_paths": [rel]}))
            with self.assertRaises(
                voice_registry.VoiceError,
                msg="FINDING S1: create_voice(source='clone') succeeded with confirmed='false'",
            ):
                voice_registry.create_voice(
                    PROJECT_ID,
                    "char_maya",
                    source="clone",
                    consent={"confirmed": "false", "attested_name": "Jane Doe"},
                )

    @given(
        vid=st.one_of(st.none(), st.just(""), st.text(min_size=1, max_size=24)),
        req_ver=st.booleans(),
    )
    @settings(max_examples=50, deadline=None)
    def test_usable_voice_id_respects_verification_gate(self, vid: str | None, req_ver: bool) -> None:
        result = voice_registry.usable_voice_id(
            {"elevenlabs_voice_id": vid, "requires_verification": req_ver}
        )
        if not vid or req_ver:
            self.assertIsNone(result)
        else:
            self.assertEqual(result, str(vid))

    @given(
        chunk_sizes=st.lists(st.integers(min_value=1, max_value=64), min_size=1, max_size=10),
        max_bytes=st.integers(min_value=1, max_value=128),
    )
    @settings(max_examples=40, deadline=None)
    def test_stream_upload_to_temp_enforces_max_bytes_and_cleans_up(
        self, chunk_sizes: list[int], max_bytes: int
    ) -> None:
        chunks = [b"x" * n for n in chunk_sizes]
        total = sum(chunk_sizes)
        created_paths: list[Path] = []
        real_ntf = voice_registry.tempfile.NamedTemporaryFile

        def tracking_ntf(*args: Any, **kwargs: Any):
            handle = real_ntf(*args, **kwargs)
            created_paths.append(Path(handle.name))
            return handle

        with patch("storyboard.voice_registry.tempfile.NamedTemporaryFile", side_effect=tracking_ntf):
            if total > max_bytes:
                with self.assertRaises(voice_registry.VoiceError):
                    voice_registry.stream_upload_to_temp(chunks, max_bytes=max_bytes, suffix=".mp3")
                self.assertTrue(created_paths)
                for p in created_paths:
                    self.assertFalse(p.exists(), f"Temp file {p} was not deleted after overflow")
            else:
                out = voice_registry.stream_upload_to_temp(chunks, max_bytes=max_bytes, suffix=".mp3")
                try:
                    self.assertTrue(out.is_file())
                    self.assertEqual(out.stat().st_size, total)
                finally:
                    out.unlink(missing_ok=True)

    @given(
        bad_rel=st.sampled_from(
            [
                "voice/char_maya/../char_other/abcdef012345.mp3",
                "voice/char_other/abcdef012345.mp3",
                "voice/char_maya/ABCDEF012345.mp3",
                "voice/char_maya/abcdef01234.mp3",
                "voice/char_maya/abcdef0123456.mp3",
                "voice/char_maya/abcdef012345.wav",
                "voice/char_maya/consent.json",
                "likeness/char_maya/abcdef012345.mp3",
                "..\\..\\secret.mp3",
            ]
        )
    )
    @settings(max_examples=15, deadline=None)
    def test_delete_sample_rejects_invalid_paths(self, bad_rel: str) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
        ):
            with self.assertRaises(voice_registry.VoiceError):
                voice_registry.delete_sample(PROJECT_ID, "char_maya", bad_rel)

    def test_remote_delete_precedes_local_delete(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
        ):
            rel = "voice/char_maya/abcdef012345.mp3"
            sample_file = prepro_store.assets_dir(PROJECT_ID) / rel
            sample_file.parent.mkdir(parents=True, exist_ok=True)
            sample_file.write_bytes(b"audio")
            voice = {
                "source": "clone",
                "elevenlabs_voice_id": "remote12345678",
                "sample_paths": [rel],
            }
            prepro_store.write_bundle(PROJECT_ID, _voice_bundle(voice))

            # API unavailable -> both delete_voice and forget_character must fail & keep local sample
            with patch("storyboard.voice_registry.elevenlabs_client.available", return_value=False):
                with self.assertRaises(voice_registry.VoiceError):
                    voice_registry.delete_voice(PROJECT_ID, "char_maya", remove_samples=True)
                self.assertTrue(sample_file.is_file())
                with self.assertRaises(voice_registry.VoiceError):
                    voice_registry.forget_character(PROJECT_ID, {"id": "char_maya", "voice": voice})
                self.assertTrue(sample_file.is_file())

            # Remote delete error -> keep local sample
            with (
                patch("storyboard.voice_registry.elevenlabs_client.available", return_value=True),
                patch(
                    "storyboard.voice_registry.elevenlabs_client.delete_voice",
                    side_effect=RuntimeError("500 upstream"),
                ),
            ):
                with self.assertRaises(RuntimeError):
                    voice_registry.delete_voice(PROJECT_ID, "char_maya", remove_samples=True)
                self.assertTrue(sample_file.is_file())
                with self.assertRaises(RuntimeError):
                    voice_registry.forget_character(PROJECT_ID, {"id": "char_maya", "voice": voice})
                self.assertTrue(sample_file.is_file())

            # Remote delete succeeds -> local sample directory removed after remote call
            events: list[str] = []

            def fake_delete(vid: str) -> None:
                self.assertTrue(sample_file.is_file(), "Remote delete must occur BEFORE local deletion")
                events.append(f"remote:{vid}")

            with (
                patch("storyboard.voice_registry.elevenlabs_client.available", return_value=True),
                patch("storyboard.voice_registry.elevenlabs_client.delete_voice", side_effect=fake_delete),
            ):
                voice_registry.delete_voice(PROJECT_ID, "char_maya", remove_samples=True)
            self.assertEqual(events, ["remote:remote12345678"])
            self.assertFalse(sample_file.exists())


class ImageSearchSSRFTests(unittest.TestCase):
    def test_host_is_public_blocks_standard_non_public_ips(self) -> None:
        blocked = [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "0.0.0.0",
            "224.0.0.1",
            "::1",
            "fe80::1",
            "fc00::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:10.0.0.1",
        ]
        for ip in blocked:
            with self.subTest(ip=ip), patch("socket.getaddrinfo", return_value=_fake_addrinfo(ip)):
                self.assertFalse(image_search._host_is_public("example.test"), f"{ip} should be blocked")

        with patch("socket.getaddrinfo", return_value=_fake_addrinfo("93.184.216.34")):
            self.assertTrue(image_search._host_is_public("example.test"))

    def test_finding_s3_cgnat_100_64_blocked(self) -> None:
        """Confirms finding S3(c): RFC 6598 CGNAT 100.64.0.1 passes _host_is_public."""
        with patch("socket.getaddrinfo", return_value=_fake_addrinfo("100.64.0.1")):
            self.assertFalse(
                image_search._host_is_public("cgnat.example.test"),
                "FINDING S3: _host_is_public returned True for CGNAT 100.64.0.1 (is_global=False)",
            )

    def test_finding_s3_empty_dns_blocked(self) -> None:
        """Confirms finding S3(b): empty getaddrinfo [] passes _host_is_public."""
        with patch("socket.getaddrinfo", return_value=[]):
            self.assertFalse(
                image_search._host_is_public("empty.example.test"),
                "FINDING S3: _host_is_public returned True when socket.getaddrinfo returned []",
            )

    def test_finding_s3_download_public_image_blocks_302_redirect_to_internal(self) -> None:
        """Confirms finding S3(a): download_public_image follows HTTP 302 from a public
        host straight to http://127.0.0.1/ or http://169.254.169.254/ with zero re-check.

        Uses a fully offline fake HTTP handler plugged into urllib's real HTTPRedirectHandler.
        """
        for internal_target in ("http://127.0.0.1:8000/secret", "http://169.254.169.254/latest/meta-data/"):
            with self.subTest(target=internal_target):
                fetched_urls: list[str] = []

                class OfflineHTTPHandler(urllib.request.HTTPHandler):
                    def http_open(self, req: urllib.request.Request):
                        url = req.full_url
                        fetched_urls.append(url)
                        if url.startswith("http://public.example.test/"):
                            return _FakeHTTPResponse(
                                b"",
                                status=302,
                                headers={"Location": internal_target},
                                url=url,
                            )
                        return _FakeHTTPResponse(b"INTERNAL-SECRET", status=200, url=url)

                opener = urllib.request.build_opener(OfflineHTTPHandler)

                def fake_getaddrinfo(host: str, *args: Any, **kwargs: Any):
                    if host == "public.example.test":
                        return _fake_addrinfo("93.184.216.34")
                    if host == "127.0.0.1":
                        return _fake_addrinfo("127.0.0.1")
                    return _fake_addrinfo("169.254.169.254")

                real_build_opener = urllib.request.build_opener
                with (
                    patch("storyboard.image_search.require_online"),
                    patch("socket.getaddrinfo", side_effect=fake_getaddrinfo),
                    patch("urllib.request.build_opener", side_effect=lambda *handlers: real_build_opener(OfflineHTTPHandler, *handlers)),
                ):
                    with self.assertRaises(ValueError):
                        image_search.download_public_image("http://public.example.test/photo.jpg")
                self.assertNotIn(
                    internal_target,
                    fetched_urls,
                    f"FINDING S3: download_public_image followed 302 redirect to {internal_target}",
                )

    def test_prune_sessions_and_resolve_result(self) -> None:
        saved = dict(image_search._SESSIONS)
        try:
            image_search._SESSIONS.clear()
            now = time.time()
            image_search._SESSIONS["expired"] = {"created": now - image_search._SESSION_TTL_SEC - 10, "by_id": {"r1": "https://a.test/1.jpg"}}
            for i in range(image_search._MAX_SESSIONS + 5):
                image_search._SESSIONS[f"s{i:03d}"] = {"created": now - (100 - i), "by_id": {"r1": f"https://a.test/{i}.jpg"}}
            with self.assertRaises(KeyError):
                image_search.resolve_search_result_url("expired", "r1")
            self.assertLessEqual(len(image_search._SESSIONS), image_search._MAX_SESSIONS)
            self.assertNotIn("s000", image_search._SESSIONS)
            self.assertEqual(
                image_search.resolve_search_result_url(f"s{image_search._MAX_SESSIONS + 4:03d}", "r1"),
                f"https://a.test/{image_search._MAX_SESSIONS + 4}.jpg",
            )
            with self.assertRaises(KeyError):
                image_search.resolve_search_result_url(f"s{image_search._MAX_SESSIONS + 4:03d}", "missing")
        finally:
            image_search._SESSIONS.clear()
            image_search._SESSIONS.update(saved)


class PathContainmentAndProfileTests(unittest.TestCase):
    def test_finding_s4_delete_character_profile_sibling_prefix_escape(self) -> None:
        """Confirms finding S4(a): character_profiles.delete_character_profile:741-742
        deletes a sibling `profiles_evil` directory without any symlink."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
        ):
            root = prepro_store.assets_dir(PROJECT_ID)
            evil_dir = root / "profiles_evil"
            evil_dir.mkdir(parents=True, exist_ok=True)
            victim = evil_dir / "keep_me.txt"
            victim.write_text("do not delete", encoding="utf-8")

            evil_cid = "x/../../profiles_evil"
            bundle = {"bible": {"characters": [{"id": evil_cid, "name": "EVIL", "profile": {}}]}}
            character_profiles.delete_character_profile(PROJECT_ID, bundle, evil_cid)
            self.assertTrue(
                victim.is_file(),
                "FINDING S4: delete_character_profile deleted sibling directory profiles_evil/ via startswith prefix match",
            )

    def test_finding_s4_valid_view_path_sibling_prefix_escape(self) -> None:
        """Confirms finding S4(b): character_profiles._valid_view_path:116 uses
        str(full).startswith(str(root)) without os.sep."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
        ):
            root = prepro_store.assets_dir(PROJECT_ID).resolve()
            sibling = root.parent / "assets_evil"
            sibling.mkdir(parents=True, exist_ok=True)
            secret = sibling / "secret.png"
            secret.write_bytes(_make_valid_png(7))

            link_path = root / "link.png"
            used_real_symlink = False
            try:
                os.symlink(secret, link_path)
                used_real_symlink = True
            except OSError:
                link_path.write_bytes(b"placeholder")

            real_resolve = Path.resolve

            def fake_resolve(self_path: Path, *args: Any, **kwargs: Any) -> Path:
                if not used_real_symlink and self_path.name == "link.png":
                    return secret
                return real_resolve(self_path, *args, **kwargs)

            with patch.object(Path, "resolve", fake_resolve):
                try:
                    val = character_profiles._valid_view_path(PROJECT_ID, "link.png")
                except ValueError:
                    self.fail(
                        "FINDING S4: _valid_view_path:116 passed startswith check on assets_evil/secret.png and crashed in relative_to()"
                    )
                self.assertIsNone(val, "FINDING S4: _valid_view_path:116 accepted assets_evil/secret.png")

    def test_finding_s4_routes_api_prepro_asset_sibling_prefix_escape(self) -> None:
        """Confirms finding S4(c): routes.api_prepro_asset:2162 serves sibling-prefix
        files (`assets_evil/secret.png`) because str(full).startswith(str(root)) lacks os.sep."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
        ):
            root = prepro_store.assets_dir(PROJECT_ID).resolve()
            sibling = root.parent / "assets_evil"
            sibling.mkdir(parents=True, exist_ok=True)
            secret = sibling / "secret.png"
            secret.write_bytes(_make_valid_png(7))

            link_path = root / "link.png"
            used_real_symlink = False
            try:
                os.symlink(secret, link_path)
                used_real_symlink = True
            except OSError:
                link_path.write_bytes(b"placeholder")

            real_resolve = Path.resolve

            def fake_resolve(self_path: Path, *args: Any, **kwargs: Any) -> Path:
                if not used_real_symlink and self_path.name == "link.png":
                    return secret
                return real_resolve(self_path, *args, **kwargs)

            with patch.object(Path, "resolve", fake_resolve):
                try:
                    resp = routes.api_prepro_asset(project_id=PROJECT_ID, path="link.png")
                except routes.HTTPException as exc:
                    self.assertIn(exc.status_code, (400, 404))
                else:
                    self.fail(
                        f"FINDING S4: api_prepro_asset:2162 served sibling-prefix file {resp.path}"
                    )

    @given(
        status=st.sampled_from(["pending_review", "rejected", "draft", "", None, "APPROVED"]),
    )
    @settings(max_examples=20, deadline=None)
    def test_profile_approval_gate_blocks_non_approved(self, status: Any) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
        ):
            rel = "profiles/char_maya/front.png"
            img_path = prepro_store.assets_dir(PROJECT_ID) / rel
            img_path.parent.mkdir(parents=True, exist_ok=True)
            img_path.write_bytes(_make_valid_png(11))

            char = {
                "id": "char_maya",
                "profile": {
                    "status": status,
                    "views": {"front": {"path": rel}},
                },
            }
            self.assertIsNone(character_profiles.approved_profile_primary_path(PROJECT_ID, char))
            self.assertIsNone(character_profiles.select_character_profile_view(PROJECT_ID, char, {"angle": "frontal"}))

            # Flip to approved -> returns path
            char["profile"]["status"] = "approved"
            self.assertEqual(character_profiles.approved_profile_primary_path(PROJECT_ID, char), rel)
            self.assertEqual(
                character_profiles.select_character_profile_view(PROJECT_ID, char, {"angle": "frontal"}),
                (rel, "front"),
            )

    def test_is_profile_stale_detects_likeness_change(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
        ):
            rel = "likeness/char_maya/face.png"
            face = prepro_store.assets_dir(PROJECT_ID) / rel
            face.parent.mkdir(parents=True, exist_ok=True)
            face.write_bytes(_make_valid_png(1))

            char: dict[str, Any] = {"id": "char_maya", "likeness_paths": [rel]}
            _paths, digest = character_profiles.source_likeness_digest(PROJECT_ID, char)
            char["profile"] = {"mode": "photo_anchored", "source_likeness_sha256": digest}
            self.assertFalse(character_profiles.is_profile_stale(PROJECT_ID, char))

            # Mutate likeness bytes -> stale
            face.write_bytes(_make_valid_png(2))
            self.assertTrue(character_profiles.is_profile_stale(PROJECT_ID, char))

            # The first photo supersedes a previously script-only identity.
            char["profile"] = {"mode": "script_to_face", "source_likeness_sha256": ""}
            self.assertTrue(character_profiles.is_profile_stale(PROJECT_ID, char))
            char["likeness_paths"] = []
            self.assertFalse(character_profiles.is_profile_stale(PROJECT_ID, char))


class ImageFeedbackInvariantTests(unittest.TestCase):
    @given(
        bad_status=st.text(min_size=1, max_size=16).filter(lambda s: s not in image_feedback.STATUSES),
    )
    @settings(max_examples=30, deadline=None)
    def test_clean_entry_rejects_invalid_status(self, bad_status: str) -> None:
        with self.assertRaises(ValueError):
            image_feedback._clean_entry(bad_status, [], "")

    @given(
        bad_cat=st.text(min_size=1, max_size=20).filter(lambda c: c not in image_feedback.CATEGORY_IDS),
    )
    @settings(max_examples=30, deadline=None)
    def test_clean_entry_rejects_invalid_category(self, bad_cat: str) -> None:
        with self.assertRaises(ValueError):
            image_feedback._clean_entry("fix", [bad_cat], "")

    @given(extra=st.integers(min_value=1, max_value=200))
    @settings(max_examples=20, deadline=None)
    def test_clean_entry_rejects_overlong_note(self, extra: int) -> None:
        with self.assertRaises(ValueError):
            image_feedback._clean_entry("fix", ["likeness"], "a" * (image_feedback.MAX_NOTE + extra))

    @given(
        shot_statuses=st.lists(
            st.sampled_from(["unreviewed", "ok", "fix", "absent"]),
            min_size=0,
            max_size=25,
        )
    )
    @settings(max_examples=50, deadline=None)
    def test_summary_conservation_invariant(self, shot_statuses: list[str]) -> None:
        shots = [{"id": f"beat_{i:03d}"} for i in range(len(shot_statuses))]
        feedback = {
            f"beat_{i:03d}": {"status": st_val}
            for i, st_val in enumerate(shot_statuses)
            if st_val != "absent"
        }
        counts = image_feedback.summary(shots, feedback)
        self.assertEqual(counts["total"], len(shots))
        self.assertEqual(counts["ok"] + counts["fix"] + counts["unreviewed"], counts["total"])
        self.assertEqual(counts["reviewed"], counts["ok"] + counts["fix"])

    def test_save_feedback_mark_unreviewed_ok_and_thumbnail(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
        ):
            bundle = {
                "shot_plan": {
                    "shots": [
                        {"id": "beat_001", "beat_order": 1},
                        {"id": "beat_002", "beat_order": 2},
                        {"id": "beat_003", "beat_order": 3},
                    ]
                }
            }
            prepro_store.write_bundle(PROJECT_ID, bundle)

            # Invalid shot id & unknown shot
            with self.assertRaises(ValueError):
                image_feedback.save_feedback(PROJECT_ID, "../evil", "ok", [], "")
            with self.assertRaises(LookupError):
                image_feedback.save_feedback(PROJECT_ID, "beat_999", "ok", [], "")

            image_feedback.save_feedback(PROJECT_ID, "beat_001", "fix", ["props", "likeness", "likeness"], "fix prop")
            # mark_unreviewed_ok must preserve beat_001='fix' and only flip beat_002 & beat_003
            changed = image_feedback.mark_unreviewed_ok(PROJECT_ID, ["beat_001", "beat_002", "beat_003", "beat_999"])
            self.assertEqual(changed, 2)
            fb = image_feedback.read_feedback(PROJECT_ID)
            self.assertEqual(fb["beat_001"]["status"], "fix")
            self.assertEqual(fb["beat_001"]["categories"], ["likeness", "props"])
            self.assertEqual(fb["beat_002"]["status"], "ok")
            self.assertEqual(fb["beat_003"]["status"], "ok")

            # Thumbnail validation & generation
            still = image_feedback.still_path(PROJECT_ID, "beat_001")
            still.parent.mkdir(parents=True, exist_ok=True)
            still.write_bytes(_make_valid_png(9))
            with self.assertRaises(ValueError):
                image_feedback.thumbnail(PROJECT_ID, "../evil", 320)
            with self.assertRaises(ValueError):
                image_feedback.thumbnail(PROJECT_ID, "beat_001", 999)
            thumb = image_feedback.thumbnail(PROJECT_ID, "beat_001", 320)
            self.assertTrue(thumb.is_file())


if __name__ == "__main__":
    unittest.main()
