"""Local live-server end-to-end test for ScriptBox (offline zero-spend mode).

Boots ``uvicorn server:app`` on an ephemeral localhost port against a temporary
``SCRIPTBOX_DATA_DIR`` with ``SCRIPTBOX_OFFLINE=1`` and walks the full workflow
over real HTTP requests:
  pages/assets -> writing draft/versions/PDF export & import -> prepro compute
  -> cast likeness & offline profile -> wardrobe continuity -> still generation
  & cost audit -> feedback review board & brief export -> voice/motion/timeline
  -> assemble probe -> clean shutdown.

Usage:
    .venv\\Scripts\\python.exe -m unittest evals/e2e/test_e2e_local.py -v
"""
from __future__ import annotations

import io
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ID = "e2e-midnight-run"

DEMO_ELEMENTS: list[dict[str, str]] = [
    {"type": "scene", "text": "INT. ALL-NIGHT DINER - NIGHT"},
    {"type": "action", "text": "Rain streaks the neon-lit glass. MAYA slides into the corner booth."},
    {"type": "character", "text": "MAYA"},
    {"type": "parenthetical", "text": "(quietly)"},
    {"type": "dialogue", "text": "You came back."},
    {"type": "character", "text": "LEO"},
    {"type": "dialogue", "text": "I never left."},
    {"type": "scene", "text": "INT. ALL-NIGHT DINER - CONTINUOUS"},
    {"type": "action", "text": "MAYA pushes a folded map across the laminate table."},
    {"type": "character", "text": "MAYA"},
    {"type": "dialogue", "text": "Train leaves at midnight."},
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_portrait_png(seed: int = 7, size: tuple[int, int] = (320, 320)) -> bytes:
    rng = random.Random(seed)
    w, h = size
    raw = bytearray(w * h * 3)
    for i in range(0, len(raw), 3):
        raw[i] = 110 + rng.getrandbits(5)
        raw[i + 1] = 140 + rng.getrandbits(5)
        raw[i + 2] = 175 + rng.getrandbits(5)
    buf = io.BytesIO()
    Image.frombytes("RGB", size, bytes(raw)).save(buf, format="PNG")
    return buf.getvalue()


def _encode_multipart(
    field_name: str, filename: str, content_type: str, data: bytes
) -> tuple[bytes, str]:
    boundary = f"----ScriptBoxE2E{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + data + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return body, f"multipart/form-data; boundary={boundary}"


class ScriptBoxLocalE2ETest(unittest.TestCase):
    server_proc: subprocess.Popen[str]
    tmp_dir: tempfile.TemporaryDirectory[str]
    base_url: str
    log_path: Path
    log_handle: Any
    state: dict[str, Any] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.TemporaryDirectory(prefix="scriptbox-e2e-")
        cls.state = {}
        port = _free_port()
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.log_path = Path(cls.tmp_dir.name) / "uvicorn.log"
        cls.log_handle = cls.log_path.open("w+", encoding="utf-8")

        env = {
            **os.environ,
            "SCRIPTBOX_DATA_DIR": cls.tmp_dir.name,
            "SCRIPTBOX_OFFLINE": "1",
            "SCRIPTBOX_RELOAD": "0",
            "SCRIPTBOX_AUTH_PASSWORD": "",
            "SCRIPTBOX_REQUIRE_AUTH": "0",
            "PREPRO_LLM_STORYBOARD_PLANNER": "0",
            "PREPRO_STORY_ANALYSIS_LLM": "0",
            "PREPRO_SCENE_SUMMARY": "0",
            "PREPRO_IMPORT_REVIEW_LLM": "0",
        }
        cls.server_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "server:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=cls.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )

        deadline = time.monotonic() + 20.0
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if cls.server_proc.poll() is not None:
                cls.log_handle.flush()
                tail = cls.log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                raise RuntimeError(f"uvicorn exited early ({cls.server_proc.returncode}):\n{tail}")
            try:
                status, _headers, raw = cls._request("GET", "/healthz", timeout=2.0)
                if status == 200 and json.loads(raw).get("status") == "ok":
                    return
            except Exception as exc:  # noqa: BLE001 - retry until startup completes
                last_err = exc
            time.sleep(0.2)

        cls._stop_server()
        tail = cls.log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"Server did not become healthy in time ({last_err}):\n{tail}")

    @classmethod
    def _stop_server(cls) -> None:
        proc = getattr(cls, "server_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        handle = getattr(cls, "log_handle", None)
        if handle is not None and not handle.closed:
            handle.close()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._stop_server()
        cls.tmp_dir.cleanup()

    @classmethod
    def _request(
        cls,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        multipart: tuple[str, str, str, bytes] | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, dict[str, str], bytes]:
        url = cls.base_url + path
        data: bytes | None = None
        headers: dict[str, str] = {}
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif multipart is not None:
            data, content_type = _encode_multipart(*multipart)
            headers["Content-Type"] = content_type
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()

    def _get_json(self, path: str) -> tuple[int, Any]:
        status, _h, raw = self._request("GET", path)
        return status, json.loads(raw.decode("utf-8"))

    def _post_json(self, path: str, body: dict[str, Any] | None = None) -> tuple[int, Any]:
        status, _h, raw = self._request("POST", path, json_body=body if body is not None else {})
        return status, json.loads(raw.decode("utf-8"))

    def _put_json(self, path: str, body: dict[str, Any]) -> tuple[int, Any]:
        status, _h, raw = self._request("PUT", path, json_body=body)
        return status, json.loads(raw.decode("utf-8"))

    def _server_log_tail(self) -> str:
        self.log_handle.flush()
        return self.log_path.read_text(encoding="utf-8", errors="replace")[-3000:]

    def test_01_pages_and_static_assets(self) -> None:
        checks = [
            ("/", "html"),
            ("/landing", "ScriptBox"),
            (f"/edit?p={PROJECT_ID}", "html"),
            (f"/prepro?p={PROJECT_ID}", "html"),
            (f"/feedback?p={PROJECT_ID}", "html"),
            ("/static/scriptbox.css", ":root"),
            ("/guides/ARCHITECTURE.html", "ScriptBox"),
        ]
        for path, marker in checks:
            with self.subTest(path=path):
                status, _h, raw = self._request("GET", path)
                self.assertEqual(status, 200, f"{path} failed: {raw[:200]!r}\n{self._server_log_tail()}")
                self.assertIn(marker.lower(), raw.decode("utf-8", errors="replace").lower())

    def test_02_writing_draft_versions_pdf_roundtrip(self) -> None:
        draft_payload = {
            "title": "The Midnight Run",
            "author": "E2E Test",
            "editorEntered": True,
            "beats": [{"elements": DEMO_ELEMENTS}],
        }
        status, saved = self._post_json(f"/api/draft?project_id={PROJECT_ID}", draft_payload)
        self.assertEqual(status, 200, saved)
        self.assertEqual(saved["title"], "The Midnight Run")

        status, listing = self._get_json("/api/drafts")
        self.assertEqual(status, 200)
        self.assertIn(PROJECT_ID, [row["project_id"] for row in listing["drafts"]])

        status, fetched = self._get_json(f"/api/draft?project_id={PROJECT_ID}")
        self.assertEqual(status, 200)
        self.assertEqual(fetched["title"], "The Midnight Run")
        self.assertEqual(len(fetched["beats"]), 1)

        status, ver = self._post_json(
            f"/api/draft/version?project_id={PROJECT_ID}",
            {**draft_payload, "label": "v1-e2e"},
        )
        self.assertEqual(status, 200, ver)
        self.assertTrue(ver["versionId"])

        status, vers = self._get_json(f"/api/draft/versions?project_id={PROJECT_ID}")
        self.assertEqual(status, 200)
        self.assertIn(ver["versionId"], [row["versionId"] for row in vers["versions"]])

        status, headers, pdf_bytes = self._request(
            "POST",
            "/api/export-pdf",
            json_body={
                "title": "The Midnight Run",
                "author": "E2E Test",
                "blocks": DEMO_ELEMENTS,
            },
        )
        self.assertEqual(status, 200, pdf_bytes[:300])
        self.assertIn("application/pdf", headers.get("content-type", ""))
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"), "Exported PDF missing %PDF- header")

        status, _h, imp_raw = self._request(
            "POST",
            "/api/import-pdf",
            multipart=("file", "midnight_run.pdf", "application/pdf", pdf_bytes),
        )
        self.assertEqual(status, 200, imp_raw[:400])
        imported = json.loads(imp_raw.decode("utf-8"))
        blob = json.dumps(imported).upper()
        self.assertIn("ALL-NIGHT DINER", blob)
        self.assertIn("MAYA", blob)

    def test_03_prepro_compute_and_story_review(self) -> None:
        status, computed = self._post_json(f"/api/prepro/compute?project_id={PROJECT_ID}")
        self.assertEqual(status, 200, f"compute failed: {computed}\n{self._server_log_tail()}")

        status, payload = self._get_json(f"/api/prepro?project_id={PROJECT_ID}")
        self.assertEqual(status, 200, payload)
        chars = payload.get("characters") or []
        seqs = payload.get("sequences") or []
        shots = payload.get("shots") or []
        maya = next((c for c in chars if (c.get("name") or "").upper() == "MAYA"), None)
        self.assertIsNotNone(maya, f"Expected MAYA in characters: {chars}")
        self.assertEqual(len(seqs), 2, f"Expected 2 sequences, got {len(seqs)}")
        self.assertGreaterEqual(len(shots), 2, f"Expected >=2 drawable shots, got {len(shots)}")

        self.state["maya_id"] = maya["id"]
        self.state["seqs"] = seqs
        self.state["shots"] = shots

        status, review = self._get_json(f"/api/prepro/story-review?project_id={PROJECT_ID}")
        self.assertEqual(status, 200, review)
        self.assertTrue(review.get("ok"))

    def test_04_cast_likeness_and_offline_profile(self) -> None:
        maya_id = self.state["maya_id"]
        png_bytes = _make_portrait_png()
        status, _h, raw = self._request(
            "POST",
            f"/api/prepro/character/likeness?project_id={PROJECT_ID}&character_id={urllib.parse.quote(maya_id)}",
            multipart=("file", "maya.png", "image/png", png_bytes),
        )
        self.assertEqual(status, 200, f"likeness upload failed: {raw[:400]!r}\n{self._server_log_tail()}")
        uploaded = json.loads(raw.decode("utf-8"))
        maya = next(c for c in uploaded["characters"] if c["id"] == maya_id)
        self.assertTrue(maya.get("likeness_paths"))
        asset_url = maya["likeness_urls"][0]

        status, _h, fetched_png = self._request("GET", asset_url)
        self.assertEqual(status, 200)
        self.assertTrue(fetched_png.startswith(b"\x89PNG"))

        status, prof = self._post_json(
            f"/api/prepro/character/profile/generate?project_id={PROJECT_ID}&character_id={urllib.parse.quote(maya_id)}",
            {"mode": "auto", "force": False},
        )
        self.assertEqual(status, 200, f"profile generate failed: {prof}\n{self._server_log_tail()}")
        self.assertTrue(prof.get("ok"))

        status, approved = self._post_json(
            f"/api/prepro/character/profile/approve?revision={prof['profile']['revision']}&project_id={PROJECT_ID}&character_id={urllib.parse.quote(maya_id)}",
        )
        self.assertEqual(status, 200, f"profile approve failed: {approved}\n{self._server_log_tail()}")
        self.assertEqual((approved.get("profile") or {}).get("status"), "approved")

    def test_05_wardrobe_catalog_and_offline_tryon(self) -> None:
        status, wd = self._get_json(f"/api/prepro/wardrobe?project_id={PROJECT_ID}")
        self.assertEqual(status, 200, wd)
        self.assertTrue(wd.get("ok"))
        seqs = wd.get("sequences") or []
        self.assertEqual(len(seqs), 2)
        self.assertEqual(
            seqs[1].get("wardrobe_continuity_id"),
            seqs[0].get("wardrobe_continuity_id"),
            f"CONTINUOUS scene did not inherit wardrobe_continuity_id: {seqs}",
        )
        items = (wd.get("wardrobe") or {}).get("items") or []
        if items:
            wid = items[0]["id"]
            status, gen = self._post_json(
                f"/api/prepro/wardrobe/item/generate?project_id={PROJECT_ID}",
                {"wardrobe_id": wid, "force": False},
            )
            self.assertEqual(status, 200, gen)
            status, tryon = self._post_json(
                f"/api/prepro/wardrobe/try-on?project_id={PROJECT_ID}",
                {"sequence_id": seqs[0]["id"], "character_id": self.state["maya_id"], "force": False},
            )
            self.assertEqual(status, 200, tryon)

    def test_06_generate_stills_and_cost_audit(self) -> None:
        status, started = self._post_json(
            f"/api/prepro/audit/start?project_id={PROJECT_ID}",
            {"label": "e2e offline run", "scope": "first two beats", "provider": "auto", "target_count": 2},
        )
        self.assertEqual(status, 200, started)
        run_id = started["run_id"]

        shots = self.state["shots"][:2]
        for ids in ([], [shot["id"] for shot in shots]):
            status, plan = self._post_json(
                f"/api/prepro/generation-order?project_id={PROJECT_ID}", {"shot_ids": ids}
            )
            self.assertEqual(status, 200, plan)
            self.assertEqual(plan["shot_ids"], ids)
        generated_ids: list[str] = []
        for shot in shots:
            sid = shot["id"]
            status, res = self._post_json(
                f"/api/prepro/generate?project_id={PROJECT_ID}",
                {
                    "shot_id": sid,
                    "provider": "auto",
                    "max_attempts": 2,
                    "auto_approve": True,
                    "audit_run_id": run_id,
                },
            )
            self.assertEqual(status, 200, f"generate {sid} failed: {res}\n{self._server_log_tail()}")
            # Offline mode has no vision verifier, so the app MUST keep frames unaccepted.
            self.assertFalse(res.get("accepted"), f"Offline unverified still must not auto-accept for {sid}: {res}")
            self.assertTrue(res.get("pending_review"), f"Expected pending_review=True for {sid}: {res}")
            self.assertEqual(res["attempts"][-1].get("non_retry_reason"), "verifier_offline")
            sel_status, _h, _raw = self._request(
                "GET", f"/api/prepro/asset?project_id={PROJECT_ID}&path=shots/{sid}/selected.png"
            )
            self.assertEqual(sel_status, 404, f"selected.png should not exist before human approval for {sid}")
            # Finding G1 fixed: pending.png / pending_url must be written on non-retryable exit.
            self.assertTrue(res.get("pending_url"), f"Expected pending_url for {sid}: {res}")
            status, _h, img_bytes = self._request("GET", res["pending_url"])
            self.assertEqual(status, 200, f"Expected generated image at {res['pending_url']}")
            self.assertTrue(img_bytes.startswith(b"\x89PNG"))
            # Simulate explicit human approval in the isolated temp data dir so downstream
            # feedback-board and motion-timeline steps exercise real generated PNGs.
            selected_file = Path(self.tmp_dir.name) / PROJECT_ID / "assets" / "shots" / sid / "selected.png"
            selected_file.write_bytes(img_bytes)
            generated_ids.append(sid)

        self.state["generated_ids"] = generated_ids

        status, finished = self._post_json(
            f"/api/prepro/audit/finish?project_id={PROJECT_ID}",
            {"run_id": run_id, "status": "completed"},
        )
        self.assertEqual(status, 200, finished)
        status, report = self._get_json(f"/api/prepro/audit?project_id={PROJECT_ID}&run_id={run_id}")
        self.assertEqual(status, 200, report)
        self.assertEqual(report["totals"]["reported_usd"], 0.0)

    def test_07_feedback_review_board_and_brief_export(self) -> None:
        beat_1, beat_2 = self.state["generated_ids"]

        status, fb = self._get_json(f"/api/prepro/feedback?project_id={PROJECT_ID}")
        self.assertEqual(status, 200, fb)
        by_id = {b["id"]: b for b in fb["beats"]}
        self.assertTrue(by_id[beat_1]["has_still"])
        self.assertTrue(by_id[beat_2]["has_still"])

        status, saved = self._put_json(
            f"/api/prepro/feedback/beat?project_id={PROJECT_ID}&shot_id={beat_1}",
            {"status": "fix", "categories": ["framing"], "note": "Tighten close-up"},
        )
        self.assertEqual(status, 200, saved)
        self.assertEqual(saved["entry"]["status"], "fix")

        status, marked = self._post_json(
            f"/api/prepro/feedback/mark-ok?project_id={PROJECT_ID}",
            {"shot_ids": [beat_2]},
        )
        self.assertEqual(status, 200, marked)
        self.assertEqual(marked["changed"], 1)

        status, headers, thumb = self._request(
            "GET", f"/api/prepro/feedback/thumb?project_id={PROJECT_ID}&shot_id={beat_1}&w=320"
        )
        self.assertEqual(status, 200, thumb[:200])
        self.assertIn("image/jpeg", headers.get("content-type", ""))
        self.assertTrue(thumb.startswith(b"\xff\xd8\xff"))

        status, exported = self._post_json(f"/api/prepro/feedback/export?project_id={PROJECT_ID}")
        self.assertEqual(status, 200, exported)
        self.assertEqual(exported["count"], 1)
        self.assertEqual(exported["brief"]["beats"][0]["id"], beat_1)
        self.assertEqual(exported["brief"]["beats"][0]["feedback"]["note"], "Tighten close-up")

    def test_08_voice_motion_estimate_timeline_and_assemble_probe(self) -> None:
        status, vc = self._get_json(f"/api/prepro/voice/config?project_id={PROJECT_ID}")
        self.assertEqual(status, 200, vc)
        self.assertTrue(vc["offline"])

        status, motion = self._get_json(f"/api/prepro/motion?project_id={PROJECT_ID}")
        self.assertEqual(status, 200, motion)

        status, est = self._post_json(
            f"/api/prepro/motion/estimate?project_id={PROJECT_ID}",
            {"beat_ids": self.state["generated_ids"]},
        )
        self.assertEqual(status, 200, est)
        self.assertTrue(est["totals"]["offline"])
        self.assertEqual(est["totals"]["estimated_usd"], 0.0)

        seq_id = self.state["seqs"][0]["id"]
        status, tl = self._get_json(
            f"/api/prepro/motion/timeline?project_id={PROJECT_ID}&sequence_id={urllib.parse.quote(seq_id)}"
        )
        self.assertEqual(status, 200, tl)
        starts = [b["start_s"] for b in tl["beats"]]
        self.assertEqual(starts, sorted(starts))
        self.assertGreaterEqual(tl["total_s"], 0.0)

        status, _h, assemble_raw = self._request(
            "POST",
            f"/api/prepro/assemble?project_id={PROJECT_ID}",
            json_body={"sequence_id": seq_id, "mode": "animatic"},
        )
        from storyboard.prepro_video import _resolve_ffmpeg

        if _resolve_ffmpeg():
            self.assertEqual(status, 200, assemble_raw[:400])
        else:
            # Finding G2 fixed: missing ffmpeg returns HTTP 400 JSON instead of unhandled HTTP 500.
            self.assertEqual(status, 400, assemble_raw[:400])

        status, _h, health = self._request("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(health).get("status"), "ok")


if __name__ == "__main__":
    unittest.main()
