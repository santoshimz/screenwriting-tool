"""Offline unit tests for Gemini image generation, vision verification, and planning."""
from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from storyboard.cost_audit import audit_scope, start_run
from storyboard.generation_policy import provider_request, verifier_request
from storyboard.http_client import HttpError
from storyboard.image_providers import (
    DEFAULT_IMAGE_FALLBACK_CHAIN,
    GeminiProvider,
    ImageProviderError,
    generate_with_fallback,
    provider_available,
    provider_fallback_chain,
    vision_verify_with_receipt,
)
from storyboard.llm_client import resolve_llm_provider
from storyboard.llm_storyboard_planner import (
    plan_storyboard_beat,
    planner_model,
    planner_provider,
)


def _make_image_bytes(fmt: str = "PNG", color: tuple[int, int, int] = (40, 110, 190)) -> bytes:
    """Create a non-uniform image so stub detection does not reject it."""
    img = Image.new("RGB", (64, 36), color)
    for x in range(64):
        for y in range(36):
            img.putpixel((x, y), ((color[0] + x * 3) % 256, (color[1] + y * 5) % 256, (color[2] + x + y) % 256))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _base_env(**extra: str) -> dict[str, str]:
    env = {
        "OPENAI_API_KEY": "",
        "GEMINI_API_KEY": "",
        "GOOGLE_API_KEY": "",
        "XAI_API_KEY": "",
        "GROK_API_KEY": "",
        "PREPRO_LLM_PROVIDER": "",
        "SCRIPTBOX_OFFLINE": "",
        "PREPRO_ALLOW_IMAGE_STUBS": "",
        "PREPRO_IMAGE_FALLBACK_CHAIN": "",
        "PREPRO_CURSOR_GENERATEIMAGE": "0",
        "OPENAI_VERIFY_MODEL": "",
        "OPENAI_VERIFY_IMAGE_DETAIL": "",
        "GEMINI_IMAGE_MODEL": "",
        "GEMINI_IMAGE_ASPECT_RATIO": "",
        "GEMINI_IMAGE_SIZE": "",
        "GEMINI_VERIFY_MODEL": "",
        "GEMINI_PLANNER_MODEL": "",
        "PREPRO_LLM_STORYBOARD_PLANNER": "auto",
    }
    env.update(extra)
    return env


def _read_events(root: Path, project_id: str, run_id: str) -> list[dict]:
    path = root / project_id / "prepro_assets" / "audit" / "runs" / run_id / "events.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class _FakeBadRequest(Exception):
    def __init__(self, message: str = "unsupported json_schema keyword") -> None:
        super().__init__(message)
        self.status_code = 400


class _FakeChatResponse:
    def __init__(self, content: str, *, prompt_tokens: int = 100, completion_tokens: int = 40) -> None:
        self.choices = [SimpleNamespace(message=SimpleNamespace(content=content))]
        self.usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        self._request_id = "req_fake_gemini"


class GeminiRoutingTests(unittest.TestCase):
    def test_resolve_llm_provider_matrix(self) -> None:
        with patch.dict(os.environ, _base_env(), clear=False):
            self.assertEqual(resolve_llm_provider(), "unavailable")
            self.assertEqual(verifier_request([])["model"], "gpt-4o-mini")
            self.assertEqual(verifier_request([])["provider"], "unavailable")

        with patch.dict(os.environ, _base_env(GEMINI_API_KEY="gem-secret"), clear=False):
            self.assertEqual(resolve_llm_provider(), "gemini")
            self.assertEqual(planner_provider(), "gemini")
            self.assertEqual(planner_model(), "gemini-3.5-flash-lite")
            req = verifier_request([])
            self.assertEqual(req["provider"], "gemini")
            self.assertEqual(req["model"], "gemini-3.5-flash-lite")
            self.assertEqual(req["max_tokens"], 4096)

        with patch.dict(os.environ, _base_env(GOOGLE_API_KEY="goog-secret"), clear=False):
            self.assertEqual(resolve_llm_provider(), "gemini")
            self.assertTrue(provider_available("gemini"))

        with patch.dict(
            os.environ,
            _base_env(OPENAI_API_KEY="oa-secret", GEMINI_API_KEY="gem-secret"),
            clear=False,
        ):
            self.assertEqual(resolve_llm_provider(), "openai")
            self.assertEqual(verifier_request([])["provider"], "openai")
            self.assertEqual(verifier_request([])["model"], "gpt-4o-mini")

        with patch.dict(
            os.environ,
            _base_env(
                OPENAI_API_KEY="oa-secret",
                GEMINI_API_KEY="gem-secret",
                PREPRO_LLM_PROVIDER="gemini",
            ),
            clear=False,
        ):
            self.assertEqual(resolve_llm_provider(), "gemini")
            self.assertEqual(verifier_request([])["provider"], "gemini")

    def test_provider_request_gemini_has_no_hardcoded_dimensions(self) -> None:
        with patch.dict(os.environ, _base_env(GEMINI_IMAGE_ASPECT_RATIO="16:9"), clear=False):
            req = provider_request("gemini", "INT. DINER - NIGHT", 2)
        self.assertEqual(req["provider"], "gemini")
        self.assertEqual(req["model"], "gemini-nano-banana-3")
        self.assertEqual(req["endpoint"], "models/gemini-nano-banana-3:generateContent")
        self.assertTrue(req["references_supported"])
        self.assertEqual(req["reference_count"], 2)
        self.assertEqual(req["aspect_ratio"], "16:9")
        self.assertNotIn("size", req)
        self.assertNotIn("width", req)
        self.assertNotIn("height", req)

    def test_default_fallback_chain_includes_gemini(self) -> None:
        self.assertIn("gemini", DEFAULT_IMAGE_FALLBACK_CHAIN)
        with patch.dict(os.environ, _base_env(), clear=False):
            chain = provider_fallback_chain("auto")
        self.assertEqual(chain[:2], ["openai", "gemini"])


class GeminiImageProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.project_id = "proj_gem"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _assets_dir(self, pid: str) -> Path:
        p = self.root / pid / "prepro_assets"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def test_generate_text_only_and_multi_reference_with_audit(self) -> None:
        secret = "gem-test-secret-do-not-leak"
        png_out = _make_image_bytes("PNG")
        ref_png = _make_image_bytes("PNG", (200, 50, 50))
        ref_jpg = _make_image_bytes("JPEG", (50, 200, 80))
        calls: list[dict] = []

        def fake_request_json(method, url, *, headers=None, payload=None, timeout=120.0):
            calls.append({"method": method, "url": url, "headers": headers or {}, "payload": payload or {}})
            return {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": base64.b64encode(png_out).decode("ascii"),
                                    }
                                }
                            ]
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 500,
                    "candidatesTokenCount": 1290,
                    "totalTokenCount": 1790,
                    "promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 200},
                        {"modality": "IMAGE", "tokenCount": 300},
                    ],
                    "candidatesTokensDetails": [
                        {"modality": "IMAGE", "tokenCount": 1290},
                    ],
                },
            }

        with (
            patch.dict(os.environ, _base_env(GEMINI_API_KEY=secret), clear=False),
            patch("storyboard.cost_audit.assets_dir", side_effect=self._assets_dir),
            patch("storyboard.image_providers.request_json", side_effect=fake_request_json),
        ):
            run = start_run(self.project_id)
            with audit_scope(project_id=self.project_id, run_id=run["run_id"], beat_id="b1", attempt=1):
                out_single = GeminiProvider().generate("Rainy alley establishing shot")
                out_refs = GeminiProvider().generate("Two actors at counter", [ref_png, ref_jpg])

        self.assertTrue(out_single.startswith(b"\x89PNG"))
        self.assertTrue(out_refs.startswith(b"\x89PNG"))
        self.assertEqual(len(calls), 2)

        for call in calls:
            self.assertNotIn(secret, call["url"])
            self.assertEqual(call["headers"].get("x-goog-api-key"), secret)
            self.assertEqual(call["payload"]["generationConfig"]["responseModalities"], ["IMAGE"])
            self.assertEqual(call["payload"]["generationConfig"]["imageConfig"]["aspectRatio"], "16:9")

        ref_parts = calls[1]["payload"]["contents"][0]["parts"]
        self.assertEqual(len(ref_parts), 3)
        self.assertEqual(ref_parts[0]["text"], "Two actors at counter")
        self.assertEqual(ref_parts[1]["inline_data"]["mime_type"], "image/png")
        self.assertEqual(ref_parts[2]["inline_data"]["mime_type"], "image/jpeg")

        events = _read_events(self.root, self.project_id, run["run_id"])
        self.assertEqual(len(events), 2)
        for evt in events:
            self.assertEqual(evt["provider"], "gemini")
            self.assertEqual(evt["model"], "gemini-nano-banana-3")
            self.assertEqual(evt["status"], "completed")
            self.assertTrue(evt["cost"]["exact"])
            self.assertAlmostEqual(
                evt["cost"]["total_usd"],
                (200 * 1.50 + 300 * 1.50 + 1290 * 30.00) / 1_000_000,
                places=8,
            )
            self.assertNotIn(secret, json.dumps(evt))

    def test_auto_fallback_selects_gemini_without_double_audit(self) -> None:
        png_out = _make_image_bytes("PNG")

        def fake_request_json(method, url, *, headers=None, payload=None, timeout=120.0):
            return {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": base64.b64encode(png_out).decode("ascii"),
                                    }
                                }
                            ]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 500, "totalTokenCount": 600},
            }

        with (
            patch.dict(os.environ, _base_env(GEMINI_API_KEY="gem-only-key"), clear=False),
            patch("storyboard.cost_audit.assets_dir", side_effect=self._assets_dir),
            patch("storyboard.image_providers.request_json", side_effect=fake_request_json),
        ):
            run = start_run(self.project_id)
            with audit_scope(project_id=self.project_id, run_id=run["run_id"], beat_id="b1", attempt=1):
                img, provider_used, skipped = generate_with_fallback(
                    "Wide neon street", preferred="auto", allow_cursor=False
                )

        self.assertEqual(provider_used, "gemini")
        self.assertEqual(skipped, [])
        self.assertTrue(img.startswith(b"\x89PNG"))
        events = _read_events(self.root, self.project_id, run["run_id"])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["provider"], "gemini")

    def test_moderation_blocks_stop_fallback_immediately(self) -> None:
        blocked_payloads = [
            {"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []},
            {"candidates": [{"finishReason": "IMAGE_SAFETY", "content": {"parts": []}}]},
        ]
        for payload in blocked_payloads:
            with (
                patch.dict(os.environ, _base_env(GEMINI_API_KEY="gem-key"), clear=False),
                patch("storyboard.image_providers.request_json", return_value=payload),
                patch("storyboard.image_providers.PollinationsProvider.generate") as mock_poll,
            ):
                with self.assertRaises(ImageProviderError) as ctx:
                    generate_with_fallback("blocked prompt", preferred="auto", allow_cursor=False)
                self.assertTrue(ctx.exception.moderation)
                mock_poll.assert_not_called()

    def test_http_error_redacts_api_key(self) -> None:
        secret = "super-secret-gem-key-123"
        err = HttpError(400, "Bad Request", json.dumps({"error": {"message": f"Invalid key {secret}"}}).encode())
        with (
            patch.dict(os.environ, _base_env(GEMINI_API_KEY=secret), clear=False),
            patch("storyboard.cost_audit.assets_dir", side_effect=self._assets_dir),
            patch("storyboard.image_providers.request_json", side_effect=err),
        ):
            run = start_run(self.project_id)
            with audit_scope(project_id=self.project_id, run_id=run["run_id"], beat_id="b1", attempt=1):
                with self.assertRaises(ImageProviderError) as ctx:
                    GeminiProvider().generate("test")
        self.assertNotIn(secret, str(ctx.exception))
        events = _read_events(self.root, self.project_id, run["run_id"])
        self.assertEqual(len(events), 1)
        self.assertNotIn(secret, json.dumps(events[0]))


class GeminiVerifierAndPlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.project_id = "proj_gem_llm"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _assets_dir(self, pid: str) -> Path:
        p = self.root / pid / "prepro_assets"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def test_vision_verify_routes_to_gemini_maps_detail_and_falls_back_on_schema_400(self) -> None:
        captured_kwargs: list[dict] = []
        captured_init: list[dict] = []

        class FakeClient:
            def __init__(self, **kwargs) -> None:
                captured_init.append(kwargs)
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def _create(self, **kwargs):
                captured_kwargs.append(kwargs)
                if len(captured_kwargs) == 1:
                    raise _FakeBadRequest("strict schema not supported")
                return _FakeChatResponse(
                    json.dumps({"items": [{"id": "c1", "pass": True, "notes": "looks good"}]})
                )

        checklist = [{"id": "c1", "category": "framing", "criterion": "Wide shot", "required": True}]
        with (
            patch.dict(
                os.environ,
                _base_env(GEMINI_API_KEY="gem-v-key", OPENAI_VERIFY_IMAGE_DETAIL="original"),
                clear=False,
            ),
            patch("storyboard.cost_audit.assets_dir", side_effect=self._assets_dir),
            patch("openai.OpenAI", FakeClient),
        ):
            run = start_run(self.project_id)
            with audit_scope(project_id=self.project_id, run_id=run["run_id"], beat_id="b1", attempt=1):
                results, meta = vision_verify_with_receipt(
                    checklist, "wide shot prompt", _make_image_bytes("PNG")
                )

        self.assertEqual(meta["provider"], "gemini")
        self.assertEqual(meta["status"], "completed")
        self.assertEqual(meta["image_detail"], "high")
        self.assertEqual(meta["response_format"], {"type": "json_object"})
        self.assertTrue(results[0]["pass"])
        self.assertIn("generativelanguage.googleapis.com/v1beta/openai/", captured_init[0]["base_url"])
        self.assertEqual(len(captured_kwargs), 2)
        self.assertEqual(captured_kwargs[1]["response_format"], {"type": "json_object"})
        events = _read_events(self.root, self.project_id, run["run_id"])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["provider"], "gemini")
        self.assertEqual(events[0]["status"], "completed")

    def test_planner_routes_to_gemini_with_schema_fallback_and_cache(self) -> None:
        captured_kwargs: list[dict] = []
        plan_payload = {
            "resolved_action": "Maya slides the envelope across the diner booth.",
            "active_character_ids": ["maya"],
            "narrative_intent": "Raise tension before the cut.",
            "story_exclusions": [],
            "blocking": ["Maya seated frame left"],
            "set_dressing": [],
            "continuity": {"location": "Diner booth", "lighting": "Warm neon", "wardrobe": [], "screen_direction": "left-to-right"},
            "reference_beat_ids": [],
            "physics": [],
            "inference_notes": [],
        }

        class FakeClient:
            def __init__(self, **kwargs) -> None:
                self.base_url = kwargs.get("base_url")
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def _create(self, **kwargs):
                captured_kwargs.append(kwargs)
                if len(captured_kwargs) == 1:
                    raise _FakeBadRequest("strict schema rejected")
                return _FakeChatResponse(json.dumps(plan_payload))

        bundle = {
            "bible": {
                "characters": [{"id": "maya", "name": "Maya", "description": "Detective"}],
                "locations": [{"id": "loc1", "name": "Diner", "description": "Late night booth"}],
            },
            "sequences": {"sequences": [{"id": "seq1", "scene_heading": "INT. DINER - NIGHT"}]},
            "shot_plan": {"shots": [{"id": "s1", "sequence_id": "seq1", "location_id": "loc1", "description": "Maya slides envelope"}]},
        }
        shot = bundle["shot_plan"]["shots"][0]

        with (
            patch.dict(os.environ, _base_env(GEMINI_API_KEY="gem-p-key"), clear=False),
            patch("storyboard.prepro_store.assets_dir", side_effect=self._assets_dir),
            patch("storyboard.cost_audit.assets_dir", side_effect=self._assets_dir),
            patch("openai.OpenAI", FakeClient),
        ):
            run = start_run(self.project_id)
            with audit_scope(project_id=self.project_id, run_id=run["run_id"], beat_id="s1", attempt=1):
                first = plan_storyboard_beat(self.project_id, bundle, shot, "Maya slides envelope")
                second = plan_storyboard_beat(self.project_id, bundle, shot, "Maya slides envelope")

        self.assertEqual(first["provider"], "gemini")
        self.assertEqual(first["status"], "completed")
        self.assertEqual(first["model"], "gemini-3.5-flash-lite")
        self.assertEqual(first["plan"]["resolved_action"], plan_payload["resolved_action"])
        self.assertEqual(second["status"], "cached")
        self.assertEqual(len(captured_kwargs), 2)
        self.assertIn("max_tokens", captured_kwargs[0])
        self.assertNotIn("max_completion_tokens", captured_kwargs[0])
        events = _read_events(self.root, self.project_id, run["run_id"])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["provider"], "gemini")


if __name__ == "__main__":
    unittest.main()
