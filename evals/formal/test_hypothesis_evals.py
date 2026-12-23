"""Hypothesis property-based and stateful model-checking evals against real storyboard code.

Runs 100% offline with temporary DRAFT_DIR roots and patched fake providers.
Zero network calls, zero API spend, and never touches the user's drafts/ directory.
"""
from __future__ import annotations

import hashlib
import io
import os
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from hypothesis import HealthCheck, given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
from PIL import Image

from storyboard import cost_audit, motion_jobs, prepro_store
from storyboard.generation_pipeline import (
    _automatic_attempt_limit,
    _bounded_reference_records,
    _verification_non_retry_reason,
    generate_one_shot,
)
from storyboard.generation_repair import build_generation_checkpoint, reconcile_generation_assets
from storyboard.image_providers import ImageProviderError, STUB_BG_RGB, is_stub_image_bytes
from storyboard.llm_storyboard_planner import AUTHORITY, normalize_plan
from storyboard.prepro_store import assets_dir, merge_preserve_manual, read_bundle, write_bundle

PROJECT_ID = "formal-eval-demo"


def _make_valid_png(seed: int, size: tuple[int, int] = (320, 180)) -> bytes:
    """Create a unique, >1KB non-stub PNG matching exact target dimensions."""
    rng = random.Random(seed)
    # Use a deterministic noisy strip so PNG stays >1KB and SHA-256 differs per seed.
    w, h = size
    raw = bytearray(w * h * 3)
    base_r = (seed * 53 + 17) % 256
    base_g = (seed * 97 + 41) % 256
    base_b = (seed * 131 + 73) % 256
    for i in range(0, len(raw), 3):
        raw[i] = (base_r + rng.getrandbits(4)) % 256
        raw[i + 1] = (base_g + rng.getrandbits(4)) % 256
        raw[i + 2] = (base_b + rng.getrandbits(4)) % 256
    buf = io.BytesIO()
    Image.frombytes("RGB", size, bytes(raw)).save(buf, format="PNG")
    data = buf.getvalue()
    assert len(data) > 1000 and not is_stub_image_bytes(data)
    return data


def _make_stub_png() -> bytes:
    """Create a PNG that matches storyboard.image_providers.is_stub_image_bytes."""
    buf = io.BytesIO()
    Image.new("RGB", (1280, 720), STUB_BG_RGB).save(buf, format="PNG")
    data = buf.getvalue()
    assert is_stub_image_bytes(data)
    return data


_CACHED_STUB_PNG = _make_stub_png()


def _demo_bundle() -> dict[str, Any]:
    return {
        "bible": {
            "characters": [
                {
                    "id": "char_maya",
                    "name": "MAYA",
                    "aliases": [],
                    "costume_lock": "a yellow rain slicker",
                    "likeness_paths": [],
                }
            ],
            "locations": [
                {"id": "loc_diner", "canonical_name": "ALL-NIGHT DINER", "int_ext": "INT"}
            ],
        },
        "sequences": {
            "sequences": [
                {
                    "id": "seq_01",
                    "scene_heading": "INT. ALL-NIGHT DINER - NIGHT",
                    "tod": "NIGHT",
                    "location_id": "loc_diner",
                    "character_ids": ["char_maya"],
                }
            ]
        },
        "shot_plan": {
            "shots": [
                {
                    "id": f"beat_{i:03d}",
                    "beat_order": i,
                    "sequence_id": "seq_01",
                    "location_id": "loc_diner",
                    "character_ids": ["char_maya"],
                    "action": f"MAYA checks her watch in beat {i}.",
                    "shot_size": "MS",
                    "angle": "eye-level",
                    "movement": "static",
                    "coverage": "single",
                    "lens_mm": 50,
                    "status": "pending",
                }
                for i in (1, 2, 3)
            ]
        },
        "continuity": {"locks": []},
        "aesthetic": {
            "style_template_id": "96",
            "selected_image_model": "auto",
        },
        "prompts": {"by_shot": {}},
        "verify": {"by_shot": {}},
        "assemble": {"layout": "horizontal", "items": []},
        "wardrobe": {
            "schema_version": "screenplay-wardrobe-v1",
            "analysis": {"status": "pending"},
            "items": [],
            "tryons": [],
        },
    }


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _FakeProvider:
    def __init__(self, pid: str, fn: Any) -> None:
        self.id = pid
        self._fn = fn

    def generate(self, prompt: str, refs: list[bytes] | None = None) -> bytes:
        return self._fn(prompt, refs)


class GenerationPipelineStateMachine(RuleBasedStateMachine):
    """Stateful model check driving real generate_one_shot / reconcile_generation_assets."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmp.name)
        self._patches = [
            patch("storyboard.prepro_store.DRAFT_DIR", tmp_path),
            patch("writing.draft_store.DRAFT_DIR", tmp_path),
            patch.dict(
                os.environ,
                {
                    "SCRIPTBOX_OFFLINE": "",
                    "PREPRO_LLM_STORYBOARD_PLANNER": "0",
                    "PREPRO_MAX_AUTOMATIC_ATTEMPTS": "2",
                    "PREPRO_IMAGE_FALLBACK_CHAIN": "openai,grok,pollinations",
                    "OPENAI_IMAGE_SIZE": "320x180",
                },
                clear=False,
            ),
        ]
        for p in self._patches:
            p.start()
        write_bundle(PROJECT_ID, _demo_bundle())
        self.root = assets_dir(PROJECT_ID)
        self.seq = 1
        # Track every SHA-256 ever legitimately written to selected.png per beat
        self.authorized_selected_hashes: dict[str, set[str]] = {
            f"beat_{i:03d}": set() for i in (1, 2, 3)
        }
        self.expected_selected_bytes: dict[str, bytes | None] = {
            f"beat_{i:03d}": None for i in (1, 2, 3)
        }
        self.forbidden_selected_hashes: set[str] = {_sha256(_CACHED_STUB_PNG)}
        self.prior_selected_history: dict[str, list[str]] = {
            f"beat_{i:03d}": [] for i in (1, 2, 3)
        }

    def teardown(self) -> None:
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    @rule(
        beat_idx=st.sampled_from([1, 2, 3]),
        auto_approve=st.booleans(),
        outcome_kind=st.sampled_from(
            [
                "pass",
                "fail_retryable",
                "fail_non_retryable",
                "stub_image",
                "moderation_block",
                "concurrent_swap_during_run",
            ]
        ),
    )
    def run_generation(self, beat_idx: int, auto_approve: bool, outcome_kind: str) -> None:
        shot_id = f"beat_{beat_idx:03d}"
        selected_path = self.root / "shots" / shot_id / "selected.png"
        before_bytes = selected_path.read_bytes() if selected_path.is_file() else None
        self.seq += 1
        cand_bytes = _make_valid_png(self.seq, size=(320, 180))
        downstream_called: list[str] = []

        def fake_get_provider(pid: str) -> _FakeProvider:
            if pid == "openai":
                if outcome_kind == "moderation_block":
                    return _FakeProvider(
                        pid,
                        lambda *_: (_ for _ in ()).throw(
                            ImageProviderError(
                                "moderation blocked",
                                code="moderation_blocked",
                                moderation=True,
                                moderation_stage="input",
                            )
                        ),
                    )
                if outcome_kind == "stub_image":
                    return _FakeProvider(pid, lambda *_: _CACHED_STUB_PNG)
                return _FakeProvider(pid, lambda *_: cand_bytes)

            def _downstream(*_args: Any) -> bytes:
                downstream_called.append(pid)
                if outcome_kind == "stub_image":
                    return _CACHED_STUB_PNG
                return cand_bytes

            return _FakeProvider(pid, _downstream)

        def fake_verify(checklist: list[dict[str, Any]], prompt: str, img: bytes, **_kw: Any):
            if outcome_kind == "concurrent_swap_during_run":
                self.seq += 1
                winner_bytes = _make_valid_png(self.seq, size=(320, 180))
                selected_path.parent.mkdir(parents=True, exist_ok=True)
                selected_path.write_bytes(winner_bytes)
                self.authorized_selected_hashes[shot_id].add(_sha256(winner_bytes))
                self.expected_selected_bytes[shot_id] = winner_bytes

            if outcome_kind in ("pass", "concurrent_swap_during_run"):
                items = [
                    {**item, "pass": True, "notes": "ok"}
                    for item in checklist
                ]
                return items, {"status": "completed", "reference_roles": []}

            if outcome_kind == "fail_retryable":
                items = [
                    {**item, "pass": item.get("category") != "framing", "notes": "bad framing"}
                    for item in checklist
                ]
                return items, {"status": "completed", "reference_roles": []}

            # fail_non_retryable: verifier unavailable stops retries immediately
            items = [{**item, "pass": None, "notes": "unavailable"} for item in checklist]
            return items, {"status": "unavailable", "reference_roles": []}

        with (
            patch("storyboard.image_providers.provider_available", return_value=True),
            patch("storyboard.image_providers.get_provider", side_effect=fake_get_provider),
            patch("storyboard.generation_pipeline.vision_verify_with_receipt", side_effect=fake_verify),
        ):
            if outcome_kind == "moderation_block":
                try:
                    generate_one_shot(
                        PROJECT_ID,
                        shot_id,
                        provider="auto",
                        max_attempts=2,
                        auto_approve=auto_approve,
                    )
                    raise AssertionError("moderation_block must raise ImageProviderError")
                except ImageProviderError as exc:
                    assert exc.moderation, f"Expected moderation flag on {exc}"
                assert downstream_called == [], (
                    f"Moderation block routed around to downstream provider(s): {downstream_called}"
                )
                after_bytes = selected_path.read_bytes() if selected_path.is_file() else None
                assert after_bytes == before_bytes, "Moderation block mutated selected.png"
                return

            if outcome_kind == "stub_image":
                self.forbidden_selected_hashes.add(_sha256(_CACHED_STUB_PNG))
                try:
                    generate_one_shot(
                        PROJECT_ID,
                        shot_id,
                        provider="auto",
                        max_attempts=2,
                        auto_approve=auto_approve,
                    )
                    raise AssertionError("stub_image must not succeed")
                except ImageProviderError:
                    pass
                after_bytes = selected_path.read_bytes() if selected_path.is_file() else None
                assert after_bytes == before_bytes, "Stub image mutated selected.png"
                return

            if outcome_kind in ("fail_retryable", "fail_non_retryable"):
                self.forbidden_selected_hashes.add(_sha256(cand_bytes))
                report = generate_one_shot(
                    PROJECT_ID,
                    shot_id,
                    provider="auto",
                    max_attempts=2,
                    auto_approve=auto_approve,
                )
                assert report["accepted"] is False
                if outcome_kind == "fail_non_retryable":
                    assert report["attempt"] == 1, "Non-retryable verifier status must stop after 1 attempt"
                after_bytes = selected_path.read_bytes() if selected_path.is_file() else None
                assert after_bytes == before_bytes, "Failed verification mutated selected.png"
                return

            if outcome_kind == "concurrent_swap_during_run":
                self.forbidden_selected_hashes.add(_sha256(cand_bytes))
                report = generate_one_shot(
                    PROJECT_ID,
                    shot_id,
                    provider="auto",
                    max_attempts=2,
                    auto_approve=auto_approve,
                )
                assert report.get("superseded_by_concurrent_acceptance") is not None
                after_bytes = selected_path.read_bytes() if selected_path.is_file() else None
                assert after_bytes == self.expected_selected_bytes[shot_id], (
                    "Late concurrent run overwrote winning selected.png"
                )
                return

            # outcome_kind == "pass"
            if auto_approve:
                if before_bytes is not None and before_bytes != cand_bytes:
                    self.prior_selected_history[shot_id].append(_sha256(before_bytes))
                self.authorized_selected_hashes[shot_id].add(_sha256(cand_bytes))
                self.expected_selected_bytes[shot_id] = cand_bytes
            else:
                self.forbidden_selected_hashes.add(_sha256(cand_bytes))

            report = generate_one_shot(
                PROJECT_ID,
                shot_id,
                provider="auto",
                max_attempts=2,
                auto_approve=auto_approve,
            )
            assert report["accepted"] is auto_approve

    @rule(beat_idx=st.sampled_from([1, 2, 3]))
    def simulate_crash_orphan_candidate(self, beat_idx: int) -> None:
        shot_id = f"beat_{beat_idx:03d}"
        self.seq += 1
        orphan_bytes = _make_valid_png(self.seq, size=(320, 180))
        self.forbidden_selected_hashes.add(_sha256(orphan_bytes))
        cand_path = self.root / "shots" / shot_id / "candidates" / f"attempt_{90 + self.seq}.png"
        cand_path.parent.mkdir(parents=True, exist_ok=True)
        cand_path.write_bytes(orphan_bytes)

    @rule()
    def run_reconcile(self) -> None:
        bundle = read_bundle(PROJECT_ID)
        updated, _meta = reconcile_generation_assets(PROJECT_ID, bundle)
        write_bundle(PROJECT_ID, updated)
        for shot in (updated.get("shot_plan") or {}).get("shots") or []:
            sid = shot["id"]
            selected_path = self.root / "shots" / sid / "selected.png"
            if not selected_path.is_file():
                assert shot.get("status") != "accepted", (
                    f"reconcile_generation_assets marked {sid} accepted with no selected.png"
                )

    @invariant()
    def selected_only_from_authorized_pass(self) -> None:
        for i in (1, 2, 3):
            sid = f"beat_{i:03d}"
            selected_path = self.root / "shots" / sid / "selected.png"
            if not selected_path.is_file():
                continue
            data = selected_path.read_bytes()
            digest = _sha256(data)
            assert digest not in self.forbidden_selected_hashes, (
                f"{sid} selected.png holds forbidden unverified/stub/orphan bytes"
            )
            assert digest in self.authorized_selected_hashes[sid], (
                f"{sid} selected.png holds unauthorized bytes not produced by verified pass"
            )

    @invariant()
    def replaced_selected_preserved_in_history(self) -> None:
        for i in (1, 2, 3):
            sid = f"beat_{i:03d}"
            for digest in self.prior_selected_history[sid]:
                hist_path = self.root / "shots" / sid / "history" / f"selected_{digest[:16]}.png"
                assert hist_path.is_file(), (
                    f"Prior selected.png hash {digest[:16]} missing from history for {sid}"
                )
                assert _sha256(hist_path.read_bytes()) == digest

    @invariant()
    def checkpoint_next_pending_matches_disk(self) -> None:
        bundle = read_bundle(PROJECT_ID)
        shots = list((bundle.get("shot_plan") or {}).get("shots") or [])
        cp = build_generation_checkpoint(PROJECT_ID, shots)
        expected_next = None
        for s in shots:
            sel = self.root / "shots" / s["id"] / "selected.png"
            if not sel.is_file() or sel.stat().st_size <= 1000 or is_stub_image_bytes(sel.read_bytes()):
                expected_next = s["id"]
                break
        assert cp["next_pending_beat"] == expected_next, (
            f"Checkpoint next_pending_beat={cp['next_pending_beat']} != expected {expected_next}"
        )


def _ref_strategy() -> st.SearchStrategy[dict[str, Any]]:
    kinds = st.sampled_from(["identity", "wardrobe", "grooming", "continuity", "other", ""])
    roles = st.sampled_from(
        [
            "Authoritative exact face identity reference for MAYA",
            "Virtual try-on wardrobe plate — never use as face identity",
            "Grooming calibration for hair silhouette only",
            "Accepted continuity frame — continuity-only, never use as face identity",
            "Location layout reference",
        ]
    )
    return st.fixed_dictionaries({"kind": kinds, "role": roles, "id": st.integers(0, 999)})


class StoryboardHypothesisEvalTests(unittest.TestCase):
    def test_generation_pipeline_state_machine(self) -> None:
        GenerationPipelineStateMachine.TestCase.settings = settings(
            max_examples=12,
            stateful_step_count=8,
            deadline=None,
            suppress_health_check=[HealthCheck.too_slow],
        )
        GenerationPipelineStateMachine.TestCase("runTest").runTest()

    @given(
        base_records=st.lists(_ref_strategy(), max_size=12),
        has_primary=st.booleans(),
        max_refs=st.integers(min_value=-5, max_value=20),
    )
    @settings(max_examples=100, deadline=None)
    def test_bounded_reference_records_invariants(
        self, base_records: list[dict[str, Any]], has_primary: bool, max_refs: int
    ) -> None:
        primary = {"kind": "repair_primary", "role": "PRIMARY REPAIR SOURCE", "id": -1} if has_primary else None
        out = _bounded_reference_records(base_records, primary, max_refs)
        limit = max(1, min(int(max_refs), 10))
        self.assertLessEqual(len(out), limit)
        if has_primary:
            self.assertGreaterEqual(len(out), 1)
            self.assertIs(out[0], primary)
            # Identify actual kinds as _bounded_reference_records sees them
            from storyboard.generation_pipeline import _reference_kind

            ids = [r for r in base_records if _reference_kind(r) == "identity"]
            conts = [
                r
                for r in base_records
                if _reference_kind(r) == "continuity"
                and _reference_kind(r) not in {"identity", "wardrobe", "grooming"}
            ]
            if len(ids) >= 4 and conts and limit >= 2:
                self.assertIs(out[1], conts[0])

    @given(
        n_id=st.integers(min_value=4, max_value=8),
        n_ward=st.integers(min_value=0, max_value=4),
        n_cont=st.integers(min_value=1, max_value=3),
        max_refs=st.integers(min_value=2, max_value=10),
    )
    @settings(max_examples=80, deadline=None)
    def test_bounded_reference_records_crowded_repair_anchor(
        self, n_id: int, n_ward: int, n_cont: int, max_refs: int
    ) -> None:
        primary = {"kind": "repair_primary", "role": "PRIMARY REPAIR SOURCE", "id": -1}
        identities = [
            {"kind": "identity", "role": f"Authoritative exact face identity #{i}", "id": i}
            for i in range(n_id)
        ]
        wardrobes = [
            {"kind": "wardrobe", "role": f"Virtual try-on wardrobe plate #{i}", "id": 100 + i}
            for i in range(n_ward)
        ]
        continuities = [
            {"kind": "continuity", "role": f"Accepted continuity frame #{i} — continuity-only", "id": 200 + i}
            for i in range(n_cont)
        ]
        base_records = [*identities, *wardrobes, *continuities]
        out = _bounded_reference_records(base_records, primary, max_refs)
        self.assertLessEqual(len(out), max_refs)
        self.assertIs(out[0], primary)
        self.assertIs(out[1], continuities[0], "Crowded repair must retain 1 continuity anchor in slot 1")

    @given(
        requested=st.integers(min_value=-10, max_value=50),
        env_cap=st.integers(min_value=-5, max_value=20),
    )
    @settings(max_examples=80, deadline=None)
    def test_automatic_attempt_limit_bounds(self, requested: int, env_cap: int) -> None:
        with patch.dict(os.environ, {"PREPRO_MAX_AUTOMATIC_ATTEMPTS": str(env_cap)}):
            res = _automatic_attempt_limit(requested)
        expected_env = max(1, min(env_cap, 5))
        self.assertGreaterEqual(res, 1)
        self.assertLessEqual(res, 5)
        self.assertLessEqual(res, expected_env)

    @given(
        status=st.sampled_from(["completed", "unavailable", "offline", "error", ""]),
        likeness_failed=st.booleans(),
        has_positive_identity=st.booleans(),
        include_negative_disclaimer=st.booleans(),
    )
    @settings(max_examples=80, deadline=None)
    def test_verification_non_retry_reason_invariants(
        self,
        status: str,
        likeness_failed: bool,
        has_positive_identity: bool,
        include_negative_disclaimer: bool,
    ) -> None:
        results = [
            {
                "id": "v_likeness",
                "category": "likeness",
                "required": True,
                "pass": not likeness_failed,
            }
        ]
        roles: list[str] = []
        if include_negative_disclaimer:
            roles.append("Virtual try-on wardrobe plate — never use as face identity")
        if has_positive_identity:
            roles.append("Authoritative exact face identity reference for MAYA")
        reason = _verification_non_retry_reason(
            results, {"status": status, "reference_roles": roles}
        )
        if status != "completed":
            self.assertIsNotNone(reason)
            self.assertTrue(reason.startswith("verifier_"))
        elif likeness_failed and not has_positive_identity:
            self.assertEqual(reason, "likeness_reference_missing")
        else:
            self.assertIsNone(reason)

    @given(
        bad_chars=st.lists(
            st.fixed_dictionaries(
                {
                    "id": st.text(min_size=1, max_size=16),
                    "role": st.text(max_size=20),
                    "evidence": st.text(max_size=20),
                    "confidence": st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
                }
            ),
            max_size=8,
        ),
        bad_refs=st.lists(
            st.fixed_dictionaries(
                {
                    "beat_id": st.sampled_from(["beat_001", "beat_002", "hallucinated_999", ""]),
                    "purpose": st.text(max_size=30),
                }
            ),
            max_size=10,
        ),
        bad_auth=st.text(max_size=24),
    )
    @settings(max_examples=80, deadline=None)
    def test_planner_normalize_grounding(
        self,
        bad_chars: list[dict[str, Any]],
        bad_refs: list[dict[str, Any]],
        bad_auth: str,
    ) -> None:
        context = {
            "characters": [{"id": "char_maya"}, {"id": "char_leo"}],
            "reference_candidates": [{"beat_id": "beat_001"}],
        }
        raw = {
            "resolved_action": "MAYA opens the diner door.",
            "active_characters": [{"id": "char_maya", "role": "lead", "evidence": "script", "confidence": 1.7}, *bad_chars],
            "reference_selection": bad_refs,
            "set_dressing": [{"detail": "rain on glass", "authority": bad_auth, "reason": "tod"}],
            "inference_notes": [{"claim": "wet pavement", "authority": bad_auth, "evidence": "night", "confidence": -0.5}],
        }
        plan = normalize_plan(raw, context)
        valid_cids = {"char_maya", "char_leo"}
        for row in plan["active_characters"]:
            self.assertIn(row["id"], valid_cids)
            self.assertGreaterEqual(row["confidence"], 0.0)
            self.assertLessEqual(row["confidence"], 1.0)
        seen = set()
        for ref in plan["reference_selection"]:
            self.assertEqual(ref["beat_id"], "beat_001")
            self.assertNotIn(ref["beat_id"], seen)
            seen.add(ref["beat_id"])
        self.assertLessEqual(len(plan["reference_selection"]), 5)
        for item in plan["set_dressing"]:
            self.assertIn(item["authority"], AUTHORITY)
        for note in plan["inference_notes"]:
            self.assertIn(note["authority"], AUTHORITY)
            self.assertGreaterEqual(note["confidence"], 0.0)
            self.assertLessEqual(note["confidence"], 1.0)

    @given(
        note=st.text(min_size=1, max_size=40),
        visual_desc=st.text(min_size=1, max_size=40),
        costume_lock=st.text(min_size=1, max_size=40),
        style_id=st.sampled_from(["96", "murari", "rockstar"]),
        custom_heading=st.text(min_size=1, max_size=40).filter(lambda s: s.strip() != ""),
    )
    @settings(max_examples=50, deadline=None)
    def test_merge_preserve_manual_invariants(
        self, note: str, visual_desc: str, costume_lock: str, style_id: str, custom_heading: str
    ) -> None:
        old = {
            "bible": {
                "characters": [
                    {
                        "id": "char_maya",
                        "name": "MAYA",
                        "notes": note,
                        "visual_desc": visual_desc,
                        "costume_lock": costume_lock,
                        "likeness_paths": ["likeness/maya.png"],
                    },
                    {"id": "char_extra", "name": "EXTRACAST", "manual": True, "notes": "keep me"},
                ],
                "locations": [{"id": "loc_1", "canonical_name": "DINER", "visual_desc": "neon booth"}],
            },
            "sequences": {
                "sequences": [
                    {
                        "id": "seq_01",
                        "default_scene_heading": "INT. DINER - NIGHT",
                        "source_scene_heading": "INT. DINER - NIGHT",
                        "scene_heading": custom_heading,
                        "look_mood": "noir",
                    }
                ]
            },
            "aesthetic": {"style_template_id": style_id, "selected_image_model": "openai"},
            "verify": {"by_shot": {"beat_001": {"accepted": True}}},
            "assemble": {"layout": "vertical", "items": ["beat_001"]},
            "wardrobe": {"schema_version": "screenplay-wardrobe-v1", "items": [{"id": "w1"}], "tryons": []},
        }
        new = {
            "bible": {
                "characters": [{"id": "char_maya", "name": "MAYA"}],
                "locations": [{"id": "loc_1", "canonical_name": "DINER"}],
            },
            "sequences": {
                "sequences": [
                    {
                        "id": "seq_01",
                        "default_scene_heading": "INT. DINER - NIGHT",
                        "source_scene_heading": "INT. DINER - NIGHT",
                        "scene_heading": "INT. DINER - NIGHT",
                    }
                ]
            },
            "aesthetic": {"style_template_id": "96", "selected_image_model": "auto"},
            "shot_plan": {"shots": []},
            "prompts": {"by_shot": {}},
        }
        merged = merge_preserve_manual(old, new)
        chars = {c["name"]: c for c in merged["bible"]["characters"]}
        self.assertEqual(chars["MAYA"]["notes"], note)
        self.assertEqual(chars["MAYA"]["visual_desc"], visual_desc)
        self.assertEqual(chars["MAYA"]["costume_lock"], costume_lock)
        self.assertEqual(chars["MAYA"]["likeness_paths"], ["likeness/maya.png"])
        self.assertIn("EXTRACAST", chars)
        self.assertEqual(merged["aesthetic"]["style_template_id"], style_id)
        self.assertEqual(merged["verify"], old["verify"])
        self.assertEqual(merged["wardrobe"], old["wardrobe"])
        self.assertEqual(merged["sequences"]["sequences"][0]["look_mood"], "noir")
        if custom_heading.strip().upper() != "INT. DINER - NIGHT":
            self.assertEqual(merged["sequences"]["sequences"][0]["scene_heading"], custom_heading.strip())

    def test_merge_preserve_manual_legacy_missing_source_heading_finding(self) -> None:
        """Confirms FINDING M1 against storyboard.prepro_store.merge_preserve_manual:494-505.

        When a legacy sequence lacks source_scene_heading, prev_source falls back to
        prev['scene_heading'] (the custom label itself), so custom != prev_source is False
        and recompute silently overwrites the custom heading with default_scene_heading.
        """
        old = {
            "bible": {"characters": [], "locations": []},
            "sequences": {
                "sequences": [
                    {
                        "id": "seq_01",
                        "default_scene_heading": "INT. DINER - NIGHT",
                        "scene_heading": "CUSTOM DINER OPENING",
                    }
                ]
            },
            "aesthetic": {},
        }
        new = {
            "bible": {"characters": [], "locations": []},
            "sequences": {
                "sequences": [
                    {
                        "id": "seq_01",
                        "default_scene_heading": "INT. DINER - NIGHT",
                        "scene_heading": "INT. DINER - NIGHT",
                    }
                ]
            },
            "aesthetic": {},
            "shot_plan": {"shots": []},
            "prompts": {"by_shot": {}},
        }
        merged = merge_preserve_manual(old, new)
        self.assertEqual(
            merged["sequences"]["sequences"][0]["scene_heading"],
            "CUSTOM DINER OPENING",
            "FINDING M1: merge_preserve_manual wiped custom scene_heading when source_scene_heading was absent",
        )

    @given(
        prompt=st.integers(min_value=0, max_value=1_000_000),
        cached=st.integers(min_value=0, max_value=1_000_000),
        completion=st.integers(min_value=0, max_value=1_000_000),
        text_in=st.integers(min_value=0, max_value=1_000_000),
        image_in=st.integers(min_value=0, max_value=1_000_000),
        image_out=st.integers(min_value=0, max_value=1_000_000),
        combined_in=st.integers(min_value=0, max_value=1_000_000),
    )
    @settings(max_examples=100, deadline=None)
    def test_cost_audit_token_math_and_report(
        self,
        prompt: int,
        cached: int,
        completion: int,
        text_in: int,
        image_in: int,
        image_out: int,
        combined_in: int,
    ) -> None:
        chat = cost_audit._chat_cost(
            "gpt-4o-mini",
            {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "prompt_tokens_details": {"cached_tokens": cached},
            },
        )
        for v in chat["components"].values():
            self.assertGreaterEqual(v, 0.0)
        self.assertAlmostEqual(chat["total_usd"], sum(chat["components"].values()), places=12)

        img = cost_audit._image_cost(
            "gpt-image-1",
            {
                "input_tokens": combined_in,
                "input_tokens_details": {"text_tokens": text_in, "image_tokens": image_in},
                "output_tokens_details": {"image_tokens": image_out},
            },
            {},
        )
        numeric = [v for v in img["components"].values() if isinstance(v, (int, float))]
        for v in numeric:
            self.assertGreaterEqual(v, 0.0)
        self.assertAlmostEqual(img["total_usd"], sum(numeric), places=12)
        unclassified = max(0, combined_in - text_in - image_in)
        self.assertEqual(img["exact"], unclassified == 0)

    def test_cost_audit_report_totals_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)):
            run_id = cost_audit.start_run(PROJECT_ID)["run_id"]
            with cost_audit.audit_scope(project_id=PROJECT_ID, run_id=run_id, beat_id="beat_001", operation="verify"):
                cost_audit.record_call(
                    provider="openai",
                    endpoint="chat.completions",
                    model="gpt-4o-mini",
                    status="completed",
                    usage={"prompt_tokens": 1000, "completion_tokens": 200},
                )
                cost_audit.record_call(
                    provider="openai",
                    endpoint="images.generate",
                    model="gpt-image-1",
                    status="completed",
                    usage={"input_tokens": 500},
                )
                cost_audit.record_call(
                    provider="openai",
                    endpoint="images.generate",
                    model="gpt-image-1",
                    status="error",
                    error="timeout",
                )
            report = cost_audit.build_report(PROJECT_ID, run_id)
            totals = report["totals"]
            self.assertEqual(totals["calls"], len(report["events"]))
            self.assertEqual(
                totals["reported_usd"],
                round(totals["exact_usd"] + totals["estimated_usd"], 8),
            )
            self.assertEqual(totals["is_fully_exact"], totals["non_exact_calls"] == 0)
            self.assertEqual(totals["unknown_cost_calls"], 1)

            # Fail closed if ledger write fails
            with (
                cost_audit.audit_scope(project_id=PROJECT_ID, run_id=run_id, beat_id="beat_001"),
                patch("storyboard.cost_audit._run_dir", side_effect=OSError("disk full")),
            ):
                with self.assertRaises(cost_audit.AuditPersistenceError):
                    cost_audit.record_call(
                        provider="offline",
                        endpoint="local",
                        model="offline",
                        status="completed",
                    )

    @given(
        max_usd=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=50, deadline=None)
    def test_create_job_max_usd_zero_finding(self, max_usd: float) -> None:
        """Regression B1 keeps an explicit zero cap even with a higher environment limit."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.DRAFT_DIR", Path(tmp)),
            patch("writing.draft_store.DRAFT_DIR", Path(tmp)),
            patch("storyboard.motion_jobs.enqueue"),
            patch.dict(os.environ, {"PREPRO_MOTION_MAX_USD_PER_RUN": "25.0"}),
        ):
            job = motion_jobs.create_job(PROJECT_ID, ["beat_001"], max_usd=max_usd)
        self.assertLessEqual(
            job["max_usd"],
            max_usd,
            f"FINDING B1: create_job(..., max_usd={max_usd}) stored job['max_usd']={job['max_usd']} > {max_usd}",
        )


if __name__ == "__main__":
    unittest.main()
