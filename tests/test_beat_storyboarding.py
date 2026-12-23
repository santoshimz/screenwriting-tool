from __future__ import annotations

import base64
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["SCRIPTBOX_STORY_PACK_DIR"] = str(Path(__file__).resolve().parent / "fixtures" / "story_pack")

from storyboard.image_providers import (  # noqa: E402
    ImageProviderError,
    OpenAIProvider,
    generate_with_fallback,
    load_generation_reference_records,
    vision_verify_with_receipt,
)
from storyboard.generation_pipeline import (  # noqa: E402
    _automatic_attempt_limit,
    _bounded_reference_records,
    _concurrent_acceptance,
    _cross_beat_duplicate_result,
    _dimension_validation_result,
    _identity_only_reference_records,
    _normalize_near_match_dimensions,
    _prepare_checklist_for_shot,
    _preserve_replaced_selected,
    _prior_verifier_repair_constraints,
    _requires_fresh_identity_source,
    _requires_fresh_composition,
    _retryable_required_failures,
    _verification_non_retry_reason,
    _verified_adjacent_edit_anchor,
    _verified_adjacent_geography_edit_anchor,
    generation_call_plan,
    generate_one_shot,
)
from storyboard.prepro_compute import (  # noqa: E402
    build_verify_checklist,
    compute_from_draft,
    split_action_into_visual_beats,
)
from storyboard.generation_policy import (  # noqa: E402
    effective_prompt,
    load_operational_policy,
    manifest_checklist,
    policy_block,
    verifier_request,
)
from storyboard.wardrobe import (  # noqa: E402
    _apply_llm_assignments,
    assign_item,
    ensure_wardrobe_catalog,
    reconcile_generated_assets,
)


class WardrobeCatalogTests(unittest.TestCase):
    def _bundle(self) -> dict:
        costume = "muted beige shirt; charcoal trousers; brown belt and shoes"
        return {
            "bible": {
                "characters": [{"id": "char_leo", "name": "LEO", "likeness_paths": ["likeness/char_leo/ref.png"]}],
                "locations": [{"id": "loc_office", "canonical_name": "OFFICE"}],
            },
            "sequences": {
                "sequences": [
                    {"id": "seq_1", "location_id": "loc_office", "character_ids": ["char_leo"], "costume_by_character": {"char_leo": costume}, "wardrobe_continuity_id": "seq_1"},
                    {"id": "seq_2", "location_id": "loc_office", "character_ids": ["char_leo"], "costume_by_character": {"char_leo": costume}, "wardrobe_continuity_id": "seq_2"},
                ]
            },
            "shot_plan": {"shots": []},
        }

    def test_migration_deduplicates_identical_costumes(self) -> None:
        bundle = ensure_wardrobe_catalog(self._bundle())
        self.assertEqual(len(bundle["wardrobe"]["items"]), 1)
        ids = {
            seq["wardrobe_assignments"]["char_leo"]["wardrobe_id"]
            for seq in bundle["sequences"]["sequences"]
        }
        self.assertEqual(len(ids), 1)

    def test_group_frame_requires_distinct_wardrobe(self) -> None:
        shot = {
            "action": "Employees crowd around Leo in the office.",
            "character_ids": ["char_leo", "char_employee"],
        }
        characters = [
            {"id": "char_leo", "name": "LEO", "costume_lock": "slate blue shirt"},
            {"id": "char_employee", "name": "EMPLOYEE", "costume_lock": "muted olive overshirt"},
        ]
        checklist = build_verify_checklist(shot, None, characters, [])
        row = next(item for item in checklist if item["id"] == "v_wardrobe_distinct_principals")
        self.assertTrue(row["required"])
        self.assertIn("no cloned shirts", row["criterion"])

    def test_llm_plan_preserves_manual_item_and_prunes_superseded_inference(self) -> None:
        bundle = ensure_wardrobe_catalog(self._bundle())
        first = bundle["wardrobe"]["items"][0]
        first["source"] = "manual"
        bundle["wardrobe"]["items"].append(
            {
                **first,
                "id": "wardrobe_stale_inference",
                "source": "screenplay_inference",
            }
        )
        _apply_llm_assignments(
            bundle,
            [
                {
                    "sequence_id": "seq_1",
                    "character_id": "char_leo",
                    "name": "Leo office look",
                    "garment_description": "beige shirt and charcoal trousers",
                    "colors": ["beige", "charcoal"],
                    "materials": ["cotton"],
                    "accessories": "brown belt and shoes",
                    "cultural_context": "office",
                    "evidence": "screenplay",
                }
            ],
        )
        assignment = bundle["sequences"]["sequences"][0]["wardrobe_assignments"]["char_leo"]
        self.assertEqual(assignment["wardrobe_id"], first["id"])
        self.assertNotIn(
            "wardrobe_stale_inference",
            {item["id"] for item in bundle["wardrobe"]["items"]},
        )

    def test_assignment_propagates_only_inside_continuity_group(self) -> None:
        bundle = ensure_wardrobe_catalog(self._bundle())
        sequences = bundle["sequences"]["sequences"]
        sequences[1]["continued_from_sequence_id"] = "seq_1"
        existing = bundle["wardrobe"]["items"][0]
        bundle["wardrobe"]["items"].append({**existing, "id": "wardrobe_alt", "garment_description": "navy suit"})
        assigned = assign_item(bundle, "seq_1", "char_leo", "wardrobe_alt")
        self.assertEqual(assigned["sequences"]["sequences"][0]["wardrobe_assignments"]["char_leo"]["wardrobe_id"], "wardrobe_alt")
        self.assertEqual(assigned["sequences"]["sequences"][1]["wardrobe_assignments"]["char_leo"]["wardrobe_id"], "wardrobe_alt")

    def test_reusing_character_costume_reuses_cached_tryon(self) -> None:
        bundle = ensure_wardrobe_catalog(self._bundle())
        wid = bundle["wardrobe"]["items"][0]["id"]
        bundle["wardrobe"]["tryons"] = [
            {
                "key": __import__("hashlib").sha256(
                    f"char_leo|{wid}|".encode("utf-8")
                ).hexdigest()[:16],
                "character_id": "char_leo",
                "wardrobe_id": wid,
                "layer_variation": "",
                "path": "wardrobe/tryons/cached.png",
                "status": "ready",
            }
        ]
        assigned = assign_item(bundle, "seq_2", "char_leo", wid)
        row = assigned["sequences"]["sequences"][1]["wardrobe_assignments"]["char_leo"]
        self.assertEqual(row["tryon_status"], "ready")
        self.assertEqual(row["tryon_path"], "wardrobe/tryons/cached.png")

    def test_reconcile_recovers_completed_files_after_stale_bundle_write(self) -> None:
        bundle = ensure_wardrobe_catalog(self._bundle())
        wid = bundle["wardrobe"]["items"][0]["id"]
        key = __import__("hashlib").sha256(
            f"char_leo|{wid}|".encode("utf-8")
        ).hexdigest()[:16]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "wardrobe/items").mkdir(parents=True)
            (root / "wardrobe/tryons").mkdir(parents=True)
            (root / f"wardrobe/items/{wid}.png").write_bytes(b"catalog")
            (root / f"wardrobe/tryons/{key}.png").write_bytes(b"tryon")
            with patch("storyboard.prepro_store.assets_dir", return_value=root):
                recovered = reconcile_generated_assets("project", bundle)
        item = recovered["wardrobe"]["items"][0]
        self.assertEqual(item["image_status"], "ready")
        assignment = recovered["sequences"]["sequences"][0]["wardrobe_assignments"]["char_leo"]
        self.assertEqual(assignment["tryon_status"], "ready")
        self.assertEqual(assignment["tryon_path"], f"wardrobe/tryons/{key}.png")

    def test_replaced_garment_does_not_recover_an_obsolete_fitting(self) -> None:
        from storyboard.wardrobe import generate_item_image, generate_tryon_image

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("storyboard.prepro_store.assets_dir", return_value=Path(tmp)),
            patch("storyboard.image_providers.generate_with_fallback", return_value=(b"image", "openai", [])),
        ):
            face = Path(tmp) / "likeness/char_leo/ref.png"
            face.parent.mkdir(parents=True)
            face.write_bytes(b"actor")
            bundle = ensure_wardrobe_catalog(self._bundle())
            wid = bundle["wardrobe"]["items"][0]["id"]
            bundle, _ = generate_item_image("project", bundle, wid)
            bundle, original = generate_tryon_image("project", bundle, "seq_1", "char_leo")
            bundle, _ = generate_item_image("project", bundle, wid, force=True)
            self.assertTrue((Path(tmp) / original["path"]).is_file())
            recovered = reconcile_generated_assets("project", bundle)
            self.assertFalse(recovered["wardrobe"]["tryons"])
            for scene in recovered["sequences"]["sequences"]:
                self.assertNotIn("tryon_path", scene["wardrobe_assignments"]["char_leo"])
            recovered, updated = generate_tryon_image("project", recovered, "seq_1", "char_leo")
            self.assertNotEqual(original["path"], updated["path"])
            recovered["wardrobe"]["tryons"] = []
            restored = reconcile_generated_assets("project", recovered)
            self.assertEqual(restored["wardrobe"]["tryons"][0]["path"], updated["path"])

    def test_active_character_tryon_precedes_likeness_reference(self) -> None:
        bundle = ensure_wardrobe_catalog(self._bundle())
        seq = bundle["sequences"]["sequences"][0]
        seq["wardrobe_plate_paths_by_character"] = {"char_leo": "wardrobe/tryons/x.png"}
        shot = {"id": "beat_001", "sequence_id": "seq_1", "character_ids": ["char_leo"]}
        bundle["shot_plan"] = {"shots": [shot]}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "wardrobe/tryons").mkdir(parents=True)
            (root / "likeness/char_leo").mkdir(parents=True)
            (root / "wardrobe/tryons/x.png").write_bytes(b"tryon")
            (root / "likeness/char_leo/ref.png").write_bytes(b"identity")
            with patch("storyboard.prepro_store.assets_dir", return_value=root):
                records = load_generation_reference_records("project", bundle, shot)
        self.assertIn("virtual try-on wardrobe plate", records[0]["role"])
        self.assertTrue(any("exact face identity" in row["role"] for row in records))


class PolicyPlaybookTests(unittest.TestCase):
    def test_blank_verifier_model_uses_safe_default(self) -> None:
        with patch.dict("os.environ", {"OPENAI_VERIFY_MODEL": ""}, clear=False):
            request = verifier_request([])
        self.assertEqual(request["model"], "gpt-4o-mini")

    def test_operational_policy_loads_from_playbook(self) -> None:
        policy = load_operational_policy()
        self.assertEqual(policy.get("id"), "codex-storyboard-operational-policy-v62")
        self.assertTrue(policy.get("identity"))
        self.assertIn("physics", policy.get("checklist") or {})
        self.assertIn("identity_integration", policy.get("checklist") or {})
        self.assertIn("location_fidelity", policy.get("checklist") or {})
        self.assertIn("device_orientation", policy.get("checklist") or {})
        self.assertIn("moving vehicle", policy["checklist"]["physics"])
        self.assertIn("physical driver/passenger sides", policy["checklist"]["physics"])
        self.assertIn("camera viewpoints", policy["checklist"]["physics"])
        self.assertIn("unmistakably distinct", policy["checklist"]["cast_scope"])
        self.assertIn("medical tubes", policy["checklist"]["physics"])
        self.assertIn("vehicle-window actions", policy["checklist"]["physics"])
        self.assertIn("perspective-correct glass edge", policy["checklist"]["physics"])
        self.assertIn("visible breathing room", policy["checklist"]["framing"])
        self.assertIn("authorized format crop", policy["checklist"]["framing"])
        self.assertIn("canvas-extension edit", policy["checklist"]["framing"])
        self.assertIn("outpaints only coherent environment", policy["checklist"]["framing"])

    def test_temporal_reference_isolation_requires_owner_and_preserves_review_scope(self) -> None:
        rules = " ".join(load_operational_policy()["acceptance"])
        self.assertIn("immutable rejected evidence identifies a supplied adjacent frame", rules)
        self.assertIn("current owner may explicitly direct a separately authorized later run", rules)
        self.assertIn("exact current repair parent alone when sufficient", rules)
        self.assertIn("all untargeted content", rules)
        self.assertIn("Keep the rejected raster/report and exact prompt", rules)
        self.assertIn("ordered supplied versus inspected reference provenance", rules)
        self.assertIn("both existing neighbors with exact hashes", rules)
        self.assertIn("not an automatic filter, blanket neighbor ban, same-run retry", rules)
        self.assertIn("extra image-call allowance or verification waiver", rules)
        self.assertIn("comparative net gain and affected-join rechecks", rules)

    def test_policy_block_includes_playbook_text(self) -> None:
        block = policy_block()
        self.assertIn("Canonical Codex storyboard policy", block)
        self.assertIn("FACE GEOMETRY ONLY", effective_prompt("base", [{"role": "x"}]))
        self.assertIn("pasting in a portrait", block)
        self.assertIn("sole facial authority", block)
        self.assertIn("grooming calibration", block)
        self.assertIn("over-the-shoulder fragments", block)
        self.assertIn("identity-avoidance substitute", block)
        self.assertIn("unlabeled pictograms", block)
        self.assertIn("pseudo-writing", block)
        self.assertIn(
            "exact scripted count and state",
            effective_prompt("base", [{"role": "x"}]),
        )
        self.assertIn(
            "cannot re-anchor the drift",
            " ".join(load_operational_policy().get("acceptance") or []),
        )
        self.assertIn(
            "poison frame",
            " ".join(load_operational_policy().get("acceptance") or []),
        )
        self.assertIn(
            "never treat a generated continuity frame",
            effective_prompt("base", [{"role": "x"}]),
        )

    def test_mapped_cast_adds_identity_integration_verification(self) -> None:
        rows = manifest_checklist({"character_ids": ["char_leo"]}, {"char_leo"})
        by_id = {row["id"]: row for row in rows}
        self.assertIn("v_identity_integration", by_id)
        self.assertIn("shot size and lens intent", by_id["v_identity_integration"]["criterion"])
        self.assertTrue(by_id["v_identity_integration"]["required"])
        self.assertIn("over-the-shoulder fragments", by_id["v_likeness"]["criterion"])
        self.assertIn("fully off camera", by_id["v_likeness"]["criterion"])
        self.assertIn("may not be hidden", by_id["v_likeness"]["criterion"])
        self.assertIn("never merely to evade", by_id["v_framing"]["criterion"])

    def test_volume_only_grooming_invariant_uses_existing_likeness_gate(self) -> None:
        policy = load_operational_policy()
        invariant = policy["grooming_edit_invariant"]
        self.assertIn("When a grooming edit changes only volume or outer silhouette", invariant)
        for trait in (
            "authoritative hair texture and curl pattern",
            "strand density",
            "hairline",
            "part",
            "length",
            "facial-hair details",
            "underlying facial geometry",
        ):
            with self.subTest(trait=trait):
                self.assertIn(trait, invariant)
        self.assertIn("current timeline-scoped grooming lock may explicitly authorize", invariant)
        self.assertIn("apply only that authorized change while preserving all other traits", invariant)
        self.assertIn("Generated neighbors remain continuity-only", invariant)
        self.assertIn("never a replacement for mapped identity or current grooming authority", invariant)
        straight_prompt = effective_prompt("A person with straight hair listens.", [])
        self.assertIn("A person with straight hair listens.", straight_prompt)
        self.assertEqual(straight_prompt.count(invariant), 1)

        rows = manifest_checklist({"character_ids": ["char_artist"]}, {"char_artist"})
        likeness = next(row for row in rows if row["id"] == "v_likeness")
        self.assertTrue(likeness["required"])
        self.assertIn(invariant, likeness["criterion"])
        self.assertFalse(any(row["id"].startswith("v_grooming_volume") for row in rows))


class BeatPlanningTests(unittest.TestCase):
    def test_continuous_scene_inherits_exact_costume_from_previous_scene(self) -> None:
        draft = {
            "title": "Continuous wardrobe",
            "beats": [
                {"scene": "INT. OFFICE - NIGHT", "action": "LEO waits.", "character": "", "parenthetical": "", "dialogue": "", "transition": ""},
                {"scene": "EXT. OFFICE PARKING - CONTINUOUS", "action": "LEO walks to his car.", "character": "", "parenthetical": "", "dialogue": "", "transition": ""},
                {"scene": "INT. HOME - DAY", "action": "LEO enters.", "character": "", "parenthetical": "", "dialogue": "", "transition": ""},
            ],
        }
        bundle = compute_from_draft(draft)
        scenes = bundle["sequences"]["sequences"]
        self.assertEqual(scenes[1]["wardrobe_continuity_id"], scenes[0]["id"])
        self.assertEqual(scenes[1]["wardrobe_continued_from"], scenes[0]["id"])
        self.assertEqual(
            scenes[1]["costume_by_character"]["char_leo"],
            "office-appropriate shirt and trousers; closed shoes — workplace, no formal tuxedo",
        )
        self.assertEqual(scenes[2]["wardrobe_continuity_id"], scenes[2]["id"])
        self.assertNotIn("costume_by_character", scenes[2])

    def test_action_sentences_become_separate_visual_beats(self) -> None:
        text = (
            "He nods without stopping. He checks his phone. "
            "The elevator opens and then he steps inside."
        )
        self.assertEqual(
            split_action_into_visual_beats(text),
            [
                "He nods without stopping.",
                "He checks his phone.",
                "The elevator opens and then he steps inside.",
            ],
        )

    def test_pdf_line_wraps_and_orphans_merge_into_true_beats(self) -> None:
        text = (
            "The newsroom thins out\n"
            "in twos and threes — except around LEO, who moves like a man\n"
            "who is already late.\n"
            "He\n"
            "waves without looking up. The last train waits. Maya\n"
            "waits. The rain does not."
        )
        beats = split_action_into_visual_beats(text)
        self.assertTrue(all(b.rstrip().endswith((".", "!", "?")) for b in beats))
        self.assertFalse(any(b.strip() in {"He", "Maya", "waits."} for b in beats))
        self.assertIn("Maya waits.", beats)
        joined = " ".join(beats)
        self.assertIn("waves without looking up", joined)
        self.assertIn("The rain does not", joined)

    def test_short_lines_set_apart_are_beats(self) -> None:
        text = "LEO waits by the door. The hallway is quiet. |\nKnock\nSilence\nKnock again - softer.\n\nMAYA's shadow crosses the glass."
        self.assertEqual(
            split_action_into_visual_beats(text),
            [
                "LEO waits by the door.",
                "The hallway is quiet. |",
                "Knock",
                "Silence",
                "Knock again - softer.",
                "MAYA's shadow crosses the glass.",
            ],
        )

    def test_paragraph_final_sentence_without_full_stop_stays_a_beat(self) -> None:
        self.assertEqual(
            split_action_into_visual_beats("MAYA tries to calm him. She holds his hand"),
            ["MAYA tries to calm him.", "She holds his hand"],
        )

    def test_every_complete_sentence_is_its_own_beat(self) -> None:
        self.assertEqual(
            split_action_into_visual_beats("LEO raises a hand. It's gentle and final. Call ends."),
            ["LEO raises a hand.", "It's gentle and final.", "Call ends."],
        )

    def test_dialogue_is_its_own_beat(self) -> None:
        draft = {
            "title": "Test",
            "beats": [
                {"scene": "INT. OFFICE - NIGHT", "action": "", "character": "", "parenthetical": "", "dialogue": "", "transition": ""},
                {"scene": "", "action": "Lights dim.", "character": "", "parenthetical": "", "dialogue": "", "transition": ""},
                {"scene": "", "action": "", "character": "MAYA", "parenthetical": "", "dialogue": "", "transition": ""},
                {"scene": "", "action": "", "character": "", "parenthetical": "", "dialogue": "We leave now.", "transition": ""},
            ],
        }
        shots = compute_from_draft(draft)["shot_plan"]["shots"]
        kinds = [s["beat_kind"] for s in shots]
        self.assertIn("dialogue", kinds)
        dlg = next(s for s in shots if s["beat_kind"] == "dialogue")
        self.assertEqual(dlg["speaker"], "MAYA")
        self.assertEqual(dlg["dialogue"], "We leave now.")

    def test_coalesce_dedupes_menus_open_and_micro_atmosphere(self) -> None:
        from storyboard.prepro_compute import coalesce_visual_beats

        parts = [
            "Upscale restaurant.",
            "They collapse into chairs — feet sore, faces lit.",
            "Menus open.",
            "Menus open.",
            "Flirtation resumes like muscle memory.",
        ]
        out = coalesce_visual_beats(parts)
        self.assertLessEqual(len(out), 3)
        joined = " ".join(out).lower()
        self.assertIn("collapse into chairs", joined)
        # Duplicate "Menus open." must not survive as two separate beats.
        self.assertLessEqual(joined.count("menus open"), 1)

    def test_coalesce_respects_max_beats(self) -> None:
        from storyboard.prepro_compute import coalesce_visual_beats

        parts = [f"Beat number {i} happens on screen with purpose." for i in range(20)]
        out = coalesce_visual_beats(parts, max_beats=8)
        self.assertEqual(len(out), 8)

    def test_long_temporal_sentence_splits_at_then(self) -> None:
        first = "A" * 80
        second = "B" * 80
        self.assertEqual(
            split_action_into_visual_beats(f"{first} and then {second}"),
            [first, second],
        )


def _normalize_beat_key_safe(text: str) -> str:
    from storyboard.prepro_compute import _normalize_beat_key

    return _normalize_beat_key(text)

    def test_compute_uses_beat_ids_and_metadata(self) -> None:
        draft = {
            "title": "Test",
            "beats": [
                {
                    "elements": [
                        {"type": "scene", "text": "INT. OFFICE - NIGHT"},
                        {"type": "action", "text": "Lights dim. A man walks out."},
                    ]
                }
            ],
        }
        result = compute_from_draft(draft)
        shots = result["shot_plan"]["shots"]
        self.assertEqual([s["id"] for s in shots], ["beat_001", "beat_002"])
        self.assertEqual([s["beat_order"] for s in shots], [1, 2])
        self.assertTrue(all(s["beat_kind"] == "action" for s in shots))

    def test_default_scene_heading_from_slug_and_summary(self) -> None:
        from storyboard.prepro_compute import build_default_scene_heading, parse_heading

        parsed = parse_heading("int office – night")
        self.assertIsNotNone(parsed)
        assert parsed is not None
        heading = build_default_scene_heading(
            parsed=parsed,
            canonical_place="Office",
            summary="Owen waits for Nina",
        )
        self.assertEqual(heading, "Owen waits for Nina")

    def test_compute_sets_generated_default_heading(self) -> None:
        draft = {
            "title": "Test",
            "beats": [
                {
                    "elements": [
                        {"type": "scene", "text": "INT. CAFE - DAY"},
                        {"type": "action", "text": "Morning rush fills the cafe."},
                        {"type": "character", "text": "MAYA"},
                        {"type": "dialogue", "text": "Two coffees."},
                    ]
                }
            ],
        }
        result = compute_from_draft(draft)
        seq = result["sequences"]["sequences"][0]
        self.assertEqual(seq["source_scene_heading"], "INT. CAFE - DAY")
        self.assertEqual(seq["scene_heading_base"], "INT. CAFE - DAY")
        self.assertFalse(seq["default_scene_heading"].upper().startswith("INT."))
        self.assertNotIn(" — ", seq["default_scene_heading"])
        self.assertIn("scene_summary", seq)
        self.assertTrue(len(seq.get("scene_summary") or "") > 3)
        self.assertEqual(seq["scene_heading"], seq["default_scene_heading"])


class OpenAIProviderTests(unittest.TestCase):
    def test_references_use_image_edit_endpoint(self) -> None:
        calls: dict[str, object] = {}

        class Images:
            def edit(self, **kwargs):
                calls["edit"] = kwargs
                return SimpleNamespace(
                    data=[SimpleNamespace(b64_json=base64.b64encode(b"png").decode())]
                )

            def generate(self, **kwargs):
                calls["generate"] = kwargs
                raise AssertionError("generate should not be used when refs are supplied")

        fake_module = SimpleNamespace(
            OpenAI=lambda api_key=None: SimpleNamespace(images=Images())
        )
        env = {
            "OPENAI_API_KEY": "test-key",
            "OPENAI_IMAGE_MODEL": "gpt-image-2.5-sunburst",
        }
        with patch.dict(sys.modules, {"openai": fake_module}), patch.dict(
            os.environ, env, clear=False
        ):
            out = OpenAIProvider().generate("one visual beat", [b"reference"])

        self.assertEqual(out, b"png")
        self.assertIn("edit", calls)
        kwargs = calls["edit"]
        self.assertEqual(kwargs["input_fidelity"], "low")
        self.assertEqual(len(kwargs["image"]), 1)

    def test_moderation_block_is_structured_and_does_not_fallback(self) -> None:
        class ModerationError(Exception):
            status_code = 400
            body = {
                "error": {
                    "code": "moderation_blocked",
                    "moderation_stage": "input",
                    "safety_violations": ["sexual"],
                }
            }

        class Images:
            def generate(self, **kwargs):
                raise ModerationError("request rejected by safety system")

        fake_module = SimpleNamespace(
            OpenAI=lambda api_key=None: SimpleNamespace(images=Images())
        )
        fallback_called = False

        class FallbackProvider:
            def generate(self, prompt, refs=None):
                nonlocal fallback_called
                fallback_called = True
                return b"should-not-run"

        def provider(provider_id):
            return OpenAIProvider() if provider_id == "openai" else FallbackProvider()

        with patch.dict(sys.modules, {"openai": fake_module}), patch.dict(
            os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False
        ), patch("storyboard.image_providers.record_call"), patch(
            "storyboard.image_providers.provider_fallback_chain",
            return_value=["openai", "pollinations"],
        ), patch(
            "storyboard.image_providers.provider_available", return_value=True
        ), patch(
            "storyboard.image_providers.get_provider", side_effect=provider
        ):
            with self.assertRaises(ImageProviderError) as caught:
                generate_with_fallback("non-explicit story implication")

        self.assertTrue(caught.exception.moderation)
        self.assertEqual(caught.exception.code, "moderation_blocked")
        self.assertEqual(caught.exception.moderation_stage, "input")
        self.assertFalse(fallback_called)


class VisionVerifierTests(unittest.TestCase):
    def test_verifier_receives_candidate_and_labelled_likeness_reference(self) -> None:
        calls: dict[str, object] = {}

        class Completions:
            def create(self, **kwargs):
                calls["request"] = kwargs
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"items":[{"id":"v_likeness","pass":true,"notes":"matches"}]}'
                            )
                        )
                    ]
                )

        fake_module = SimpleNamespace(
            OpenAI=lambda api_key=None: SimpleNamespace(
                chat=SimpleNamespace(completions=Completions())
            )
        )
        checklist = [
            {
                "id": "v_likeness",
                "category": "likeness",
                "criterion": "Match the identity reference",
                "required": True,
            }
        ]
        references = [
            {
                "bytes": b"\xff\xd8\xffreference",
                "path": "likeness/leo.jpg",
                "role": "authoritative exact face identity for LEO",
            }
        ]
        with patch.dict(sys.modules, {"openai": fake_module}), patch.dict(
            os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False
        ), patch("storyboard.image_providers.record_call"):
            results, metadata = vision_verify_with_receipt(
                checklist, "prompt", b"candidate-png", reference_records=references
            )

        content = calls["request"]["messages"][0]["content"]
        images = [part for part in content if part["type"] == "image_url"]
        labels = [part["text"] for part in content if part["type"] == "text"]
        self.assertEqual(len(images), 2)
        self.assertEqual([part["image_url"]["detail"] for part in images], ["high", "high"])
        self.assertTrue(images[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertTrue(any("authoritative exact face identity" in label for label in labels))
        self.assertEqual(metadata["reference_count"], 1)
        self.assertTrue(results[0]["pass"])

    def test_verifier_can_opt_into_original_detail_for_supported_models(self) -> None:
        with patch.dict(
            os.environ,
            {"OPENAI_VERIFY_IMAGE_DETAIL": "original"},
            clear=False,
        ):
            request = verifier_request([], [])
        self.assertEqual(request["image_detail"], "original")

    def test_verifier_rejects_unknown_detail_values(self) -> None:
        with patch.dict(
            os.environ,
            {"OPENAI_VERIFY_IMAGE_DETAIL": "ultra"},
            clear=False,
        ):
            request = verifier_request([], [])
        self.assertEqual(request["image_detail"], "high")

    def test_missing_likeness_evidence_blocks_paid_retry(self) -> None:
        reason = _verification_non_retry_reason(
            [
                {
                    "category": "likeness",
                    "required": True,
                    "pass": False,
                }
            ],
            {"status": "completed", "reference_roles": []},
        )
        self.assertEqual(reason, "likeness_reference_missing")

    def test_verifier_error_blocks_paid_retry(self) -> None:
        reason = _verification_non_retry_reason(
            [{"category": "physics", "required": True, "pass": False}],
            {"status": "error", "reference_roles": []},
        )
        self.assertEqual(reason, "verifier_error")

    def test_omitted_verifier_item_is_unknown_and_blocks_retry(self) -> None:
        class Completions:
            def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"items":[{"id":"v_physics","pass":true,"notes":"ok"}]}'
                            )
                        )
                    ]
                )

        fake_module = SimpleNamespace(
            OpenAI=lambda api_key=None: SimpleNamespace(
                chat=SimpleNamespace(completions=Completions())
            )
        )
        checklist = [
            {"id": "v_physics", "category": "physics", "criterion": "Physics", "required": True},
            {"id": "v_likeness", "category": "likeness", "criterion": "Likeness", "required": True},
        ]
        with patch.dict(sys.modules, {"openai": fake_module}), patch.dict(
            os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False
        ), patch("storyboard.image_providers.record_call"):
            results, metadata = vision_verify_with_receipt(
                checklist,
                "prompt",
                b"candidate-png",
                reference_records=[
                    {"bytes": b"identity", "role": "authoritative exact face identity"}
                ],
            )

        self.assertEqual(metadata["status"], "incomplete")
        self.assertEqual(metadata["missing_criterion_ids"], ["v_likeness"])
        self.assertIsNone(results[1]["pass"])
        self.assertEqual(
            _verification_non_retry_reason(results, metadata), "verifier_incomplete"
        )


class RetryPolicyTests(unittest.TestCase):
    def test_identity_isolation_keeps_only_authoritative_mapped_portraits(self) -> None:
        records = [
            {"role": "accepted continuity frame for staging", "bytes": b"continuity"},
            {"role": "authoritative virtual try-on wardrobe plate", "bytes": b"wardrobe"},
            {"role": "authoritative exact face identity for LEO", "bytes": b"leo"},
            {"role": "validated grooming calibration for LEO", "bytes": b"hair"},
            {"role": "authoritative exact face identity for MAYA", "bytes": b"maya"},
            {"role": "authoritative geography plate", "bytes": b"location"},
        ]

        isolated = _identity_only_reference_records(records)

        self.assertEqual([row["bytes"] for row in isolated], [b"leo", b"maya"])
        self.assertTrue(
            all("authoritative exact face identity" in row["role"] for row in isolated)
        )

    def test_identity_isolation_requires_a_mapped_portrait(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires an active mapped likeness"):
            _identity_only_reference_records(
                [{"role": "accepted continuity frame", "bytes": b"pixels"}]
            )

    def test_explicit_adjacent_geography_anchor_preserves_verified_landmark_pixels(self) -> None:
        bundle = {
            "shot_plan": {
                "shots": [
                    {
                        "id": "beat_904",
                        "sequence_id": "seq_taj",
                        "location_id": "loc_taj",
                        "status": "pending",
                    },
                    {
                        "id": "beat_905",
                        "sequence_id": "seq_taj",
                        "location_id": "loc_taj",
                        "status": "accepted",
                    },
                ]
            }
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = root / "shots" / "beat_905" / "selected.png"
            selected.parent.mkdir(parents=True)
            selected.write_bytes(b"verified landmark pixels")

            record = _verified_adjacent_geography_edit_anchor(
                root, bundle, bundle["shot_plan"]["shots"][0], "beat_905"
            )

        self.assertIsNotNone(record)
        self.assertEqual(record["anchor_shot_id"], "beat_905")
        self.assertEqual(record["anchor_location"], "loc_taj")
        self.assertIn("signature structural-element counts", record["role"])
        self.assertIn("complete verifier", record["role"])

    def test_geography_anchor_rejects_a_different_location(self) -> None:
        bundle = {
            "shot_plan": {
                "shots": [
                    {
                        "id": "beat_001",
                        "sequence_id": "seq_1",
                        "location_id": "loc_gate",
                        "status": "accepted",
                    },
                    {
                        "id": "beat_002",
                        "sequence_id": "seq_1",
                        "location_id": "loc_garden",
                        "status": "pending",
                    },
                ]
            }
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = root / "shots" / "beat_001" / "selected.png"
            selected.parent.mkdir(parents=True)
            selected.write_bytes(b"pixels")
            with self.assertRaisesRegex(ValueError, "same location"):
                _verified_adjacent_geography_edit_anchor(
                    root, bundle, bundle["shot_plan"]["shots"][1], "beat_001"
                )

    def test_explicit_accepted_adjacent_still_can_anchor_identity_recovery(self) -> None:
        bundle = {
            "bible": {
                "characters": [
                    {
                        "id": "char_leo",
                        "name": "LEO",
                        "likeness_paths": ["likeness/char_leo/ref.png"],
                    }
                ]
            },
            "sequences": {
                "sequences": [
                    {"id": "seq_1", "character_ids": ["char_leo"]}
                ]
            },
            "shot_plan": {
                "shots": [
                    {
                        "id": "beat_001",
                        "sequence_id": "seq_1",
                        "character_ids": ["char_leo"],
                        "status": "accepted",
                    },
                    {
                        "id": "beat_002",
                        "sequence_id": "seq_1",
                        "character_ids": ["char_leo"],
                        "status": "pending",
                    },
                ]
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = root / "shots" / "beat_001" / "selected.png"
            selected.parent.mkdir(parents=True)
            selected.write_bytes(b"accepted pixels")

            record = _verified_adjacent_edit_anchor(
                root,
                bundle,
                bundle["shot_plan"]["shots"][1],
                "beat_001",
                ["char_leo"],
            )

        self.assertIsNotNone(record)
        self.assertEqual(record["anchor_shot_id"], "beat_001")
        self.assertEqual(record["shared_mapped_character_ids"], ["char_leo"])
        self.assertIn("PRIMARY VERIFIED ADJACENT PIXEL ANCHOR", record["role"])
        self.assertIn("sole facial authority", record["role"])

    def test_adjacent_identity_anchor_rejects_unaccepted_or_nonadjacent_beats(self) -> None:
        bundle = {
            "bible": {
                "characters": [
                    {"id": "char_leo", "likeness_paths": ["ref.png"]}
                ]
            },
            "sequences": {
                "sequences": [
                    {"id": "seq_1", "character_ids": ["char_leo"]}
                ]
            },
            "shot_plan": {
                "shots": [
                    {
                        "id": "beat_001",
                        "sequence_id": "seq_1",
                        "character_ids": ["char_leo"],
                        "status": "accepted",
                    },
                    {
                        "id": "beat_002",
                        "sequence_id": "seq_1",
                        "character_ids": ["char_leo"],
                        "status": "pending",
                    },
                    {
                        "id": "beat_003",
                        "sequence_id": "seq_1",
                        "character_ids": ["char_leo"],
                        "status": "pending",
                    },
                ]
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for beat in ("beat_001", "beat_002"):
                selected = root / "shots" / beat / "selected.png"
                selected.parent.mkdir(parents=True)
                selected.write_bytes(b"pixels")
            with self.assertRaisesRegex(ValueError, "immediately adjacent"):
                _verified_adjacent_edit_anchor(
                    root,
                    bundle,
                    bundle["shot_plan"]["shots"][2],
                    "beat_001",
                    ["char_leo"],
                )
            with self.assertRaisesRegex(ValueError, "already be accepted"):
                _verified_adjacent_edit_anchor(
                    root,
                    bundle,
                    bundle["shot_plan"]["shots"][2],
                    "beat_002",
                    ["char_leo"],
                )

    def test_one_pixel_provider_dimension_drift_is_normalized_before_verification(self) -> None:
        from io import BytesIO
        from PIL import Image

        def png(size: tuple[int, int], color: str) -> bytes:
            out = BytesIO()
            Image.new("RGB", size, color).save(out, format="PNG")
            return out.getvalue()

        repaired, info = _normalize_near_match_dimensions(
            png((1671, 941), "navy"),
            primary_reference={"bytes": png((1672, 941), "black")},
            provider_metadata={"size": "1536x1024"},
        )

        with Image.open(BytesIO(repaired)) as image:
            self.assertEqual(image.size, (1672, 941))
        self.assertTrue(info["normalized"])
        self.assertEqual(info["target_source"], "primary_repair_source")

    def test_material_aspect_mismatch_is_audibly_center_cropped_then_reverified(self) -> None:
        from io import BytesIO
        from PIL import Image

        source = BytesIO()
        Image.new("RGB", (1280, 720), "navy").save(source, format="PNG")
        candidate = BytesIO()
        Image.new("RGB", (1536, 1024), "black").save(candidate, format="PNG")

        cropped, info = _normalize_near_match_dimensions(
            candidate.getvalue(),
            primary_reference={"bytes": source.getvalue()},
            provider_metadata={"size": "1536x1024"},
            content_safe_crop_authorized=True,
        )

        with Image.open(BytesIO(cropped)) as image:
            self.assertEqual(image.size, (1536, 864))
        self.assertTrue(info["normalized"])
        self.assertEqual(info["operation"], "center_crop_to_target_aspect")
        self.assertTrue(info["content_safe_crop_authorized"])
        self.assertTrue(info["requires_full_reverification"])
        self.assertAlmostEqual(info["removed_area_fraction"], 0.15625)

    def test_material_crop_requires_explicit_content_safety_authorization(self) -> None:
        from io import BytesIO
        from PIL import Image

        def png(size: tuple[int, int]) -> bytes:
            out = BytesIO()
            Image.new("RGB", size, "black").save(out, format="PNG")
            return out.getvalue()

        candidate = png((1536, 1024))
        untouched, info = _normalize_near_match_dimensions(
            candidate,
            primary_reference={"bytes": png((1672, 941))},
            provider_metadata={"size": "1536x1024"},
        )

        self.assertEqual(untouched, candidate)
        self.assertFalse(info["normalized"])
        self.assertEqual(
            info["reason"], "aspect_crop_requires_content_safe_authorization"
        )
        self.assertTrue(info["requires_crop_safety_review"])
        result = _dimension_validation_result(info)
        self.assertFalse(result["pass"])
        self.assertTrue(result["required"])
        self.assertEqual(result["id"], "v_output_dimensions")

    def test_large_aspect_crop_is_left_untouched_for_review(self) -> None:
        from io import BytesIO
        from PIL import Image

        def png(size: tuple[int, int], color: str) -> bytes:
            out = BytesIO()
            Image.new("RGB", size, color).save(out, format="PNG")
            return out.getvalue()

        candidate = png((1024, 1536), "black")
        untouched, info = _normalize_near_match_dimensions(
            candidate,
            primary_reference={"bytes": png((1280, 720), "navy")},
            provider_metadata={"size": "1024x1536"},
        )

        self.assertEqual(untouched, candidate)
        self.assertFalse(info["normalized"])
        self.assertEqual(
            info["reason"], "aspect_crop_exceeds_safe_twenty_percent_limit"
        )

    def test_publish_guard_detects_a_newly_accepted_still(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            selected = Path(tmp) / "shots" / "beat_001" / "selected.png"
            self.assertIsNone(_concurrent_acceptance(selected, None))
            selected.parent.mkdir(parents=True)
            selected.write_bytes(b"accepted by another worker")

            conflict = _concurrent_acceptance(selected, None)

        self.assertIsNotNone(conflict)
        self.assertEqual(
            conflict["reason"], "selected_still_changed_since_run_started"
        )
        self.assertIsNone(conflict["starting_selected"])
        self.assertEqual(conflict["current_selected"]["bytes"], 26)

    def test_late_worker_cannot_overwrite_concurrently_accepted_still(self) -> None:
        shot = {
            "id": "beat_001",
            "beat_order": 1,
            "sequence_id": "seq_1",
            "action": "A woman reaches for the cup.",
            "character_ids": [],
        }
        bundle = {
            "shot_plan": {"shots": [shot]},
            "prompts": {
                "by_shot": {
                    "beat_001": {
                        "prompt": "one visual beat",
                        "checklist": [
                            {
                                "id": "v_two_hands",
                                "category": "physics",
                                "criterion": "Both hands are anatomically correct",
                                "required": True,
                            }
                        ],
                    }
                }
            },
            "sequences": {"sequences": [{"id": "seq_1", "character_ids": []}]},
            "bible": {"characters": [], "locations": []},
            "aesthetic": {"selected_image_model": "openai"},
            "verify": {"by_shot": {}},
            "wardrobe": {"items": [], "tryons": [], "analysis": {"status": "pending"}},
        }
        late_candidate = b"late-candidate" * 200
        winner = b"concurrent-winner" * 200

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            def fake_verify(checklist, prompt, image, **kwargs):
                selected = root / "shots" / "beat_001" / "selected.png"
                selected.parent.mkdir(parents=True, exist_ok=True)
                selected.write_bytes(winner)
                return (
                    [{**checklist[0], "pass": True, "notes": "ok"}],
                    {"status": "completed", "reference_roles": []},
                )

            with patch("storyboard.generation_pipeline.read_bundle", return_value=bundle), patch(
                "storyboard.generation_pipeline.write_bundle", side_effect=lambda *_: bundle
            ), patch(
                "storyboard.generation_pipeline.assets_dir", return_value=root
            ), patch(
                "storyboard.generation_repair.assets_dir", return_value=root
            ), patch(
                "storyboard.generation_pipeline.rebuild_shot_prompt", side_effect=lambda value, _sid: value
            ), patch(
                "storyboard.generation_pipeline.plan_storyboard_beat", return_value={"status": "disabled", "plan": {}}
            ), patch(
                "storyboard.generation_pipeline.load_generation_reference_records", return_value=[]
            ), patch(
                "storyboard.generation_pipeline.compile_codex_production_brief", return_value={"prompt": "compiled", "compiler_id": "test"}
            ), patch(
                "storyboard.generation_pipeline.generate_with_fallback", return_value=(late_candidate, "openai", [])
            ), patch(
                "storyboard.generation_pipeline.vision_verify_with_receipt", side_effect=fake_verify
            ), patch(
                "storyboard.scene_wardrobe.seed_story_day_arcs_on_bundle", side_effect=lambda value, force=False: value
            ), patch(
                "storyboard.scene_wardrobe.synchronize_continued_wardrobe_on_bundle", side_effect=lambda value: value
            ), patch(
                "storyboard.wardrobe.ensure_wardrobe_catalog", side_effect=lambda value: value
            ):
                report = generate_one_shot(
                    "project", "beat_001", max_attempts=1, auto_approve=True
                )

            selected = root / "shots" / "beat_001" / "selected.png"
            self.assertEqual(selected.read_bytes(), winner)
            self.assertFalse((root / "shots" / "beat_001" / "pending.png").exists())

        self.assertTrue(report["accepted"])
        self.assertIn("superseded_by_concurrent_acceptance", report)

    def test_explicit_repair_preserves_prior_selected_still_by_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selected = root / "shots" / "beat_001" / "selected.png"
            selected.parent.mkdir(parents=True)
            selected.write_bytes(b"prior accepted still")

            preserved = _preserve_replaced_selected(
                root, "beat_001", selected, b"new repaired still"
            )
            repeated = _preserve_replaced_selected(
                root, "beat_001", selected, b"new repaired still"
            )

            self.assertIsNotNone(preserved)
            self.assertEqual(preserved, repeated)
            self.assertEqual(Path(preserved["path"]).read_bytes(), b"prior accepted still")
            self.assertEqual(preserved["bytes"], len(b"prior accepted still"))

    def test_side_specific_accessory_failure_is_retryable(self) -> None:
        checklist = build_verify_checklist(
            {"id": "beat_001", "shot_size": "MS", "coverage": "master", "angle": "eye-level"},
            None,
            [],
            [
                {
                    "id": "hospital_band_right_wrist",
                    "kind": "accessory",
                    "rule": "White hospital band remains on the anatomical right wrist",
                }
            ],
        )
        accessory = next(row for row in checklist if row["id"] == "v_hospital_band_right_wrist")
        accessory["pass"] = False
        accessory["notes"] = "band drifted to the left wrist"

        self.assertEqual(accessory["category"], "accessory")
        self.assertIn("do not duplicate", accessory["criterion"])
        self.assertIn("off-frame is not absence", accessory["criterion"])
        self.assertEqual(
            [row["id"] for row in _retryable_required_failures([accessory])],
            ["v_hospital_band_right_wrist"],
        )

    def test_adjacent_beat_staging_reuse_is_a_retryable_required_check(self) -> None:
        checklist = manifest_checklist(
            {"id": "beat_002", "action": "They arrive outside before entering."},
            set(),
        )
        scope = next(row for row in checklist if row["id"] == "v_beat_scope")
        scope["pass"] = False
        scope["notes"] = "reuses the following beat's interior-entry staging"

        self.assertTrue(scope["required"])
        self.assertIn("not a reuse", scope["criterion"])
        self.assertEqual(
            [row["id"] for row in _retryable_required_failures([scope])],
            ["v_beat_scope"],
        )
        self.assertTrue(_requires_fresh_composition([scope]))

    def test_landmark_structure_and_signature_counts_are_required_and_retryable(self) -> None:
        checklist = manifest_checklist(
            {
                "id": "beat_904",
                "action": "The Taj Mahal at dawn.",
                "location": "Taj Mahal",
            },
            set(),
        )
        location = next(row for row in checklist if row["id"] == "v_location_fidelity")
        location["pass"] = False
        location["notes"] = "invented two extra minarets"

        self.assertTrue(location["required"])
        self.assertIn("exact count of signature structural elements", location["criterion"])
        self.assertIn("invented", location["criterion"])
        self.assertEqual(
            [row["id"] for row in _retryable_required_failures([location])],
            ["v_location_fidelity"],
        )

    def test_local_text_defect_keeps_bounded_edit_strategy(self) -> None:
        text = {
            "id": "v_text_free",
            "category": "text_free",
            "required": True,
            "pass": False,
            "notes": "tiny invented wordmark on the travel bag",
        }
        self.assertFalse(_requires_fresh_composition([text]))

    def test_resumed_compositional_duplicate_restores_fresh_generation_strategy(self) -> None:
        constraints = [
            "- duplicate: camera position, pose, and overall composition are too similar to accepted beat 1577"
        ]
        self.assertTrue(_requires_fresh_composition(constraints))

    def test_resumed_identity_drift_drops_rejected_edit_source(self) -> None:
        self.assertTrue(
            _requires_fresh_identity_source(
                ["- likeness: face became a generic substitute with the wrong jaw"]
            )
        )
        self.assertTrue(
            _requires_fresh_identity_source(
                ["- grooming: facial hair and hair drift remain visible"]
            )
        )
        self.assertFalse(
            _requires_fresh_identity_source(
                ["- prop_continuity: one duplicate bottle remains"]
            )
        )

    def test_extra_principal_in_background_or_indirect_surface_is_retryable(self) -> None:
        checklist = manifest_checklist(
            {"id": "beat_002", "action": "Maya listens alone."},
            set(),
        )
        cast_scope = next(row for row in checklist if row["id"] == "v_cast_scope")
        cast_scope["pass"] = False
        cast_scope["notes"] = "an off-camera principal appears in a wall portrait"

        self.assertTrue(cast_scope["required"])
        self.assertIn("reflections or mirrors", cast_scope["criterion"])
        self.assertIn("photographs or posters", cast_scope["criterion"])
        self.assertIn("explicitly required flat depictions", cast_scope["criterion"])
        self.assertIn("repeated copies of the same flat depiction", cast_scope["criterion"])
        self.assertIn("exact count and layout", cast_scope["criterion"])
        self.assertIn("no unrequested copy", cast_scope["criterion"])
        self.assertEqual(
            [row["id"] for row in _retryable_required_failures([cast_scope])],
            ["v_cast_scope"],
        )

    def test_scripted_speaker_and_explicit_silence_mouth_scope_are_retryable(self) -> None:
        dialogue = manifest_checklist(
            {"id": "beat_004", "speaker": "Maya", "dialogue": "Wait."},
            set(),
        )
        dialogue_scope = next(row for row in dialogue if row["id"] == "v_performance_scope")
        dialogue_scope["pass"] = False
        dialogue_scope["notes"] = "a silent bystander has a speech-shaped mouth"

        silent = manifest_checklist(
            {"id": "beat_005", "action": "Nobody talks after the box opens."},
            set(),
        )
        silent_scope = next(row for row in silent if row["id"] == "v_performance_scope")
        silent_scope["pass"] = False
        silent_scope["notes"] = "one visible person's lips are parted"

        self.assertIn("only the scripted on-camera speaker", dialogue_scope["criterion"])
        self.assertIn("every visible mouth is fully closed", silent_scope["criterion"])
        self.assertEqual(
            [row["id"] for row in _retryable_required_failures([dialogue_scope, silent_scope])],
            ["v_performance_scope", "v_performance_scope"],
        )

    def test_ordinary_non_dialogue_action_does_not_force_closed_mouths(self) -> None:
        checklist = manifest_checklist(
            {"id": "beat_006", "action": "The family laughs together."},
            set(),
        )
        self.assertNotIn("v_performance_scope", [row["id"] for row in checklist])

    def test_exact_prop_count_or_state_failure_is_retryable(self) -> None:
        checklist = manifest_checklist(
            {"id": "beat_003", "action": "He sets the two bags down."},
            set(),
        )
        props = next(row for row in checklist if row["id"] == "v_prop_continuity")
        props["pass"] = False
        props["notes"] = "three bags and an extra candle appeared"

        self.assertTrue(props["required"])
        self.assertIn("exact count", props["criterion"])
        self.assertEqual(
            [row["id"] for row in _retryable_required_failures([props])],
            ["v_prop_continuity"],
        )

    def test_stethoscope_topology_uses_the_existing_required_physics_check(self) -> None:
        checklist = manifest_checklist(
            {"id": "beat_008", "action": "Victor checks a stethoscope at the patio table."},
            set(),
        )
        unrelated = manifest_checklist(
            {"id": "beat_008", "action": "Victor checks a closed folder at the patio table."},
            set(),
        )
        physics = next(row for row in checklist if row["id"] == "v_physics")
        self.assertTrue(physics["required"])
        for phrase in (
            "when a stethoscope is visible",
            "one connected instrument", "single chestpiece assembly", "legitimate dual-sided head",
            "coherent tubing and earpiece connections where visible",
            "duplicated, floating, or disconnected",
            "natural hand/grip/contact when handled", "performance", "introducing an unrequired instrument",
        ):
            self.assertIn(phrase, physics["criterion"])
        self.assertEqual(
            {row["id"] for row in checklist}, {row["id"] for row in unrelated}
        )

    def test_grip_pressure_skin_continuity_uses_existing_required_physics_check(self) -> None:
        checklist = manifest_checklist(
            {"id": "beat_009", "action": "Victor keeps a tight grip on the rail."},
            set(),
        )
        relaxed = manifest_checklist(
            {"id": "beat_009", "action": "Victor rests his relaxed hands beside the chair."},
            set(),
        )
        physics = next(row for row in checklist if row["id"] == "v_physics")
        self.assertTrue(physics["required"])
        for phrase in (
            "only when visible hand/grip pressure is required",
            "localized compression, subtle blanching, or tendon tension",
            "actual pose/contact", "exact hand count, pose, and established contact",
            "scars, wounds, scar-like raised ridges, or etched/synthetic skin texture",
            "scripted or established injuries/skin marks", "ordinary relaxed hands",
            "performance", "composition",
        ):
            self.assertIn(phrase, physics["criterion"])
        self.assertEqual(
            {row["id"] for row in checklist}, {row["id"] for row in relaxed}
        )

    def test_ordered_inset_sequence_duplicate_or_omission_is_retryable(self) -> None:
        checklist = manifest_checklist(
            {
                "id": "beat_003",
                "action": "He opens a folio of four photographs showing the journey in order.",
            },
            set(),
        )
        props = next(row for row in checklist if row["id"] == "v_prop_continuity")
        props["pass"] = False
        props["notes"] = (
            "the final destination photo is missing because two vehicle panels are near duplicates"
        )

        self.assertIn("distinct content", props["criterion"])
        self.assertIn("narrative order", props["criterion"])
        self.assertIn("near-duplicate inset", props["criterion"])
        self.assertEqual(
            [row["id"] for row in _retryable_required_failures([props])],
            ["v_prop_continuity"],
        )

    def test_ambiguous_tabletop_phone_orientation_is_retryable(self) -> None:
        checklist = manifest_checklist(
            {"id": "beat_007", "action": "She leaves the phone on the bedside table."},
            set(),
        )
        device = next(row for row in checklist if row["id"] == "v_device_orientation")
        device["pass"] = False
        device["notes"] = (
            "the phone is a featureless black slab, so screen-up versus back-up cannot be verified"
        )

        self.assertIn("front/back orientation", device["criterion"])
        self.assertIn("rear-camera module", device["criterion"])
        self.assertIn("screen-up versus back-up", device["criterion"])
        self.assertEqual(
            [row["id"] for row in _retryable_required_failures([device])],
            ["v_device_orientation"],
        )

    def test_exact_cross_beat_duplicate_is_retryable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = b"same-generated-image" * 200
            selected = root / "shots" / "beat_001" / "selected.png"
            selected.parent.mkdir(parents=True)
            selected.write_bytes(source)

            duplicate = _cross_beat_duplicate_result(root, "beat_002", source)
            unique = _cross_beat_duplicate_result(root, "beat_002", b"different" * 300)

        self.assertFalse(duplicate["pass"])
        self.assertEqual(duplicate["matching_beat_ids"], ["beat_001"])
        self.assertTrue(unique["pass"])
        self.assertEqual(
            [row["id"] for row in _retryable_required_failures([duplicate])],
            ["v_cross_beat_duplicate"],
        )

    def test_repair_inputs_are_reduced_before_provider_limit(self) -> None:
        primary = {"role": "PRIMARY REPAIR SOURCE", "bytes": b"target"}
        records = [
            {"role": "general continuity frame", "bytes": b"continuity-1"},
            {"role": "authoritative face identity for Maya", "bytes": b"maya"},
            {"role": "authoritative virtual try-on wardrobe plate", "bytes": b"wardrobe"},
            {"role": "general continuity frame", "bytes": b"continuity-2"},
            {"role": "authoritative likeness for Leo", "bytes": b"leo"},
            {"role": "validated grooming calibration for Leo", "bytes": b"grooming"},
            {"role": "following-beat boundary", "bytes": b"boundary"},
        ]

        bounded = _bounded_reference_records(records, primary, 5)

        self.assertEqual(len(bounded), 5)
        self.assertIs(bounded[0], primary)
        self.assertEqual(
            [row["bytes"] for row in bounded[1:4]],
            [b"maya", b"wardrobe", b"leo"],
        )
        self.assertEqual(bounded[4]["bytes"], b"grooming")
        self.assertNotIn(b"continuity-1", [row["bytes"] for row in bounded])

    def test_crowded_repair_keeps_one_multi_character_continuity_anchor(self) -> None:
        primary = {"role": "PRIMARY REPAIR SOURCE", "bytes": b"target"}
        records = [
            {"role": "binding accepted continuity frame for the preceding beat", "bytes": b"group"},
            {"role": "authoritative face identity for Maya", "bytes": b"maya"},
            {"role": "authoritative face identity for Leo", "bytes": b"leo"},
            {"role": "authoritative face identity for Iris", "bytes": b"iris"},
            {"role": "authoritative face identity for Otto", "bytes": b"otto"},
            {"role": "authoritative face identity for Ruth", "bytes": b"ruth"},
        ]

        bounded = _bounded_reference_records(records, primary, 5)

        self.assertEqual(
            [row["bytes"] for row in bounded],
            [b"target", b"group", b"maya", b"leo", b"iris"],
        )

    def test_resumed_repair_reuses_last_required_verifier_defects(self) -> None:
        bundle = {
            "verify": {
                "by_shot": {
                    "beat_001": {
                        "attempts": [
                            {
                                "items": [
                                    {
                                        "category": "likeness",
                                        "criterion": "Mapped face geometry matches",
                                        "required": True,
                                        "pass": False,
                                        "notes": "face became too round",
                                    },
                                    {
                                        "category": "continuity",
                                        "criterion": "Screen direction matches",
                                        "required": False,
                                        "pass": False,
                                        "notes": "minor axis drift",
                                    },
                                    {
                                        "category": "physics",
                                        "criterion": "Hands are natural",
                                        "required": True,
                                        "pass": True,
                                        "notes": "ok",
                                    },
                                ]
                            }
                        ]
                    }
                }
            }
        }

        self.assertEqual(
            _prior_verifier_repair_constraints(bundle, "beat_001"),
            ["- likeness: face became too round"],
        )
        self.assertEqual(_prior_verifier_repair_constraints(bundle, "beat_002"), [])

    def test_retry_edits_previous_candidate_instead_of_starting_over(self) -> None:
        shot = {
            "id": "beat_001",
            "beat_order": 1,
            "sequence_id": "seq_1",
            "action": "A woman reaches for the cup.",
            "character_ids": [],
        }
        bundle = {
            "shot_plan": {"shots": [shot]},
            "prompts": {
                "by_shot": {
                    "beat_001": {
                        "prompt": "one visual beat",
                        "checklist": [
                            {
                                "id": "v_two_hands",
                                "category": "physics",
                                "criterion": "Both hands are anatomically correct",
                                "required": True,
                            }
                        ],
                    }
                }
            },
            "sequences": {"sequences": [{"id": "seq_1", "character_ids": []}]},
            "bible": {"characters": [], "locations": []},
            "aesthetic": {"selected_image_model": "openai"},
            "verify": {"by_shot": {}},
            "wardrobe": {"items": [], "tryons": [], "analysis": {"status": "pending"}},
        }
        first = b"first-candidate" * 200
        second = b"repaired-candidate" * 200
        sent_references: list[list[bytes]] = []

        def fake_generate(prompt, refs, **kwargs):
            sent_references.append(list(refs or []))
            return (first if len(sent_references) == 1 else second, "openai", [])

        verifier_calls = 0

        def fake_verify(checklist, prompt, image, **kwargs):
            nonlocal verifier_calls
            verifier_calls += 1
            passed = verifier_calls > 1
            return (
                [{**checklist[0], "pass": passed, "notes": "ok" if passed else "left hand malformed"}],
                {"status": "completed", "reference_roles": []},
            )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch("storyboard.generation_pipeline.read_bundle", return_value=bundle), patch(
                "storyboard.generation_pipeline.write_bundle", side_effect=lambda *_: bundle
            ), patch(
                "storyboard.generation_pipeline.assets_dir", return_value=root
            ), patch(
                "storyboard.generation_repair.assets_dir", return_value=root
            ), patch(
                "storyboard.generation_pipeline.rebuild_shot_prompt", side_effect=lambda value, _sid: value
            ), patch(
                "storyboard.generation_pipeline.plan_storyboard_beat", return_value={"status": "disabled", "plan": {}}
            ), patch(
                "storyboard.generation_pipeline.load_generation_reference_records", return_value=[]
            ), patch(
                "storyboard.generation_pipeline.compile_codex_production_brief", return_value={"prompt": "compiled", "compiler_id": "test"}
            ), patch(
                "storyboard.generation_pipeline.generate_with_fallback", side_effect=fake_generate
            ), patch(
                "storyboard.generation_pipeline.vision_verify_with_receipt", side_effect=fake_verify
            ), patch(
                "storyboard.scene_wardrobe.seed_story_day_arcs_on_bundle", side_effect=lambda value, force=False: value
            ), patch(
                "storyboard.scene_wardrobe.synchronize_continued_wardrobe_on_bundle", side_effect=lambda value: value
            ), patch(
                "storyboard.wardrobe.ensure_wardrobe_catalog", side_effect=lambda value: value
            ):
                report = generate_one_shot(
                    "project", "beat_001", max_attempts=2, auto_approve=True
                )

        self.assertTrue(report["accepted"])
        self.assertEqual(sent_references[0], [])
        self.assertEqual(sent_references[1][0], first)

    def test_checklist_deduplicates_generic_checks_and_downgrades_conversation(self) -> None:
        rows = _prepare_checklist_for_shot(
            {"action": "He keeps checking his phone.", "dialogue": ""},
            [
                {"id": "v_preoccupied_exit", "category": "physics", "required": True, "criterion": "Expression: preoccupied_exit"},
                {"id": "v_beat_motivated_expression", "category": "physics", "required": True, "criterion": "Generic expression"},
                {"id": "v_two_hands", "category": "physics", "required": True, "criterion": "Two hands"},
                {"id": "v_anatomy_global", "category": "physics", "required": True, "criterion": "Anatomy"},
                {"id": "v_physics", "category": "physics", "required": True, "criterion": "Generic physics"},
                {"id": "v_phone", "category": "continuity", "required": True, "criterion": "Prop: phone"},
                {"id": "v_continuity", "category": "continuity", "required": True, "criterion": "Generic continuity"},
                {"id": "v_office_conversation_facing", "category": "continuity", "required": True, "criterion": "Face colleagues when talking"},
                {"id": "v_like_LEO", "category": "likeness", "required": True, "criterion": "Specific likeness"},
                {"id": "v_likeness", "category": "likeness", "required": True, "criterion": "Generic likeness"},
            ],
        )
        by_id = {row["id"]: row for row in rows}
        self.assertNotIn("v_beat_motivated_expression", by_id)
        self.assertNotIn("v_anatomy_global", by_id)
        self.assertNotIn("v_physics", by_id)
        self.assertNotIn("v_continuity", by_id)
        self.assertNotIn("v_likeness", by_id)
        self.assertFalse(by_id["v_office_conversation_facing"]["required"])

    def test_only_critical_failures_are_retryable(self) -> None:
        failures = _retryable_required_failures(
            [
                {"id": "v_preoccupied_exit", "category": "physics", "required": True, "pass": False, "criterion": "Expression"},
                {"id": "v_wardrobe_char_leo", "category": "continuity", "required": True, "pass": False, "criterion": "Wardrobe"},
                {"id": "v_like_LEO", "category": "likeness", "required": True, "pass": False, "criterion": "Likeness"},
                {"id": "v_office_sides", "category": "continuity", "required": True, "pass": False, "criterion": "Screen direction"},
                {"id": "v_framing", "category": "framing", "required": True, "pass": False, "criterion": "MCU single eye-level"},
            ]
        )
        self.assertEqual(
            [item["id"] for item in failures],
            ["v_wardrobe_char_leo", "v_like_LEO", "v_framing"],
        )

    def test_automatic_attempts_default_to_two(self) -> None:
        with patch.dict(os.environ, {"PREPRO_MAX_AUTOMATIC_ATTEMPTS": "2"}, clear=False):
            self.assertEqual(_automatic_attempt_limit(5), 2)

    def test_generation_call_plan_counts_planning_generation_verification_and_repair(self) -> None:
        with patch.dict(os.environ, {"PREPRO_MAX_AUTOMATIC_ATTEMPTS": "2"}, clear=False):
            plan = generation_call_plan(2)
        self.assertEqual(plan["model_calls_without_repair"], {"min": 2, "max": 3})
        self.assertEqual(plan["maximum_image_calls"], 2)
        self.assertEqual(plan["maximum_verifier_calls"], 2)
        self.assertEqual(plan["maximum_model_calls"], {"min": 4, "max": 5})


class BeatCastTests(unittest.TestCase):
    def test_off_scene_name_drop_keeps_scene_cast(self) -> None:
        from storyboard.prepro_compute import _cast_ids_for_beat, _off_camera_mentions

        char_stats = {
            "LEO": {"id": "char_leo", "name": "LEO"},
            "MAYA": {"id": "char_maya", "name": "MAYA"},
            "BARNEY": {"id": "char_barney", "name": "BARNEY"},
        }
        scene = ["char_leo", "char_maya"]
        text = "He jokes that BARNEY will faint if he comes home sober."
        cast = _cast_ids_for_beat(text, char_stats, scene_ids=scene)
        self.assertEqual(cast, scene)
        self.assertEqual(
            _off_camera_mentions(text, char_stats, cast),
            ["BARNEY"],
        )

    def test_in_scene_guest_mention_still_includes_guest(self) -> None:
        from storyboard.prepro_compute import _cast_ids_for_beat

        char_stats = {
            "LEO": {"id": "char_leo", "name": "LEO"},
            "MAYA": {"id": "char_maya", "name": "MAYA"},
            "WATCHMAN": {"id": "char_watchman", "name": "WATCHMAN"},
        }
        scene = ["char_leo", "char_maya", "char_watchman"]
        text = "The WATCHMAN checks their IDs at the gate."
        cast = _cast_ids_for_beat(text, char_stats, scene_ids=scene)
        self.assertEqual(cast, ["char_watchman"])


class StoryPackTests(unittest.TestCase):
    def _bundle(self) -> dict:
        return {
            "bible": {
                "characters": [{"id": "char_leo", "name": "LEO"}, {"id": "char_iris", "name": "IRIS"}],
                "locations": [
                    {"id": "loc_market", "canonical_name": "HARBOR MARKET", "space_tags": ["street", "exterior"]},
                    {"id": "loc_room", "canonical_name": "LEO ROOM", "space_tags": ["apartment", "interior"]},
                ],
            },
            "sequences": {
                "sequences": [
                    {"id": "seq_1_office_day", "tod": "DAY", "location_id": "loc_market",
                     "character_ids": ["char_leo"], "wardrobe_day_id": "harbor_day",
                     "wardrobe_kit": {"char_leo": {}}, "look_feel": "salt-haze harbor glow"},
                    {"id": "seq_2_harbor_market_day", "tod": "DAY", "location_id": "loc_market",
                     "scene_heading": "EXT. HARBOR MARKET - DAY", "character_ids": ["char_leo"]},
                    {"id": "seq_3_room_night", "tod": "NIGHT", "location_id": "loc_room",
                     "scene_heading": "INT. LEO ROOM - NIGHT", "character_ids": ["char_leo"]},
                ]
            },
            "shot_plan": {"shots": [{"id": "beat_009", "sequence_id": "seq_3_room_night", "location_id": "loc_room"}]},
        }

    def test_overlay_merges_dicts_and_replaces_lists(self) -> None:
        from storyboard import prepro_store

        with tempfile.TemporaryDirectory() as base, tempfile.TemporaryDirectory() as pack:
            (Path(base) / "demo.json").write_text(
                '{"cues": {"a": ["x"]}, "items": [1, 2], "keep": true}', encoding="utf-8"
            )
            (Path(pack) / "demo.json").write_text(
                '{"cues": {"b": ["y"]}, "items": [3]}', encoding="utf-8"
            )
            with patch.object(prepro_store, "PLAYBOOKS_DIR", Path(base)), patch.dict(
                os.environ, {"SCRIPTBOX_STORY_PACK_DIR": pack}
            ):
                merged = prepro_store.load_playbook("demo.json")
        self.assertEqual(merged, {"cues": {"a": ["x"], "b": ["y"]}, "items": [3], "keep": True})

    def test_day_arc_seeds_kit_look_and_remaps_location(self) -> None:
        from storyboard.scene_wardrobe import seed_story_day_arcs_on_bundle

        out = seed_story_day_arcs_on_bundle(self._bundle(), force=True)
        seqs = {s["id"]: s for s in out["sequences"]["sequences"]}
        misfit = seqs["seq_1_office_day"]
        self.assertNotIn("wardrobe_day_id", misfit)
        self.assertNotIn("look_feel", misfit)
        market = seqs["seq_2_harbor_market_day"]
        self.assertEqual(market["wardrobe_day_id"], "harbor_day")
        self.assertEqual(market["scene_layer_key"], "market_day")
        self.assertIn("coat open in the sun", market["costume_by_character"]["char_leo"])
        self.assertEqual(market["look_feel"], "salt-haze harbor market daylight, soft grain")
        night = seqs["seq_3_room_night"]
        self.assertEqual(night["location_id"], "loc_pier_road")
        self.assertEqual(night["scene_heading"], "EXT. PIER ROAD - NIGHT")
        self.assertEqual(night["scene_layer_key"], "pier_night")
        self.assertEqual(out["shot_plan"]["shots"][0]["location_id"], "loc_pier_road")
        self.assertIn("loc_pier_road", {loc["id"] for loc in out["bible"]["locations"]})

    def test_empty_story_pack_keeps_code_generic(self) -> None:
        from storyboard.scene_wardrobe import (
            seed_story_day_arcs_on_bundle,
            suggest_costume_for_character,
        )

        with tempfile.TemporaryDirectory() as empty, patch.dict(
            os.environ, {"SCRIPTBOX_STORY_PACK_DIR": empty}
        ):
            out = seed_story_day_arcs_on_bundle(self._bundle(), force=True)
            seqs = {s["id"]: s for s in out["sequences"]["sequences"]}
            self.assertNotIn("wardrobe_day_id", seqs["seq_2_harbor_market_day"])
            self.assertEqual(seqs["seq_3_room_night"]["location_id"], "loc_room")
            costume = suggest_costume_for_character(
                {"id": "char_iris", "name": "IRIS", "notes": "woman"},
                seq={"id": "seq_x", "scene_heading": "EXT. MARKET - DAY"},
            )
        self.assertTrue(costume.startswith("casual street layers"))

    def test_story_pack_street_text_and_gender_hints(self) -> None:
        from storyboard.scene_wardrobe import suggest_costume_for_character

        costume = suggest_costume_for_character(
            {"id": "char_iris", "name": "IRIS"},
            seq={"id": "seq_x", "scene_heading": "EXT. NOODLE CART - NIGHT"},
        )
        self.assertEqual(costume, "harbor street layers: rain jacket, knit dress, ankle boots")

    def test_promoted_stage_lock_is_placed_early_once(self) -> None:
        from storyboard.prepro_compute import build_prompt

        locks = [
            {"id": "pier_stage", "kind": "blocking_side", "prompt_clause": "STAGE LOCK: car frame-left"},
            {"id": "other", "kind": "blocking_side", "prompt_clause": "keep eyelines"},
        ]
        with tempfile.TemporaryDirectory() as pack:
            (Path(pack) / "continuity_locks.json").write_text(
                '{"locks": [{"id": "pier_stage", "promote_as_stage_lock": true}]}', encoding="utf-8"
            )
            with patch.dict(os.environ, {"SCRIPTBOX_STORY_PACK_DIR": pack}):
                prompt = build_prompt(
                    shot={"action": "They stop by the car."},
                    location=None,
                    characters=[],
                    style=None,
                    aesthetic_clauses=[],
                    locks=locks,
                    prompt_pb={},
                )
        self.assertEqual(prompt.count("STAGE LOCK: car frame-left"), 1)
        self.assertLess(prompt.index("STAGE LOCK"), prompt.index("Shot:"))
        self.assertIn("Lock: keep eyelines", prompt)

    def test_grooming_lock_uses_narrowest_current_timeline_scope(self) -> None:
        from storyboard.prepro_compute import build_prompt, build_verify_checklist

        character = {
            "id": "char_leo",
            "name": "LEO",
            "grooming_lock": "adult beard and moustache",
            "likeness_paths": ["likeness/leo.png"],
        }
        seq = {
            "id": "seq_college",
            "grooming_lock_by_character": {"char_leo": "college clean-shaven face and flat straight hair"},
        }
        shot = {
            "action": "Leo listens.",
            "grooming_lock_by_character": {"LEO": "flashback buzz cut with no facial hair"},
        }
        prompt = build_prompt(
            shot=shot,
            location=None,
            characters=[character],
            style=None,
            aesthetic_clauses=[],
            locks=[],
            prompt_pb={},
            seq=seq,
        )
        self.assertIn("GROOMING LOCK (beat, current timeline only): flashback buzz cut", prompt)
        self.assertNotIn("college clean-shaven", prompt)
        self.assertNotIn("adult beard", prompt)
        checklist = build_verify_checklist(shot, None, [character], [], seq)
        grooming = next(row for row in checklist if row["id"] == "v_grooming_char_leo")
        self.assertIn("Current beat grooming", grooming["criterion"])

    def test_volume_only_grooming_edit_preserves_texture_in_prompt_and_existing_check(self) -> None:
        from storyboard.prepro_compute import build_prompt

        character = {
            "id": "char_artist",
            "name": "ARTIST",
            "likeness_paths": ["likeness/artist.png"],
            "grooming_lock": "established dense tight curls with a left part and a narrow moustache",
        }
        baseline_shot = {"action": "The artist quietly listens."}
        volume_lock = "Reduce only the outer hair volume."
        shot = {
            **baseline_shot,
            "grooming_lock_by_character": {"char_artist": volume_lock},
        }
        invariant = load_operational_policy()["grooming_edit_invariant"]
        prompt = build_prompt(
            shot=shot,
            location=None,
            characters=[character],
            style=None,
            aesthetic_clauses=[],
            locks=[],
            prompt_pb={},
        )
        self.assertIn("GROOMING LOCK (beat, current timeline only)", prompt)
        self.assertIn(volume_lock, prompt)
        for fact in ("dense tight curls", "left part", "narrow moustache"):
            with self.subTest(prompt_fact=fact):
                self.assertIn(fact, prompt)
        self.assertEqual(prompt.count(invariant), 1)
        checklist = build_verify_checklist(shot, None, [character], [])
        baseline = build_verify_checklist(baseline_shot, None, [character], [])
        self.assertEqual({row["id"] for row in checklist}, {row["id"] for row in baseline})
        grooming = next(row for row in checklist if row["id"] == "v_grooming_char_artist")
        self.assertTrue(grooming["required"])
        self.assertIn(volume_lock, grooming["criterion"])
        for fact in ("dense tight curls", "left part", "narrow moustache"):
            with self.subTest(criterion_fact=fact):
                self.assertIn(fact, grooming["criterion"])
        self.assertIn(invariant, grooming["criterion"])

    def test_volume_only_grooming_edit_inherits_current_scene_not_character_period(self) -> None:
        from storyboard.prepro_compute import build_prompt

        character = {
            "id": "char_artist",
            "name": "ARTIST",
            "likeness_paths": ["likeness/artist.png"],
            "grooming_lock": "adult full beard and tight curls",
        }
        seq = {
            "grooming_lock_by_character": {
                "char_artist": "current scene clean-shaven face and straight hair with a center part"
            }
        }
        volume_lock = "Reduce only the outer hair volume."
        shot = {
            "action": "The artist quietly listens.",
            "grooming_lock_by_character": {"char_artist": volume_lock},
        }
        prompt = build_prompt(
            shot=shot,
            location=None,
            characters=[character],
            style=None,
            aesthetic_clauses=[],
            locks=[],
            prompt_pb={},
            seq=seq,
        )
        checklist = build_verify_checklist(shot, None, [character], [], seq)
        grooming = next(row for row in checklist if row["id"] == "v_grooming_char_artist")
        self.assertTrue(grooming["required"])
        for text in (prompt, grooming["criterion"]):
            with self.subTest(route="prompt" if text == prompt else "criterion"):
                self.assertIn(volume_lock, text)
                self.assertIn("clean-shaven face", text)
                self.assertIn("straight hair", text)
                self.assertIn("center part", text)
                self.assertNotIn("adult full beard", text)
                self.assertNotIn("tight curls", text)

    def test_authorized_current_texture_change_still_overrides_earlier_grooming(self) -> None:
        from storyboard.prepro_compute import build_prompt

        character = {
            "id": "char_artist",
            "name": "ARTIST",
            "likeness_paths": ["likeness/artist.png"],
            "grooming_lock": "baseline tight curls and moustache",
        }
        seq = {
            "grooming_lock_by_character": {
                "char_artist": "earlier scene loose waves and full beard"
            }
        }
        authorized_lock = "Explicitly authorized straightened hair and a clean-shaven face."
        shot = {
            "action": "The artist quietly listens.",
            "grooming_lock_by_character": {"char_artist": authorized_lock},
        }
        invariant = load_operational_policy()["grooming_edit_invariant"]
        prompt = build_prompt(
            shot=shot,
            location=None,
            characters=[character],
            style=None,
            aesthetic_clauses=[],
            locks=[],
            prompt_pb={},
            seq=seq,
        )
        self.assertIn("GROOMING LOCK (beat, current timeline only)", prompt)
        self.assertIn(authorized_lock, prompt)
        self.assertIn(invariant, prompt)
        self.assertIn("current timeline-scoped grooming lock may explicitly authorize", invariant)
        self.assertNotIn("baseline tight curls", prompt)
        self.assertNotIn("earlier scene loose waves", prompt)
        checklist = build_verify_checklist(shot, None, [character], [], seq)
        grooming = next(row for row in checklist if row["id"] == "v_grooming_char_artist")
        self.assertTrue(grooming["required"])
        self.assertIn("Current beat grooming", grooming["criterion"])
        self.assertIn(authorized_lock, grooming["criterion"])
        self.assertIn(invariant, grooming["criterion"])
        self.assertNotIn("baseline tight curls", grooming["criterion"])
        self.assertNotIn("earlier scene loose waves", grooming["criterion"])

    def test_period_grooming_override_does_not_leak_to_another_sequence(self) -> None:
        from storyboard.prepro_compute import build_prompt

        character = {"id": "char_leo", "name": "LEO", "grooming_lock": "adult beard and moustache"}
        prompt = build_prompt(
            shot={"action": "Leo eats breakfast."},
            location=None,
            characters=[character],
            style=None,
            aesthetic_clauses=[],
            locks=[],
            prompt_pb={},
            seq={"id": "seq_adult"},
        )
        self.assertIn("GROOMING LOCK (character, current timeline only): adult beard and moustache", prompt)
        self.assertNotIn("college clean-shaven", prompt)

    def test_face_visibility_lock_uses_narrowest_scope_in_prompt_and_verifier(self) -> None:
        from storyboard.prepro_compute import build_prompt, build_verify_checklist

        character = {
            "id": "char_leo",
            "name": "LEO",
            "likeness_paths": ["likeness/leo.png"],
            "face_visibility_lock": "keep both eyes and the full jaw visible",
        }
        seq = {
            "face_visibility_lock_by_character": {
                "char_leo": "show a recognizable frontal or three-quarter canonical face"
            }
        }
        shot = {
            "action": "Leo answers the call.",
            "face_visibility_lock_by_character": {
                "LEO": "phone beside the cheek, never covering facial geometry"
            },
        }
        prompt = build_prompt(
            shot=shot,
            location=None,
            characters=[character],
            style=None,
            aesthetic_clauses=[],
            locks=[],
            prompt_pb={},
            seq=seq,
        )
        self.assertIn("FACE VISIBILITY LOCK (beat)", prompt)
        self.assertIn("phone beside the cheek", prompt)
        self.assertNotIn("show a recognizable frontal", prompt)
        self.assertNotIn("keep both eyes", prompt)
        checklist = build_verify_checklist(shot, None, [character], [], seq)
        visibility = next(
            row for row in checklist if row["id"] == "v_face_visibility_char_leo"
        )
        self.assertTrue(visibility["required"])
        self.assertIn("Explicit beat face-visibility lock", visibility["criterion"])
        self.assertIn("rear-only/profile-hidden", visibility["criterion"])

    def test_compiled_brief_promotes_sequence_face_visibility_lock(self) -> None:
        from storyboard.codex_prompt_compiler import compile_codex_production_brief

        shot = {
            "id": "beat_001",
            "beat_order": 1,
            "sequence_id": "seq_1",
            "action": "Leo listens beside the gate.",
            "character_ids": ["char_leo"],
        }
        bundle = {
            "bible": {
                "characters": [
                    {
                        "id": "char_leo",
                        "name": "LEO",
                        "likeness_paths": ["likeness/leo.png"],
                    }
                ],
                "locations": [],
            },
            "sequences": {
                "sequences": [
                    {
                        "id": "seq_1",
                        "character_ids": ["char_leo"],
                        "face_visibility_lock_by_character": {"char_leo": True},
                    }
                ]
            },
            "shot_plan": {"shots": [shot]},
            "aesthetic": {},
        }
        compiled = compile_codex_production_brief(bundle, shot, "", [])
        section = next(
            row for row in compiled["sections"] if row["label"] == "Face visibility locks"
        )
        self.assertIn("LEO (scene)", section["value"])
        self.assertIn("outranks generic identity-safe occlusion", section["value"])

    def test_canonical_likeness_is_grooming_baseline_without_override(self) -> None:
        from storyboard.prepro_compute import build_prompt, build_verify_checklist

        character = {"id": "char_artist", "name": "ARTIST", "likeness_paths": ["likeness/artist.png"]}
        shot = {"action": "The artist listens."}
        prompt = build_prompt(
            shot=shot,
            location=None,
            characters=[character],
            style=None,
            aesthetic_clauses=[],
            locks=[],
            prompt_pb={},
            seq={"id": "seq_artist_room"},
        )
        self.assertIn("GROOMING LOCK (likeness baseline, current timeline only)", prompt)
        self.assertIn("do not invent, remove, or restyle hair", prompt)
        checklist = build_verify_checklist(shot, None, [character], [], {"id": "seq_artist_room"})
        grooming = next(row for row in checklist if row["id"] == "v_grooming_char_artist")
        self.assertIn("Current likeness baseline grooming", grooming["criterion"])

    def test_base_blocking_separates_family_and_date_tables(self) -> None:
        from storyboard.prepro_compute import _blocking_for
        from storyboard.prepro_store import load_playbook

        with tempfile.TemporaryDirectory() as empty, patch.dict(
            os.environ, {"SCRIPTBOX_STORY_PACK_DIR": empty}
        ):
            pb = load_playbook("blocking.json")
        family = _blocking_for("Her mother-in-law folds a napkin.", pb, ["restaurant"])
        date = _blocking_for("They share a dessert.", pb, ["restaurant"])
        cabin = _blocking_for("He is starting the engine.", pb, ["street"])
        self.assertTrue(family.startswith("Family dinner"))
        self.assertTrue(date.startswith("Intimate two-top"))
        self.assertTrue(cabin.startswith("Car cabin"))


class LikenessPipelineFixesTests(unittest.TestCase):
    def test_repair_mode_and_policy_survive_openai_prompt_cap(self) -> None:
        from storyboard.codex_prompt_compiler import compile_codex_production_brief
        from storyboard.generation_policy import provider_request

        bundle = {
            "bible": {
                "characters": [
                    {"id": "char_a", "name": "ALICE", "likeness_paths": ["likeness/char_a/a.png"]}
                ],
                "locations": [{"id": "loc_1", "canonical_name": "CAFE", "visual_desc": "Quiet cafe"}],
            },
            "sequences": {
                "sequences": [
                    {
                        "id": "seq_1",
                        "scene_heading": "INT. CAFE - DAY",
                        "tod": "DAY",
                        "character_ids": ["char_a"],
                    }
                ]
            },
            "shot_plan": {
                "shots": [
                    {
                        "id": "beat_001",
                        "sequence_id": "seq_1",
                        "beat_order": 1,
                        "location_id": "loc_1",
                        "character_ids": ["char_a"],
                        "speaker": "ALICE",
                        "dialogue": "We need to leave now.",
                        "action": "ALICE leans across the table.",
                    }
                ]
            },
            "aesthetic": {},
        }
        shot = bundle["shot_plan"]["shots"][0]
        compiled = compile_codex_production_brief(
            bundle,
            shot,
            "base prompt",
            [{"role": "authoritative exact face identity for ALICE", "relative_path": "likeness/char_a/a.png"}],
        )
        base_prompt = compiled["prompt"]
        repair_section = "\n\nREPAIR MODE\nVerifier repair constraints:\n- likeness: Match ALICE reference."
        policy_marker = policy_block()
        head, tail = base_prompt.split(policy_marker, 1)
        working = head + repair_section + policy_marker + tail
        with patch.dict("os.environ", {"OPENAI_IMAGE_PROMPT_MAX_CHARS": ""}, clear=False):
            os.environ.pop("OPENAI_IMAGE_PROMPT_MAX_CHARS", None)
            req = provider_request("openai", working, 1)
        self.assertFalse(req["prompt_was_truncated"])
        self.assertIn("REPAIR MODE", req["prompt"])
        self.assertIn("- FRAMING:", req["prompt"])
        self.assertIn("- TEXT:", req["prompt"])

    def test_input_fidelity_applies_to_all_gpt_image_models(self) -> None:
        from storyboard.generation_policy import provider_request

        with patch.dict(
            "os.environ",
            {"OPENAI_IMAGE_MODEL": "gpt-image-1", "OPENAI_IMAGE_INPUT_FIDELITY": "high"},
            clear=False,
        ):
            req = provider_request("openai", "test prompt", 2)
        self.assertEqual(req["endpoint"], "images.edit")
        self.assertEqual(req["input_fidelity"], "high")

    def test_three_characters_with_tryons_preserve_all_face_identities(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for rel in (
                "likeness/c1/a.png",
                "likeness/c2/a.png",
                "likeness/c3/a.png",
                "wardrobe/tryons/t1.png",
                "wardrobe/tryons/t2.png",
                "wardrobe/tryons/t3.png",
                "shots/beat_001/selected.png",
                "shots/beat_002/pending.png",
            ):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"x" * 2048)

            cids = ["c1", "c2", "c3"]
            bundle = {
                "bible": {
                    "characters": [
                        {"id": cid, "name": f"CHAR{i}", "likeness_paths": [f"likeness/{cid}/a.png"]}
                        for i, cid in enumerate(cids, start=1)
                    ],
                    "locations": [],
                },
                "sequences": {
                    "sequences": [
                        {
                            "id": "seq_1",
                            "character_ids": cids,
                            "wardrobe_plate_paths_by_character": {
                                cid: f"wardrobe/tryons/t{i}.png" for i, cid in enumerate(cids, start=1)
                            },
                        }
                    ]
                },
                "shot_plan": {
                    "shots": [
                        {
                            "id": "beat_001",
                            "sequence_id": "seq_1",
                            "beat_order": 1,
                            "character_ids": cids,
                            "action": "CHAR1, CHAR2, CHAR3 meet.",
                        },
                        {
                            "id": "beat_002",
                            "sequence_id": "seq_1",
                            "beat_order": 2,
                            "character_ids": cids,
                            "speaker": "CHAR1",
                            "action": "CHAR1 speaks to CHAR2 and CHAR3.",
                        },
                    ]
                },
                "aesthetic": {},
            }
            shot = bundle["shot_plan"]["shots"][1]
            with patch("storyboard.prepro_store.assets_dir", return_value=root):
                initial_refs = load_generation_reference_records(
                    "project", bundle, shot, semantic_plan={"active_character_ids": cids}
                )
            self.assertEqual(len(initial_refs), 5)
            initial_paths = [row["relative_path"] for row in initial_refs]
            for cid in cids:
                self.assertIn(f"likeness/{cid}/a.png", initial_paths)

            primary = {
                "bytes": b"p" * 2048,
                "role": "PRIMARY REPAIR SOURCE",
                "relative_path": "shots/beat_002/pending.png",
                "kind": "repair_primary",
            }
            repair_refs = _bounded_reference_records(initial_refs, primary, 5)
            self.assertEqual(len(repair_refs), 5)
            repair_paths = [row["relative_path"] for row in repair_refs]
            for cid in cids:
                self.assertIn(f"likeness/{cid}/a.png", repair_paths)

    def test_negative_continuity_disclaimer_never_fools_missing_likeness_guard(self) -> None:
        results = [
            {
                "id": "v_likeness",
                "category": "likeness",
                "required": True,
                "pass": False,
                "notes": "face mismatch",
            }
        ]
        metadata = {
            "status": "completed",
            "reference_roles": [
                "binding accepted continuity frame (never use as face identity or grooming authority; "
                "authoritative likeness and text grooming locks win)",
                "authoritative virtual try-on wardrobe plate for CHAR1: use the separate likeness reference for face identity",
            ],
        }
        self.assertEqual(
            _verification_non_retry_reason(results, metadata),
            "likeness_reference_missing",
        )


if __name__ == "__main__":
    unittest.main()
