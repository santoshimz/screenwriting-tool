"""Hypothesis & unittest evals for wardrobe continuity, catalog reconciliation, face locks, and active cast.

Runs 100% offline with temporary DRAFT_DIR roots patching storyboard.prepro_store.DRAFT_DIR
and writing.draft_store.DRAFT_DIR. Never touches the user's drafts/ directory.
"""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from hypothesis import HealthCheck, given, settings, strategies as st

from storyboard import character_locks, codex_prompt_compiler as cpc, prepro_store, scene_wardrobe, wardrobe
from writing import draft_store

PROJECT_ID = "formal-wardrobe-cast"


def _char(
    cid: str,
    name: str,
    *,
    costume_lock: str = "",
    scene_count: int = 5,
    dialogue_count: int = 5,
    aliases: list[str] | None = None,
    face_visibility_lock: Any = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": cid,
        "name": name,
        "aliases": aliases or [],
        "costume_lock": costume_lock,
        "scene_count": scene_count,
        "dialogue_count": dialogue_count,
        "likeness_paths": [],
    }
    if face_visibility_lock is not None:
        row["face_visibility_lock"] = face_visibility_lock
    return row


def _empty_wardrobe() -> dict[str, Any]:
    return {
        "schema_version": wardrobe.SCHEMA_VERSION,
        "analysis": {"status": "pending"},
        "items": [],
        "tryons": [],
    }


class TestWardrobeContinuity(unittest.TestCase):
    @given(
        field=st.sampled_from(["source_scene_heading", "scene_heading_base", "default_scene_heading"]),
        marker=st.sampled_from(["CONTINUED", "CONTINUOUS", "continued", "continuous"]),
    )
    @settings(max_examples=20, deadline=None)
    def test_is_continued_scene_honors_explicit_heading_fields(self, field: str, marker: str) -> None:
        seq = {"id": "seq_02", field: f"INT. DINER - {marker}", "tod": "NIGHT"}
        self.assertTrue(scene_wardrobe.is_continued_scene(seq))

    @given(
        tod_field=st.sampled_from(["tod", "heading_tod"]),
        tod_val=st.sampled_from(["CONTINUOUS", "continuous"]),
    )
    @settings(max_examples=10, deadline=None)
    def test_is_continued_scene_honors_tod_continuous(self, tod_field: str, tod_val: str) -> None:
        seq = {"id": "seq_02", tod_field: tod_val}
        self.assertTrue(scene_wardrobe.is_continued_scene(seq))

    def test_is_continued_scene_rejects_plain_repeated_location(self) -> None:
        seq = {
            "id": "seq_02",
            "scene_heading": "INT. DINER - DAY",
            "source_scene_heading": "INT. DINER - DAY",
            "tod": "DAY",
        }
        self.assertFalse(scene_wardrobe.is_continued_scene(seq))
        self.assertTrue(
            scene_wardrobe.is_continued_scene({**seq, "continued_from_sequence_id": "seq_01"})
        )

    @given(
        flags=st.lists(st.booleans(), min_size=1, max_size=6),
    )
    @settings(max_examples=30, deadline=None)
    def test_sync_idempotent_on_sequential_continued_chains(self, flags: list[bool]) -> None:
        chars = [_char("c1", "MAYA", costume_lock="navy coat"), _char("c2", "LEO", costume_lock="grey hoodie")]
        locs = {"l1": {"id": "l1", "canonical_name": "DINER"}}
        seqs: list[dict[str, Any]] = []
        for idx, cont in enumerate(flags):
            seq: dict[str, Any] = {
                "id": f"s{idx + 1}",
                "source_scene_heading": f"INT. DINER - {'CONTINUOUS' if cont else 'DAY'}",
                "tod": "CONTINUOUS" if cont else "DAY",
                "location_id": "l1",
                "character_ids": ["c1", "c2"],
            }
            if idx == 0:
                seq["costume_by_character"] = {"c1": "yellow rain slicker"}
            seqs.append(seq)
        pass1 = scene_wardrobe.synchronize_continued_wardrobe_sequences(seqs, characters=chars, locations=locs)
        pass2 = scene_wardrobe.synchronize_continued_wardrobe_sequences(pass1, characters=chars, locations=locs)
        self.assertEqual(pass1, pass2)
        for idx, cont in enumerate(flags):
            if idx == 0 or not cont:
                self.assertEqual(pass1[idx]["wardrobe_continuity_id"], f"s{idx + 1}")
            else:
                self.assertEqual(
                    pass1[idx]["wardrobe_continuity_id"],
                    pass1[idx - 1]["wardrobe_continuity_id"],
                )
                prev_effective = scene_wardrobe.effective_costume_map(
                    pass1[idx - 1], chars, locs["l1"]
                )["c1"]["effective"]
                self.assertEqual(
                    pass1[idx]["costume_by_character"]["c1"],
                    prev_effective,
                )

    def test_clear_day_arc_if_misfit_strips_outside_arc_only(self) -> None:
        fake_rules = {
            "day_arcs": [
                {
                    "id": "day_one",
                    "sequence_ids": ["seq_arc"],
                    "stale_look_tokens": ["LEAKED_ARC_TOKEN"],
                    "compact": {"c1": "olive parka; knit beanie"},
                }
            ]
        }
        with patch.object(scene_wardrobe, "_story_rules", return_value=fake_rules):
            in_arc = {
                "id": "seq_arc",
                "wardrobe_day_id": "day_one",
                "wardrobe_kit": {"c1": {"base": "olive parka"}},
                "look_feel": "LEAKED_ARC_TOKEN dusk",
            }
            out_arc = {
                "id": "seq_other",
                "wardrobe_day_id": "day_one",
                "wardrobe_kit": {"c1": {"base": "olive parka"}},
                "costume_by_character": {"c1": "olive parka"},
                "look_feel": "LEAKED_ARC_TOKEN dusk",
            }
            self.assertEqual(scene_wardrobe.clear_day_arc_if_misfit(in_arc), in_arc)
            cleaned = scene_wardrobe.clear_day_arc_if_misfit(out_arc)
            self.assertNotIn("wardrobe_day_id", cleaned)
            self.assertNotIn("wardrobe_kit", cleaned)
            self.assertNotIn("look_feel", cleaned)
            self.assertNotIn("costume_by_character", cleaned)

    @given(
        chunks=st.lists(
            st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=1, max_size=90),
            min_size=1,
            max_size=5,
        )
    )
    @settings(max_examples=30, deadline=None)
    def test_compact_costume_for_character_truncates_and_keeps_two_chunks(self, chunks: list[str]) -> None:
        costume = "; ".join(chunks)
        with patch.object(scene_wardrobe, "_story_rules", return_value={"day_arcs": []}):
            compact = scene_wardrobe.compact_costume_for_character(
                _char("c1", "MAYA", costume_lock=costume),
                seq={"id": "s1"},
            )
        self.assertLessEqual(len(compact), 220)
        self.assertLessEqual(compact.count(";"), 1)

    # --- Confirming Findings W1 / W2 ---

    def test_finding_w1_is_continued_scene_ignores_scene_heading(self) -> None:
        """Confirms FINDING W1 against storyboard/scene_wardrobe.py:33-36."""
        seq = {"id": "seq_02", "scene_heading": "INT. DINER - CONTINUOUS", "tod": "NIGHT"}
        self.assertTrue(
            scene_wardrobe.is_continued_scene(seq),
            "FINDING W1: is_continued_scene ignored scene_heading='INT. DINER - CONTINUOUS' "
            "because lines 33-36 only inspect source_scene_heading, scene_heading_base, and default_scene_heading.",
        )

    def test_finding_w2a_sync_rejects_self_parent(self) -> None:
        """Confirms FINDING W2 (self-parent) against storyboard/scene_wardrobe.py:61-74."""
        chars = [_char("c1", "MAYA")]
        locs = {"l1": {"id": "l1", "canonical_name": "DINER"}}
        seqs = [
            {
                "id": "s1",
                "scene_heading": "INT. DINER - DAY",
                "location_id": "l1",
                "character_ids": ["c1"],
                "continued_from_sequence_id": "s1",
            }
        ]
        res = scene_wardrobe.synchronize_continued_wardrobe_sequences(seqs, characters=chars, locations=locs)
        self.assertNotEqual(
            res[0].get("wardrobe_continued_from"),
            "s1",
            "FINDING W2a: synchronize_continued_wardrobe_sequences allowed self-parent s1->s1 "
            "and locked s1's own suggested costume into costume_by_character.",
        )

    def test_finding_w2b_sync_idempotent_on_forward_parent_chain(self) -> None:
        """Confirms FINDING W2 (forward-parent non-idempotence) against storyboard/scene_wardrobe.py:59-74."""
        chars = [_char("c1", "MAYA")]
        locs = {"l1": {"id": "l1", "canonical_name": "DINER"}}
        seqs = [
            {"id": "s1", "location_id": "l1", "character_ids": ["c1"], "continued_from_sequence_id": "s2", "costume_by_character": {"c1": "red coat"}},
            {"id": "s2", "location_id": "l1", "character_ids": ["c1"], "continued_from_sequence_id": "s3", "costume_by_character": {"c1": "blue coat"}},
            {"id": "s3", "location_id": "l1", "character_ids": ["c1"], "costume_by_character": {"c1": "green coat"}},
        ]
        p1 = scene_wardrobe.synchronize_continued_wardrobe_sequences(seqs, characters=chars, locations=locs)
        p2 = scene_wardrobe.synchronize_continued_wardrobe_sequences(p1, characters=chars, locations=locs)
        self.assertEqual(
            [r["wardrobe_continuity_id"] for r in p1],
            [r["wardrobe_continuity_id"] for r in p2],
            f"FINDING W2b: forward-parent chain s1->s2->s3 was non-idempotent: "
            f"pass1={[r['wardrobe_continuity_id'] for r in p1]} vs pass2={[r['wardrobe_continuity_id'] for r in p2]}.",
        )

    def test_finding_w2c_sync_idempotent_on_cycle(self) -> None:
        """Confirms FINDING W2 (cyclic oscillation) against storyboard/scene_wardrobe.py:59-74."""
        chars = [_char("c1", "MAYA")]
        locs = {"l1": {"id": "l1", "canonical_name": "DINER"}}
        seqs = [
            {"id": "s1", "location_id": "l1", "character_ids": ["c1"], "continued_from_sequence_id": "s2"},
            {"id": "s2", "location_id": "l1", "character_ids": ["c1"], "continued_from_sequence_id": "s3"},
            {"id": "s3", "location_id": "l1", "character_ids": ["c1"], "continued_from_sequence_id": "s1"},
        ]
        c1 = scene_wardrobe.synchronize_continued_wardrobe_sequences(seqs, characters=chars, locations=locs)
        c2 = scene_wardrobe.synchronize_continued_wardrobe_sequences(c1, characters=chars, locations=locs)
        self.assertEqual(
            [r["wardrobe_continuity_id"] for r in c1],
            [r["wardrobe_continuity_id"] for r in c2],
            f"FINDING W2c: cyclic continued_from_sequence_id oscillated across passes: "
            f"pass1={[r['wardrobe_continuity_id'] for r in c1]} vs pass2={[r['wardrobe_continuity_id'] for r in c2]}.",
        )

    def test_finding_w2d_sync_no_shallow_alias_wardrobe_kit(self) -> None:
        """Confirms FINDING W2 (shallow-alias wardrobe_kit) against storyboard/scene_wardrobe.py:55,95-97."""
        chars = [_char("c1", "MAYA")]
        locs = {"l1": {"id": "l1", "canonical_name": "DINER"}}
        orig_kit = {"c1": {"base": "jacket", "accessories": "scarf", "layer": "open"}}
        seqs = [
            {"id": "s1", "scene_heading": "INT. DINER - DAY", "location_id": "l1", "character_ids": ["c1"], "wardrobe_kit": orig_kit},
            {"id": "s2", "source_scene_heading": "INT. DINER - CONTINUOUS", "location_id": "l1", "character_ids": ["c1"]},
        ]
        res = scene_wardrobe.synchronize_continued_wardrobe_sequences(seqs, characters=chars, locations=locs)
        self.assertIsNot(
            res[1]["wardrobe_kit"],
            res[0]["wardrobe_kit"],
            "FINDING W2d: synchronize_continued_wardrobe_sequences shallow-aliased wardrobe_kit between parent and child; "
            "mutating child['wardrobe_kit'] silently mutates parent['wardrobe_kit'] and caller input.",
        )


class TestWardrobeCatalogAndReconcile(unittest.TestCase):
    @given(
        desc=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=3, max_size=30).filter(lambda s: s.strip()),
        acc=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=0, max_size=20),
        extra_ws=st.sampled_from([" ", "  ", "\t", "\n"]),
    )
    @settings(max_examples=30, deadline=None)
    def test_item_id_and_tryon_key_stability(self, desc: str, acc: str, extra_ws: str) -> None:
        noisy_desc = extra_ws + desc.upper().replace(" ", extra_ws) + extra_ws
        noisy_acc = extra_ws + acc.upper().replace(" ", extra_ws) + extra_ws
        self.assertEqual(wardrobe._item_id(desc, acc), wardrobe._item_id(noisy_desc, noisy_acc))
        wid = wardrobe._item_id(desc, acc)
        self.assertEqual(
            wardrobe._tryon_key("c1", wid, "  Open   Jacket "),
            wardrobe._tryon_key("c1", wid, "open jacket"),
        )
        self.assertNotEqual(
            wardrobe._tryon_key("c1", wid, "open jacket"),
            wardrobe._tryon_key("c2", wid, "open jacket"),
        )

    @given(
        manual_count=st.integers(min_value=1, max_value=4),
        upload_count=st.integers(min_value=0, max_value=2),
        assign_override=st.booleans(),
    )
    @settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_ensure_wardrobe_catalog_never_drops_manual_or_upload_items(
        self, manual_count: int, upload_count: int, assign_override: bool
    ) -> None:
        items = [
            {"id": f"wardrobe_manual_{i}", "garment_description": f"manual garment {i}", "source": "manual"}
            for i in range(manual_count)
        ] + [
            {"id": f"wardrobe_upload_{i}", "garment_description": f"upload garment {i}", "source": "upload"}
            for i in range(upload_count)
        ]
        expected_ids = {row["id"] for row in items}
        seq: dict[str, Any] = {"id": "s1", "scene_heading": "INT. DINER - DAY", "character_ids": ["c1"]}
        if assign_override:
            seq["costume_by_character"] = {"c1": "custom override coat"}
        bundle = {
            "bible": {"characters": [_char("c1", "MAYA", costume_lock="blue shirt")], "locations": []},
            "sequences": {"sequences": [seq]},
            "wardrobe": {**_empty_wardrobe(), "items": items},
        }
        out = wardrobe.ensure_wardrobe_catalog(bundle)
        after_ids = {row["id"] for row in out["wardrobe"]["items"]}
        self.assertTrue(expected_ids.issubset(after_ids))

    def test_apply_assignments_to_costume_locks_is_authoritative(self) -> None:
        bundle = {
            "sequences": {
                "sequences": [
                    {
                        "id": "s1",
                        "costume_by_character": {"c1": "stale text"},
                        "wardrobe_assignments": {
                            "c1": {
                                "wardrobe_id": "w_1",
                                "layer_variation": "jacket unbuttoned",
                                "tryon_path": "wardrobe/tryons/abc.png",
                            }
                        },
                    }
                ]
            },
            "wardrobe": {
                **_empty_wardrobe(),
                "items": [
                    {
                        "id": "w_1",
                        "garment_description": "olive wool coat",
                        "accessories": "brass watch",
                        "source": "manual",
                    }
                ],
            },
        }
        out = wardrobe.apply_assignments_to_costume_locks(bundle)
        seq = out["sequences"]["sequences"][0]
        self.assertEqual(
            seq["costume_by_character"]["c1"],
            "olive wool coat; Accessories: brass watch; Scene layer: jacket unbuttoned",
        )
        self.assertEqual(seq["wardrobe_plate_paths_by_character"], {"c1": "wardrobe/tryons/abc.png"})

    def test_reconcile_collapses_llm_dup_recovers_tryon_and_preserves_unrelated_scene(self) -> None:
        manual_id = "wardrobe_manual01"
        llm_id = "wardrobe_llm00001"
        other_id = "wardrobe_other001"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with patch.object(prepro_store, "DRAFT_DIR", root), patch.object(draft_store, "DRAFT_DIR", root):
                tkey = wardrobe._tryon_key("c1", manual_id, "")
                tpath = prepro_store.assets_dir(PROJECT_ID) / f"wardrobe/tryons/{tkey}.png"
                tpath.parent.mkdir(parents=True, exist_ok=True)
                tpath.write_bytes(b"fake-png")
                ipath = prepro_store.assets_dir(PROJECT_ID) / f"wardrobe/items/{manual_id}.png"
                ipath.parent.mkdir(parents=True, exist_ok=True)
                ipath.write_bytes(b"fake-item")

                bundle = {
                    "bible": {"characters": [_char("c1", "MAYA")], "locations": []},
                    "sequences": {
                        "sequences": [
                            {
                                "id": "s1",
                                "scene_heading": "INT. DINER - DAY",
                                "character_ids": ["c1"],
                                "wardrobe_assignments": {
                                    "c1": {"wardrobe_id": llm_id, "layer_variation": ""}
                                },
                            },
                            {
                                "id": "s2",
                                "scene_heading": "INT. HOME - NIGHT",
                                "character_ids": ["c1"],
                                "wardrobe_assignments": {
                                    "c1": {"wardrobe_id": other_id, "layer_variation": ""}
                                },
                                "costume_by_character": {"c1": "red wool sweater"},
                            },
                        ]
                    },
                    "wardrobe": {
                        **_empty_wardrobe(),
                        "items": [
                            {"id": manual_id, "garment_description": "Navy wool coat", "accessories": "watch", "source": "manual"},
                            {"id": llm_id, "garment_description": "navy wool coat!", "accessories": "", "source": "screenplay_llm"},
                            {"id": other_id, "garment_description": "red wool sweater", "accessories": "", "source": "screenplay_llm"},
                        ],
                    },
                }
                s2_before = copy.deepcopy(bundle["sequences"]["sequences"][1]["wardrobe_assignments"])
                out = wardrobe.reconcile_generated_assets(PROJECT_ID, bundle)
                s1, s2 = out["sequences"]["sequences"]
                self.assertEqual(s1["wardrobe_assignments"]["c1"]["wardrobe_id"], manual_id)
                self.assertEqual(s1["wardrobe_assignments"]["c1"]["tryon_path"], f"wardrobe/tryons/{tkey}.png")
                self.assertEqual(s1["wardrobe_assignments"]["c1"]["tryon_status"], "ready")
                # Unrelated scene s2 keeps its wardrobe assignment and costume untouched.
                self.assertEqual(s2["wardrobe_assignments"]["c1"]["wardrobe_id"], s2_before["c1"]["wardrobe_id"])
                self.assertEqual(s2["costume_by_character"]["c1"], "red wool sweater")
                item_ids = {row["id"] for row in out["wardrobe"]["items"]}
                self.assertIn(manual_id, item_ids)
                self.assertIn(other_id, item_ids)
                self.assertNotIn(llm_id, item_ids)
                manual_item = next(r for r in out["wardrobe"]["items"] if r["id"] == manual_id)
                self.assertEqual(manual_item["image_path"], f"wardrobe/items/{manual_id}.png")
                self.assertEqual(manual_item["image_status"], "ready")

    def test_finding_w3_reconcile_clears_stale_tryon_on_collapse(self) -> None:
        """Confirms stale tryon_path bug in storyboard/wardrobe.py:224-229 when collapsing LLM->manual."""
        manual_id = "wardrobe_manual01"
        llm_id = "wardrobe_llm00001"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with patch.object(prepro_store, "DRAFT_DIR", root), patch.object(draft_store, "DRAFT_DIR", root):
                bundle = {
                    "bible": {"characters": [_char("c1", "MAYA")], "locations": []},
                    "sequences": {
                        "sequences": [
                            {
                                "id": "s1",
                                "scene_heading": "INT. DINER - DAY",
                                "character_ids": ["c1"],
                                "wardrobe_assignments": {
                                    "c1": {
                                        "wardrobe_id": llm_id,
                                        "layer_variation": "",
                                        "tryon_path": "wardrobe/tryons/old_llm.png",
                                        "tryon_status": "ready",
                                    }
                                },
                            }
                        ]
                    },
                    "wardrobe": {
                        **_empty_wardrobe(),
                        "items": [
                            {"id": manual_id, "garment_description": "Navy wool coat", "accessories": "watch", "source": "manual"},
                            {"id": llm_id, "garment_description": "navy wool coat!", "accessories": "", "source": "screenplay_llm"},
                        ],
                    },
                }
                out = wardrobe.reconcile_generated_assets(PROJECT_ID, bundle)
                a1 = out["sequences"]["sequences"][0]["wardrobe_assignments"]["c1"]
                self.assertNotEqual(
                    a1.get("tryon_path"),
                    "wardrobe/tryons/old_llm.png",
                    "FINDING W3 (edge case): reconcile_generated_assets collapsed wardrobe_id from LLM item "
                    "to manual item without clearing the old LLM item's stale tryon_path when no manual try-on file exists.",
                )


class TestFaceVisibilityLocks(unittest.TestCase):
    @given(
        beat_val=st.sampled_from([None, False, "", "   ", True, "beat frontal"]),
        scene_val=st.sampled_from([None, False, "", "   ", True, "scene three-quarter"]),
        char_val=st.sampled_from([None, False, "", "   ", True, "char recognizable"]),
        use_alt_key=st.booleans(),
    )
    @settings(max_examples=80, deadline=None)
    def test_precedence_beat_gt_scene_gt_character(
        self, beat_val: Any, scene_val: Any, char_val: Any, use_alt_key: bool
    ) -> None:
        map_key = "face_visibility_by_character" if use_alt_key else "face_visibility_lock_by_character"
        char = _char("c1", "Maya", face_visibility_lock=char_val)
        shot = {map_key: {"c1": beat_val}} if beat_val is not None else {}
        seq = {map_key: {"MAYA": scene_val}} if scene_val is not None else {}

        def norm(v: Any) -> str:
            if v is True:
                return character_locks._VISIBLE_FACE_DEFAULT
            if isinstance(v, str) and v.strip():
                return v.strip()
            return ""

        expected = ("", "")
        for s_name, v in (("beat", beat_val), ("scene", scene_val), ("character", char_val)):
            nv = norm(v)
            if nv:
                expected = (nv, s_name)
                break

        self.assertEqual(character_locks.resolve_face_visibility_lock(char, shot, seq), expected)

    def test_false_empty_and_non_string_never_create_lock(self) -> None:
        for bad in (None, False, "", "   ", 0, 1, [], {}):
            char = _char("c1", "MAYA", face_visibility_lock=bad)
            shot = {"face_visibility_lock_by_character": {"c1": bad}}
            seq = {"face_visibility_lock_by_character": {"c1": bad}}
            self.assertEqual(character_locks.resolve_face_visibility_lock(char, shot, seq), ("", ""))


class TestActiveCastResolution(unittest.TestCase):
    def test_longest_nested_name_wins(self) -> None:
        chars = {
            "m": _char("m", "MAYA"),
            "mm": _char("mm", "MAYA MOTHER IN LAW"),
            "mil": _char("mil", "MOTHER IN LAW"),
        }
        spans = cpc._mention_spans("MAYA MOTHER IN LAW ENTERS. MAYA WAVES.", chars)
        self.assertEqual([cid for _, _, cid in spans], ["mm", "m"])
        self.assertEqual(spans[0][:2], (0, len("MAYA MOTHER IN LAW")))

    @given(
        prefix=st.sampled_from(["", "Suddenly, ", "Outside, "]),
        suffix=st.sampled_from(["", " enters.", " waits."]),
    )
    @settings(max_examples=15, deadline=None)
    def test_nested_name_never_double_counted(self, prefix: str, suffix: str) -> None:
        chars = {"m": _char("m", "MAYA"), "mm": _char("mm", "MAYA MOTHER IN LAW")}
        text = f"{prefix}MAYA MOTHER IN LAW{suffix}".upper()
        spans = cpc._mention_spans(text, chars)
        self.assertEqual([cid for _, _, cid in spans], ["mm"])

    def test_possessive_remote_and_absent_exclusions(self) -> None:
        chars = {"m": _char("m", "MAYA"), "l": _char("l", "LEO")}
        rules = cpc._presence_rules()
        self.assertEqual(cpc._classify_mentions("MAYA's car idles outside.", chars, rules), ([], []))
        self.assertEqual(cpc._classify_mentions("LEO calls MAYA.", chars, rules), (["l"], ["m"]))
        self.assertEqual(cpc._classify_mentions("LEO calls MAYA and LEO.", chars, rules), (["l"], ["m"]))
        self.assertEqual(cpc._classify_mentions("LEO calls MAYA and SARA.", {**chars, "s": _char("s", "SARA")}, rules), (["l"], ["m", "s"]))
        self.assertEqual(cpc._classify_mentions("Photos of MAYA sit on the desk.", chars, rules), ([], []))
        self.assertEqual(cpc._classify_mentions("Photos of MAYA and LEO on the wall.", chars, rules), ([], []))
        self.assertEqual(cpc._classify_mentions("MAYA on the phone listens.", chars, rules), ([], ["m"]))
        self.assertEqual(cpc._classify_mentions("MAYA's phone rings.", chars, rules), (["m"], []))

    def test_is_unpopulated_establishing_and_opening_shot(self) -> None:
        shot = {
            "id": "b1",
            "sequence_id": "s1",
            "coverage": "establishing",
            "action": "Rain falls on the empty neon street.",
            "character_ids": ["m"],
        }
        self.assertTrue(cpc.is_unpopulated_establishing(shot))
        self.assertFalse(cpc.is_unpopulated_establishing({**shot, "action": "She walks down the street."}))
        self.assertFalse(cpc.is_unpopulated_establishing({**shot, "speaker": "MAYA", "dialogue": "Hi."}))
        self.assertFalse(cpc.is_unpopulated_establishing({**shot, "coverage": "MS"}))

        bundle = {
            "bible": {"characters": [_char("m", "MAYA")], "locations": [{"id": "l1", "canonical_name": "STREET"}]},
            "sequences": {"sequences": [{"id": "s1", "scene_heading": "EXT. STREET - NIGHT"}]},
            "shot_plan": {"shots": [shot]},
        }
        self.assertEqual(cpc.resolve_active_character_ids(bundle, shot), [])

    def test_typo_canonical_gates(self) -> None:
        chars = {
            "lead": _char("lead", "MARGARET", scene_count=6, dialogue_count=10),
            "rare_sub": _char("rare_sub", "MARGERET", scene_count=1, dialogue_count=1),
            "rare_del": _char("rare_del", "MARGARE", scene_count=1, dialogue_count=0),
            "rare_2edit": _char("rare_2edit", "MXRGXRET", scene_count=1, dialogue_count=0),
            "freq_like": _char("freq_like", "MARGARETA", scene_count=2, dialogue_count=0),
            "chatty": _char("chatty", "MARGARETE", scene_count=1, dialogue_count=3),
            "short_lead": _char("short_lead", "MAYAA", scene_count=6, dialogue_count=10),
            "short_rare": _char("short_rare", "MAYAB", scene_count=1, dialogue_count=0),
            "guard1": _char("guard1", "SECURITY 1", scene_count=6, dialogue_count=10),
            "guard2": _char("guard2", "SECURITY 2", scene_count=1, dialogue_count=0),
        }
        mapping = cpc._typo_canonical(chars)
        self.assertEqual(mapping.get("rare_sub"), "lead")
        self.assertEqual(mapping.get("rare_del"), "lead")
        self.assertNotIn("rare_2edit", mapping)
        self.assertNotIn("freq_like", mapping)
        self.assertNotIn("chatty", mapping)
        self.assertNotIn("short_rare", mapping)
        self.assertNotIn("guard2", mapping)

    def test_finding_w5_unpopulated_establishing_after_populated_beat(self) -> None:
        """Confirms FINDING W5 against storyboard/codex_prompt_compiler.py:586-589."""
        b1 = {
            "id": "b1",
            "sequence_id": "s1",
            "coverage": "MS",
            "action": "MAYA walks down the street.",
            "character_ids": ["m"],
        }
        b2 = {
            "id": "b2",
            "sequence_id": "s1",
            "coverage": "establishing",
            "action": "Rain falls on the empty neon street.",
            "character_ids": ["m"],
        }
        bundle = {
            "bible": {"characters": [_char("m", "MAYA")], "locations": [{"id": "l1", "canonical_name": "STREET"}]},
            "sequences": {"sequences": [{"id": "s1", "scene_heading": "EXT. STREET - NIGHT"}]},
            "shot_plan": {"shots": [b1, b2]},
        }
        self.assertTrue(cpc.is_unpopulated_establishing(b2))
        self.assertEqual(
            cpc.resolve_active_character_ids(bundle, b2),
            [],
            "FINDING W5: resolve_active_character_ids leaked prior cast ['m'] into unpopulated "
            "establishing beat b2 because _scene_frame_cast:587 only checks is_unpopulated_establishing "
            "when frame is empty.",
        )


if __name__ == "__main__":
    unittest.main()
