from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from storyboard.best_available import BestAvailableCollection
from storyboard.generation_policy import atomic_json, sha256_file, utc_now
from storyboard.review_checkpoint import DEFAULT_REVIEW_GATES, acquire_pilot_reconciler_lease, initialize_pilot_review, release_pilot_reconciler_lease


class BestAvailableCollectionTests(unittest.TestCase):
    @staticmethod
    def png(color: str) -> bytes:
        output = io.BytesIO()
        Image.new("RGB", (640, 360), color).save(output, format="PNG")
        return output.getvalue()

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "assets"
        shots = []
        for number, color in enumerate(("red", "green", "blue"), 1):
            beat_id = f"beat_{number:03d}"
            selected = self.root / "shots" / beat_id / "selected.png"
            selected.parent.mkdir(parents=True, exist_ok=True)
            selected.write_bytes(self.png(color))
            shots.append({"id": beat_id, "beat_order": number, "sequence_id": "sequence"})
        self.assets_patch = patch("storyboard.review_checkpoint.assets_dir", return_value=self.root)
        self.assets_patch.start()
        initialize_pilot_review(
            "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
        )
        acquire_pilot_reconciler_lease("project", run_id="editorial-run")
        self.manifest = self.root / "pilot_review" / "manifest.json"
        data = json.loads(self.manifest.read_text())
        for beat_id, verdict, color in (("beat_001", "fail", "purple"), ("beat_003", "pass", "orange")):
            candidate = self.root / "pilot_review" / "candidates" / f"{beat_id}.png"
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(self.png(color))
            report = candidate.with_suffix(".review.json")
            atomic_json(report, {"beat_id": beat_id, "verdict": verdict, "generation_status": "completed"})
            row = next(item for item in data["beats"] if item["beat_id"] == beat_id)
            row["candidates"].append({
                "path": str(candidate), "sha256": sha256_file(candidate), "verdict": verdict,
                "run_id": "generation-run", "report": str(report), "report_sha256": sha256_file(report),
            })
        atomic_json(self.manifest, data)
        self.export = Path(self.temporary.name) / "best"
        self.collection = BestAvailableCollection("project", self.export, free_space_reserve=0)

    def tearDown(self) -> None:
        self.assets_patch.stop()
        self.temporary.cleanup()

    def report(self, beat_id: str = "beat_001", *, candidate: bool = True, **updates) -> Path:
        strict = json.loads(self.manifest.read_text())
        source = next(row for row in strict["beats"] if row["beat_id"] == beat_id)
        export = json.loads((self.export / "manifest.json").read_text())
        ordered = sorted(export["beats"], key=lambda row: (row["beat_order"], row["beat_id"]))
        index = next(i for i, row in enumerate(ordered) if row["beat_id"] == beat_id)
        neighbors = ordered[max(0, index - 1):index] + ordered[index + 1:index + 2]
        chosen = source["candidates"][0] if candidate else {
            "path": source["baseline_path"], "sha256": source["baseline_sha256"]
        }
        report = {
            "beat_id": beat_id, "run_id": "editorial-run",
            "decision": "use_candidate" if candidate else "retain_baseline",
            "selected_path": chosen["path"], "selected_sha256": chosen["sha256"],
            "baseline_path": source["baseline_path"], "baseline_sha256": source["baseline_sha256"],
            "compared_candidate_paths": [row["path"] for row in source["candidates"]],
            "comparison_notes": ["Compared at useful original resolution."] * len(source["candidates"]),
            "source_and_neighbors_reviewed": True,
            "neighbors_inspected": [
                {
                    "beat_id": row["beat_id"], "selected_path": str(self.export / row["output"]),
                    "selected_sha256": row["selected_sha256"],
                }
                for row in neighbors
            ],
            "scope": "Editorial comparison only; strict outcomes remain unchanged.",
            "source_action_or_dialogue": "Fictional source action.",
            "source_location": "location-a", "source_sequence": "sequence-a",
            "source_user_feedback": "No additional feedback; existing locks retained.",
            "provenance_note": "Exact registered evidence was checked; no conflict found.",
            "historical_strict_verdict": chosen.get("verdict") if candidate else "not_selected",
            "improvement": "Clearer overall storytelling.", "reviewer": "editorial-reviewer",
            "residual_issues": ["Minor cosmetic variation."] if candidate else [],
            "major_regressions": [],
        }
        report.update(updates)
        path = Path(self.temporary.name) / f"{beat_id}-comparison.json"
        atomic_json(path, report)
        return path

    def test_initializes_complete_independent_fallback_set(self) -> None:
        status = self.collection.initialize(run_id="editorial-run")
        self.assertEqual(status["total_images"], 3)
        self.assertEqual(status["pending_comparisons"], 2)
        self.assertEqual(status["without_candidate"], 1)
        self.assertEqual(status["new_images_generated"], 0)
        for beat_id in ("beat_001", "beat_002", "beat_003"):
            output = self.export / f"{beat_id}.png"
            self.assertTrue(output.is_file())
            self.assertFalse(output.is_symlink())

    def test_next_is_read_only_ascending_and_bounded(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        before = (self.export / "manifest.json").read_bytes()
        self.assertEqual([row["beat_id"] for row in self.collection.next()], ["beat_001", "beat_003"])
        self.assertEqual((self.export / "manifest.json").read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "between 1 and 6"):
            self.collection.next(7)
        schedule = self.collection.scheduled_batches()
        self.assertEqual(schedule["batches"], [["beat_001", "beat_003"]])
        self.assertFalse(schedule["mutated"])
        with self.assertRaisesRegex(ValueError, "between 1 and 48"):
            self.collection.scheduled_batches(49)

    def preliminary_recommendation(self, **updates) -> Path:
        report = json.loads(self.report().read_text())
        export = json.loads((self.export / "manifest.json").read_text())
        neighbor = export["beats"][1]
        strict = json.loads(self.manifest.read_text())
        candidates = strict["beats"][0]["candidates"]
        report.update({
            "candidate_comparisons": [
                {"path": item["path"], "sha256": item["sha256"], "observation": "Compared."}
                for item in candidates
            ],
            "proposed_winner": {
                "kind": "use_candidate", "path": report["selected_path"],
                "sha256": report["selected_sha256"],
            },
            "neighbors": [{
                "beat_id": neighbor["beat_id"], "path": str(self.export / neighbor["output"]),
                "sha256": neighbor["selected_sha256"],
            }],
            "source_evidence": {
                "manifest_path": "/immutable/source/beat-manifest.json",
                "action": "Fictional source action.", "dialogue": "",
                "prompt_reviewed_verbatim": True,
                "prompt_facts": ["Preserve the established direction."],
                "v2_feedback": "Preserve wardrobe and geography.",
            },
            "evidence_timestamp": "2026-10-25T23:00:00Z",
            "preliminary_only": True,
        })
        report.update(updates)
        path = self.export / "reviewer_queue" / "reviewer-run" / "beat_001.recommendation.json"
        atomic_json(path, report)
        return path

    def test_next_exposes_only_compatible_preliminary_evidence_without_approval(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        report = self.preliminary_recommendation()
        before = (self.export / "manifest.json").read_bytes()
        recommendation = self.collection.next(1)[0]["preliminary_recommendations"][0]
        self.assertEqual(recommendation["path"], str(report.resolve()))
        self.assertEqual(recommendation["sha256"], sha256_file(report))
        self.assertTrue(recommendation["neighbor_hashes_current"])
        self.assertTrue(recommendation["central_review_required"])
        self.assertEqual((self.export / "manifest.json").read_bytes(), before)
        self.assertEqual(self.collection.status()["reviewed_candidate_beats"], 0)

    def test_preliminary_evidence_with_stale_neighbors_is_flagged_not_approved(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        self.preliminary_recommendation(neighbors=[{
            "beat_id": "beat_002", "sha256": "a" * 64,
            "path": str(self.export / "beat_002.png"),
        }])
        recommendation = self.collection.next(1)[0]["preliminary_recommendations"][0]
        self.assertFalse(recommendation["neighbor_hashes_current"])
        self.assertTrue(recommendation["central_review_required"])

    def test_earlier_preliminary_schema_is_reused_without_rewriting_evidence(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        path = self.preliminary_recommendation()
        report = json.loads(path.read_text())
        report["compared_candidates"] = report.pop("candidate_comparisons")
        report.pop("compared_candidate_paths")
        report["inspected_neighbors"] = report.pop("neighbors")
        report["proposed_decision"] = report.pop("decision")
        winner = report.pop("proposed_winner")
        report["proposed_selected_path"] = winner["path"]
        report["proposed_selected_sha256"] = winner["sha256"]
        source = report.pop("source_evidence")
        report["source_action"] = source["action"]
        report["source_dialogue"] = source["dialogue"]
        report["source_prompt"] = "Exact source prompt reviewed."
        report["v2_feedback"] = source["v2_feedback"]
        atomic_json(path, report)
        before = path.read_bytes()
        recommendation = self.collection.next(1)[0]["preliminary_recommendations"][0]
        self.assertEqual(recommendation["decision"], "use_candidate")
        self.assertEqual(recommendation["proposed_winner"]["path"], winner["path"])
        self.assertTrue(recommendation["neighbor_hashes_current"])
        self.assertTrue(recommendation["central_review_required"])
        self.assertEqual(path.read_bytes(), before)

    def test_named_preliminary_packet_schema_is_discovered_without_rewriting_evidence(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        path = self.preliminary_recommendation()
        report = json.loads(path.read_text())
        report["compared_candidates"] = report.pop("candidate_comparisons")
        report.pop("compared_candidate_paths")
        report["inspected_neighbors"] = report.pop("neighbors")
        report["proposed_decision"] = report.pop("decision")
        winner = report.pop("proposed_winner")
        report["proposed_path"] = winner["path"]
        report["proposed_sha256"] = winner["sha256"]
        source = report.pop("source_evidence")
        report["source_reviewed"] = {
            "action": source["action"], "dialogue": source["dialogue"],
            "prompt": "Exact source prompt reviewed.",
        }
        report["v2_feedback_reviewed"] = source["v2_feedback"]
        report["registry_hashes_verified"] = True
        report["neighbor_hashes_current"] = True
        report["provenance_limitations"] = ["Legacy provenance remains explicit."]
        atomic_json(path, report)
        before = path.read_bytes()
        recommendation = self.collection.next(1)[0]["preliminary_recommendations"][0]
        self.assertEqual(recommendation["decision"], "use_candidate")
        self.assertEqual(recommendation["proposed_winner"]["path"], winner["path"])
        self.assertTrue(recommendation["neighbor_hashes_current"])
        self.assertEqual(path.read_bytes(), before)

    def test_manifest_linked_preliminary_packet_schema_is_discovered(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        path = self.preliminary_recommendation()
        report = json.loads(path.read_text())
        report["candidates"] = report.pop("candidate_comparisons")
        report.pop("compared_candidate_paths")
        report["proposed_decision"] = report.pop("decision")
        winner = report.pop("proposed_winner")
        report["proposed_winner_path"] = winner["path"]
        report["proposed_winner_sha256"] = winner["sha256"]
        source = report["source_evidence"]
        source["manifest"] = source.pop("manifest_path")
        source.pop("prompt_reviewed_verbatim")
        source.pop("prompt_facts")
        for item in report["candidates"]:
            item["comparison"] = item.pop("observation")
        atomic_json(path, report)
        recommendation = self.collection.next(1)[0]["preliminary_recommendations"][0]
        self.assertEqual(recommendation["proposed_winner"]["sha256"], winner["sha256"])
        self.assertTrue(recommendation["neighbor_hashes_current"])

    def test_skeletal_preliminary_evidence_is_not_reused(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        for missing in (
            "reviewer", "evidence_timestamp", "improvement", "source_evidence",
            "candidate_comparisons", "neighbors",
        ):
            with self.subTest(missing=missing):
                path = self.preliminary_recommendation()
                report = json.loads(path.read_text())
                if missing in {"reviewer", "evidence_timestamp", "improvement"}:
                    report[missing] = ""
                elif missing == "candidate_comparisons":
                    for item in report[missing]:
                        item.pop("observation", None)
                else:
                    report.pop(missing)
                atomic_json(path, report)
                self.assertEqual(self.collection.next(1)[0]["preliminary_recommendations"], [])

    def test_invalid_incomplete_or_symlinked_preliminary_evidence_is_ignored(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        path = self.preliminary_recommendation(baseline_sha256="wrong")
        self.assertEqual(self.collection.next(1)[0]["preliminary_recommendations"], [])
        outside = Path(self.temporary.name) / "outside-recommendation.json"
        outside.write_bytes(path.read_bytes())
        path.unlink()
        try:
            path.symlink_to(outside)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege unavailable")
            raise
        broken = path.parent / "beat_003.recommendation.json"
        broken.write_text("{broken JSON")
        self.assertEqual(self.collection.next(1)[0]["preliminary_recommendations"], [])

    def test_strict_failure_can_be_selected_without_changing_strict_manifest(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        before = self.manifest.read_bytes()
        status = self.collection.select("beat_001", self.report(), run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)
        self.assertEqual(self.manifest.read_bytes(), before)
        row = json.loads((self.export / "manifest.json").read_text())["beats"][0]
        self.assertEqual(row["strict_verdict"], "fail")
        self.assertEqual(row["candidate_provenance_status"], "legacy_unrecorded")
        self.assertEqual(sha256_file(self.export / row["output"]), row["selected_sha256"])

    def test_interrupted_selection_recovers_only_the_exact_review(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        report = self.report()
        original = self.collection._assert_lease
        calls = []

        def lose_after_copy(owner: str) -> None:
            calls.append(owner)
            if len(calls) == 3:
                raise ValueError("lease lost after raster copy")
            original(owner)

        with patch.object(self.collection, "_assert_lease", side_effect=lose_after_copy):
            with self.assertRaisesRegex(ValueError, "lease lost"):
                self.collection.select("beat_001", report, run_id="editorial-run")
        self.assertTrue((self.export / ".selection_pending.json").is_file())
        atomic_json(
            self.root / "pilot_review" / "reconciler_lease.json",
            {"run_id": "recovery-run", "acquired_at": "2099-01-01T00:00:00+00:00", "ttl_seconds": 1800},
        )
        status = self.collection.select("beat_001", report, run_id="recovery-run")
        self.assertEqual(status["chosen_candidates"], 1)
        self.assertFalse((self.export / ".selection_pending.json").exists())

    def test_no_candidate_is_not_falsely_reviewed(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        with self.assertRaisesRegex(ValueError, "without registered candidates"):
            self.collection.select("beat_002", self.report("beat_002", candidate=False), run_id="editorial-run")

    def test_retain_v2_alias_records_a_reviewed_tie_without_a_strict_pass(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        report = self.report(candidate=False, decision="retain_v2")
        status = self.collection.select("beat_001", report, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 0)
        self.assertEqual(status["reviewed_candidate_beats"], 1)
        row = json.loads((self.export / "manifest.json").read_text())["beats"][0]
        self.assertEqual(row["selection"], "baseline_fallback")
        self.assertIsNone(row["strict_verdict"])

    def test_revision_is_explicit_append_only_and_rechecks_prior_evidence(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        self.collection.select("beat_001", self.report(), run_id="editorial-run")
        revised = self.report(improvement="Corrected comparison after neighbor evidence changed.")
        with self.assertRaisesRegex(ValueError, "explicit revision"):
            self.collection.select("beat_001", revised, run_id="editorial-run")
        status = self.collection.select(
            "beat_001", revised, run_id="editorial-run", revision=True
        )
        self.assertEqual(status["reviewed_candidate_beats"], 1)
        row = json.loads((self.export / "manifest.json").read_text())["beats"][0]
        self.assertEqual(len(row["review_history"]), 1)
        self.assertNotEqual(row["review_history"][0]["sha256"], row["review_sha256"])
        self.assertEqual(len(list((self.export / "reviews").glob("*.json"))), 2)

    def test_every_candidate_and_major_regression_are_fail_closed(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        with self.assertRaisesRegex(ValueError, "every registered candidate"):
            self.collection.select(
                "beat_001", self.report(compared_candidate_paths=[]), run_id="editorial-run"
            )
        with self.assertRaisesRegex(ValueError, "major regression"):
            self.collection.select(
                "beat_001", self.report(major_regressions=["Wrong action."]), run_id="editorial-run"
            )

    def test_report_requires_source_context_candidate_notes_and_exact_neighbors(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        with self.assertRaisesRegex(ValueError, "source_action_or_dialogue"):
            self.collection.select(
                "beat_001", self.report(source_action_or_dialogue=""), run_id="editorial-run"
            )
        with self.assertRaisesRegex(ValueError, "comparison_notes"):
            self.collection.select(
                "beat_001", self.report(comparison_notes=[]), run_id="editorial-run"
            )
        with self.assertRaisesRegex(ValueError, "every existing adjacent"):
            self.collection.select(
                "beat_001", self.report(neighbors_inspected=[]), run_id="editorial-run"
            )

    def test_structured_source_neighbor_candidate_and_provenance_evidence_is_supported(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        report_path = self.report()
        report = json.loads(report_path.read_text())
        report["source_evidence"] = {
            "action": report.pop("source_action_or_dialogue"),
            "location": report.pop("source_location"),
        }
        report["neighbor_evidence"] = [
            {
                "beat_id": item["beat_id"], "path": item["selected_path"],
                "note": "Inspected at original resolution for continuity.",
            }
            for item in report.pop("neighbors_inspected")
        ]
        report["candidate_comparisons"] = [
            {"path": path, "assessment": "Compared at original resolution."}
            for path in report["compared_candidate_paths"]
        ]
        report["provenance_limitations"] = [report.pop("provenance_note")]
        for field in ("scope", "source_sequence", "source_user_feedback", "comparison_notes"):
            report.pop(field)
        report.pop("historical_strict_verdict")
        atomic_json(report_path, report)
        status = self.collection.select("beat_001", report_path, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)

    def test_structured_source_and_reviewed_neighbor_aliases_keep_hashes_exact(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        report_path = self.report()
        report = json.loads(report_path.read_text())
        report["source"] = {
            "action": report.pop("source_action_or_dialogue"),
            "dialogue": "", "prompt_summary": "Continuity-aware fictional storyboard review.",
        }
        report["v2_feedback"] = report.pop("source_user_feedback")
        report["neighbors_reviewed"] = [
            {
                "beat_id": item["beat_id"], "path": item["selected_path"],
                "sha256": item["selected_sha256"],
            }
            for item in report.pop("neighbors_inspected")
        ]
        strict = json.loads(self.manifest.read_text())
        candidates = strict["beats"][0]["candidates"]
        report["candidate_comparisons"] = [
            {"path": item["path"], "sha256": item["sha256"], "assessment": "Exact comparison."}
            for item in candidates
        ]
        report["provenance_limitations"] = [report.pop("provenance_note")]
        for field in ("scope", "source_location", "source_sequence", "comparison_notes"):
            report.pop(field)
        report.pop("historical_strict_verdict")
        atomic_json(report_path, report)
        status = self.collection.select("beat_001", report_path, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)

    def test_central_review_schema_requires_prompt_feedback_and_direct_review_note(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        report_path = self.report()
        report = json.loads(report_path.read_text())
        report["source_action"] = report.pop("source_action_or_dialogue")
        report["source_dialogue"] = ""
        report["source_prompt"] = "Exact fictional generation prompt."
        report["v2_feedback_reviewed"] = report.pop("source_user_feedback")
        report["central_review_note"] = (
            "Central reviewer directly compared the baseline, winner, neighbors, and evidence."
        )
        report["candidate_comparisons"] = [
            {"path": path, "assessment": "Direct original-resolution comparison."}
            for path in report["compared_candidate_paths"]
        ]
        report["provenance_limitations"] = [report.pop("provenance_note")]
        for field in ("scope", "source_location", "source_sequence", "comparison_notes"):
            report.pop(field)
        atomic_json(report_path, report)
        status = self.collection.select("beat_001", report_path, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)

        self.collection.initialize(run_id="editorial-run")
        report_path = self.report("beat_003")
        report = json.loads(report_path.read_text())
        report["source_action"] = report.pop("source_action_or_dialogue")
        report["source_dialogue"] = ""
        report["source_prompt"] = "Exact fictional generation prompt."
        report["v2_feedback_reviewed"] = report.pop("source_user_feedback")
        report["central_review_note"] = ""
        report["candidate_comparisons"] = [
            {"path": path, "assessment": "Direct original-resolution comparison."}
            for path in report["compared_candidate_paths"]
        ]
        report["provenance_limitations"] = [report.pop("provenance_note")]
        for field in ("scope", "source_location", "source_sequence", "comparison_notes"):
            report.pop(field)
        atomic_json(report_path, report)
        with self.assertRaisesRegex(ValueError, "central_review_note"):
            self.collection.select("beat_003", report_path, run_id="editorial-run")

    def test_central_review_markers_require_true_values_and_candidate_provenance(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        report_path = self.report()
        report = json.loads(report_path.read_text())
        report["source_action"] = report.pop("source_action_or_dialogue")
        report["source_dialogue"] = ""
        report["source_prompt_reviewed"] = True
        report["v2_feedback_reviewed"] = True
        report["central_review_note"] = (
            "Central reviewer directly rechecked current neighbors and all comparison evidence."
        )
        report["reviewer_evidence_path"] = "/immutable/reviewer-queue/beat_001.json"
        report["candidate_comparisons"] = [
            {
                "path": path,
                "visual_comparison": "Direct original-resolution comparison.",
                "provenance_notes": "Exact registered path and hash were checked.",
            }
            for path in report["compared_candidate_paths"]
        ]
        for field in (
            "scope", "source_location", "source_sequence", "source_user_feedback",
            "provenance_note", "comparison_notes",
        ):
            report.pop(field)
        atomic_json(report_path, report)
        status = self.collection.select("beat_001", report_path, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)

        self.collection.initialize(run_id="editorial-run")
        report_path = self.report("beat_003")
        report = json.loads(report_path.read_text())
        report["source_action"] = report.pop("source_action_or_dialogue")
        report["source_dialogue"] = ""
        report["source_prompt_reviewed"] = False
        report["v2_feedback_reviewed"] = True
        report["central_review_note"] = "Direct evidence review completed."
        report["reviewer_evidence_path"] = "/immutable/reviewer-queue/beat_003.json"
        report["candidate_comparisons"] = [
            {
                "path": path, "visual_comparison": "Direct comparison.",
                "provenance_notes": "Exact registered evidence.",
            }
            for path in report["compared_candidate_paths"]
        ]
        for field in (
            "scope", "source_location", "source_sequence", "source_user_feedback",
            "provenance_note", "comparison_notes",
        ):
            report.pop(field)
        atomic_json(report_path, report)
        with self.assertRaisesRegex(ValueError, "source_prompt_reviewed"):
            self.collection.select("beat_003", report_path, run_id="editorial-run")

    def test_final_review_can_bind_an_immutable_preliminary_evidence_packet(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        report_path = self.report()
        report = json.loads(report_path.read_text())
        packet = Path(self.temporary.name) / "beat_001.recommendation.json"
        packet_payload = {
            "source_action": report["source_action_or_dialogue"], "source_dialogue": "",
            "source_prompt": "Exact fictional source prompt.",
            "v2_feedback": report["source_user_feedback"],
            "source_and_neighbors_reviewed": True, "all_candidates_reviewed": True,
            "reviewer": "preliminary-reviewer", "evidence_timestamp": "2026-10-25T23:10:00Z",
        }
        atomic_json(packet, packet_payload)
        report["source_action"] = report.pop("source_action_or_dialogue")
        report["source_dialogue"] = ""
        report["v2_feedback"] = report.pop("source_user_feedback")
        report["review_evidence"] = {
            "path": str(packet), "sha256": sha256_file(packet),
            "reviewer": packet_payload["reviewer"],
            "evidence_timestamp": packet_payload["evidence_timestamp"],
            "all_registered_candidates_reviewed": True,
        }
        report["final_inspected_neighbors"] = [
            {"beat": item["beat_id"], "path": item["selected_path"], "sha256": item["selected_sha256"]}
            for item in report.pop("neighbors_inspected")
        ]
        report["candidate_comparisons"] = [
            {"path": path, "finding": "Direct original-resolution comparison."}
            for path in report["compared_candidate_paths"]
        ]
        for field in ("scope", "source_location", "source_sequence", "provenance_note", "comparison_notes"):
            report.pop(field)
        atomic_json(report_path, report)
        status = self.collection.select("beat_001", report_path, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)

        report_path = self.report("beat_003")
        report = json.loads(report_path.read_text())
        report["source_action"] = report.pop("source_action_or_dialogue")
        report["source_dialogue"] = ""
        report["v2_feedback"] = report.pop("source_user_feedback")
        report["review_evidence"] = {
            "path": str(packet), "sha256": "0" * 64, "reviewer": "preliminary-reviewer",
            "evidence_timestamp": "2026-10-25T23:10:00Z",
            "all_registered_candidates_reviewed": True,
        }
        report["final_inspected_neighbors"] = [
            {"beat": item["beat_id"], "path": item["selected_path"], "sha256": item["selected_sha256"]}
            for item in report.pop("neighbors_inspected")
        ]
        report["candidate_comparisons"] = [
            {"path": path, "finding": "Direct original-resolution comparison."}
            for path in report["compared_candidate_paths"]
        ]
        for field in ("scope", "source_location", "source_sequence", "provenance_note", "comparison_notes"):
            report.pop(field)
        atomic_json(report_path, report)
        with self.assertRaisesRegex(ValueError, "review evidence changed"):
            self.collection.select("beat_003", report_path, run_id="editorial-run")

    def test_final_review_can_bind_an_older_named_candidate_packet(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        report_path = self.report("beat_003")
        report = json.loads(report_path.read_text())
        strict = json.loads(self.manifest.read_text())
        candidates = next(row for row in strict["beats"] if row["beat_id"] == "beat_003")["candidates"]
        packet = Path(self.temporary.name) / "beat_003.legacy-recommendation.json"
        packet_payload = {
            "source_reviewed": {
                "action": report["source_action_or_dialogue"], "dialogue": "",
                "prompt": "Exact fictional source prompt.",
            },
            "v2_feedback_reviewed": report["source_user_feedback"],
            "source_and_neighbors_reviewed": True,
            "compared_candidates": [
                {"path": item["path"], "sha256": item["sha256"], "visual_comparison": "Compared."}
                for item in candidates
            ],
            "proposed_path": report["selected_path"],
            "proposed_sha256": report["selected_sha256"],
            "reviewer": "legacy-preliminary-reviewer",
            "evidence_timestamp": "2026-10-25T23:20:00Z",
        }
        atomic_json(packet, packet_payload)
        report["source_action"] = report.pop("source_action_or_dialogue")
        report["source_dialogue"] = ""
        report.pop("source_user_feedback")
        report["review_evidence"] = {
            "path": str(packet), "sha256": sha256_file(packet),
            "reviewer": packet_payload["reviewer"],
            "evidence_timestamp": packet_payload["evidence_timestamp"],
            "all_registered_candidates_reviewed": True,
            "proposed_winner_recovered_from_named_candidate_comparison": True,
        }
        report["final_inspected_neighbors"] = [
            {"beat": item["beat_id"], "path": item["selected_path"], "sha256": item["selected_sha256"]}
            for item in report.pop("neighbors_inspected")
        ]
        report["candidate_comparisons"] = [
            {"path": path, "finding": "Direct original-resolution comparison."}
            for path in report["compared_candidate_paths"]
        ]
        for field in ("scope", "source_location", "source_sequence", "provenance_note", "comparison_notes"):
            report.pop(field)
        atomic_json(report_path, report)
        status = self.collection.select("beat_003", report_path, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)

    def test_final_review_can_recheck_preliminary_packet_with_digest_keyed_findings(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        report_path = self.report()
        report = json.loads(report_path.read_text())
        strict = json.loads(self.manifest.read_text())
        candidates = strict["beats"][0]["candidates"]
        packet = Path(self.temporary.name) / "beat_001.preliminary.json"
        packet_payload = {
            "source_reviewed": {
                "action": report["source_action_or_dialogue"], "dialogue": "",
                "prompt": "Exact fictional source prompt.",
            },
            "v2_feedback_reviewed": report["source_user_feedback"],
            "source_and_neighbors_reviewed": True,
            "compared_candidates": [
                {"path": item["path"], "sha256": item["sha256"], "visual_comparison": "Compared."}
                for item in candidates
            ],
            "proposed_path": report["selected_path"],
            "proposed_sha256": report["selected_sha256"],
            "reviewer": "preliminary-reviewer",
            "evidence_timestamp": "2026-10-25T23:30:00Z",
        }
        atomic_json(packet, packet_payload)
        report["source"] = {
            "action": report.pop("source_action_or_dialogue"), "dialogue": "",
        }
        report.pop("source_user_feedback")
        report["preliminary_evidence"] = {
            "path": str(packet), "sha256": sha256_file(packet),
            "reviewer": packet_payload["reviewer"],
            "evidence_timestamp": packet_payload["evidence_timestamp"],
        }
        report["candidate_comparisons"] = {
            item["sha256"][:16]: "Direct original-resolution finding."
            for item in candidates
        }
        report["provenance_limitations"] = [report.pop("provenance_note")]
        for field in ("scope", "source_location", "source_sequence", "comparison_notes"):
            report.pop(field)
        atomic_json(report_path, report)
        status = self.collection.select("beat_001", report_path, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)

    def test_compact_final_review_can_delegate_exact_evidence_to_preliminary_packet(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        report_path = self.report()
        report = json.loads(report_path.read_text())
        strict = json.loads(self.manifest.read_text())
        candidates = strict["beats"][0]["candidates"]
        packet = Path(self.temporary.name) / "beat_001.compact-preliminary.json"
        packet_payload = {
            "source_reviewed": {
                "action": report["source_action_or_dialogue"], "dialogue": "",
                "prompt": "Exact fictional source prompt.",
            },
            "v2_feedback_reviewed": report["source_user_feedback"],
            "source_and_neighbors_reviewed": True,
            "compared_candidates": [
                {"path": item["path"], "sha256": item["sha256"], "visual_comparison": "Compared."}
                for item in candidates
            ],
            "proposed_path": report["selected_path"],
            "proposed_sha256": report["selected_sha256"],
            "reviewer": "preliminary-reviewer",
            "evidence_timestamp": "2026-10-25T23:45:00Z",
            "provenance_limitations": ["Candidate provenance remains historical strict evidence."],
        }
        atomic_json(packet, packet_payload)
        report["source_action"] = "Concise central summary after direct source reinspection."
        report.pop("source_action_or_dialogue")
        report.pop("source_user_feedback")
        report["preliminary_evidence"] = {
            "path": str(packet), "sha256": sha256_file(packet),
            "reviewer": packet_payload["reviewer"],
            "evidence_timestamp": packet_payload["evidence_timestamp"],
        }
        for field in (
            "scope", "source_location", "source_sequence", "provenance_note",
            "comparison_notes", "candidate_comparisons", "provenance_limitations",
        ):
            report.pop(field, None)
        atomic_json(report_path, report)
        status = self.collection.select("beat_001", report_path, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)

    def test_central_recheck_can_bind_a_complete_preliminary_review(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        packet = self.preliminary_recommendation()
        packet_payload = json.loads(packet.read_text())
        report_path = self.report()
        report = json.loads(report_path.read_text())
        report["source"] = {
            "action": report.pop("source_action_or_dialogue"),
            "dialogue": "", "summary": "Exact source was centrally rechecked.",
        }
        report["v2_feedback_reviewed"] = report.pop("source_user_feedback")
        report["candidate_comparisons"] = [
            {"path": item["path"], "sha256": item["sha256"], "observation": "Compared centrally."}
            for item in packet_payload["candidate_comparisons"]
        ]
        report["inspected_neighbors"] = report.pop("neighbors_inspected")
        report["preliminary_review"] = {
            "path": str(packet), "sha256": sha256_file(packet),
            "reviewer": packet_payload["reviewer"],
            "evidence_timestamp": packet_payload["evidence_timestamp"],
        }
        report["central_recheck"] = "Baseline, proposed winner, source, feedback, and live neighbors rechecked."
        report["reviewed_at"] = "2026-10-26T00:05:00Z"
        report["provenance_limitations"] = [report.pop("provenance_note")]
        for field in ("scope", "source_location", "source_sequence", "comparison_notes"):
            report.pop(field)
        atomic_json(report_path, report)
        status = self.collection.select("beat_001", report_path, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)

    def test_central_recheck_accepts_manifest_linked_packet_and_nested_feedback(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        packet = self.preliminary_recommendation()
        packet_payload = json.loads(packet.read_text())
        packet_payload["candidates"] = packet_payload.pop("candidate_comparisons")
        packet_payload.pop("compared_candidate_paths")
        winner = packet_payload.pop("proposed_winner")
        packet_payload["proposed_winner_path"] = winner["path"]
        packet_payload["proposed_winner_sha256"] = winner["sha256"]
        source_packet = packet_payload["source_evidence"]
        source_packet["manifest"] = source_packet.pop("manifest_path")
        source_packet.pop("prompt_reviewed_verbatim")
        source_packet.pop("prompt_facts")
        for item in packet_payload["candidates"]:
            item["comparison"] = item.pop("observation")
        atomic_json(packet, packet_payload)
        report_path = self.report()
        report = json.loads(report_path.read_text())
        feedback = report.pop("source_user_feedback")
        report["source"] = {
            "action": report.pop("source_action_or_dialogue"), "dialogue": "",
            "v2_feedback": feedback,
        }
        report["candidate_comparisons"] = [
            {"path": item["path"], "sha256": item["sha256"], "observation": "Compared centrally."}
            for item in packet_payload["candidates"]
        ]
        report["inspected_neighbors"] = report.pop("neighbors_inspected")
        report["preliminary_review"] = {
            "path": str(packet), "sha256": sha256_file(packet),
            "reviewer": packet_payload["reviewer"],
            "evidence_timestamp": packet_payload["evidence_timestamp"],
        }
        report["central_recheck"] = "Baseline, winner, source, feedback, and live neighbors rechecked."
        report["reviewed_at"] = "2026-10-26T00:10:00Z"
        report["provenance_limitations"] = [report.pop("provenance_note")]
        for field in ("scope", "source_location", "source_sequence", "comparison_notes"):
            report.pop(field)
        atomic_json(report_path, report)
        status = self.collection.select("beat_001", report_path, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)

    def test_minimal_final_report_can_embed_central_review_evidence(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        packet = self.preliminary_recommendation()
        packet_payload = json.loads(packet.read_text())
        packet_payload["candidates"] = packet_payload.pop("candidate_comparisons")
        winner = packet_payload.pop("proposed_winner")
        packet_payload["proposed_winner_path"] = winner["path"]
        packet_payload["proposed_winner_sha256"] = winner["sha256"]
        source = packet_payload["source_evidence"]
        source["manifest"] = source.pop("manifest_path")
        atomic_json(packet, packet_payload)
        report_path = self.report()
        report = json.loads(report_path.read_text())
        report["review_evidence"] = {
            "preliminary_evidence_path": str(packet),
            "preliminary_evidence_sha256": sha256_file(packet),
            "preliminary_reviewer": packet_payload["reviewer"],
            "preliminary_evidence_timestamp": packet_payload["evidence_timestamp"],
            "source_action": source["action"],
            "neighbors": [
                {
                    "beat": int(item["beat_id"].rsplit("_", 1)[-1]),
                    "path": item["selected_path"], "sha256": item["selected_sha256"],
                }
                for item in report["neighbors_inspected"]
            ],
            "candidate_comparisons": [
                {"path": item["path"], "sha256": item["sha256"], "observation": "Compared centrally."}
                for item in packet_payload["candidates"]
            ],
        }
        for field in (
            "neighbors_inspected", "comparison_notes", "source_action_or_dialogue",
            "source_user_feedback", "scope", "source_location", "source_sequence",
            "provenance_note",
        ):
            report.pop(field)
        atomic_json(report_path, report)
        status = self.collection.select("beat_001", report_path, run_id="editorial-run")
        self.assertEqual(status["chosen_candidates"], 1)

    def test_wrong_owner_and_duplicate_raster_are_rejected(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        with self.assertRaisesRegex(ValueError, "owned by this run"):
            self.collection.select("beat_001", self.report(), run_id="wrong-owner")
        data = json.loads(self.manifest.read_text())
        first = data["beats"][0]["candidates"][0]
        data["beats"][2]["candidates"][0]["sha256"] = first["sha256"]
        atomic_json(self.manifest, data)
        with self.assertRaisesRegex(ValueError, "another beat"):
            self.collection.select("beat_001", self.report(), run_id="editorial-run")

    def repair_report(
        self, *, beat_id="beat_001", generation_run="repair-run", parent=None,
        color="yellow", verdict="pass", gates=None, **updates,
    ) -> Path:
        owner = getattr(self, "repair_owner", "editorial-run")
        if not (self.export / "manifest.json").exists():
            self.collection.initialize(run_id=owner)
        self.collection.authorize_editorial_repairs(
            run_id=owner, authorized_by="synthetic owner",
            authorization="Explicitly authorized editorial replacement only.",
        )
        reservation = self.collection.reserve_repair(
            beat_id, generation_run_id=generation_run, lane_id="worker-a", run_id=owner,
        )
        data = self.collection._manifest()
        row = next(item for item in data["beats"] if item["beat_id"] == beat_id)
        strict = json.loads(self.manifest.read_text())
        source = next(item for item in strict["beats"] if item["beat_id"] == beat_id)
        parent = parent or {
            "path": source["baseline_path"], "sha256": source["baseline_sha256"],
        }
        tool = Path(self.temporary.name) / f"{generation_run}-explicit-result.png"
        tool.write_bytes(self.png(color))
        raster = Path(reservation["raster_path"])
        raster.parent.mkdir(parents=True, exist_ok=True)
        raster.write_bytes(tool.read_bytes())
        digest = sha256_file(raster)
        index = data["beats"].index(row)
        neighbors = data["beats"][max(0, index - 1):index] + data["beats"][index + 1:index + 2]
        current = str(self.collection.export / row["output"])
        inspected = [
            {"role": "current_selection", "path": current, "sha256": row["selected_sha256"]},
            {"role": "baseline", "path": row["baseline_path"], "sha256": row["baseline_sha256"]},
        ] + [
            {"role": "adjacent_context", "path": str(self.collection.export / neighbor["output"]),
             "sha256": neighbor["selected_sha256"]}
            for neighbor in neighbors
        ]
        report = {
            "beat_id": beat_id, "run_id": generation_run, "lane_id": "worker-a",
            "generation_status": "completed", "staged_sha256": digest,
            "generation_provenance": {
                "run_id": generation_run, "beat_id": beat_id, "lane_id": "worker-a",
                "tool_status": "completed", "explicit_tool_result": True,
                "recovered_by_directory_scan": False, "tool_result_path": str(tool),
                "tool_result_sha256": digest,
            },
            "parent_path": parent["path"], "parent_sha256": parent["sha256"],
            "baseline_path": row["baseline_path"], "baseline_sha256": row["baseline_sha256"],
            "current_path": current, "current_sha256": row["selected_sha256"],
            "prompt": "Change only the synthetic surface defect; preserve correct composition.",
            "defect": "Synthetic surface defect.", "edit_request": "Targeted surface correction.",
            "visual_result": "Inspected correction preserves the correct surrounding content.",
            "supplied_references": [{"role": "edit_parent", **parent}],
            "inspected_references": inspected,
            "neighbors": [
                {"beat_id": neighbor["beat_id"], "path": str(self.collection.export / neighbor["output"]),
                 "sha256": neighbor["selected_sha256"]}
                for neighbor in neighbors
            ],
            "gates": gates or {name: "pass" for name in DEFAULT_REVIEW_GATES},
            "gate_evidence": {"grooming": "Synthetic review observation."},
            "verdict": verdict, "issues": [], "residual_issues": [], "major_regressions": [],
        }
        report.update(updates)
        path = Path(reservation["report_path"])
        atomic_json(path, report)
        return path

    def repair_comparison(self, candidate, **updates) -> Path:
        beat_id = candidate["beat_id"]
        path = self.report(beat_id, candidate=False)
        report = json.loads(path.read_text())
        strict = json.loads(self.manifest.read_text())
        source = next(item for item in strict["beats"] if item["beat_id"] == beat_id)
        row = next(item for item in self.collection._manifest()["beats"] if item["beat_id"] == beat_id)
        evidence = json.loads(Path(candidate["report"]).read_text())
        candidates = self.collection._candidates(source)
        report.update({
            "run_id": getattr(self, "repair_owner", "editorial-run"),
            "decision": "use_candidate", "selected_path": candidate["path"],
            "selected_sha256": candidate["sha256"], "historical_strict_verdict": "not_applicable",
            "compared_candidate_paths": [item["path"] for item in candidates],
            "comparison_notes": ["Compared exact alternative."] * len(candidates),
            "current_path": str(self.collection.export / row["output"]),
            "current_sha256": row["selected_sha256"],
            "improvement_over_current": "Target defect is improved without a major regression.",
            "editorial_gates": evidence["gates"], "residual_issues": evidence["residual_issues"],
        })
        report.update(updates)
        atomic_json(path, report)
        return path

    def next_repair_owner(self, owner="later-owner") -> None:
        release_pilot_reconciler_lease("project", run_id=getattr(self, "repair_owner", "editorial-run"))
        acquire_pilot_reconciler_lease("project", run_id=owner)
        self.repair_owner = owner

    def test_editorial_registration_is_explicitly_authorized_single_worker_and_run_bound(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        with self.assertRaisesRegex(ValueError, "explicit editorial"):
            self.collection.reserve_repair("beat_001", generation_run_id="one", lane_id="a", run_id="editorial-run")
        self.collection.authorize_editorial_repairs(
            run_id="editorial-run", authorized_by="synthetic owner", authorization="Editorial only.",
        )
        first = self.collection.reserve_repair("beat_001", generation_run_id="one", lane_id="a", run_id="editorial-run")
        self.assertFalse(first["idempotent"])
        self.assertTrue(self.collection.reserve_repair("beat_001", generation_run_id="one", lane_id="a", run_id="editorial-run")["idempotent"])
        with self.assertRaisesRegex(ValueError, "one active"):
            self.collection.reserve_repair("beat_003", generation_run_id="two", lane_id="b", run_id="editorial-run")
        with self.assertRaisesRegex(ValueError, "one candidate job"):
            self.collection.reserve_repair("beat_003", generation_run_id="one", lane_id="a", run_id="editorial-run")
        with self.assertRaisesRegex(ValueError, "non-empty detail"):
            self.collection.fail_repair("beat_001", generation_run_id="one", detail=" ", run_id="editorial-run")
        result = self.collection.fail_repair("beat_001", generation_run_id="one", status="uncertain", detail="Transport ended without an attributable result.", run_id="editorial-run")
        self.assertTrue(result["pending"])
        self.assertEqual(self.collection.status()["baseline_fallbacks"], 3)
        with self.assertRaisesRegex(ValueError, "cannot retry"):
            self.collection.reserve_repair("beat_001", generation_run_id="one", lane_id="a", run_id="editorial-run")
        with self.assertRaisesRegex(ValueError, "one new candidate job per scheduled"):
            self.collection.reserve_repair("beat_001", generation_run_id="sequential", lane_id="a", run_id="editorial-run")

    def test_editorial_preflight_registration_selection_and_verification_preserve_strict_state(self) -> None:
        strict_before = self.manifest.read_bytes()
        worker = self.repair_report(beat_id="beat_002")
        before = {str(path): path.read_bytes() for path in self.collection.export.rglob("*") if path.is_file()}
        result = self.collection.register_repair("beat_002", worker, run_id="editorial-run", validate_only=True)
        self.assertFalse(result["mutated"])
        self.assertFalse(result["visual_approval"])
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.collection.export.rglob("*") if path.is_file()})
        candidate = self.collection.register_repair("beat_002", worker, run_id="editorial-run")["candidate"]
        self.assertEqual(candidate["verdict"], "editorial")
        self.assertEqual(candidate["review_verdict"], "pass")
        status = self.collection.select("beat_002", self.repair_comparison(candidate), run_id="editorial-run")
        self.assertEqual(status["selected_editorial_repairs"], 1)
        selected = self.collection._manifest()["beats"][1]
        self.assertIsNone(selected["strict_verdict"])
        self.assertTrue(selected["editorial_repair"])
        self.assertEqual(self.manifest.read_bytes(), strict_before)
        self.assertEqual(self.collection.verify()["verified_outputs"], 3)
        self.assertTrue(self.collection.register_repair("beat_002", worker, run_id="editorial-run")["idempotent"])

    def test_later_parent_only_repair_keeps_rejected_temporal_evidence_and_both_neighbors(self) -> None:
        strict_before = self.manifest.read_bytes()
        gates = {name: "pass" for name in DEFAULT_REVIEW_GATES}
        gates["performance_and_face_visibility"] = "fail"
        issue = "An adjacent future reaction replaced the current calm foreground."
        worker = self.repair_report(
            beat_id="beat_002", verdict="fail", gates=gates,
            issues=[issue], residual_issues=[issue], major_regressions=[issue],
        )
        report = json.loads(worker.read_text())
        future = report["neighbors"][1]
        report["supplied_references"].append({"role": "next_continuity", **{
            key: future[key] for key in ("path", "sha256")
        }})
        atomic_json(worker, report)
        rejected = self.collection.register_repair("beat_002", worker, run_id="editorial-run")["candidate"]
        immutable = {path: Path(path).read_bytes() for path in (rejected["path"], rejected["report"])}
        with self.assertRaisesRegex(ValueError, "major regression"):
            self.collection.select("beat_002", self.repair_comparison(rejected), run_id="editorial-run")
        self.assertEqual(self.collection._manifest()["beats"][1]["selection"], "baseline_fallback")
        with self.assertRaisesRegex(ValueError, "one new candidate job per scheduled"):
            self.collection.reserve_repair("beat_002", generation_run_id="too-soon", lane_id="worker-a", run_id="editorial-run")

        self.next_repair_owner()
        later = self.repair_report(
            beat_id="beat_002", generation_run="later-isolated-run", color="cyan",
            prompt="Clean the background only; preserve the current calm foreground and exact performance.",
            reference_selection_reason="Owner-directed omission of the input identified in the prior rejection.",
            prior_rejected_evidence={"path": rejected["report"], "sha256": rejected["report_sha256"]},
        )
        isolated = json.loads(later.read_text())
        self.assertEqual([item["role"] for item in isolated["supplied_references"]], ["edit_parent"])
        self.assertNotIn(future["path"], [item["path"] for item in isolated["supplied_references"]])
        self.assertEqual([item["beat_id"] for item in isolated["neighbors"]], ["beat_001", "beat_003"])
        self.assertIn(future["path"], [item["path"] for item in isolated["inspected_references"]])
        incomplete = dict(isolated, inspected_references=[
            item for item in isolated["inspected_references"] if item["path"] != future["path"]
        ])
        atomic_json(later, incomplete)
        registry_before = (self.export / "editorial_repairs" / "registry.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "both neighbors"):
            self.collection.register_repair("beat_002", later, run_id="later-owner", validate_only=True)
        self.assertEqual((self.export / "editorial_repairs" / "registry.json").read_bytes(), registry_before)
        atomic_json(later, isolated)
        replacement = self.collection.register_repair("beat_002", later, run_id="later-owner")["candidate"]
        comparison = self.repair_comparison(replacement)
        self.assertIn(rejected["path"], json.loads(comparison.read_text())["compared_candidate_paths"])
        self.collection.select("beat_002", comparison, run_id="later-owner")
        self.assertEqual(self.collection.status()["selected_editorial_repairs"], 1)
        self.assertTrue(self.collection.verify()["complete"])
        self.assertEqual(immutable, {path: Path(path).read_bytes() for path in immutable})
        self.assertEqual(self.manifest.read_bytes(), strict_before)
        self.assertIsNone(self.collection._manifest()["beats"][1]["strict_verdict"])

    def test_failed_editorial_preflight_is_read_only_and_same_raster_can_be_corrected(self) -> None:
        worker = self.repair_report()
        valid = json.loads(worker.read_text())
        invalid_reports = [
            {**valid, "prompt": "", "exact_prompt": valid["prompt"]},
            {**valid, "gates": {**valid["gates"], "additional": "pass"}},
            {**valid, "gates": {**valid["gates"], "identity": {"status": "pass"}}},
            {**valid, "gate_evidence": {"identity": {"note": "not a string"}}},
            {**valid, "verdict": "hold", "issues": []},
            {**valid, "supplied_references": []},
            {**valid, "neighbors": []},
            {**valid, "current_sha256": "a" * 64},
        ]
        registry = (self.collection.export / "editorial_repairs" / "registry.json").read_bytes()
        raster = Path(self.collection._editorial_registry()["reservations"][0]["raster_path"])
        raster_bytes = raster.read_bytes()
        for report in invalid_reports:
            with self.subTest(report=next(key for key in report if report[key] != valid.get(key))):
                atomic_json(worker, report)
                with self.assertRaises(ValueError):
                    self.collection.register_repair("beat_001", worker, run_id="editorial-run", validate_only=True)
                self.assertEqual((self.collection.export / "editorial_repairs" / "registry.json").read_bytes(), registry)
                self.assertEqual(raster.read_bytes(), raster_bytes)
        atomic_json(worker, valid)
        self.assertTrue(self.collection.register_repair("beat_001", worker, run_id="editorial-run", validate_only=True)["valid"])

    def test_exact_generation_provenance_reference_roles_and_immutable_report_are_enforced(self) -> None:
        worker = self.repair_report()
        valid = json.loads(worker.read_text())
        for field, value in (("lane_id", "other"), ("tool_status", "uncertain"), ("recovered_by_directory_scan", True), ("tool_result_sha256", "a" * 64)):
            invalid = {**valid, "generation_provenance": {**valid["generation_provenance"], field: value}}
            atomic_json(worker, invalid)
            with self.assertRaisesRegex(ValueError, "provenance"):
                self.collection.register_repair("beat_001", worker, run_id="editorial-run")
        invalid = {**valid, "supplied_references": [{**valid["supplied_references"][0], "role": ""}]}
        atomic_json(worker, invalid)
        with self.assertRaisesRegex(ValueError, "role"):
            self.collection.register_repair("beat_001", worker, run_id="editorial-run")
        atomic_json(worker, valid)
        candidate = self.collection.register_repair("beat_001", worker, run_id="editorial-run")["candidate"]
        comparison = self.repair_comparison(candidate)
        evidence = Path(candidate["report"])
        evidence.write_bytes(evidence.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "report changed"):
            self.collection.select("beat_001", comparison, run_id="editorial-run")

    def test_editorial_current_export_parent_alias_resolves_to_known_registered_source(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        self.collection.select("beat_001", self.report(), run_id="editorial-run")
        row = self.collection._manifest()["beats"][0]
        parent = {"path": str(self.collection.export / row["output"]), "sha256": row["selected_sha256"]}
        worker = self.repair_report(parent=parent)
        self.assertTrue(self.collection.register_repair("beat_001", worker, run_id="editorial-run", validate_only=True)["valid"])
        data = json.loads(self.manifest.read_text())
        data["beats"][0].setdefault("attempts_by_run", {})["generation-run"] = {"generation_status": "uncertain"}
        atomic_json(self.manifest, data)
        with self.assertRaisesRegex(ValueError, "uncertain"):
            self.collection.register_repair("beat_001", worker, run_id="editorial-run")

    def test_editorial_selection_requires_current_gain_immutable_gates_and_honest_residuals(self) -> None:
        gates = {name: "pass" for name in DEFAULT_REVIEW_GATES}
        gates["grooming"] = "fail"
        worker = self.repair_report(verdict="fail", gates=gates, issues=["Small synthetic surface variance."], residual_issues=["Small synthetic surface variance."])
        candidate = self.collection.register_repair("beat_001", worker, run_id="editorial-run")["candidate"]
        for update in (
            {"improvement_over_current": ""}, {"current_sha256": "a" * 64},
            {"editorial_gates": {**gates, "grooming": "pass"}}, {"residual_issues": []},
            {"major_regressions": ["A major new defect."]},
        ):
            with self.assertRaises(ValueError):
                self.collection.select("beat_001", self.repair_comparison(candidate, **update), run_id="editorial-run")
        status = self.collection.select("beat_001", self.repair_comparison(candidate), run_id="editorial-run")
        self.assertEqual(status["selected_editorial_repairs"], 1)
        self.assertIsNone(self.collection._manifest()["beats"][0]["strict_verdict"])

    def test_hold_editorial_evidence_cannot_be_selected(self) -> None:
        gates = {name: "pass" for name in DEFAULT_REVIEW_GATES}
        gates["identity"] = "uncertain"
        worker = self.repair_report(verdict="hold", gates=gates, issues=["Synthetic appearance uncertain."])
        candidate = self.collection.register_repair("beat_001", worker, run_id="editorial-run")["candidate"]
        with self.assertRaisesRegex(ValueError, "uncertain or hold"):
            self.collection.select("beat_001", self.repair_comparison(candidate), run_id="editorial-run")

    def test_editorial_cross_beat_registered_and_staged_duplicates_block_both_results(self) -> None:
        first_worker = self.repair_report()
        first = self.collection.register_repair("beat_001", first_worker, run_id="editorial-run")["candidate"]
        self.next_repair_owner()
        second_worker = self.repair_report(beat_id="beat_003", generation_run="second", color="yellow")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.collection.register_repair("beat_003", second_worker, run_id="later-owner")
        with self.assertRaisesRegex(ValueError, "ambiguous cross-beat"):
            self.collection.select("beat_001", self.repair_comparison(first), run_id="later-owner")

    def test_editorial_registered_generation_report_cannot_be_rewritten(self) -> None:
        worker = self.repair_report()
        self.collection.register_repair("beat_001", worker, run_id="editorial-run")
        report = json.loads(worker.read_text())
        report["visual_result"] += " Changed evidence."
        atomic_json(worker, report)
        with self.assertRaisesRegex(ValueError, "cannot be changed"):
            self.collection.register_repair("beat_001", worker, run_id="editorial-run")

    def test_registered_job_does_not_allow_second_generation_under_same_scheduled_owner(self) -> None:
        worker = self.repair_report()
        self.collection.register_repair("beat_001", worker, run_id="editorial-run")
        with self.assertRaisesRegex(ValueError, "one new candidate job per scheduled"):
            self.collection.reserve_repair(
                "beat_003", generation_run_id="second-provider-run", lane_id="worker-a", run_id="editorial-run",
            )
        self.next_repair_owner()
        result = self.collection.reserve_repair(
            "beat_003", generation_run_id="second-provider-run", lane_id="worker-a", run_id="later-owner",
        )
        self.assertEqual(result["reserved_by"], "later-owner")
        self.assertEqual(self.collection._editorial_authorization()["max_candidate_jobs_per_reconciler_run"], 1)

    def test_verification_rejects_pending_transactions_changed_source_and_report(self) -> None:
        self.collection.initialize(run_id="editorial-run")
        self.assertTrue(self.collection.verify()["valid"])
        pending = self.collection.export / ".selection_pending.json"
        atomic_json(pending, {"beat_id": "beat_001"})
        with self.assertRaisesRegex(ValueError, "pending selection"):
            self.collection.verify()
        pending.unlink()
        baseline = Path(self.collection._manifest()["beats"][0]["baseline_path"])
        baseline.write_bytes(self.png("white"))
        with self.assertRaisesRegex(ValueError, "baseline source changed"):
            self.collection.verify()

    def test_later_uncertainty_invalidates_nominal_editorial_completion_without_losing_evidence(self) -> None:
        worker = self.repair_report()
        candidate = self.collection.register_repair("beat_001", worker, run_id="editorial-run")["candidate"]
        original = Path(candidate["report"]).read_bytes()
        self.collection.fail_repair(
            "beat_001", generation_run_id="repair-run", run_id="editorial-run", status="uncertain",
            detail="A late provenance conflict makes the nominal completion uncertain.",
        )
        self.assertEqual(Path(candidate["report"]).read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "uncertain editorial"):
            self.collection.select("beat_001", self.repair_comparison(candidate), run_id="editorial-run")
        self.assertTrue(self.collection.verify()["complete"])

    def test_unselected_uncertain_history_does_not_block_later_certain_replacement_verification(self) -> None:
        worker = self.repair_report()
        old = self.collection.register_repair("beat_001", worker, run_id="editorial-run")["candidate"]
        immutable = {path: Path(path).read_bytes() for path in (old["path"], old["report"])}
        self.collection.fail_repair(
            "beat_001", generation_run_id="repair-run", run_id="editorial-run", status="uncertain",
            detail="A later exact-result provenance conflict invalidates promotion, not historical evidence.",
        )
        self.next_repair_owner()
        replacement_worker = self.repair_report(generation_run="later-certain-run", color="cyan")
        replacement = self.collection.register_repair("beat_001", replacement_worker, run_id="later-owner")["candidate"]
        self.collection.select("beat_001", self.repair_comparison(replacement), run_id="later-owner")
        self.assertTrue(self.collection.verify()["complete"])
        self.assertEqual(self.collection.verify()["verified_editorial_reports"], 2)
        self.assertEqual(immutable, {path: Path(path).read_bytes() for path in immutable})
        with self.assertRaisesRegex(ValueError, "uncertain editorial"):
            self.collection.select(
                "beat_001", self.repair_comparison(old), run_id="later-owner", revision=True,
            )
        rows = self.collection._editorial_registry()["reservations"]
        self.assertEqual(next(row for row in rows if row["run_id"] == "repair-run")["state"], "uncertain")

    def test_real_editorial_registration_completes_frozen_campaign_only_after_join_and_verification(self) -> None:
        from storyboard.replacement_campaign import FrozenReplacementCampaign

        self.collection.initialize(run_id="editorial-run")
        campaign = FrozenReplacementCampaign(self.collection, "synthetic-replacement")
        initial = campaign.initialize(
            ["beat_001"], run_id="editorial-run", authorized_by="synthetic owner",
            authorization="Replace the exact frozen baseline with a reviewed editorial improvement.",
        )
        self.assertEqual(initial["remaining_target_baselines"], 1)
        worker = self.repair_report()
        candidate = self.collection.register_repair("beat_001", worker, run_id="editorial-run")["candidate"]
        self.assertEqual(self.collection.status()["new_images_generated"], 1)
        self.assertEqual(self.collection.status()["imagegen_calls_made_by_collection"], 0)
        self.collection.select("beat_001", self.repair_comparison(candidate), run_id="editorial-run")
        rows = self.collection._manifest()["beats"]
        report_path = Path(self.temporary.name) / "campaign-comparison.json"
        atomic_json(report_path, {
            "beat_id": "beat_001", "reviewer": "synthetic reviewer", "reviewed_at": utc_now(),
            "reason": "The selected certain repair improves the exact frozen baseline.",
            "remaining_issues": [], "outcome": "selected_replacement",
            "current_sha256": rows[0]["selected_sha256"],
            "neighbors": {"beat_002": rows[1]["selected_sha256"]},
            "selection_review_sha256": rows[0]["review_sha256"],
        })
        reviewed = campaign.record_review(report_path, run_id="editorial-run")
        self.assertEqual(reviewed["selected_replacements"], 1)
        self.assertFalse(reviewed["complete"])
        atomic_json(report_path, {
            "beat_ids": ["beat_001", "beat_002"], "reviewer": "synthetic join reviewer",
            "reviewed_at": utc_now(), "reason": "Both current adjacent hashes have coherent geography.",
            "remaining_issues": [], "verdict": "pass",
            "selected_hashes": {row["beat_id"]: row["selected_sha256"] for row in rows[:2]},
        })
        campaign.record_join(report_path, run_id="editorial-run")
        final = campaign.checkpoint(run_id="editorial-run", verify=True)
        self.assertTrue(final["complete"])
        self.assertEqual(final["remaining_target_baselines"], 0)
        self.assertEqual(final["pending_replacements"], 0)


if __name__ == "__main__":
    unittest.main()
