from __future__ import annotations

import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from storyboard.best_available import BestAvailableCollection
from storyboard.generation_policy import atomic_json, sha256_file, utc_now
from storyboard.replacement_campaign import FrozenReplacementCampaign
from storyboard.review_checkpoint import acquire_pilot_reconciler_lease, initialize_pilot_review


class FrozenReplacementCampaignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.assets = self.base / "assets"
        self.assets_patch = patch("storyboard.review_checkpoint.assets_dir", return_value=self.assets)
        self.assets_patch.start()
        shots = []
        for number, color in enumerate(("red", "green", "blue"), 1):
            beat_id = f"beat_{number:03d}"
            source = self.assets / "shots" / beat_id / "selected.png"
            source.parent.mkdir(parents=True)
            source.write_bytes(self.png(color))
            shots.append({"id": beat_id, "beat_order": number, "sequence_id": "synthetic-sequence"})
        initialize_pilot_review("project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0)
        acquire_pilot_reconciler_lease("project", run_id="owner")
        self.collection = BestAvailableCollection("project", self.base / "export", free_space_reserve=0)
        self.collection.initialize(run_id="owner")
        self.campaign = FrozenReplacementCampaign(self.collection, "replacement-test")
        self.registered = {}
        # Simulate already registered selections; the registry's own integration
        # and generation/provenance gates are tested in test_best_available.
        self.registry_patch = patch.object(
            self.collection, "_editorial_candidates", create=True,
            side_effect=lambda beat_id: self.registered.get(beat_id, []),
        )
        self.registry_patch.start()
        self.observation_patch = patch.object(
            self.collection, "_editorial_registry", create=True,
            side_effect=lambda: {"reservations": [
                {"beat_id": beat_id, "run_id": item["run_id"], "state": item.get("generation_state", "registered"),
                 "candidate_sha256": item["sha256"]}
                for beat_id, candidates in self.registered.items() for item in candidates
            ], "repairs": [item for candidates in self.registered.values() for item in candidates]},
        )
        self.observation_patch.start()

    def tearDown(self) -> None:
        self.observation_patch.stop()
        self.registry_patch.stop()
        self.assets_patch.stop()
        self.temporary.cleanup()

    @staticmethod
    def png(color: str) -> bytes:
        stream = io.BytesIO()
        Image.new("RGB", (640, 360), color).save(stream, format="PNG")
        return stream.getvalue()

    def initialize(self, beats=None, **updates):
        return self.campaign.initialize(
            beats or ["beat_001"], run_id=updates.get("run_id", "owner"),
            authorized_by="operator", authorization="Replace each frozen baseline with a reviewed improvement.",
        )

    def manifest(self):
        return json.loads((self.collection.export / "manifest.json").read_text())

    def write_report(self, name="review", **updates):
        data = self.manifest()
        row = data["beats"][0]
        report = {
            "beat_id": "beat_001", "reviewer": "synthetic-reviewer", "reviewed_at": utc_now(),
            "reason": "A complete synthetic comparison records the actual outcome.",
            "outcome": "retain_baseline", "current_sha256": row["selected_sha256"],
            "neighbors": {"beat_002": data["beats"][1]["selected_sha256"]},
            "remaining_issues": [],
        }
        report.update(updates)
        path = self.base / f"{name}.json"
        atomic_json(path, report)
        return path

    def select_registered(self, beat_id="beat_001", color="purple"):
        data = self.manifest()
        row = next(item for item in data["beats"] if item["beat_id"] == beat_id)
        source = self.base / f"{beat_id}-{color}.png"
        source.write_bytes(self.png(color))
        report = source.with_suffix(".worker.json")
        atomic_json(report, {"kind": "editorial_repair", "beat_id": beat_id})
        review = source.with_suffix(".comparison.json")
        atomic_json(review, {"decision": "use_candidate", "beat_id": beat_id})
        candidate = {
            "beat_id": beat_id, "run_id": f"generation-{beat_id}",
            "path": str(source), "sha256": sha256_file(source), "registered_at": utc_now(),
            "report": str(report), "report_sha256": sha256_file(report),
        }
        self.registered[beat_id] = [candidate]
        (self.collection.export / row["output"]).write_bytes(source.read_bytes())
        row.update({
            "selected_path": str(source), "selected_sha256": candidate["sha256"],
            "selection": "candidate", "editorial_repair": True, "strict_verdict": None,
            "review_report": str(review), "review_sha256": sha256_file(review), "reviewed": True,
        })
        atomic_json(self.collection.export / "manifest.json", data)
        return row, candidate

    def record_replacement(self):
        row, candidate = self.select_registered()
        report = self.write_report(
            outcome="selected_replacement", selection_review_sha256=row["review_sha256"],
        )
        return self.campaign.record_review(report, run_id="owner")

    def join_report(self, **updates):
        data = self.manifest()
        report = {
            "beat_ids": ["beat_001", "beat_002"], "reviewer": "join-reviewer",
            "reviewed_at": utc_now(), "reason": "The adjacent action and geography remain coherent.",
            "verdict": "pass", "remaining_issues": [],
            "selected_hashes": {row["beat_id"]: row["selected_sha256"] for row in data["beats"][:2]},
        }
        report.update(updates)
        path = self.base / "join.json"
        atomic_json(path, report)
        return path

    def test_freezes_scope_and_prior_retention_does_not_complete_replacement(self):
        self.initialize(["beat_001", "beat_002"])
        path = self.campaign.root / "cohort.json"
        frozen = path.read_bytes()
        result = self.campaign.record_review(self.write_report(), run_id="owner")
        self.assertEqual(result["retained_pending"], 1)
        self.assertEqual(result["pending_replacements"], 2)
        self.assertEqual(result["remaining_target_baselines"], 2)
        self.assertFalse(result["complete"])
        self.assertEqual(path.read_bytes(), frozen)
        with self.assertRaisesRegex(ValueError, "immutable"):
            self.initialize(["beat_001"])

    def test_status_is_read_only_and_ignores_cached_counters(self):
        self.initialize()
        progress = self.campaign.root / "progress.json"
        atomic_json(progress, {"selected_replacements": 999, "complete": True})
        before = {str(path): path.read_bytes() for path in self.campaign.root.rglob("*") if path.is_file()}
        result = self.campaign.status()
        self.assertEqual(result["selected_replacements"], 0)
        self.assertEqual(result["next_pending_beat"], "beat_001")
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.campaign.root.rglob("*") if path.is_file()})

    def test_explicit_authorization_lease_and_order_required(self):
        with self.assertRaisesRegex(ValueError, "authorization"):
            self.campaign.initialize(["beat_001"], run_id="owner", authorized_by="operator", authorization=" ")
        with self.assertRaisesRegex(ValueError, "lease"):
            self.initialize(run_id="other-owner")
        with self.assertRaisesRegex(ValueError, "ascending"):
            self.initialize(["beat_002", "beat_001"])
        self.assertFalse(self.campaign.root.exists())

    def test_failed_and_uncertain_outcomes_need_error_detail_and_stay_pending(self):
        self.initialize()
        bad = self.write_report(outcome="failed", error=" ")
        before = (self.campaign.root / "progress.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "error detail"):
            self.campaign.record_review(bad, run_id="owner")
        self.assertFalse((self.campaign.root / "ledger.jsonl").exists())
        self.assertEqual((self.campaign.root / "progress.json").read_bytes(), before)
        report = self.write_report(outcome="uncertain", error="Transport ended without a certain tool result.")
        first = self.campaign.record_review(report, run_id="owner")
        ledger = (self.campaign.root / "ledger.jsonl").read_bytes()
        second = self.campaign.record_review(report, run_id="owner")
        self.assertEqual(first["failed_or_uncertain"], 1)
        self.assertEqual(first["pending_replacements"], 1)
        self.assertTrue(second["idempotent"])
        self.assertEqual((self.campaign.root / "ledger.jsonl").read_bytes(), ledger)

    def test_new_hash_or_relabel_without_registered_repair_is_not_success(self):
        self.initialize()
        row, _ = self.select_registered()
        self.registered.clear()
        report = self.write_report(outcome="selected_replacement", selection_review_sha256=row["review_sha256"])
        with self.assertRaisesRegex(ValueError, "not a selected replacement"):
            self.campaign.record_review(report, run_id="owner")
        self.assertEqual(self.campaign.status()["selected_replacements"], 0)

    def test_old_registered_candidate_cannot_satisfy_new_generation_objective(self):
        self.initialize()
        row, candidate = self.select_registered()
        candidate["registered_at"] = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        with self.assertRaisesRegex(ValueError, "not a selected replacement"):
            self.campaign.record_review(self.write_report(
                outcome="selected_replacement", selection_review_sha256=row["review_sha256"],
            ), run_id="owner")

    def test_replacement_needs_join_review_and_complete_output_verification(self):
        self.initialize()
        result = self.record_replacement()
        self.assertEqual(result["selected_replacements"], 1)
        self.assertEqual(result["pending_replacements"], 0)
        self.assertEqual(result["affected_joins_pending"], [["beat_001", "beat_002"]])
        self.assertFalse(result["complete"])
        self.campaign.record_join(self.join_report(), run_id="owner")
        self.assertFalse(self.campaign.status()["complete"])
        with patch.object(self.collection, "verify", create=True, return_value={"complete": True}) as verify:
            self.assertTrue(self.campaign.checkpoint(run_id="owner", verify=True)["complete"])
            verify.assert_called_once_with()
        with patch.object(self.collection, "verify", create=True, return_value={"complete": False}):
            self.assertFalse(self.campaign.status(verify=True)["complete"])

    def test_neighbor_selection_change_invalidates_join_and_audit_evidence(self):
        self.initialize()
        self.record_replacement()
        old_join = self.join_report()
        self.campaign.record_join(old_join, run_id="owner")
        self.select_registered("beat_002", "orange")
        result = self.campaign.status()
        self.assertEqual(result["selected_replacements"], 1)
        self.assertEqual(result["audited"], 0)
        self.assertEqual(result["stale_reviews"], 1)
        self.assertEqual(result["affected_joins_pending"], [["beat_001", "beat_002"]])
        with self.assertRaisesRegex(ValueError, "stale"):
            self.campaign.record_join(old_join, run_id="owner")
        self.campaign.record_join(self.join_report(), run_id="owner")
        with patch.object(self.collection, "verify", create=True, return_value={"complete": True}):
            self.assertFalse(self.campaign.status(verify=True)["complete"])

    def test_later_uncertainty_returns_previously_selected_target_to_pending(self):
        self.initialize()
        self.record_replacement()
        self.registered["beat_001"][0]["generation_state"] = "uncertain"
        result = self.campaign.status()
        self.assertEqual(result["selected_replacements"], 0)
        self.assertEqual(result["pending_replacements"], 1)
        self.assertFalse(result["complete"])

    def test_campaign_review_checks_actual_neighbor_output_not_just_manifest(self):
        self.initialize()
        report = self.write_report()
        (self.collection.export / "beat_002.png").write_bytes(self.png("yellow"))
        with self.assertRaisesRegex(ValueError, "hash changed"):
            self.campaign.record_review(report, run_id="owner")
        self.assertFalse((self.campaign.root / "ledger.jsonl").exists())

    def test_immutable_cohort_and_review_tampering_fail_closed(self):
        self.initialize()
        self.campaign.record_review(self.write_report(), run_id="owner")
        evidence = next((self.campaign.root / "evidence").glob("*.json"))
        evidence.write_text("{}")
        with self.assertRaisesRegex(ValueError, "review evidence changed"):
            self.campaign.status()
        (self.campaign.root / "cohort.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "cohort changed"):
            self.campaign.status()

    def test_full_order_and_timezone_aware_reviews_required(self):
        self.initialize()
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            self.campaign.record_review(self.write_report(reviewed_at="2026-01-01T00:00:00"), run_id="owner")
        data = self.manifest()
        data["beats"].reverse()
        atomic_json(self.collection.export / "manifest.json", data)
        with self.assertRaisesRegex(ValueError, "ascending"):
            self.campaign.status()

    def test_checkpoint_failure_recovers_from_append_only_evidence_without_new_candidate(self):
        self.initialize()
        report = self.write_report(outcome="needs_scene_repair", remaining_issues=["Neighboring coverage needs coordinated correction."])
        with patch("storyboard.replacement_campaign.atomic_json", side_effect=OSError("checkpoint interrupted")):
            with self.assertRaisesRegex(OSError, "checkpoint interrupted"):
                self.campaign.record_review(report, run_id="owner")
        self.assertEqual(self.campaign.status()["needs_scene_repair"], 1)
        ledger = (self.campaign.root / "ledger.jsonl").read_bytes()
        result = self.campaign.record_review(report, run_id="owner")
        self.assertTrue(result["idempotent"])
        self.assertEqual((self.campaign.root / "ledger.jsonl").read_bytes(), ledger)

    def test_interrupted_initialization_recovers_only_exact_frozen_bytes_and_authority(self):
        original = atomic_json

        def interrupted(path, data):
            if Path(path).name == "authorization.json":
                raise OSError("initialization interrupted")
            original(path, data)

        with patch("storyboard.replacement_campaign.atomic_json", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "initialization interrupted"):
                self.initialize()
        frozen = (self.campaign.root / "cohort.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "exact frozen"):
            self.initialize(["beat_001", "beat_002"])
        result = self.initialize()
        self.assertEqual(result["pending_replacements"], 1)
        self.assertEqual((self.campaign.root / "cohort.json").read_bytes(), frozen)

    def test_symlink_evidence_directory_and_dangling_ledger_cannot_write_outside_campaign(self):
        self.initialize()
        outside = self.base / "outside"
        outside.mkdir()
        evidence = self.campaign.root / "evidence"
        try:
            evidence.symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege unavailable")
            raise
        with self.assertRaisesRegex(ValueError, "symlinks"):
            self.campaign.record_review(self.write_report(), run_id="owner")
        self.assertEqual(list(outside.iterdir()), [])
        evidence.unlink()
        (self.campaign.root / "ledger.jsonl").symlink_to(outside / "not-created.jsonl")
        with self.assertRaisesRegex(ValueError, "symlinks"):
            self.campaign.record_review(self.write_report(), run_id="owner")
        self.assertFalse((outside / "not-created.jsonl").exists())

    def test_pending_transaction_or_strict_changes_prevent_completion(self):
        self.initialize()
        self.record_replacement()
        self.campaign.record_join(self.join_report(), run_id="owner")
        atomic_json(self.collection.export / ".selection_pending.json", {"beat_id": "beat_001"})
        with patch.object(self.collection, "verify", create=True, return_value={"complete": True}):
            self.assertFalse(self.campaign.status(verify=True)["complete"])
        (self.collection.export / ".selection_pending.json").unlink()
        strict = self.collection.pilot_root / "manifest.json"
        strict.write_text(strict.read_text() + "\n")
        with patch.object(self.collection, "verify", create=True, return_value={"complete": True}):
            result = self.campaign.status(verify=True)
            self.assertFalse(result["strict_manifest_unchanged"])
            self.assertFalse(result["complete"])


if __name__ == "__main__":
    unittest.main()
