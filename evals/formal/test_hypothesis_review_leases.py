"""Hypothesis property-based & stateful evals for review leases, permit pools, archives, and isolation.

Exercises the real Python modules directly with both storyboard.prepro_store.DRAFT_DIR and
writing.draft_store.DRAFT_DIR patched into a temporary directory. Zero network/API spend
and never touches drafts/.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import tempfile
import time
import unittest
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

from hypothesis import example, given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
from PIL import Image

from storyboard import prepro_store, review_checkpoint
from storyboard.best_available import BestAvailableCollection
from storyboard.replacement_campaign import FrozenReplacementCampaign

PROJECT_ID = "formal-review-leases"


def _make_valid_png(seed: int, size: tuple[int, int] = (320, 180)) -> bytes:
    """Create a deterministic, >1KB non-stub 16:9 PNG distinct per seed."""
    rng = random.Random(seed)
    w, h = size
    raw = bytearray(w * h * 3)
    base_r = (seed * 41 + 19) % 256
    base_g = (seed * 83 + 53) % 256
    base_b = (seed * 127 + 89) % 256
    for i in range(0, len(raw), 3):
        raw[i] = (base_r + rng.getrandbits(4)) % 256
        raw[i + 1] = (base_g + rng.getrandbits(4)) % 256
        raw[i + 2] = (base_b + rng.getrandbits(4)) % 256
    buf = io.BytesIO()
    Image.frombytes("RGB", size, bytes(raw)).save(buf, format="PNG")
    data = buf.getvalue()
    assert len(data) > 1000
    return data


_PNG_CACHE = [_make_valid_png(i) for i in range(1, 6)]


def _patched_draft_dir(tmp: str) -> ExitStack:
    stack = ExitStack()
    root = Path(tmp)
    stack.enter_context(patch("storyboard.prepro_store.DRAFT_DIR", root))
    stack.enter_context(patch("writing.draft_store.DRAFT_DIR", root))
    return stack


def _seed_shots(project_id: str, count: int = 3) -> list[dict[str, Any]]:
    assets = prepro_store.assets_dir(project_id)
    shots: list[dict[str, Any]] = []
    for i in range(1, count + 1):
        beat_id = f"beat_{i:03d}"
        selected = assets / "shots" / beat_id / "selected.png"
        selected.parent.mkdir(parents=True, exist_ok=True)
        selected.write_bytes(_PNG_CACHE[(i - 1) % len(_PNG_CACHE)])
        shots.append(
            {
                "id": beat_id,
                "beat_order": i,
                "sequence_id": f"seq_{i:02d}",
                "continuity_group": f"cg_{i:02d}",
            }
        )
    return shots


def _backdate_json_timestamp(path: Path, field: str, seconds: int) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    ts = datetime.now(timezone.utc) - timedelta(seconds=seconds)
    data[field] = ts.isoformat().replace("+00:00", "Z")
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class PermitPoolAdaptiveMachine(RuleBasedStateMachine):
    """Stateful model check against real record_pilot_generation_outcome."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory()
        self._stack = _patched_draft_dir(self._tmp.name)
        self._stack.__enter__()
        orig_atomic_json = review_checkpoint.atomic_json

        def _win_retry_atomic_json(path: Path, value: dict[str, Any]) -> None:
            for attempt in range(5):
                try:
                    orig_atomic_json(path, value)
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.005 * (attempt + 1))

        self._stack.enter_context(
            patch("storyboard.review_checkpoint.atomic_json", side_effect=_win_retry_atomic_json)
        )
        self.expected_cap = review_checkpoint.DEFAULT_GENERATION_PERMIT_CAP
        self.expected_streak = 0
        self.last_cap = self.expected_cap
        self.last_streak = self.expected_streak

    def teardown(self) -> None:
        self._stack.__exit__(None, None, None)
        self._tmp.cleanup()

    @rule()
    def certain_completion(self) -> None:
        res = review_checkpoint.record_pilot_generation_outcome(
            PROJECT_ID, certain_completed=True
        )
        self.expected_streak += 1
        if (
            self.expected_streak >= review_checkpoint.PERMIT_PROMOTION_STREAK
            and self.expected_cap < review_checkpoint.MAX_GENERATION_PERMITS
        ):
            self.expected_cap += 1
            self.expected_streak = 0
        self.last_cap = res["generation_permit_cap"]
        self.last_streak = res["certain_completion_streak"]

    @rule(
        transport_error=st.booleans(),
        uncertain_outcome=st.booleans(),
        provenance_conflict=st.booleans(),
        certain_completed=st.booleans(),
    )
    def error_or_noop(
        self,
        transport_error: bool,
        uncertain_outcome: bool,
        provenance_conflict: bool,
        certain_completed: bool,
    ) -> None:
        res = review_checkpoint.record_pilot_generation_outcome(
            PROJECT_ID,
            certain_completed=certain_completed,
            transport_error=transport_error,
            uncertain_outcome=uncertain_outcome,
            provenance_conflict=provenance_conflict,
        )
        if transport_error or uncertain_outcome or provenance_conflict:
            self.expected_cap = review_checkpoint.DEFAULT_GENERATION_PERMIT_CAP
            self.expected_streak = 0
        elif certain_completed:
            self.expected_streak += 1
            if (
                self.expected_streak >= review_checkpoint.PERMIT_PROMOTION_STREAK
                and self.expected_cap < review_checkpoint.MAX_GENERATION_PERMITS
            ):
                self.expected_cap += 1
                self.expected_streak = 0
        self.last_cap = res["generation_permit_cap"]
        self.last_streak = res["certain_completion_streak"]

    @invariant()
    def bounds_and_exact_model_match(self) -> None:
        assert 1 <= self.last_cap <= review_checkpoint.MAX_GENERATION_PERMITS
        assert self.last_cap == self.expected_cap
        assert self.last_streak == self.expected_streak


class TestReviewLeasesAndPermits(unittest.TestCase):
    @given(
        ttl_a=st.integers(min_value=10, max_value=3600),
        ttl_b=st.integers(min_value=1, max_value=3598),
        elapsed=st.integers(min_value=2, max_value=3599),
    )
    @example(ttl_a=1800, ttl_b=1, elapsed=2)
    @settings(max_examples=25, deadline=None)
    def test_reconciler_lease_exclusivity_finding(
        self, ttl_a: int, ttl_b: int, elapsed: int
    ) -> None:
        """Confirms FINDING R1 against real acquire_pilot_reconciler_lease.

        review_checkpoint.py:920-926 compares stored acquired_at against the caller's
        ttl_seconds instead of the stored lease['ttl_seconds'], letting Run B steal
        an active lease held by Run A.
        """
        with tempfile.TemporaryDirectory() as tmp, _patched_draft_dir(tmp):
            res_a = review_checkpoint.acquire_pilot_reconciler_lease(
                PROJECT_ID, run_id="run_a", ttl_seconds=ttl_a
            )
            self.assertTrue(res_a["acquired"])
            _, _, root = review_checkpoint._pilot_paths(PROJECT_ID)
            lease_path = root / "reconciler_lease.json"
            _backdate_json_timestamp(lease_path, "acquired_at", elapsed)
            res_b = review_checkpoint.acquire_pilot_reconciler_lease(
                PROJECT_ID, run_id="run_b", ttl_seconds=ttl_b
            )
        if elapsed < ttl_a:
            self.assertFalse(
                res_b["acquired"],
                (
                    f"FINDING R1: run_a held active lease (ttl_seconds={ttl_a}, elapsed={elapsed}s), "
                    f"yet run_b calling with ttl_seconds={ttl_b} stole the lease: {res_b}"
                ),
            )

    @given(
        ttl_b=st.integers(min_value=1, max_value=10),
        elapsed=st.integers(min_value=2, max_value=1199),
    )
    @example(ttl_b=1, elapsed=2)
    @settings(max_examples=20, deadline=None)
    def test_generation_permit_reap_ttl_isolation_finding(
        self, ttl_b: int, elapsed: int
    ) -> None:
        """Confirms FINDING R2 against real _reap_generation_permits / acquire_pilot_generation_permit.

        Holders omit ttl_seconds, so caller B's shorter ttl_seconds prematurely reaps
        Worker A's active permit and grants a second concurrent permit under cap=1.
        """
        if not (ttl_b < elapsed < review_checkpoint.GENERATION_PERMIT_TTL_SECONDS):
            return
        with tempfile.TemporaryDirectory() as tmp, _patched_draft_dir(tmp):
            shots = _seed_shots(PROJECT_ID, count=3)
            review_checkpoint.initialize_pilot_review(
                PROJECT_ID, shots, pilot_beat_ids=["beat_001"]
            )
            _, claimed = review_checkpoint.claim_pilot_candidates(
                PROJECT_ID,
                run_id="run_permits",
                minimum_order=1,
                maximum_order=3,
                count=2,
                shard="s1",
                lane_ids=["lane_a", "lane_b"],
            )
            self.assertEqual(len(claimed), 2)
            first, second = claimed[0], claimed[1]
            res_a = review_checkpoint.acquire_pilot_generation_permit(
                PROJECT_ID,
                first["beat_id"],
                run_id="run_permits",
                lane_id=first["lane_id"],
                maximum=1,
                ttl_seconds=review_checkpoint.GENERATION_PERMIT_TTL_SECONDS,
            )
            self.assertTrue(res_a["acquired"])
            _, _, root = review_checkpoint._pilot_paths(PROJECT_ID)
            permit_path = root / "generation_permits.json"
            data = json.loads(permit_path.read_text(encoding="utf-8"))
            ts = datetime.now(timezone.utc) - timedelta(seconds=elapsed)
            data["holders"][0]["acquired_at"] = ts.isoformat().replace("+00:00", "Z")
            permit_path.write_text(json.dumps(data), encoding="utf-8")

            res_b = review_checkpoint.acquire_pilot_generation_permit(
                PROJECT_ID,
                second["beat_id"],
                run_id="run_permits",
                lane_id=second["lane_id"],
                maximum=1,
                ttl_seconds=ttl_b,
            )
        self.assertFalse(
            res_b["acquired"],
            (
                f"FINDING R2: holder {first['beat_id']} was still active "
                f"(ttl=1200s, elapsed={elapsed}s), yet caller with ttl_seconds={ttl_b} "
                f"reaped it and acquired a second permit under maximum=1: {res_b}"
            ),
        )

    def test_release_permit_zero_ttl_reaps_active_holder_finding(self) -> None:
        """Confirms release_pilot_generation_permit omits ttl_seconds > 0 validation (line 869)."""
        with tempfile.TemporaryDirectory() as tmp, _patched_draft_dir(tmp):
            shots = _seed_shots(PROJECT_ID, count=2)
            review_checkpoint.initialize_pilot_review(
                PROJECT_ID, shots, pilot_beat_ids=["beat_001"]
            )
            _, claimed = review_checkpoint.claim_pilot_candidates(
                PROJECT_ID,
                run_id="run_rel",
                minimum_order=1,
                maximum_order=2,
                count=1,
                shard="s1",
                lane_ids=["lane_a"],
            )
            item = claimed[0]
            res = review_checkpoint.acquire_pilot_generation_permit(
                PROJECT_ID,
                item["beat_id"],
                run_id="run_rel",
                lane_id=item["lane_id"],
                maximum=1,
            )
            self.assertTrue(res["acquired"])
            with self.assertRaises(ValueError):
                review_checkpoint.release_pilot_generation_permit(
                    PROJECT_ID,
                    "other_beat",
                    run_id="other_run",
                    lane_id="other_lane",
                    ttl_seconds=0,
                )
            after = review_checkpoint.release_pilot_generation_permit(
                PROJECT_ID,
                "other_beat",
                run_id="other_run",
                lane_id="other_lane",
                ttl_seconds=1,
            )
        self.assertEqual(
            after["active_generation_permits"],
            1,
            (
                "FINDING R2 (release): release_pilot_generation_permit(..., ttl_seconds=0) "
                "lacks a positivity guard and reaped another holder's live permit"
            ),
        )

    @given(
        owner=st.text(alphabet="abc012", min_size=1, max_size=8),
        caller=st.text(alphabet="abc012", min_size=1, max_size=8),
    )
    @settings(max_examples=30, deadline=None)
    def test_release_reconciler_lease_owner_check(self, owner: str, caller: str) -> None:
        with tempfile.TemporaryDirectory() as tmp, _patched_draft_dir(tmp):
            res_missing = review_checkpoint.release_pilot_reconciler_lease(
                PROJECT_ID, run_id=caller
            )
            self.assertFalse(res_missing["released"])
            review_checkpoint.acquire_pilot_reconciler_lease(PROJECT_ID, run_id=owner)
            _, _, root = review_checkpoint._pilot_paths(PROJECT_ID)
            lease_path = root / "reconciler_lease.json"
            if caller == owner:
                rel = review_checkpoint.release_pilot_reconciler_lease(
                    PROJECT_ID, run_id=caller
                )
                self.assertTrue(rel["released"])
                self.assertFalse(lease_path.exists())
            else:
                with self.assertRaises(ValueError):
                    review_checkpoint.release_pilot_reconciler_lease(
                        PROJECT_ID, run_id=caller
                    )
                self.assertTrue(lease_path.exists())

    def test_adaptive_permit_pool_state_machine(self) -> None:
        PermitPoolAdaptiveMachine.TestCase.settings = settings(
            max_examples=25, stateful_step_count=32, deadline=None
        )
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(
            PermitPoolAdaptiveMachine.TestCase
        )
        result = unittest.TestResult()
        suite.run(result)
        self.assertTrue(result.wasSuccessful(), f"{result.errors} {result.failures}")

    def test_observation_idempotency_and_correction_backoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _patched_draft_dir(tmp):
            shots = _seed_shots(PROJECT_ID, count=2)
            review_checkpoint.initialize_pilot_review(
                PROJECT_ID, shots, pilot_beat_ids=["beat_001"]
            )
            _, claimed = review_checkpoint.claim_pilot_candidates(
                PROJECT_ID,
                run_id="run_obs",
                minimum_order=1,
                maximum_order=2,
                count=1,
                shard="s1",
                lane_ids=["lane_1"],
            )
            entry = claimed[0]
            # Prime cap to 4 via 24 certain completions
            for _ in range(review_checkpoint.PERMIT_PROMOTION_STREAK):
                review_checkpoint.record_pilot_generation_outcome(
                    PROJECT_ID, certain_completed=True
                )
            d1 = review_checkpoint.record_pilot_generation_observation(
                PROJECT_ID,
                entry["beat_id"],
                run_id="run_obs",
                lane_id=entry["lane_id"],
                status="completed",
            )
            d2 = review_checkpoint.record_pilot_generation_observation(
                PROJECT_ID,
                entry["beat_id"],
                run_id="run_obs",
                lane_id=entry["lane_id"],
                status="completed",
            )
            self.assertEqual(d1["certain_completion_streak"], 1)
            self.assertEqual(d2["certain_completion_streak"], 1)
            # Correction completed -> uncertain backs off cap to 3 and resets streak
            d3 = review_checkpoint.record_pilot_generation_observation(
                PROJECT_ID,
                entry["beat_id"],
                run_id="run_obs",
                lane_id=entry["lane_id"],
                status="uncertain",
                detail="late transport timeout",
            )
            self.assertEqual(d3["cap"], review_checkpoint.DEFAULT_GENERATION_PERMIT_CAP)
            self.assertEqual(d3["certain_completion_streak"], 0)
            # Cannot flip uncertain -> completed
            with self.assertRaises(ValueError):
                review_checkpoint.record_pilot_generation_observation(
                    PROJECT_ID,
                    entry["beat_id"],
                    run_id="run_obs",
                    lane_id=entry["lane_id"],
                    status="completed",
                )


class TestPilotInitAndReopenArchive(unittest.TestCase):
    def test_initialize_pilot_review_non_resettable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _patched_draft_dir(tmp):
            shots = _seed_shots(PROJECT_ID, count=2)
            review_checkpoint.initialize_pilot_review(
                PROJECT_ID, shots, pilot_beat_ids=["beat_001"]
            )
            manifest_path, _, _ = review_checkpoint._pilot_paths(PROJECT_ID)
            original_bytes = manifest_path.read_bytes()
            with self.assertRaises(ValueError):
                review_checkpoint.initialize_pilot_review(
                    PROJECT_ID, shots, pilot_beat_ids=["beat_002"]
                )
            self.assertEqual(manifest_path.read_bytes(), original_bytes)

    def test_reopen_review_archives_before_pending_and_reconcile_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _patched_draft_dir(tmp):
            shots = _seed_shots(PROJECT_ID, count=2)
            review_checkpoint.record_verified_unchanged(
                PROJECT_ID, shots, "beat_001", run_id="r1", note="ok"
            )
            review_checkpoint.record_verified_unchanged(
                PROJECT_ID, shots, "beat_002", run_id="r1", note="ok"
            )
            selected_1 = prepro_store.assets_dir(PROJECT_ID) / "shots" / "beat_001" / "selected.png"
            expected_bytes = selected_1.read_bytes()
            expected_sha = hashlib.sha256(expected_bytes).hexdigest()

            # Policy change on beat_001 only; beat_002 stays unchanged
            shots[0]["review_requirement"] = {
                "mode": "must_regenerate",
                "policy_id": "pol-v2",
                "reason": "tightened lighting",
            }
            cp = review_checkpoint.reconcile_review_requirements(
                PROJECT_ID, shots, run_id="r2"
            )
            b1 = next(b for b in cp["beats"] if b["beat_id"] == "beat_001")
            b2 = next(b for b in cp["beats"] if b["beat_id"] == "beat_002")
            self.assertEqual(b1["status"], "pending")
            self.assertIsNone(b1["outcome"])
            self.assertEqual(b2["status"], "complete")
            archive = Path(b1["rejected_version_path"])
            self.assertTrue(archive.is_file())
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), expected_sha)

            # Idempotent second reconcile
            cp2 = review_checkpoint.reconcile_review_requirements(
                PROJECT_ID, shots, run_id="r3"
            )
            b2_after = next(b for b in cp2["beats"] if b["beat_id"] == "beat_002")
            self.assertEqual(b2_after["status"], "complete")

            # Corrupt archive before reopening beat_002: must raise and leave complete
            selected_2 = prepro_store.assets_dir(PROJECT_ID) / "shots" / "beat_002" / "selected.png"
            sha2 = hashlib.sha256(selected_2.read_bytes()).hexdigest()
            corrupt_archive = (
                selected_2.parent / "review_history" / "rejected" / f"selected_{sha2[:16]}.png"
            )
            corrupt_archive.parent.mkdir(parents=True, exist_ok=True)
            corrupt_archive.write_bytes(b"corrupted-archive-bytes")
            with self.assertRaises(OSError):
                review_checkpoint.reopen_review(
                    PROJECT_ID, shots, "beat_002", run_id="r4", reason="recheck"
                )
            reloaded = review_checkpoint.load_review_checkpoint(PROJECT_ID, shots)
            b2_reloaded = next(b for b in reloaded["beats"] if b["beat_id"] == "beat_002")
            self.assertEqual(b2_reloaded["status"], "complete")


class TestBestAvailableAndCampaignIsolation(unittest.TestCase):
    @given(
        ttl=st.integers(min_value=-5, max_value=120),
        elapsed=st.integers(min_value=0, max_value=130),
        same_owner=st.booleans(),
    )
    @example(ttl=30, elapsed=30, same_owner=True)
    @example(ttl=0, elapsed=0, same_owner=True)
    @settings(max_examples=40, deadline=None)
    def test_best_available_assert_lease_uses_stored_ttl_and_strict_expiry(
        self, ttl: int, elapsed: int, same_owner: bool
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp, _patched_draft_dir(tmp):
            export_dir = Path(tmp) / "export"
            col = BestAvailableCollection(PROJECT_ID, export_dir, free_space_reserve=0)
            col.pilot_root.mkdir(parents=True, exist_ok=True)
            lease_path = col.pilot_root / "reconciler_lease.json"
            acquired = datetime.now(timezone.utc) - timedelta(seconds=elapsed)
            lease_path.write_text(
                json.dumps(
                    {
                        "run_id": "owner_run",
                        "acquired_at": acquired.isoformat().replace("+00:00", "Z"),
                        "ttl_seconds": ttl,
                    }
                ),
                encoding="utf-8",
            )
            caller = "owner_run" if same_owner else "other_run"
            # Allow 2s cushion for wall-clock drift during test execution
            if not same_owner or ttl <= 0 or elapsed >= ttl:
                with self.assertRaises(ValueError):
                    col._assert_lease(caller)
            elif elapsed <= ttl - 2:
                col._assert_lease(caller)

    def test_best_available_path_and_symlink_isolation_and_campaign_non_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _patched_draft_dir(tmp):
            shots = _seed_shots(PROJECT_ID, count=2)
            review_checkpoint.initialize_pilot_review(
                PROJECT_ID, shots, pilot_beat_ids=["beat_001"]
            )
            _, _, pilot_root = review_checkpoint._pilot_paths(PROJECT_ID)

            # Export cannot equal or live inside pilot_root
            with self.assertRaises(ValueError):
                BestAvailableCollection(PROJECT_ID, pilot_root, free_space_reserve=0)
            with self.assertRaises(ValueError):
                BestAvailableCollection(
                    PROJECT_ID, pilot_root / "nested_export", free_space_reserve=0
                )

            review_checkpoint.acquire_pilot_reconciler_lease(PROJECT_ID, run_id="r_ba")
            export_dir = Path(tmp) / "export"
            col = BestAvailableCollection(PROJECT_ID, export_dir, free_space_reserve=0)
            st1 = col.initialize(run_id="r_ba")
            self.assertEqual(st1["total_images"], 2)
            # Idempotent re-init
            st2 = col.initialize(run_id="r_ba")
            self.assertEqual(st2["total_images"], 2)

            # Symlink guard on _copy (real symlink if OS permits, else mock is_symlink)
            src = prepro_store.assets_dir(PROJECT_ID) / "shots" / "beat_001" / "selected.png"
            src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
            dst = export_dir / "sym_out.png"
            used_real_symlink = False
            try:
                os.symlink(src, dst)
                used_real_symlink = True
            except OSError:
                pass
            if used_real_symlink:
                with self.assertRaises(ValueError):
                    col._copy(src, dst, src_sha)
                dst.unlink(missing_ok=True)
            else:
                orig_is_symlink = Path.is_symlink
                with patch.object(
                    Path,
                    "is_symlink",
                    autospec=True,
                    side_effect=lambda p: p == dst or orig_is_symlink(p),
                ):
                    with self.assertRaises(ValueError):
                        col._copy(src, dst, src_sha)

            # FrozenReplacementCampaign initialization, hash binding, non-reset & symlink check
            camp = FrozenReplacementCampaign(col, "camp_01")
            camp.initialize(
                ["beat_001"],
                run_id="r_ba",
                authorized_by="director",
                authorization="replace beat 1",
            )
            cohort_sha = hashlib.sha256((camp.root / "cohort.json").read_bytes()).hexdigest()
            auth = json.loads((camp.root / "authorization.json").read_text(encoding="utf-8"))
            self.assertEqual(auth["cohort_sha256"], cohort_sha)
            # Idempotent with identical args
            camp.initialize(
                ["beat_001"],
                run_id="r_ba",
                authorized_by="director",
                authorization="replace beat 1",
            )
            # Non-resettable with different scope
            with self.assertRaises(ValueError):
                camp.initialize(
                    ["beat_001", "beat_002"],
                    run_id="r_ba",
                    authorized_by="director",
                    authorization="replace beat 1",
                )
            # _check_storage rejects symlinked ledger.jsonl
            ledger = camp.root / "ledger.jsonl"
            real_sym = False
            try:
                os.symlink(camp.root / "cohort.json", ledger)
                real_sym = True
            except OSError:
                pass
            if real_sym:
                with self.assertRaises(ValueError):
                    camp._check_storage()
                ledger.unlink(missing_ok=True)
            else:
                orig_is_symlink = Path.is_symlink
                with patch.object(
                    Path,
                    "is_symlink",
                    autospec=True,
                    side_effect=lambda p: p == ledger or orig_is_symlink(p),
                ):
                    with self.assertRaises(ValueError):
                        camp._check_storage()


if __name__ == "__main__":
    unittest.main()
