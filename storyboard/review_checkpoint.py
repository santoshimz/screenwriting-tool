"""Disk-backed second-pass review outcomes for accepted storyboard stills.

Generation checkpoints answer whether a usable selected image exists.  A review
checkpoint answers a different question: whether that selected image was inspected
under the current review brief, passed unchanged, or was repaired.  Keeping these
states separate prevents an existing file from being mistaken for a completed review.
"""
from __future__ import annotations

import io
import json
import os
import shutil
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from storyboard.generation_policy import atomic_bytes, atomic_json, sha256_bytes, sha256_file, utc_now
from storyboard.image_providers import is_stub_image_path
from storyboard.prepro_store import assets_dir


SCHEMA_VERSION = "storyboard-second-pass-review-v1"
PILOT_SCHEMA_VERSION = "storyboard-pilot-review-v1"
DEFAULT_REVIEW_GATES = (
    "source_and_feedback",
    "both_neighbors",
    "canonical_references",
    "identity",
    "grooming",
    "wardrobe",
    "performance_and_face_visibility",
    "geography",
    "anatomy_and_physics",
    "devices_and_props",
    "no_text_or_duplicates",
    "cinematic_integration",
    "grade_continuity",
)
REVIEW_GATE_VALUES = {"pass", "fail", "uncertain", "not_applicable"}
PILOT_VERDICTS = {"pass", "fail", "hold"}
DEFAULT_FREE_SPACE_RESERVE = 1024**3
MAX_CANDIDATE_LANES_PER_SHARD = 3
MAX_ACTIVE_CANDIDATE_LANES = 12
MAX_ACTIVE_RESERVED_BEATS = 12
MAX_ACTIVE_SHARD_OWNERS = 4
DEFAULT_RETRY_LANES_PER_SHARD = 1
STALE_RESERVATION_SECONDS = 25 * 60
DEFAULT_GENERATION_PERMIT_CAP = 3
MAX_GENERATION_PERMITS = 12
GENERATION_PERMIT_TTL_SECONDS = 20 * 60
PERMIT_PROMOTION_STREAK = 24
RECONCILER_LEASE_TTL_SECONDS = 30 * 60
FAILED_CANDIDATE_NEAR_DUPLICATE_MAE = 4.0
DIAGNOSTIC_FAILURE_CATEGORIES = {
    "identity",
    "grooming",
    "wardrobe",
    "performance_face_visibility",
    "geography",
    "anatomy_physics",
    "devices_props",
    "text_duplicate",
    "cinematic_integration",
    "grade_continuity",
    "source_cast_staging",
    "transport_provenance",
}


def _review_requirement(shot: dict[str, Any]) -> dict[str, str]:
    """Return a stable, generic second-pass policy declared by a shot.

    A policy id versions the review standard.  Tightening a standard therefore
    invalidates outcomes recorded under an older id without hard-coding a story,
    location, character, or beat range into this module.
    """
    raw = shot.get("review_requirement") or {}
    if not isinstance(raw, dict):
        raw = {}
    mode = str(raw.get("mode") or shot.get("review_mode") or "allow_unchanged").strip()
    if mode not in {"allow_unchanged", "must_regenerate"}:
        raise ValueError(f"unsupported review mode: {mode}")
    reason = str(raw.get("reason") or shot.get("review_policy_reason") or "").strip()
    policy_id = str(raw.get("policy_id") or shot.get("review_policy_id") or "").strip()
    if mode == "must_regenerate" and not policy_id:
        raise ValueError("must_regenerate review requirements need a stable policy_id")
    return {"mode": mode, "policy_id": policy_id, "reason": reason}


def _shot(project_shots: list[dict[str, Any]], shot_id: str) -> dict[str, Any]:
    try:
        return next(shot for shot in project_shots if str(shot.get("id") or "") == shot_id)
    except StopIteration as exc:
        raise KeyError(f"Unknown review beat: {shot_id}") from exc


def _paths(project_id: str) -> tuple[Path, Path]:
    root = assets_dir(project_id)
    return root / "review_checkpoint.json", root / "review_ledger.jsonl"


def _pilot_paths(project_id: str) -> tuple[Path, Path, Path]:
    root = assets_dir(project_id) / "pilot_review"
    return root / "manifest.json", root / "ledger.jsonl", root


def _safe_evidence_component(value: str, *, label: str) -> str:
    component = str(value or "").strip()
    if not component or component in {".", ".."} or Path(component).name != component:
        raise ValueError(f"{label} must be one safe path component")
    return component


def _worker_staging_paths(root: Path, run_id: str, beat_id: str) -> tuple[Path, Path]:
    run = _safe_evidence_component(run_id, label="run id")
    beat = _safe_evidence_component(beat_id, label="beat id")
    directory = root / "worker_staging" / run
    return directory / f"{beat}.png", directory / f"{beat}.worker.json"


def _permit_path(root: Path) -> Path:
    return root / "generation_permits.json"


def _reconciler_lease_path(root: Path) -> Path:
    return root / "reconciler_lease.json"


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _selected(root: Path, shot_id: str) -> Path:
    return root / "shots" / shot_id / "selected.png"


def _image_info(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size <= 1000 or is_stub_image_path(path):
        raise ValueError(f"missing, empty, or placeholder selected image: {path}")
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.load()
            width, height = image.size
    except Exception as exc:  # noqa: BLE001 - convert decoder details to review failure
        raise ValueError(f"unreadable selected image: {path}") from exc
    if height <= 0 or abs((width / height) - (16 / 9)) > 0.02:
        raise ValueError(f"selected image is not 16:9 within tolerance: {width}x{height}")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "dimensions": [width, height],
    }


def _candidate_info(raw: bytes) -> dict[str, Any]:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            width, height = image.size
    except Exception as exc:  # noqa: BLE001
        raise ValueError("repair candidate is not a readable image") from exc
    if height <= 0 or abs((width / height) - (16 / 9)) > 0.02:
        raise ValueError(f"repair candidate is not 16:9 within tolerance: {width}x{height}")
    return {
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "dimensions": [width, height],
    }


def _candidate_evidence_info(raw: bytes) -> dict[str, Any]:
    """Read candidate evidence without pretending a wrong aspect can pass review."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            width, height = image.size
    except Exception as exc:  # noqa: BLE001
        raise ValueError("review candidate is not a readable image") from exc
    return {
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "dimensions": [width, height],
        "aspect_valid": height > 0 and abs((width / height) - (16 / 9)) <= 0.02,
    }


def _unpromoted_raster_info(path: Path) -> dict[str, Any]:
    """Snapshot audit metadata for a generated raster without staging it as a candidate."""
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"missing or empty unpromoted audit raster: {path}")
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.load()
            width, height = image.size
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"unreadable unpromoted audit raster: {path}") from exc
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "dimensions": [width, height],
        "aspect_valid": height > 0 and abs((width / height) - (16 / 9)) <= 0.02,
        "promoted": False,
    }


def _copy_once(source: Path, target: Path, *, free_space_reserve: int) -> dict[str, Any]:
    """Create an immutable evidence copy and verify its bytes and free-space guard."""
    if not source.is_file():
        raise ValueError(f"missing baseline metadata file: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    source_hash = sha256_file(source)
    if target.exists():
        if sha256_file(target) != source_hash:
            raise ValueError(f"refusing to overwrite different saved evidence: {target}")
    else:
        if shutil.disk_usage(target.parent).free < source.stat().st_size + free_space_reserve:
            raise ValueError("insufficient free space for immutable review evidence")
        shutil.copy2(source, target)
        if sha256_file(target) != source_hash:
            raise OSError(f"review evidence copy verification failed: {target}")
    return {
        "path": str(target),
        "sha256": source_hash,
        "bytes": source.stat().st_size,
    }


def _move_once(source: Path, target: Path, *, expected_sha256: str) -> None:
    """Relocate staged evidence atomically without allocating a duplicate raster."""
    if not source.is_file():
        raise ValueError(f"missing staged candidate evidence: {source}")
    source_hash = sha256_file(source)
    if source_hash != expected_sha256:
        raise ValueError("staged candidate hash changed before quarantine")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(target) != source_hash:
            raise ValueError(f"refusing to overwrite different candidate evidence: {target}")
        return
    source.replace(target)
    if sha256_file(target) != source_hash:
        raise OSError(f"candidate evidence move verification failed: {target}")


@contextmanager
def _review_lock(root: Path, shot_id: str):
    lock = root / "shots" / shot_id / ".review.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as handle:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - Windows uses the route process lock
            fcntl = None  # type: ignore[assignment]
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _append_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def initialize_review_checkpoint(
    project_id: str, shots: list[dict[str, Any]], *, force: bool = False
) -> dict[str, Any]:
    checkpoint_path, ledger_path = _paths(project_id)
    if checkpoint_path.exists() and not force:
        return json.loads(checkpoint_path.read_text(encoding="utf-8"))
    created = utc_now()
    checkpoint = {
        "schema_version": SCHEMA_VERSION,
        "created_at": created,
        "updated_at": created,
        "beats": [
            {
                "beat_id": str(shot.get("id") or ""),
                "beat_order": shot.get("beat_order") or index,
                "sequence_id": shot.get("sequence_id"),
                "status": "pending",
                "outcome": None,
                "attempts": 0,
                "consecutive_failures": 0,
                "last_attempt_run": None,
                "reviewed_at": None,
                "error": None,
                "review_mode": _review_requirement(shot)["mode"],
                "review_policy_id": _review_requirement(shot)["policy_id"],
                "review_policy_reason": _review_requirement(shot)["reason"],
            }
            for index, shot in enumerate(shots, start=1)
            if str(shot.get("id") or "")
        ],
    }
    atomic_json(checkpoint_path, checkpoint)
    if force and ledger_path.exists():
        rotated = ledger_path.with_name(
            f"{ledger_path.stem}_{created.replace(':', '').replace('+', '_')}{ledger_path.suffix}"
        )
        ledger_path.replace(rotated)
    return checkpoint


def load_review_checkpoint(project_id: str, shots: list[dict[str, Any]]) -> dict[str, Any]:
    checkpoint_path, _ = _paths(project_id)
    if not checkpoint_path.exists():
        return initialize_review_checkpoint(project_id, shots)
    return json.loads(checkpoint_path.read_text(encoding="utf-8"))


def review_summary(checkpoint: dict[str, Any]) -> dict[str, Any]:
    beats = list(checkpoint.get("beats") or [])
    counts = {"pending": 0, "repaired": 0, "verified_unchanged": 0, "unresolved": 0}
    for item in beats:
        if item.get("status") == "pending":
            counts["pending"] += 1
        elif item.get("outcome") in counts:
            counts[str(item["outcome"])] += 1
    return {
        "complete": len(beats) - counts["pending"],
        "total": len(beats),
        **counts,
        "next_pending_beat": next(
            (item.get("beat_id") for item in beats if item.get("status") == "pending"),
            None,
        ),
    }


def next_review_item(
    checkpoint: dict[str, Any], *, run_id: str | None = None
) -> dict[str, Any] | None:
    eligible = [
        item
        for item in checkpoint.get("beats") or []
        if item.get("status") == "pending"
        and (not run_id or item.get("last_attempt_run") != run_id)
    ]
    eligible.sort(
        key=lambda item: (
            int(item.get("consecutive_failures") or 0),
            item.get("beat_order") or 0,
            str(item.get("beat_id") or ""),
        )
    )
    return eligible[0] if eligible else None


def select_review_batch(
    checkpoint: dict[str, Any], *, run_id: str, max_items: int = 10
) -> list[dict[str, Any]]:
    """Select an ordered quality-first batch without mutating checkpoint state.

    Ten is an enforced ceiling, not a target. Items already attempted by this run
    are excluded so a failed beat cannot consume the batch in a retry loop.
    """
    if not 1 <= max_items <= 10:
        raise ValueError("review batch size must be between 1 and 10")
    pending = [
        item
        for item in checkpoint.get("beats") or []
        if item.get("status") == "pending" and item.get("last_attempt_run") != run_id
    ]
    # A poison beat must not monopolize one-item quality runs forever. Fresh or
    # less-failed pending work gets a turn first; equally failed items retain
    # ascending beat order. The deferred beat remains pending and auditable.
    pending.sort(
        key=lambda item: (
            int(item.get("consecutive_failures") or 0),
            item.get("beat_order") or 0,
            str(item.get("beat_id") or ""),
        )
    )
    return pending[:max_items]


def _continuity_linked(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_group = left.get("continuity_group")
    right_group = right.get("continuity_group")
    if left_group and left_group == right_group:
        return True
    if left.get("sequence_id") != right.get("sequence_id"):
        return False
    try:
        return abs(int(left.get("beat_order")) - int(right.get("beat_order"))) <= 1
    except (TypeError, ValueError):
        return True


def plan_read_only_review_phases(
    batch: list[dict[str, Any]], *, max_lanes: int = 3
) -> list[list[dict[str, Any]]]:
    """Plan bounded read-only phases while isolating continuity-linked beats.

    Only inspection and candidate creation may use these phases. Verification,
    install, failure recording, checkpoint writes, and ledger writes remain
    centralized and sequential in ascending beat order.
    """
    if not 1 <= max_lanes <= 3:
        raise ValueError("review lanes must be between 1 and 3")
    ordered = sorted(
        batch, key=lambda item: (item.get("beat_order") or 0, str(item.get("beat_id") or ""))
    )
    phases: list[list[dict[str, Any]]] = []
    for item in ordered:
        if not phases or len(phases[-1]) >= max_lanes or any(
            _continuity_linked(item, peer) for peer in phases[-1]
        ):
            phases.append([item])
        else:
            phases[-1].append(item)
    return phases


def _item(checkpoint: dict[str, Any], shot_id: str) -> dict[str, Any]:
    try:
        return next(item for item in checkpoint.get("beats") or [] if item.get("beat_id") == shot_id)
    except StopIteration as exc:
        raise KeyError(f"Unknown review beat: {shot_id}") from exc


def _save(project_id: str, checkpoint: dict[str, Any]) -> None:
    checkpoint["updated_at"] = utc_now()
    checkpoint_path, _ = _paths(project_id)
    atomic_json(checkpoint_path, checkpoint)


def record_verified_unchanged(
    project_id: str,
    shots: list[dict[str, Any]],
    shot_id: str,
    *,
    run_id: str,
    note: str,
) -> dict[str, Any]:
    """Record a completed visual review without making or publishing new pixels."""
    root = assets_dir(project_id)
    _, ledger_path = _paths(project_id)
    requirement = _review_requirement(_shot(shots, shot_id))
    if requirement["mode"] == "must_regenerate":
        raise ValueError(
            f"Review policy {requirement['policy_id']} requires a regenerated candidate: {shot_id}"
        )
    with _review_lock(root, shot_id):
        checkpoint = load_review_checkpoint(project_id, shots)
        item = _item(checkpoint, shot_id)
        if item.get("status") != "pending":
            raise ValueError(f"Review beat is no longer pending: {shot_id}")
        info = _image_info(_selected(root, shot_id))
        stamp = utc_now()
        item.update(
            status="complete",
            outcome="verified_unchanged",
            attempts=int(item.get("attempts") or 0) + 1,
            consecutive_failures=0,
            last_attempt_run=run_id,
            reviewed_at=stamp,
            error=None,
            note=note,
            saved_sha256=info["sha256"],
            dimensions=info["dimensions"],
            review_mode=requirement["mode"],
            review_policy_id=requirement["policy_id"],
            review_policy_reason=requirement["reason"],
        )
        _save(project_id, checkpoint)
        _append_event(
            ledger_path,
            {
                "beat_id": shot_id,
                "timestamp": stamp,
                "run_id": run_id,
                "outcome": "verified_unchanged",
                "note": note,
                "saved_sha256": info["sha256"],
                "dimensions": info["dimensions"],
                "review_mode": requirement["mode"],
                "review_policy_id": requirement["policy_id"],
            },
        )
        return checkpoint


def record_review_failure(
    project_id: str,
    shots: list[dict[str, Any]],
    shot_id: str,
    *,
    run_id: str,
    stage: str,
    error: str,
    unpromoted_audit_raster: Path | None = None,
) -> dict[str, Any]:
    """Keep a failed review pending while making its exact failure auditable.

    A provider/tool may return a raster that visibly fails before candidate staging.
    In that case only its path, hash, dimensions, and aspect result are recorded. The
    raster is deliberately not copied into candidate storage or made releasable.
    """
    root = assets_dir(project_id)
    _, ledger_path = _paths(project_id)
    with _review_lock(root, shot_id):
        checkpoint = load_review_checkpoint(project_id, shots)
        item = _item(checkpoint, shot_id)
        if item.get("status") != "pending":
            raise ValueError(f"Review beat is no longer pending: {shot_id}")
        # A caller may replay the same failure request after an uncertain response.
        # The first write already made this beat ineligible for the rest of the run;
        # treating the replay as a new attempt would inflate both the failure streak
        # and the append-only ledger while falsely implying another candidate existed.
        if item.get("last_attempt_run") == run_id:
            return checkpoint
        stamp = utc_now()
        failure_streak = int(item.get("consecutive_failures") or 0) + 1
        audit_evidence = (
            _unpromoted_raster_info(Path(unpromoted_audit_raster))
            if unpromoted_audit_raster is not None
            else None
        )
        failure = {"stage": stage, "message": error, "timestamp": stamp}
        if audit_evidence is not None:
            failure["unpromoted_audit_evidence"] = audit_evidence
        item.update(
            attempts=int(item.get("attempts") or 0) + 1,
            consecutive_failures=failure_streak,
            last_attempt_run=run_id,
            last_attempt_at=stamp,
            error=failure,
        )
        _save(project_id, checkpoint)
        _append_event(
            ledger_path,
            {
                "beat_id": shot_id,
                "timestamp": stamp,
                "run_id": run_id,
                "outcome": "attempt_failed_pending",
                "stage": stage,
                "error": error,
                "candidate_created": False,
                "unpromoted_audit_evidence": audit_evidence,
                "consecutive_failures": failure_streak,
                "scheduling": "pending; lower-failure pending beats are eligible first next run",
            },
        )
        return checkpoint


def record_repaired_selected(
    project_id: str,
    shots: list[dict[str, Any]],
    shot_id: str,
    candidate: bytes,
    *,
    run_id: str,
    note: str,
) -> dict[str, Any]:
    """Publish a reviewed repair with an immutable first-review source backup."""
    root = assets_dir(project_id)
    _, ledger_path = _paths(project_id)
    candidate_info = _candidate_info(candidate)
    requirement = _review_requirement(_shot(shots, shot_id))
    with _review_lock(root, shot_id):
        checkpoint = load_review_checkpoint(project_id, shots)
        item = _item(checkpoint, shot_id)
        if item.get("status") != "pending":
            raise ValueError(f"Review beat is no longer pending: {shot_id}")
        target = _selected(root, shot_id)
        original = _image_info(target)
        backup = target.parent / "review_history" / "original_before_second_pass.png"
        if backup.exists():
            backup_info = _image_info(backup)
        else:
            atomic_bytes(backup, target.read_bytes())
            backup_info = _image_info(backup)
            if backup_info["sha256"] != original["sha256"]:
                raise OSError(f"Review backup verification failed: {backup}")
        atomic_bytes(target, candidate)
        installed = _image_info(target)
        if installed["sha256"] != candidate_info["sha256"]:
            raise OSError(f"Installed repair hash mismatch: {target}")
        stamp = utc_now()
        item.update(
            status="complete",
            outcome="repaired",
            attempts=int(item.get("attempts") or 0) + 1,
            consecutive_failures=0,
            last_attempt_run=run_id,
            reviewed_at=stamp,
            error=None,
            note=note,
            backup_path=str(backup),
            backup_sha256=backup_info["sha256"],
            candidate_sha256=candidate_info["sha256"],
            saved_sha256=installed["sha256"],
            dimensions=installed["dimensions"],
            review_mode=requirement["mode"],
            review_policy_id=requirement["policy_id"],
            review_policy_reason=requirement["reason"],
        )
        _save(project_id, checkpoint)
        _append_event(
            ledger_path,
            {
                "beat_id": shot_id,
                "timestamp": stamp,
                "run_id": run_id,
                "outcome": "repaired",
                "note": note,
                "backup_path": str(backup),
                "backup_sha256": backup_info["sha256"],
                "saved_sha256": installed["sha256"],
                "dimensions": installed["dimensions"],
                "review_mode": requirement["mode"],
                "review_policy_id": requirement["policy_id"],
            },
        )
        return checkpoint


def reopen_review(
    project_id: str,
    shots: list[dict[str, Any]],
    shot_id: str,
    *,
    run_id: str,
    reason: str,
    review_requirement: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Reopen a completed review while preserving the rejected selected version."""
    root = assets_dir(project_id)
    _, ledger_path = _paths(project_id)
    with _review_lock(root, shot_id):
        checkpoint = load_review_checkpoint(project_id, shots)
        item = _item(checkpoint, shot_id)
        if item.get("status") != "complete":
            raise ValueError(f"Review beat is not complete: {shot_id}")
        target = _selected(root, shot_id)
        info = _image_info(target)
        rejected = target.parent / "review_history" / "rejected" / f"selected_{info['sha256'][:16]}.png"
        if not rejected.exists():
            atomic_bytes(rejected, target.read_bytes())
        if sha256_file(rejected) != info["sha256"]:
            raise OSError(f"Rejected-version archive verification failed: {rejected}")
        stamp = utc_now()
        prior_outcome = item.get("outcome")
        requirement = review_requirement or {
            "mode": str(item.get("review_mode") or "allow_unchanged"),
            "policy_id": str(item.get("review_policy_id") or ""),
            "reason": str(item.get("review_policy_reason") or ""),
        }
        item.update(
            status="pending",
            outcome=None,
            consecutive_failures=0,
            reviewed_at=None,
            last_attempt_run=run_id,
            error={"stage": "user_review_reopen", "message": reason, "timestamp": stamp},
            rejected_version_path=str(rejected),
            rejected_version_sha256=info["sha256"],
            review_mode=requirement["mode"],
            review_policy_id=requirement["policy_id"],
            review_policy_reason=requirement["reason"],
        )
        _save(project_id, checkpoint)
        _append_event(
            ledger_path,
            {
                "beat_id": shot_id,
                "timestamp": stamp,
                "run_id": run_id,
                "outcome": "user_reopened_pending",
                "prior_outcome": prior_outcome,
                "reason": reason,
                "rejected_version_path": str(rejected),
                "rejected_version_sha256": info["sha256"],
                "dimensions": info["dimensions"],
                "review_mode": requirement["mode"],
                "review_policy_id": requirement["policy_id"],
            },
        )
        return checkpoint


def reconcile_review_requirements(
    project_id: str,
    shots: list[dict[str, Any]],
    *,
    run_id: str,
) -> dict[str, Any]:
    """Reopen completed beats whose declared review-policy version changed.

    Reopening remains centralized and ascending.  Each rejected selected version
    is archived by :func:`reopen_review` before the checkpoint returns to pending.
    A policy already applied to a pending or completed beat is idempotent.
    """
    checkpoint = load_review_checkpoint(project_id, shots)
    shots_by_id = {str(shot.get("id") or ""): shot for shot in shots}
    ordered = sorted(
        checkpoint.get("beats") or [],
        key=lambda item: (item.get("beat_order") or 0, str(item.get("beat_id") or "")),
    )
    for item in ordered:
        shot_id = str(item.get("beat_id") or "")
        shot = shots_by_id.get(shot_id)
        if not shot:
            continue
        requirement = _review_requirement(shot)
        current_id = str(item.get("review_policy_id") or "")
        if item.get("status") == "complete" and requirement["policy_id"] != current_id:
            checkpoint = reopen_review(
                project_id,
                shots,
                shot_id,
                run_id=run_id,
                reason=requirement["reason"] or "review policy changed",
                review_requirement=requirement,
            )
        elif item.get("status") == "pending" and (
            requirement["policy_id"] != current_id
            or requirement["mode"] != str(item.get("review_mode") or "allow_unchanged")
        ):
            item = _item(checkpoint, shot_id)
            item.update(
                review_mode=requirement["mode"],
                review_policy_id=requirement["policy_id"],
                review_policy_reason=requirement["reason"],
                consecutive_failures=0,
            )
            _save(project_id, checkpoint)
    return checkpoint


@contextmanager
def _pilot_lock(root: Path):
    """Give one coordinator exclusive ownership of pilot checkpoint mutations."""
    lock = root / ".coordinator.lock"
    root.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as handle:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - route process lock is used on Windows
            fcntl = None  # type: ignore[assignment]
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _load_generation_permits(root: Path) -> dict[str, Any]:
    path = _permit_path(root)
    if not path.is_file():
        return {
            "version": 1,
            "cap": DEFAULT_GENERATION_PERMIT_CAP,
            "certain_completion_streak": 0,
            "observations": [],
            "holders": [],
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("cap", DEFAULT_GENERATION_PERMIT_CAP)
    data.setdefault("certain_completion_streak", 0)
    data.setdefault("observations", [])
    data.setdefault("holders", [])
    return data


def _reap_generation_permits(
    data: dict[str, Any], *, reference: datetime, ttl_seconds: int
) -> None:
    kept: list[dict[str, Any]] = []
    for holder in data.get("holders") or []:
        acquired_at = holder.get("acquired_at")
        if not acquired_at:
            continue
        raw_holder_ttl = holder.get("ttl_seconds")
        try:
            holder_ttl = float(raw_holder_ttl) if raw_holder_ttl is not None else float(ttl_seconds)
        except (TypeError, ValueError):
            holder_ttl = float(ttl_seconds)
        if holder_ttl > 0 and _parse_utc(acquired_at) >= reference - timedelta(seconds=holder_ttl):
            kept.append(holder)
    data["holders"] = kept


def acquire_pilot_generation_permit(
    project_id: str,
    beat_id: str,
    *,
    run_id: str,
    lane_id: str,
    maximum: int | None = None,
    ttl_seconds: int = GENERATION_PERMIT_TTL_SECONDS,
) -> dict[str, Any]:
    """Acquire one short-lived physical ImageGen permit for a durable logical lane."""
    if ttl_seconds <= 0:
        raise ValueError("generation permit TTL must be positive")
    _, _, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        item = _pilot_item(checkpoint, beat_id)
        reservation = (item.get("attempts_by_run") or {}).get(run_id)
        if not reservation or reservation.get("state") != "reserved":
            raise ValueError("generation permit requires an active reservation")
        if reservation.get("lane_id") != lane_id:
            raise ValueError("generation permit lane does not own this reservation")
        _repair_experiment_gate(checkpoint, run_id, beat_id, permit=True)
        data = _load_generation_permits(root)
        cap = int(maximum if maximum is not None else data["cap"])
        if not 1 <= cap <= MAX_GENERATION_PERMITS:
            raise ValueError("generation permit cap must be within 1..12")
        _reap_generation_permits(data, reference=datetime.now(timezone.utc), ttl_seconds=ttl_seconds)
        existing = next(
            (
                holder
                for holder in data["holders"]
                if holder.get("run_id") == run_id and holder.get("beat_id") == beat_id
            ),
            None,
        )
        acquired = existing is not None
        if existing is None and len(data["holders"]) < cap:
            data["holders"].append(
                {
                    "run_id": run_id,
                    "beat_id": beat_id,
                    "lane_id": lane_id,
                    "acquired_at": utc_now(),
                    "ttl_seconds": ttl_seconds,
                }
            )
            acquired = True
        atomic_json(_permit_path(root), data)
        return {
            "acquired": acquired,
            "active_generation_permits": len(data["holders"]),
            "generation_permit_cap": cap,
            "holders": data["holders"],
        }


def release_pilot_generation_permit(
    project_id: str,
    beat_id: str,
    *,
    run_id: str,
    lane_id: str,
    ttl_seconds: int = GENERATION_PERMIT_TTL_SECONDS,
) -> dict[str, Any]:
    """Release a physical generation permit, including after failed calls."""
    if ttl_seconds <= 0:
        raise ValueError("generation permit TTL must be positive")
    _, _, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        data = _load_generation_permits(root)
        _reap_generation_permits(data, reference=datetime.now(timezone.utc), ttl_seconds=ttl_seconds)
        before = len(data["holders"])
        data["holders"] = [
            holder
            for holder in data["holders"]
            if not (
                holder.get("run_id") == run_id
                and holder.get("beat_id") == beat_id
                and holder.get("lane_id") == lane_id
            )
        ]
        atomic_json(_permit_path(root), data)
        return {
            "released": len(data["holders"]) < before,
            "active_generation_permits": len(data["holders"]),
            "holders": data["holders"],
        }


def pilot_generation_permit_status(
    project_id: str, *, ttl_seconds: int = GENERATION_PERMIT_TTL_SECONDS
) -> dict[str, Any]:
    """Return the reaped physical holders and auditable adaptive-pool health."""
    _, _, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        data = _load_generation_permits(root)
        _reap_generation_permits(data, reference=datetime.now(timezone.utc), ttl_seconds=ttl_seconds)
        atomic_json(_permit_path(root), data)
        return data


def acquire_pilot_reconciler_lease(
    project_id: str,
    *,
    run_id: str,
    ttl_seconds: int = RECONCILER_LEASE_TTL_SECONDS,
) -> dict[str, Any]:
    """Acquire the one durable central-reconciler lease for a scheduled run."""
    if ttl_seconds <= 0:
        raise ValueError("reconciler lease TTL must be positive")
    run = _safe_evidence_component(run_id, label="reconciler run id")
    _, _, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        path = _reconciler_lease_path(root)
        lease: dict[str, Any] = {}
        if path.is_file():
            try:
                lease = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                lease = {}
        acquired_at = lease.get("acquired_at")
        raw_stored_ttl = lease.get("ttl_seconds")
        try:
            stored_ttl = float(raw_stored_ttl) if raw_stored_ttl is not None else float(ttl_seconds)
        except (TypeError, ValueError):
            stored_ttl = 0.0
        active = bool(
            acquired_at
            and stored_ttl > 0
            and _parse_utc(acquired_at)
            >= datetime.now(timezone.utc) - timedelta(seconds=stored_ttl)
        )
        if active and lease.get("run_id") != run:
            return {"acquired": False, "holder": lease, "ttl_seconds": ttl_seconds}
        lease = {"run_id": run, "acquired_at": utc_now(), "ttl_seconds": ttl_seconds}
        atomic_json(path, lease)
        return {"acquired": True, "holder": lease, "ttl_seconds": ttl_seconds}


def release_pilot_reconciler_lease(project_id: str, *, run_id: str) -> dict[str, Any]:
    """Release the reconciler lease only for its exact owner."""
    run = _safe_evidence_component(run_id, label="reconciler run id")
    _, _, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        path = _reconciler_lease_path(root)
        if not path.is_file():
            return {"released": False, "reason": "no active lease"}
        lease = json.loads(path.read_text(encoding="utf-8"))
        if lease.get("run_id") != run:
            raise ValueError("reconciler lease is owned by another run")
        path.unlink()
        return {"released": True, "run_id": run}


def record_pilot_generation_observation(
    project_id: str,
    beat_id: str,
    *,
    run_id: str,
    lane_id: str,
    status: str,
    detail: str = "",
) -> dict[str, Any]:
    """Record exactly one lane result and adapt transport concurrency audibly."""
    if status not in {"completed", "failed", "uncertain"}:
        raise ValueError("generation status must be completed, failed, or uncertain")
    _, _, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        item = _pilot_item(checkpoint, beat_id)
        reservation = (item.get("attempts_by_run") or {}).get(run_id)
        if not reservation or reservation.get("state") != "reserved":
            raise ValueError("generation observation requires an active reservation")
        if reservation.get("lane_id") != lane_id:
            raise ValueError("generation observation lane does not own this reservation")
        data = _load_generation_permits(root)
        key = [run_id, beat_id, lane_id]
        existing = next(
            (row for row in data["observations"] if row.get("key") == key), None
        )
        if existing:
            if existing.get("status") == status:
                return data
            if existing.get("status") != "completed" or status == "completed":
                raise ValueError("generation observation already recorded with another status")
            existing.update(status=status, detail=detail, corrected_at=utc_now())
        else:
            data["observations"].append(
                {
                    "key": key,
                    "run_id": run_id,
                    "beat_id": beat_id,
                    "lane_id": lane_id,
                    "status": status,
                    "detail": detail,
                    "timestamp": utc_now(),
                }
            )
        data["observations"] = data["observations"][-240:]
        if status == "completed":
            data["certain_completion_streak"] = int(data["certain_completion_streak"]) + 1
            if (
                data["certain_completion_streak"] >= PERMIT_PROMOTION_STREAK
                and int(data["cap"]) < MAX_GENERATION_PERMITS
            ):
                data["cap"] = int(data["cap"]) + 1
                data["certain_completion_streak"] = 0
                data["last_promotion_at"] = utc_now()
        else:
            data["cap"] = DEFAULT_GENERATION_PERMIT_CAP
            data["certain_completion_streak"] = 0
            data["last_backoff_at"] = utc_now()
            data["last_backoff_reason"] = detail or status
        atomic_json(_permit_path(root), data)
        reservation["generation_status"] = status
        reservation["generation_observed_at"] = utc_now()
        _refresh_repair_experiment(checkpoint)
        _save_pilot(project_id, checkpoint)
        return data


def record_pilot_generation_outcome(
    project_id: str,
    *,
    certain_completed: bool,
    transport_error: bool = False,
    uncertain_outcome: bool = False,
    provenance_conflict: bool = False,
) -> dict[str, int]:
    """Adapt physical permits from transport certainty, never visual acceptance."""
    _, _, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        data = _load_generation_permits(root)
        if transport_error or uncertain_outcome or provenance_conflict:
            data["cap"] = DEFAULT_GENERATION_PERMIT_CAP
            data["certain_completion_streak"] = 0
        elif certain_completed:
            data["certain_completion_streak"] = int(data["certain_completion_streak"]) + 1
            if (
                data["certain_completion_streak"] >= PERMIT_PROMOTION_STREAK
                and int(data["cap"]) < MAX_GENERATION_PERMITS
            ):
                data["cap"] = int(data["cap"]) + 1
                data["certain_completion_streak"] = 0
        atomic_json(_permit_path(root), data)
        return {
            "generation_permit_cap": int(data["cap"]),
            "certain_completion_streak": int(data["certain_completion_streak"]),
        }


def initialize_pilot_review(
    project_id: str,
    shots: list[dict[str, Any]],
    *,
    pilot_beat_ids: list[str],
    baseline_metadata_files: list[Path] | None = None,
    required_gates: tuple[str, ...] = DEFAULT_REVIEW_GATES,
    free_space_reserve: int = DEFAULT_FREE_SPACE_RESERVE,
) -> dict[str, Any]:
    """Create an isolated, non-resettable pilot review manifest.

    Existing selected pixels are only fingerprinted; they are never replaced or
    copied as part of initialization. Small policy/manifest inputs may be copied
    into the runtime evidence directory, once, with hash verification.
    """
    manifest_path, ledger_path, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        if manifest_path.exists():
            raise ValueError("pilot review is already initialized; reset is not permitted")
        ordered = sorted(
            shots,
            key=lambda shot: (shot.get("beat_order") or 0, str(shot.get("id") or "")),
        )
        beat_ids = [str(shot.get("id") or "") for shot in ordered]
        if not beat_ids or any(not beat_id for beat_id in beat_ids):
            raise ValueError("pilot review requires non-empty beat ids")
        if len(set(beat_ids)) != len(beat_ids):
            raise ValueError("pilot review requires distinct beat ids")
        pilot = [str(value) for value in pilot_beat_ids]
        if not pilot or len(set(pilot)) != len(pilot) or not set(pilot).issubset(beat_ids):
            raise ValueError("pilot beats must be a non-empty distinct subset of review beats")
        if not required_gates or len(set(required_gates)) != len(required_gates):
            raise ValueError("required review gates must be distinct and non-empty")

        assets = assets_dir(project_id)
        metadata = []
        for source in baseline_metadata_files or []:
            metadata.append(
                _copy_once(
                    Path(source),
                    root / "baseline_metadata" / Path(source).name,
                    free_space_reserve=free_space_reserve,
                )
            )
        created = utc_now()
        beats = []
        for shot in ordered:
            beat_id = str(shot["id"])
            baseline = _image_info(_selected(assets, beat_id))
            beats.append(
                {
                    "beat_id": beat_id,
                    "beat_order": shot.get("beat_order"),
                    "sequence_id": shot.get("sequence_id"),
                    "continuity_group": shot.get("continuity_group"),
                    "status": "pending",
                    "audit_status": "not_reviewed",
                    "baseline_path": baseline["path"],
                    "baseline_sha256": baseline["sha256"],
                    "baseline_bytes": baseline["bytes"],
                    "baseline_dimensions": baseline["dimensions"],
                    "attempts_by_run": {},
                    "candidates": [],
                    "error": None,
                }
            )
        checkpoint = {
            "schema_version": PILOT_SCHEMA_VERSION,
            "created_at": created,
            "updated_at": created,
            "phase": "pilot",
            "pilot_approved": False,
            "pilot_beat_ids": pilot,
            "required_gates": list(required_gates),
            "establishing_audit_complete": False,
            "baseline_metadata": metadata,
            "beats": beats,
        }
        atomic_json(manifest_path, checkpoint)
        _append_event(
            ledger_path,
            {
                "timestamp": created,
                "outcome": "pilot_review_initialized",
                "total": len(beats),
                "pilot_beats": pilot,
                "released": False,
            },
        )
        return checkpoint


def load_pilot_review(project_id: str) -> dict[str, Any]:
    """Load a pilot explicitly; reads never create or reset review state."""
    manifest_path, _, _ = _pilot_paths(project_id)
    if not manifest_path.exists():
        raise ValueError("initialize the pilot review explicitly before reading it")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def pilot_review_summary(checkpoint: dict[str, Any]) -> dict[str, Any]:
    beats = list(checkpoint.get("beats") or [])
    audit_counts: dict[str, int] = {}
    for item in beats:
        status = str(item.get("audit_status") or "not_reviewed")
        audit_counts[status] = audit_counts.get(status, 0) + 1
    return {
        "phase": checkpoint.get("phase"),
        "pilot_approved": bool(checkpoint.get("pilot_approved")),
        "establishing_audit_complete": bool(checkpoint.get("establishing_audit_complete")),
        "total": len(beats),
        "audit_counts": audit_counts,
        "candidates_generated": sum(len(item.get("candidates") or []) for item in beats),
        "diagnostic_pilot": diagnostic_pilot_status(checkpoint),
        "repair_experiment": repair_experiment_status(checkpoint),
    }


def diagnostic_pilot_status(checkpoint: dict[str, Any]) -> dict[str, Any] | None:
    """Return the immutable-epoch pilot result used to gate future claims."""
    strategy = checkpoint.get("diagnostic_strategy")
    if not isinstance(strategy, dict):
        return None
    epoch = _parse_utc(str(strategy.get("strategy_epoch") or ""))
    sample_size = int(strategy.get("sample_size") or 24)
    minimum_pass_rate = float(strategy.get("minimum_pass_rate") or 0.5)
    verdicts = [
        candidate.get("verdict")
        for item in checkpoint.get("beats") or []
        for candidate in item.get("candidates") or []
        if candidate.get("verdict") in PILOT_VERDICTS
        and candidate.get("reviewed_at")
        and _parse_utc(candidate["reviewed_at"]) >= epoch
    ]
    pass_count = verdicts.count("pass")
    adjudicated = len(verdicts)
    pass_rate = pass_count / adjudicated if adjudicated else None
    checkpoint_reached = adjudicated >= sample_size
    claims_allowed = not checkpoint_reached or pass_rate >= minimum_pass_rate
    return {
        "strategy_epoch": strategy["strategy_epoch"],
        "sample_size": sample_size,
        "minimum_pass_rate": minimum_pass_rate,
        "max_claims_per_shard": int(strategy.get("max_claims_per_shard") or 1),
        "adjudicated": adjudicated,
        "pass": pass_count,
        "fail": verdicts.count("fail"),
        "hold": verdicts.count("hold"),
        "pass_rate": pass_rate,
        "checkpoint_reached": checkpoint_reached,
        "claims_allowed": claims_allowed,
    }


def configure_diagnostic_pilot(
    project_id: str,
    *,
    strategy_epoch: str,
    sample_size: int = 24,
    minimum_pass_rate: float = 0.5,
    max_claims_per_shard: int = 1,
) -> dict[str, Any]:
    """Enable a measured failure-specific generation strategy without resetting evidence."""
    epoch = _parse_utc(strategy_epoch).isoformat()
    if sample_size < 1:
        raise ValueError("diagnostic pilot sample size must be positive")
    if not 0 <= minimum_pass_rate <= 1:
        raise ValueError("diagnostic pilot pass rate must be between zero and one")
    if not 1 <= max_claims_per_shard <= MAX_CANDIDATE_LANES_PER_SHARD:
        raise ValueError("diagnostic pilot shard claim limit must be between one and three")
    _, ledger_path, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        if checkpoint.get("diagnostic_strategy"):
            raise ValueError("diagnostic pilot strategy is immutable once configured")
        strategy = {
            "strategy_epoch": epoch,
            "sample_size": sample_size,
            "minimum_pass_rate": minimum_pass_rate,
            "max_claims_per_shard": max_claims_per_shard,
        }
        checkpoint["diagnostic_strategy"] = strategy
        _save_pilot(project_id, checkpoint)
        _append_event(
            ledger_path,
            {"timestamp": utc_now(), "outcome": "diagnostic_pilot_configured", **strategy},
        )
        return checkpoint


def _validate_repair_experiment(checkpoint: dict[str, Any]) -> dict[str, Any] | None:
    """Validate the optional fixed-cohort repair experiment, failing closed."""
    config = checkpoint.get("repair_experiment")
    if config is None:
        return None
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("repair experiment requires schema_version 1")
    for name in ("experiment_id", "run_id_prefix", "method"):
        if not isinstance(config.get(name), str) or not config[name].strip():
            raise ValueError(f"repair experiment requires non-empty {name}")
    if config.get("state") not in {"active", "stopped"}:
        raise ValueError("repair experiment state must be active or stopped")
    allowed = config.get("allowed_beat_ids")
    known = {str(item.get("beat_id") or "") for item in checkpoint.get("beats") or []}
    if (
        not isinstance(allowed, list)
        or not allowed
        or any(not isinstance(value, str) or not value.strip() for value in allowed)
        or len(set(allowed)) != len(allowed)
        or any(value not in known for value in allowed)
    ):
        raise ValueError("repair experiment requires ordered, unique known allowed_beat_ids")
    for name in ("max_candidates", "max_active_reservations"):
        if type(config.get(name)) is not int or config[name] < 1:
            raise ValueError(f"repair experiment requires positive integer {name}")
    if config["max_candidates"] > len(allowed):
        raise ValueError("repair experiment budget exceeds its fixed beat cohort")
    for name in ("stop_on_failure", "require_preceding_adjudication"):
        if type(config.get(name)) is not bool:
            raise ValueError(f"repair experiment requires boolean {name}")
    blocked = config.get("blocked_beats", {})
    if (
        not isinstance(blocked, dict)
        or any(
            beat_id not in set(allowed)
            or not isinstance(reason, str)
            or not reason.strip()
            for beat_id, reason in blocked.items()
        )
    ):
        raise ValueError("repair experiment blocked_beats must map cohort beat ids to reasons")
    return config


def _repair_experiment_attempts(
    checkpoint: dict[str, Any], config: dict[str, Any]
) -> list[tuple[dict[str, Any], str, dict[str, Any]]]:
    return [
        (item, run_id, attempt)
        for item in checkpoint.get("beats") or []
        for run_id, attempt in (item.get("attempts_by_run") or {}).items()
        if attempt.get("experiment_id") == config["experiment_id"]
    ]


def _stop_repair_experiment(
    checkpoint: dict[str, Any], config: dict[str, Any], reason: str
) -> None:
    stamp = utc_now()
    config.update(state="stopped", stopped_at=stamp, stop_reason=reason)
    checkpoint.setdefault("repair_experiment_history", {})[config["experiment_id"]] = {
        "method": config["method"],
        "state": "stopped",
        "stopped_at": stamp,
        "stop_reason": reason,
    }


def _refresh_repair_experiment(checkpoint: dict[str, Any]) -> dict[str, Any] | None:
    config = _validate_repair_experiment(checkpoint)
    if config is None or config["state"] == "stopped":
        return config
    history = (checkpoint.get("repair_experiment_history") or {}).get(
        config["experiment_id"], {}
    )
    if history.get("state") == "stopped":
        config.update(
            state="stopped",
            stopped_at=history.get("stopped_at"),
            stop_reason=history.get("stop_reason"),
        )
        return config
    attempts = _repair_experiment_attempts(checkpoint, config)
    reason = None
    if config["stop_on_failure"]:
        for item, run_id, attempt in attempts:
            if attempt.get("state") == "failed" or attempt.get("generation_status") in {
                "failed",
                "uncertain",
            }:
                reason = f"beat {item['beat_id']}: tool failure or uncertain generation"
                break
            if any(
                candidate.get("run_id") == run_id
                and candidate.get("verdict") in {"fail", "hold"}
                for candidate in item.get("candidates") or []
            ):
                reason = f"beat {item['beat_id']}: failed or held central review"
                break
    if (
        reason is None
        and len(attempts) >= config["max_candidates"]
        and all(attempt.get("state") != "reserved" for _, _, attempt in attempts)
    ):
        reason = "candidate reservation budget exhausted"
    if reason:
        _stop_repair_experiment(checkpoint, config, reason)
    return config


def _repair_experiment_gate(
    checkpoint: dict[str, Any], run_id: str, beat_id: str | None = None, *, permit: bool = False
) -> dict[str, Any] | None:
    """Authorize one fixed-cohort reservation or its single generation call."""
    config = _refresh_repair_experiment(checkpoint)
    if config is None:
        return None
    if config["state"] != "active":
        raise ValueError("repair experiment blocked: stopped; a new experiment id is required")
    if not run_id.startswith(config["run_id_prefix"]):
        raise ValueError("repair experiment blocked: unrelated run_id prefix")
    attempts = _repair_experiment_attempts(checkpoint, config)
    if permit:
        reason = (config.get("blocked_beats") or {}).get(str(beat_id))
        if reason:
            raise ValueError(f"repair experiment blocked: beat {beat_id} is not ready: {reason}")
        item = _pilot_item(checkpoint, str(beat_id))
        attempt = (item.get("attempts_by_run") or {}).get(run_id, {})
        if (
            beat_id not in config["allowed_beat_ids"]
            or attempt.get("experiment_id") != config["experiment_id"]
            or attempt.get("experiment_method") != config["method"]
        ):
            raise ValueError("repair experiment blocked: reservation is outside this experiment")
        if attempt.get("generation_status"):
            raise ValueError("repair experiment blocked: generation already observed for reservation")
        return config
    if len(attempts) >= config["max_candidates"]:
        raise ValueError("repair experiment blocked: candidate reservation budget exhausted")
    active = sum(
        attempt.get("state") == "reserved"
        for item in checkpoint.get("beats") or []
        for attempt in (item.get("attempts_by_run") or {}).values()
    )
    if active >= config["max_active_reservations"]:
        raise ValueError("repair experiment blocked: active reservation limit reached")
    expected = config["allowed_beat_ids"][len(attempts)]
    if beat_id is not None and beat_id != expected:
        raise ValueError(f"repair experiment blocked: next fixed-cohort beat is {expected}")
    reason = (config.get("blocked_beats") or {}).get(expected)
    if reason:
        raise ValueError(f"repair experiment blocked: beat {expected} is not ready: {reason}")
    if config["require_preceding_adjudication"]:
        for prior in config["allowed_beat_ids"][: len(attempts)]:
            matches = [row for row in attempts if row[0].get("beat_id") == prior]
            if len(matches) != 1:
                raise ValueError("repair experiment blocked: fixed-cohort reservation mismatch")
            item, owner, attempt = matches[0]
            passed = [
                candidate
                for candidate in item.get("candidates") or []
                if candidate.get("run_id") == owner
                and candidate.get("verdict") == "pass"
                and candidate.get("released") is True
            ]
            if attempt.get("state") != "reviewed" or len(passed) != 1 or item.get("status") != "complete":
                raise ValueError(f"repair experiment blocked: beat {prior} awaits full pass and release")
    return config


def _repair_experiment_metadata(config: dict[str, Any] | None) -> dict[str, str]:
    if config is None:
        return {}
    return {"experiment_id": config["experiment_id"], "experiment_method": config["method"]}


def _reservation_experiment_metadata(reservation: dict[str, Any]) -> dict[str, str]:
    experiment_id = reservation.get("experiment_id")
    method = reservation.get("experiment_method")
    if not experiment_id:
        return {}
    return {"experiment_id": str(experiment_id), "experiment_method": str(method or "")}


def configure_repair_experiment(
    project_id: str,
    *,
    experiment_id: str,
    allowed_beat_ids: list[str],
    run_id_prefix: str,
    method: str,
    max_candidates: int,
    max_active_reservations: int = 1,
    stop_on_failure: bool = True,
    require_preceding_adjudication: bool = True,
    blocked_beats: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Install a fail-closed, bounded repair experiment without resetting evidence."""
    _, ledger_path, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        existing = checkpoint.get("repair_experiment")
        if isinstance(existing, dict) and existing.get("state") == "active":
            raise ValueError("an active repair experiment is immutable")
        if isinstance(existing, dict) and existing.get("experiment_id") == experiment_id:
            raise ValueError("a stopped repair experiment id cannot be reopened")
        config = {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "state": "active",
            "allowed_beat_ids": list(allowed_beat_ids),
            "max_candidates": max_candidates,
            "max_active_reservations": max_active_reservations,
            "run_id_prefix": run_id_prefix,
            "method": method,
            "stop_on_failure": stop_on_failure,
            "require_preceding_adjudication": require_preceding_adjudication,
            "blocked_beats": dict(blocked_beats or {}),
            "configured_at": utc_now(),
        }
        checkpoint["repair_experiment"] = config
        _validate_repair_experiment(checkpoint)
        _save_pilot(project_id, checkpoint)
        _append_event(
            ledger_path,
            {"timestamp": config["configured_at"], "outcome": "repair_experiment_configured", **config},
        )
        return checkpoint


def repair_experiment_status(checkpoint: dict[str, Any]) -> dict[str, Any] | None:
    """Return a read-only summary of the current bounded repair experiment."""
    config = _validate_repair_experiment(checkpoint)
    if config is None:
        return None
    attempts = _repair_experiment_attempts(checkpoint, config)
    return {
        **config,
        "reservations_used": len(attempts),
        "active_reservations": sum(row[2].get("state") == "reserved" for row in attempts),
    }


def _calibration_reference_records(
    records: list[dict[str, Any]], *, label: str
) -> list[dict[str, str]]:
    """Validate ordered, role-labelled reference provenance without copying files."""
    if not isinstance(records, list) or not records:
        raise ValueError(f"{label} must be a non-empty ordered list")
    validated: list[dict[str, str]] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"{label} entries must be objects")
        role = str(record.get("role") or "").strip()
        path = Path(str(record.get("path") or ""))
        digest = str(record.get("sha256") or "").strip().lower()
        if not role or not path.is_file() or len(digest) != 64:
            raise ValueError(f"{label} entries require role, existing path, and sha256")
        if sha256_file(path) != digest:
            raise ValueError(f"{label} reference hash changed: {path}")
        validated.append({"role": role, "path": str(path), "sha256": digest})
    return validated


def record_pilot_review_calibration(
    project_id: str,
    calibration_id: str,
    *,
    beat_id: str,
    candidate_path: Path,
    candidate_sha256: str,
    historical_reviews: list[dict[str, Any]],
    corrections: list[dict[str, Any]],
    gates: dict[str, str],
    gate_evidence: dict[str, str],
    supplied_references: list[dict[str, Any]],
    inspected_references: list[dict[str, Any]],
    confirmed_visible_defects: list[dict[str, str]],
    canonical_identity_approved: bool = False,
    intended_composition_preservation: bool = False,
) -> dict[str, Any]:
    """Append a correction and compute fail-closed single-defect eligibility."""
    calibration = _safe_evidence_component(calibration_id, label="calibration id")
    candidate = Path(candidate_path)
    digest = str(candidate_sha256 or "").strip().lower()
    if not candidate.is_file() or len(digest) != 64 or sha256_file(candidate) != digest:
        raise ValueError("calibration candidate path and sha256 must match immutable evidence")
    if set(gates) != set(DEFAULT_REVIEW_GATES):
        raise ValueError("calibration must contain exactly the required review gates")
    if any(value not in REVIEW_GATE_VALUES for value in gates.values()):
        raise ValueError("calibration gate values must be scalar review outcomes")
    if not isinstance(gate_evidence, dict) or any(
        key not in gates or not isinstance(value, str)
        for key, value in gate_evidence.items()
    ):
        raise ValueError("calibration gate evidence must be a string map for known gates")
    if not historical_reviews:
        raise ValueError("calibration requires immutable historical review evidence")
    verified_history = _calibration_reference_records(
        [dict(row, role=str(row.get("role") or "historical_review")) for row in historical_reviews],
        label="historical reviews",
    )
    if not corrections or any(
        not isinstance(row, dict)
        or not [str(value).strip() for value in row.get("fields") or [] if str(value).strip()]
        or not str(row.get("correction") or "").strip()
        for row in corrections
    ):
        raise ValueError("calibration corrections require fields and non-empty correction text")
    supplied = _calibration_reference_records(supplied_references, label="supplied references")
    inspected = _calibration_reference_records(inspected_references, label="inspected references")
    defects = [
        {"gate": str(row.get("gate") or "").strip(), "description": str(row.get("description") or "").strip()}
        for row in confirmed_visible_defects
        if isinstance(row, dict)
    ]
    if any(not row["gate"] or not row["description"] or row["gate"] not in gates for row in defects):
        raise ValueError("confirmed defects require a known gate and non-empty description")
    failed_gates = {key for key, value in gates.items() if value == "fail"}
    defect_gates = {row["gate"] for row in defects}
    all_other_gates_pass = all(
        value == "pass" for key, value in gates.items() if key not in defect_gates
    )
    identity_qualified = gates["identity"] == "pass" and canonical_identity_approved
    fully_verified = (
        len(defects) == 1
        and failed_gates == defect_gates
        and all_other_gates_pass
        and identity_qualified
    )
    _, ledger_path, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        item = _pilot_item(checkpoint, beat_id)
        if not any(
            Path(str(row.get("path") or "")) == candidate and row.get("sha256") == digest
            for row in item.get("candidates") or []
        ):
            raise ValueError("calibration candidate is not registered for this beat")
        output = root / "review_calibration" / f"{calibration}.json"
        if output.exists():
            raise ValueError("review calibration ids are immutable and cannot be reused")
        report = {
            "schema_version": 1,
            "calibration_id": calibration,
            "reviewed_at": utc_now(),
            "beat_id": beat_id,
            "candidate": {"path": str(candidate), "sha256": digest},
            "historical_reviews_verified": verified_history,
            "corrections": corrections,
            "gates": dict(gates),
            "gate_evidence": dict(gate_evidence),
            "reference_provenance": {"supplied": supplied, "inspected": inspected},
            "intended_composition_preservation": bool(intended_composition_preservation),
            "qualification": {
                "confirmed_visible_defect_count": len(defects),
                "confirmed_visible_defects": defects,
                "canonical_identity_approved": bool(canonical_identity_approved),
                "fully_verified_single_defect": fully_verified,
                "eligible_for_new_generation": fully_verified,
                "unresolved_gates": [
                    key for key, value in gates.items()
                    if key not in defect_gates and value != "pass"
                ],
            },
            "historical_reviews_overwritten": False,
            "manifest_or_candidate_outcomes_changed": False,
        }
        atomic_json(output, report)
        _append_event(
            ledger_path,
            {
                "timestamp": report["reviewed_at"],
                "outcome": "review_calibration_recorded",
                "beat_id": beat_id,
                "calibration_id": calibration,
                "report": str(output),
                "report_sha256": sha256_file(output),
                "eligible_for_new_generation": fully_verified,
            },
        )
        return report


def _pilot_item(checkpoint: dict[str, Any], beat_id: str) -> dict[str, Any]:
    try:
        return next(item for item in checkpoint.get("beats") or [] if item.get("beat_id") == beat_id)
    except StopIteration as exc:
        raise KeyError(f"Unknown pilot review beat: {beat_id}") from exc


def _save_pilot(project_id: str, checkpoint: dict[str, Any]) -> None:
    checkpoint["updated_at"] = utc_now()
    manifest_path, _, _ = _pilot_paths(project_id)
    atomic_json(manifest_path, checkpoint)


def reserve_pilot_candidate(project_id: str, beat_id: str, *, run_id: str) -> dict[str, Any]:
    """Reserve at most one candidate for this beat and review cycle."""
    _, ledger_path, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        experiment = _repair_experiment_gate(checkpoint, run_id, beat_id)
        item = _pilot_item(checkpoint, beat_id)
        attempts = item.setdefault("attempts_by_run", {})
        if run_id in attempts:
            raise ValueError("one candidate per beat per run: already reserved")
        if item.get("status") != "pending":
            raise ValueError("pilot beat is not pending")
        if _pilot_claim_blocked(item):
            raise ValueError("beat already has an active reservation or unresolved pass/hold")
        stamp = utc_now()
        attempts[run_id] = {
            "state": "reserved",
            "reserved_at": stamp,
            **_repair_experiment_metadata(experiment),
        }
        _save_pilot(project_id, checkpoint)
        _append_event(
            ledger_path,
            {
                "timestamp": stamp,
                "beat_id": beat_id,
                "run_id": run_id,
                "outcome": "reserved",
                **_repair_experiment_metadata(experiment),
            },
        )
        return checkpoint


def _active_pilot_reservation(item: dict[str, Any]) -> bool:
    return any(
        attempt.get("state") == "reserved"
        for attempt in (item.get("attempts_by_run") or {}).values()
    )


def _pilot_unreleased_pass_or_hold(item: dict[str, Any]) -> bool:
    return any(
        candidate.get("verdict") in {"pass", "hold"} and not candidate.get("released")
        for candidate in item.get("candidates") or []
    )


def _pilot_claim_blocked(item: dict[str, Any]) -> bool:
    return _active_pilot_reservation(item) or _pilot_unreleased_pass_or_hold(item)


def _pilot_claim_compatible(
    item: dict[str, Any],
    chosen: list[dict[str, Any]],
    active: list[dict[str, Any]],
) -> bool:
    """Keep neighboring and same-sequence work out of concurrent creation lanes."""
    order = int(item.get("beat_order") or 0)
    sequence = item.get("sequence_id")
    continuity_group = item.get("continuity_group")
    for other in [*chosen, *active]:
        other_order = int(other.get("beat_order") or 0)
        if abs(order - other_order) <= 1:
            return False
        if sequence and sequence == other.get("sequence_id"):
            return False
        if continuity_group and continuity_group == other.get("continuity_group"):
            return False
    return True


def _pilot_retry_sort_key(item: dict[str, Any]) -> tuple[str, int, str]:
    attempts = item.get("attempts_by_run") or {}
    reservation_times = [
        str(attempt.get("reserved_at") or "")
        for attempt in attempts.values()
        if attempt.get("reserved_at")
    ]
    timestamp = str(
        item.get("last_attempt_at")
        or (item.get("error") or {}).get("timestamp")
        or (max(reservation_times) if reservation_times else "")
    )
    return timestamp, int(item.get("beat_order") or 0), str(item.get("beat_id") or "")


def _pilot_has_prior_attempt(item: dict[str, Any]) -> bool:
    if item.get("candidates"):
        return True
    return bool(item.get("attempts_by_run"))


def select_pilot_candidate_claims(
    checkpoint: dict[str, Any],
    *,
    minimum_order: int,
    maximum_order: int,
    count: int = 3,
    retry_count: int = DEFAULT_RETRY_LANES_PER_SHARD,
) -> list[tuple[dict[str, Any], str]]:
    """Choose a failure-first candidate batch inside one coordinator shard.

    Active reservations are excluded. If any eligible retry exists in the
    shard, claim only the oldest compatible retries and leave fresh beats
    untouched until that retry backlog is empty. ``retry_count`` remains part
    of the public API for compatibility with already-scheduled coordinators,
    but it no longer limits a retry batch. Selection is pure;
    :func:`claim_pilot_candidates` owns the atomic state mutation.
    """
    if minimum_order < 1 or maximum_order < minimum_order:
        raise ValueError("claim range must be a positive ordered interval")
    if not 1 <= count <= MAX_CANDIDATE_LANES_PER_SHARD:
        raise ValueError("candidate claim count must be between 1 and 3")
    if retry_count < 0 or retry_count > count:
        raise ValueError("retry count must be between zero and the claim count")

    active = [
        item for item in checkpoint.get("beats") or [] if _active_pilot_reservation(item)
    ]
    eligible = [
        item
        for item in checkpoint.get("beats") or []
        if minimum_order <= int(item.get("beat_order") or 0) <= maximum_order
        and item.get("status") == "pending"
        and not _pilot_claim_blocked(item)
        and _pilot_claim_compatible(item, [], active)
    ]
    retries = sorted(
        (item for item in eligible if _pilot_has_prior_attempt(item)),
        key=_pilot_retry_sort_key,
    )
    fresh = sorted(
        (item for item in eligible if not _pilot_has_prior_attempt(item)),
        key=lambda item: (int(item.get("beat_order") or 0), str(item.get("beat_id") or "")),
    )

    selected: list[tuple[dict[str, Any], str]] = []
    selected_ids: set[str] = set()

    def take(pool: list[dict[str, Any]], kind: str, target: int) -> None:
        for item in pool:
            if sum(1 for _, selected_kind in selected if selected_kind == kind) >= target:
                break
            beat_id = str(item.get("beat_id") or "")
            if beat_id in selected_ids or not _pilot_claim_compatible(
                item, [entry for entry, _ in selected], active
            ):
                continue
            selected.append((item, kind))
            selected_ids.add(beat_id)

    if retries:
        take(retries, "retry", count)
        return selected

    take(fresh, "forward", count)
    return selected


def claim_pilot_candidates(
    project_id: str,
    *,
    run_id: str,
    minimum_order: int,
    maximum_order: int,
    count: int = 3,
    retry_count: int = DEFAULT_RETRY_LANES_PER_SHARD,
    shard: str | None = None,
    lane_ids: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Atomically reserve one shard-local, completion-first worker batch."""
    _, ledger_path, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        experiment = _repair_experiment_gate(checkpoint, run_id)
        if experiment:
            if count != 1:
                raise ValueError("repair experiment claims require count 1")
            if not lane_ids or len(lane_ids) != 1:
                raise ValueError("repair experiment claims require exactly one lane id")
            expected = experiment["allowed_beat_ids"][
                len(_repair_experiment_attempts(checkpoint, experiment))
            ]
            expected_item = _pilot_item(checkpoint, expected)
            order = int(expected_item.get("beat_order") or 0)
            if not minimum_order <= order <= maximum_order:
                raise ValueError(f"repair experiment blocked: next fixed-cohort beat is {expected}")
        diagnostic = diagnostic_pilot_status(checkpoint)
        if diagnostic:
            if count > diagnostic["max_claims_per_shard"]:
                raise ValueError("candidate claim exceeds diagnostic pilot shard limit")
            if not diagnostic["claims_allowed"]:
                return checkpoint, []
        if not str(shard or "").strip():
            raise ValueError("candidate claim requires an immutable shard/owner id")
        lanes = [str(value or "").strip() for value in (lane_ids or [])]
        if lanes and (
            len(lanes) != count
            or len(set(lanes)) != len(lanes)
            or any(not lane for lane in lanes)
        ):
            raise ValueError("lane_ids must contain one unique lane for every requested claim")
        active = [
            item for item in checkpoint.get("beats") or [] if _active_pilot_reservation(item)
        ]
        active_owners = {
            str(attempt.get("shard"))
            for item in active
            for attempt in (item.get("attempts_by_run") or {}).values()
            if attempt.get("state") == "reserved" and attempt.get("shard")
        }
        if any(
            minimum_order <= int(item.get("beat_order") or 0) <= maximum_order
            for item in active
        ):
            return checkpoint, []
        if shard in active_owners:
            return checkpoint, []
        if shard not in active_owners and len(active_owners) >= MAX_ACTIVE_SHARD_OWNERS:
            return checkpoint, []
        if len(active) + count > MAX_ACTIVE_RESERVED_BEATS:
            return checkpoint, []
        if experiment:
            expected = experiment["allowed_beat_ids"][
                len(_repair_experiment_attempts(checkpoint, experiment))
            ]
            item = _pilot_item(checkpoint, expected)
            if item.get("status") != "pending" or _pilot_claim_blocked(item):
                raise ValueError("repair experiment fixed-cohort beat is not claimable")
            selected = [(item, "experiment")]
        else:
            selected = select_pilot_candidate_claims(
                checkpoint,
                minimum_order=minimum_order,
                maximum_order=maximum_order,
                count=count,
                retry_count=retry_count,
            )
        stamp = utc_now()
        claimed: list[dict[str, str]] = []
        for index, (item, kind) in enumerate(selected):
            attempts = item.setdefault("attempts_by_run", {})
            if run_id in attempts:
                raise ValueError("one candidate per beat per run: already reserved")
            attempts[run_id] = {
                "state": "reserved",
                "reserved_at": stamp,
                "selection_kind": kind,
                "shard": shard,
                "lane_id": lanes[index] if lanes else None,
                **_repair_experiment_metadata(experiment),
            }
            claimed.append(
                {
                    "beat_id": str(item["beat_id"]),
                    "kind": kind,
                    **({"lane_id": lanes[index]} if lanes else {}),
                }
            )
        if claimed:
            _save_pilot(project_id, checkpoint)
            by_id = {str(item["beat_id"]): item for item, _ in selected}
            for entry in sorted(
                claimed,
                key=lambda value: (
                    int(by_id[value["beat_id"]].get("beat_order") or 0),
                    value["beat_id"],
                ),
            ):
                _append_event(
                    ledger_path,
                    {
                        "timestamp": stamp,
                        "beat_id": entry["beat_id"],
                        "run_id": run_id,
                        "outcome": "reserved",
                        "selection_kind": entry["kind"],
                        "shard": shard,
                        "lane_id": entry.get("lane_id"),
                        "order_range": [minimum_order, maximum_order],
                        **_repair_experiment_metadata(experiment),
                    },
                )
        return checkpoint, claimed


def _validate_generation_provenance(
    *,
    beat_id: str,
    run_id: str,
    candidate: bytes,
    report: dict[str, Any],
    reservation: dict[str, Any],
) -> None:
    """Reject uncertain, cache-scanned, cross-run, or cross-lane raster recovery."""
    lane_id = reservation.get("lane_id")
    if not lane_id:
        return
    provenance = report.get("generation_provenance")
    if not isinstance(provenance, dict):
        raise ValueError("durable-lane candidate requires generation_provenance")
    required = {
        "run_id": run_id,
        "beat": beat_id,
        "lane_id": lane_id,
        "tool_status": "completed",
        "explicit_tool_result": True,
        "recovered_by_directory_scan": False,
    }
    for key, expected in required.items():
        if provenance.get(key) != expected:
            raise ValueError(f"invalid generation provenance field: {key}")
    source_path = Path(str(provenance.get("tool_result_path") or ""))
    if not source_path.is_file():
        raise ValueError("explicit ImageGen result path is missing")
    digest = sha256_bytes(candidate)
    if sha256_file(source_path) != digest:
        raise ValueError("explicit ImageGen result does not match staged candidate")
    if provenance.get("tool_result_sha256") != digest:
        raise ValueError("provenance digest does not match staged candidate")


def _duplicate_staged_beats(root: Path, *, beat_id: str, digest: str) -> set[str]:
    duplicates: set[str] = set()
    staging = root / "worker_staging"
    if not staging.is_dir():
        return duplicates
    for report_path in staging.glob("*/*.worker.json"):
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        other_beat = str(report.get("beat_id") or "")
        if other_beat and other_beat != beat_id and report.get("candidate_sha256") == digest:
            duplicates.add(other_beat)
    return duplicates


def _validate_candidate_uniqueness(
    checkpoint: dict[str, Any], root: Path, *, beat_id: str, digest: str
) -> None:
    registered = {
        str(item.get("beat_id") or "")
        for item in checkpoint.get("beats") or []
        if item.get("beat_id") != beat_id
        and any(candidate.get("sha256") == digest for candidate in item.get("candidates") or [])
    }
    staged = _duplicate_staged_beats(root, beat_id=beat_id, digest=digest)
    if registered or staged:
        conflicts = ", ".join(sorted(registered | staged))
        raise ValueError(f"candidate raster duplicates a different beat: {conflicts}")


def stage_pilot_worker_result(
    project_id: str,
    beat_id: str,
    candidate: bytes,
    report: dict[str, Any],
    *,
    run_id: str,
    free_space_reserve: int = DEFAULT_FREE_SPACE_RESERVE,
) -> dict[str, Any]:
    """Persist a worker result centrally without mutating review or release state."""
    _, _, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        item = _pilot_item(checkpoint, beat_id)
        reservation = (item.get("attempts_by_run") or {}).get(run_id)
        if not reservation or reservation.get("state") != "reserved":
            raise ValueError("worker staging requires a unique active reservation")
        if report.get("beat_id") != beat_id or report.get("run_id") != run_id:
            raise ValueError("worker report identity does not match reservation")
        diagnostic = checkpoint.get("diagnostic_strategy")
        if diagnostic:
            if report.get("strategy_epoch") != diagnostic.get("strategy_epoch"):
                raise ValueError("worker report strategy epoch does not match diagnostic pilot")
            primary = report.get("primary_failure_category")
            secondary = report.get("secondary_failure_categories")
            if primary not in DIAGNOSTIC_FAILURE_CATEGORIES:
                raise ValueError("worker report requires one valid primary failure category")
            if not isinstance(secondary, list) or any(
                value not in DIAGNOSTIC_FAILURE_CATEGORIES or value == primary
                for value in secondary
            ):
                raise ValueError("worker report secondary failure categories are invalid")
            for field in (
                "prior_failure_summary",
                "prompt_delta",
                "reference_strategy",
                "sequence_anchor",
            ):
                if not isinstance(report.get(field), str) or not report[field].strip():
                    raise ValueError(f"worker report requires non-empty {field}")
            invariants = report.get("invariants_preserved")
            if not isinstance(invariants, list) or not invariants or any(
                not isinstance(value, str) or not value.strip() for value in invariants
            ):
                raise ValueError("worker report requires non-empty invariants_preserved")
        _validate_generation_provenance(
            beat_id=beat_id,
            run_id=run_id,
            candidate=candidate,
            report=report,
            reservation=reservation,
        )
        info = _candidate_evidence_info(candidate)
        raster_path, report_path = _worker_staging_paths(root, run_id, beat_id)
        raster_path.parent.mkdir(parents=True, exist_ok=True)
        if raster_path.exists() or report_path.exists():
            raise ValueError("worker staging evidence is immutable")
        if shutil.disk_usage(raster_path.parent).free < len(candidate) + free_space_reserve:
            raise ValueError("insufficient free space for central worker staging")
        atomic_bytes(raster_path, candidate)
        saved = _candidate_evidence_info(raster_path.read_bytes())
        if saved["sha256"] != info["sha256"] or saved["dimensions"] != info["dimensions"]:
            raise OSError("central worker raster verification failed")
        staged_report = dict(report)
        staged_report.update(
            candidate_path=str(raster_path),
            candidate_sha256=info["sha256"],
            candidate_dimensions=info["dimensions"],
            candidate_aspect_valid=info["aspect_valid"],
            staged_at=utc_now(),
        )
        atomic_json(report_path, staged_report)
        return {"candidate": str(raster_path), "report": str(report_path), **info}


def record_pilot_candidate_failure(
    project_id: str,
    beat_id: str,
    *,
    run_id: str,
    stage: str,
    error: str,
) -> dict[str, Any]:
    """Close one reserved attempt as a detailed failure while keeping it pending."""
    detail = str(error or "").strip()
    if not detail:
        raise ValueError("pilot failure requires non-empty complete error detail")
    _, ledger_path, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        item = _pilot_item(checkpoint, beat_id)
        attempt = (item.get("attempts_by_run") or {}).get(run_id)
        if not attempt or attempt.get("state") != "reserved":
            raise ValueError("pilot failure requires an active reservation")
        stamp = utc_now()
        attempt.update(state="failed", failed_at=stamp)
        item.update(
            audit_status="repair_pending",
            last_attempt_run=run_id,
            error={"stage": str(stage or "generation"), "message": detail, "timestamp": stamp},
        )
        _refresh_repair_experiment(checkpoint)
        _save_pilot(project_id, checkpoint)
        _append_event(
            ledger_path,
            {
                "timestamp": stamp,
                "beat_id": beat_id,
                "run_id": run_id,
                "outcome": "attempt_failed_pending",
                "stage": str(stage or "generation"),
                "candidate_created": False,
                "error": detail,
            },
        )
        return checkpoint


def recover_stale_pilot_reservations(
    project_id: str,
    *,
    now: str | None = None,
    stale_after_seconds: int = STALE_RESERVATION_SECONDS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Plan recovery from central staging and fail stale reservations with no evidence.

    Complete staged results are returned read-only for the coordinator to validate and
    finalize through the normal registration path. Missing or incomplete evidence is
    failed under the process lock so the beat returns to the retry queue.
    """
    if stale_after_seconds <= 0:
        raise ValueError("stale reservation age must be positive")
    _, ledger_path, root = _pilot_paths(project_id)
    reference = datetime.fromisoformat((now or utc_now()).replace("Z", "+00:00"))
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    recoverable: list[dict[str, Any]] = []
    failed_events: list[dict[str, Any]] = []
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        for item in sorted(
            checkpoint.get("beats") or [],
            key=lambda value: (int(value.get("beat_order") or 0), str(value.get("beat_id") or "")),
        ):
            beat_id = str(item.get("beat_id") or "")
            for run_id, attempt in (item.get("attempts_by_run") or {}).items():
                if attempt.get("state") != "reserved":
                    continue
                reserved_at = datetime.fromisoformat(
                    str(attempt.get("reserved_at") or "").replace("Z", "+00:00")
                )
                if reserved_at.tzinfo is None:
                    reserved_at = reserved_at.replace(tzinfo=timezone.utc)
                if (reference - reserved_at).total_seconds() < stale_after_seconds:
                    continue
                raster_path, report_path = _worker_staging_paths(root, run_id, beat_id)
                if raster_path.is_file() and report_path.is_file():
                    try:
                        report = json.loads(report_path.read_text(encoding="utf-8"))
                        raster = raster_path.read_bytes()
                        info = _candidate_evidence_info(raster)
                        _validate_generation_provenance(
                            beat_id=beat_id,
                            run_id=run_id,
                            candidate=raster,
                            report=report,
                            reservation=attempt,
                        )
                        identity_matches = (
                            report.get("beat_id") == beat_id
                            and report.get("run_id") == run_id
                            and report.get("candidate_sha256") == info["sha256"]
                            and report.get("candidate_dimensions") == info["dimensions"]
                        )
                    except (OSError, ValueError, json.JSONDecodeError):
                        identity_matches = False
                    if identity_matches:
                        recoverable.append(
                            {
                                "beat_id": beat_id,
                                "run_id": run_id,
                                "candidate": str(raster_path),
                                "report": str(report_path),
                                "sha256": info["sha256"],
                                "dimensions": info["dimensions"],
                            }
                        )
                        continue
                stamp = utc_now()
                attempt["state"] = "failed"
                attempt["failed_at"] = stamp
                item["audit_status"] = "repair_pending"
                item["last_attempt_run"] = run_id
                item["error"] = {
                    "stage": "stale_reservation_recovery",
                    "message": "central worker staging has no complete verified raster/report pair",
                    "timestamp": stamp,
                }
                failed_events.append(
                    {
                        "timestamp": stamp,
                        "beat_id": beat_id,
                        "run_id": run_id,
                        "outcome": "attempt_failed_pending",
                        "stage": "stale_reservation_recovery",
                        "candidate_created": False,
                        "error": item["error"]["message"],
                    }
                )
        if failed_events:
            _save_pilot(project_id, checkpoint)
            for event in failed_events:
                _append_event(ledger_path, event)
    return checkpoint, recoverable


def _expected_neighbor_ids(checkpoint: dict[str, Any], beat_id: str) -> set[str]:
    ordered = sorted(
        checkpoint.get("beats") or [],
        key=lambda item: (item.get("beat_order") or 0, str(item.get("beat_id") or "")),
    )
    position = next(index for index, item in enumerate(ordered) if item.get("beat_id") == beat_id)
    return {
        str(ordered[index]["beat_id"])
        for index in (position - 1, position + 1)
        if 0 <= index < len(ordered)
    }


def _failed_candidate_near_duplicate(
    item: dict[str, Any], candidate: bytes
) -> dict[str, Any] | None:
    """Detect a visually unchanged retry even when re-encoding changes its hash."""
    try:
        from PIL import Image, ImageChops, ImageStat

        with Image.open(io.BytesIO(candidate)) as image:
            current = image.convert("RGB")
            current_dimensions = current.size
            current.thumbnail((256, 256))
            for prior in reversed(item.get("candidates") or []):
                if prior.get("verdict") != "fail":
                    continue
                path = Path(str(prior.get("path") or ""))
                if not path.is_file():
                    continue
                with Image.open(path) as previous_image:
                    previous = previous_image.convert("RGB")
                    if previous.size != current_dimensions:
                        continue
                    previous.thumbnail((256, 256))
                    difference = ImageChops.difference(current, previous)
                    mean = sum(ImageStat.Stat(difference).mean) / 3
                    if mean <= FAILED_CANDIDATE_NEAR_DUPLICATE_MAE:
                        return {
                            "path": str(path),
                            "sha256": prior.get("sha256"),
                            "mean_absolute_rgb_difference": mean,
                        }
    except (OSError, ValueError):
        return None
    return None


def _validate_pilot_candidate_input(
    checkpoint: dict[str, Any],
    root: Path,
    *,
    beat_id: str,
    run_id: str,
    candidate: bytes,
    review: dict[str, Any],
) -> dict[str, Any]:
    """Validate complete reconciler evidence without changing durable state."""
    item = _pilot_item(checkpoint, beat_id)
    reservation = (item.get("attempts_by_run") or {}).get(run_id)
    if not reservation or reservation.get("state") != "reserved":
        raise ValueError("candidate requires a unique active reservation")
    if not isinstance(review, dict):
        raise ValueError("candidate review must be a JSON object")
    if review.get("beat_id") != beat_id or review.get("run_id") != run_id:
        raise ValueError("review identity does not match reservation")
    info = _candidate_evidence_info(candidate)
    if reservation.get("shard"):
        staged_raster, staged_report = _worker_staging_paths(root, run_id, beat_id)
        if not staged_raster.is_file() or not staged_report.is_file():
            raise ValueError("claimed candidate requires verified central worker staging")
        if sha256_file(staged_raster) != info["sha256"]:
            raise ValueError("claimed candidate does not match central worker staging")
        worker_report = json.loads(staged_report.read_text(encoding="utf-8"))
        _validate_generation_provenance(
            beat_id=beat_id,
            run_id=run_id,
            candidate=candidate,
            report=worker_report,
            reservation=reservation,
        )
    _validate_candidate_uniqueness(
        checkpoint, root, beat_id=beat_id, digest=info["sha256"]
    )
    if not isinstance(review.get("prompt"), str) or not review["prompt"].strip():
        raise ValueError("exact generation prompt is required in the prompt field")
    references = review.get("reference_records")
    if (
        not isinstance(references, list)
        or not references
        or any(
            not isinstance(record, dict)
            or not isinstance(record.get("role"), str)
            or not record["role"].strip()
            or not isinstance(record.get("path"), str)
            or not record["path"].strip()
            for record in references
        )
    ):
        raise ValueError("ordered role-labeled reference records are required")
    gates = review.get("gates")
    required_gates = set(checkpoint.get("required_gates") or [])
    if (
        not isinstance(gates, dict)
        or set(gates) != required_gates
        or any(
            not isinstance(value, str) or value not in REVIEW_GATE_VALUES
            for value in gates.values()
        )
    ):
        raise ValueError("every required review gate must be explicitly evaluated")
    evidence = review.get("gate_evidence", {})
    if evidence and (
        not isinstance(evidence, dict)
        or any(key not in required_gates for key in evidence)
        or any(not isinstance(value, str) for value in evidence.values())
    ):
        raise ValueError("gate evidence must be a string map separate from scalar gates")
    verdict = review.get("verdict")
    if verdict not in PILOT_VERDICTS:
        raise ValueError("review verdict must be pass, fail, or hold")
    near_duplicate = _failed_candidate_near_duplicate(item, candidate)
    if verdict in {"pass", "hold"} and near_duplicate:
        raise ValueError(
            "candidate is a near-duplicate of prior failed evidence: "
            f"{near_duplicate['path']} (mean absolute RGB difference "
            f"{near_duplicate['mean_absolute_rgb_difference']:.2f})"
        )
    if verdict == "pass" and any(value in {"fail", "uncertain"} for value in gates.values()):
        raise ValueError("cannot pass an uncertain or failed review gate")
    if verdict == "hold" and any(value == "fail" for value in gates.values()):
        raise ValueError("known failed gates require fail, not hold")
    neighbors = review.get("neighbors_inspected")
    if not isinstance(neighbors, list) or any(
        not isinstance(value, str) or not value.strip() for value in neighbors
    ):
        raise ValueError("neighbors_inspected must be a list of beat ids")
    if not _expected_neighbor_ids(checkpoint, beat_id).issubset(set(neighbors)):
        raise ValueError("both adjacent frames must be explicitly inspected")
    issues = review.get("issues", [])
    if issues and (
        not isinstance(issues, list)
        or any(not isinstance(issue, str) or not issue.strip() for issue in issues)
    ):
        raise ValueError("issues must be a list of non-empty strings")
    if verdict in {"fail", "hold"} and not issues:
        raise ValueError("failure or hold requires complete issue detail")
    if verdict in {"pass", "hold"} and not info["aspect_valid"]:
        raise ValueError("a wrong-aspect candidate may be evidence only; it cannot pass or hold")
    return {
        "item": item,
        "reservation": reservation,
        "info": info,
        "verdict": verdict,
    }


def validate_pilot_candidate(
    project_id: str,
    beat_id: str,
    candidate: bytes,
    review: dict[str, Any],
    *,
    run_id: str,
) -> dict[str, Any]:
    """Run the reconciler's complete candidate preflight without mutating state."""
    _, _, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        validated = _validate_pilot_candidate_input(
            checkpoint,
            root,
            beat_id=beat_id,
            run_id=run_id,
            candidate=candidate,
            review=review,
        )
        return {
            "valid": True,
            "beat_id": beat_id,
            "run_id": run_id,
            "lane_id": validated["reservation"].get("lane_id"),
            "verdict": validated["verdict"],
            "dimensions": validated["info"]["dimensions"],
            "sha256": validated["info"]["sha256"],
            "state_mutated": False,
        }


def register_pilot_candidate(
    project_id: str,
    beat_id: str,
    candidate: bytes,
    review: dict[str, Any],
    *,
    run_id: str,
    free_space_reserve: int = DEFAULT_FREE_SPACE_RESERVE,
) -> dict[str, Any]:
    """Save immutable candidate/review evidence without releasing it.

    A pass remains a staged pilot candidate. Release is a separate coordinator
    decision and is forbidden until the pilot is approved.
    """
    _, ledger_path, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        validated = _validate_pilot_candidate_input(
            checkpoint,
            root,
            beat_id=beat_id,
            run_id=run_id,
            candidate=candidate,
            review=review,
        )
        item = validated["item"]
        reservation = validated["reservation"]
        info = validated["info"]
        verdict = validated["verdict"]
        candidate_path = root / "candidates" / f"{beat_id}_{info['sha256'][:16]}.png"
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        staged_raster, _ = _worker_staging_paths(root, run_id, beat_id)
        if verdict == "fail" and reservation.get("shard"):
            _move_once(
                staged_raster,
                candidate_path,
                expected_sha256=info["sha256"],
            )
        elif candidate_path.exists():
            if sha256_file(candidate_path) != info["sha256"]:
                raise ValueError(f"refusing to overwrite different candidate evidence: {candidate_path}")
        else:
            if shutil.disk_usage(candidate_path.parent).free < len(candidate) + free_space_reserve:
                raise ValueError("insufficient free space for candidate evidence")
            atomic_bytes(candidate_path, candidate)
        report_path = candidate_path.with_suffix(".review.json")
        if report_path.exists():
            raise ValueError("candidate review evidence is immutable")
        atomic_json(report_path, review)
        report_sha256 = sha256_file(report_path)

        stamp = utc_now()
        item.setdefault("candidates", []).append(
            {
                "path": str(candidate_path),
                "sha256": info["sha256"],
                "dimensions": info["dimensions"],
                "aspect_valid": info["aspect_valid"],
                "report": str(report_path),
                "report_sha256": report_sha256,
                "verdict": verdict,
                "run_id": run_id,
                "lane_id": reservation.get("lane_id"),
                "released": False,
                "reviewed_at": stamp,
                **_reservation_experiment_metadata(reservation),
            }
        )
        reservation.update(state="reviewed", adjudicated_at=stamp)
        item["audit_status"] = {
            "pass": "pilot_candidate_passed",
            "hold": "pilot_review_pending",
            "fail": "repair_pending",
        }[verdict]
        item["last_attempt_run"] = run_id
        item["error"] = None if verdict == "pass" else {
            "stage": "candidate_validation",
            "message": "\n".join(str(issue) for issue in review.get("issues") or []),
            "timestamp": stamp,
        }
        _refresh_repair_experiment(checkpoint)
        _save_pilot(project_id, checkpoint)
        _append_event(
            ledger_path,
            {
                "timestamp": stamp,
                "beat_id": beat_id,
                "run_id": run_id,
                "outcome": f"candidate_{verdict}",
                "candidate": str(candidate_path),
                "sha256": info["sha256"],
                "dimensions": info["dimensions"],
                "report": str(report_path),
                "report_sha256": report_sha256,
                "released": False,
                **_reservation_experiment_metadata(reservation),
            },
        )
        return checkpoint


def verify_pilot_baseline(project_id: str) -> dict[str, Any]:
    """Prove that original selected images and copied metadata still match initialization."""
    checkpoint = load_pilot_review(project_id)
    changed_beats = []
    for item in checkpoint.get("beats") or []:
        path = Path(str(item.get("baseline_path") or ""))
        if not path.is_file() or sha256_file(path) != item.get("baseline_sha256"):
            changed_beats.append(item.get("beat_id"))
    changed_metadata = []
    for record in checkpoint.get("baseline_metadata") or []:
        path = Path(str(record.get("path") or ""))
        if not path.is_file() or sha256_file(path) != record.get("sha256"):
            changed_metadata.append(str(path))
    return {
        "original_images_checked": len(checkpoint.get("beats") or []),
        "changed_original_beats": changed_beats,
        "changed_original_metadata": changed_metadata,
        "original_baseline_unchanged": not changed_beats and not changed_metadata,
    }


def approve_pilot_review(project_id: str) -> dict[str, Any]:
    """Open production only after every declared pilot beat has an unambiguous pass."""
    _, ledger_path, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        pilot_ids = list(checkpoint.get("pilot_beat_ids") or [])
        incomplete = [
            beat_id
            for beat_id in pilot_ids
            if _pilot_item(checkpoint, beat_id).get("audit_status") != "pilot_candidate_passed"
        ]
        if incomplete:
            raise ValueError(f"pilot approval blocked by incomplete beats: {', '.join(incomplete)}")
        if verify_pilot_baseline(project_id)["original_baseline_unchanged"] is not True:
            raise ValueError("pilot approval blocked because the original baseline changed")
        checkpoint["pilot_approved"] = True
        checkpoint["phase"] = "production"
        stamp = utc_now()
        _save_pilot(project_id, checkpoint)
        _append_event(
            ledger_path,
            {"timestamp": stamp, "outcome": "pilot_approved", "released": False},
        )
        return checkpoint


def authorize_full_review(project_id: str, *, note: str) -> dict[str, Any]:
    """Record an explicit operator decision to begin the full ordered review.

    Authorization expands review scope; it never converts failed or uncertain
    candidate evidence into a pass. Release still requires a passed candidate,
    unchanged baseline, and a complete continuity group.
    """
    if not str(note).strip():
        raise ValueError("full review authorization requires a non-empty note")
    _, ledger_path, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        if checkpoint.get("full_authorized"):
            return checkpoint
        stamp = utc_now()
        checkpoint.update(
            phase="full",
            full_authorized=True,
            full_authorized_at=stamp,
            full_authorization_note=str(note).strip(),
            full_scope=len(checkpoint.get("beats") or []),
            selection_order="ascending",
            fresh_candidate_required=True,
        )
        _save_pilot(project_id, checkpoint)
        _append_event(
            ledger_path,
            {
                "timestamp": stamp,
                "outcome": "full_review_authorized",
                "scope": checkpoint["full_scope"],
                "selection_order": "ascending",
                "note": checkpoint["full_authorization_note"],
                "released": False,
            },
        )
        return checkpoint


def assert_pilot_release_allowed(checkpoint: dict[str, Any], beat_ids: list[str]) -> None:
    """Block release until pilot approval and complete scene-level candidate review."""
    authorized = (
        checkpoint.get("pilot_approved") and checkpoint.get("phase") == "production"
    ) or (
        checkpoint.get("full_authorized") and checkpoint.get("phase") == "full"
    )
    if not authorized:
        raise ValueError("candidate release is blocked until pilot approval or explicit full authorization")
    if not beat_ids:
        raise ValueError("release requires an explicit complete scene or continuity group")
    incomplete = [
        beat_id
        for beat_id in beat_ids
        if _pilot_item(checkpoint, beat_id).get("audit_status") != "pilot_candidate_passed"
    ]
    if incomplete:
        raise ValueError(f"incomplete-scene release is blocked: {', '.join(incomplete)}")


def release_review_candidates(
    project_id: str,
    beat_ids: list[str],
    *,
    run_id: str,
    free_space_reserve: int = DEFAULT_FREE_SPACE_RESERVE,
) -> dict[str, Any]:
    """Release reviewed candidates to the isolated review storyboard in order."""
    _, ledger_path, root = _pilot_paths(project_id)
    with _pilot_lock(root):
        checkpoint = load_pilot_review(project_id)
        ordered_ids = sorted(
            dict.fromkeys(str(beat_id) for beat_id in beat_ids),
            key=lambda beat_id: (
                _pilot_item(checkpoint, beat_id).get("beat_order") or 0,
                beat_id,
            ),
        )
        assert_pilot_release_allowed(checkpoint, ordered_ids)
        if verify_pilot_baseline(project_id)["original_baseline_unchanged"] is not True:
            raise ValueError("candidate release is blocked because the original baseline changed")

        prepared: list[tuple[dict[str, Any], dict[str, Any], Path, dict[str, Any]]] = []
        for beat_id in ordered_ids:
            item = _pilot_item(checkpoint, beat_id)
            matches = [
                candidate
                for candidate in item.get("candidates") or []
                if candidate.get("run_id") == run_id
                and candidate.get("verdict") == "pass"
                and not candidate.get("released")
            ]
            if len(matches) != 1:
                raise ValueError("release requires exactly one unreleased passed candidate per beat for this run")
            candidate = matches[0]
            source = Path(str(candidate.get("path") or ""))
            if not source.is_file() or sha256_file(source) != candidate.get("sha256"):
                raise ValueError("saved candidate hash changed after review")
            info = _candidate_evidence_info(source.read_bytes())
            if not info["aspect_valid"] or info["dimensions"] != candidate.get("dimensions"):
                raise ValueError("saved candidate dimensions or aspect changed after review")
            report_path = Path(str(candidate.get("report") or ""))
            if not report_path.is_file():
                raise ValueError("saved candidate review report is missing")
            report_digest = candidate.get("report_sha256")
            if report_digest and sha256_file(report_path) != report_digest:
                raise ValueError("saved candidate review report changed after review")
            if candidate.get("lane_id") and not report_digest:
                raise ValueError("durable-lane release requires an immutable review digest")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            gates = report.get("gates") or {}
            if report.get("verdict") != "pass" or any(
                gates.get(gate) != "pass" for gate in checkpoint.get("required_gates") or []
            ):
                raise ValueError("release requires every review gate to pass")
            prepared.append((item, candidate, source, info))

        for item, candidate, source, info in prepared:
            beat_id = str(item["beat_id"])
            baseline = Path(str(item["baseline_path"]))
            backup = root / "baseline_backups" / f"{beat_id}.png"
            _copy_once(baseline, backup, free_space_reserve=free_space_reserve)
            target = root / "storyboard" / f"{beat_id}.png"
            _copy_once(source, target, free_space_reserve=free_space_reserve)
            if sha256_file(target) != info["sha256"]:
                raise OSError("released image hash does not match reviewed candidate")
            stamp = utc_now()
            candidate.update(released=True, released_at=stamp)
            item.update(
                status="complete",
                audit_status="released",
                selected_review_path=str(target),
                saved_sha256=info["sha256"],
                dimensions=info["dimensions"],
                backup_path=str(backup),
                backup_sha256=sha256_file(backup),
            )
            _append_event(
                ledger_path,
                {
                    "timestamp": stamp,
                    "beat_id": beat_id,
                    "run_id": run_id,
                    "outcome": "released",
                    "saved_path": str(target),
                    "saved_sha256": info["sha256"],
                    "dimensions": info["dimensions"],
                    "original_unchanged": True,
                },
            )
        _refresh_repair_experiment(checkpoint)
        _save_pilot(project_id, checkpoint)
        return checkpoint
