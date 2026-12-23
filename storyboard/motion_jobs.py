"""Background motion jobs: one worker thread, state persisted per job, resumable after restart.

Video tasks take minutes and hosted requests time out, so the UI starts a job and polls it.
Jobs survive a server restart: queued or running jobs are re-queued on startup, and a beat
that was mid-render re-polls its provider task instead of paying for a new one.
"""
from __future__ import annotations

import json
import logging
import math
import os
import queue
import threading
import uuid
from pathlib import Path
from typing import Any

from storyboard.cost_audit import AuditPersistenceError, audit_scope, build_report, finish_run, start_run
from storyboard.generation_policy import atomic_json, utc_now
from storyboard.prepro_store import assets_dir, project_write_lock

log = logging.getLogger(__name__)
ACTIVE = ("queued", "running")
DEFAULT_MAX_USD = 25.0

_queue: "queue.Queue[tuple[str, str]]" = queue.Queue()
_worker: threading.Thread | None = None
_worker_guard = threading.Lock()
_cancelled: set[tuple[str, str]] = set()
_job_locks: dict[str, threading.Lock] = {}


def _jobs_dir(project_id: str) -> Path:
    path = assets_dir(project_id) / "motion" / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _job_path(project_id: str, job_id: str) -> Path:
    if not job_id.startswith("motion_") or not job_id[7:].isalnum():
        raise ValueError("Invalid job id.")
    return _jobs_dir(project_id) / f"{job_id}.json"


def env_max_usd() -> float:
    try:
        limit = float(os.environ.get("PREPRO_MOTION_MAX_USD_PER_RUN") or DEFAULT_MAX_USD)
        return limit if math.isfinite(limit) and limit >= 0 else 0.0
    except ValueError:
        return 0.0


def read_job(project_id: str, job_id: str) -> dict[str, Any]:
    path = _job_path(project_id, job_id)
    if not path.is_file():
        raise LookupError("Job not found.")
    return json.loads(path.read_text(encoding="utf-8"))


def _write(project_id: str, job: dict[str, Any]) -> dict[str, Any]:
    job["updated_at"] = utc_now()
    atomic_json(_job_path(project_id, job["job_id"]), job)
    return job


def _update(project_id: str, job_id: str, **fields: Any) -> dict[str, Any]:
    lock = _job_locks.setdefault(job_id, threading.Lock())
    with lock:
        job = read_job(project_id, job_id)
        job.update(fields)
        return _write(project_id, job)


def list_jobs(project_id: str, limit: int = 10) -> list[dict[str, Any]]:
    paths = sorted(_jobs_dir(project_id).glob("motion_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for path in paths[:limit]:
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return out


def active_job(project_id: str) -> dict[str, Any] | None:
    return next((j for j in list_jobs(project_id, 20) if j.get("status") in ACTIVE), None)


def create_job(project_id: str, beat_ids: list[str], *, overrides: dict[str, str] | None = None, notes: dict[str, str] | None = None,
               auto_approve: bool = False, max_usd: float | None = None, estimate_usd: float | None = None) -> dict[str, Any]:
    if max_usd is not None and (not math.isfinite(float(max_usd)) or float(max_usd) < 0):
        raise ValueError("Motion budget must be finite and nonnegative")
    cap = min(float(max_usd), env_max_usd()) if max_usd is not None else env_max_usd()
    job = {
        "job_id": "motion_" + uuid.uuid4().hex[:16],
        "project_id": project_id,
        "status": "queued",
        "beat_ids": list(beat_ids),
        "overrides": dict(overrides or {}),
        "notes": dict(notes or {}),
        "auto_approve": bool(auto_approve),
        "max_usd": cap,
        "estimate_usd": estimate_usd,
        "audit_run_id": None,
        "done": [],
        "failed": {},
        "current": None,
        "created_at": utc_now(),
    }
    # Reserve the job before another request can observe an idle project.
    with project_write_lock(project_id):
        if active_job(project_id):
            raise RuntimeError("A motion job is already running for this project; cancel it or wait.")
        _write(project_id, job)
    enqueue(project_id, job["job_id"])
    return job


def enqueue(project_id: str, job_id: str) -> None:
    _queue.put((project_id, job_id))
    _ensure_worker()


def cancel_job(project_id: str, job_id: str) -> dict[str, Any]:
    job = read_job(project_id, job_id)
    if job.get("status") in ACTIVE:
        _cancelled.add((project_id, job_id))
        if job.get("status") == "queued":
            return _update(project_id, job_id, status="cancelled", finished_at=utc_now())
        return _update(project_id, job_id, cancel_requested=True)
    return job


def _spent(project_id: str, run_id: str | None) -> float:
    if not run_id:
        return 0.0
    totals = build_report(project_id, run_id).get("totals") or {}
    return float(totals.get("reported_usd") or 0.0)


def run_job(project_id: str, job_id: str) -> dict[str, Any]:
    """Process one job to completion in the calling thread."""
    from storyboard.motion_pipeline import MotionCancelled, estimate, render_beat

    job = read_job(project_id, job_id)
    if job.get("status") not in ACTIVE:
        return job
    if job.get("cancel_requested"):
        _cancelled.add((project_id, job_id))
    run_id = job.get("audit_run_id") or start_run(project_id, {"kind": "motion", "job_id": job_id})["run_id"]
    job = _update(project_id, job_id, status="running", audit_run_id=run_id, started_at=job.get("started_at") or utc_now())

    def cancelled() -> bool:
        return (project_id, job_id) in _cancelled

    final = "completed"
    for order, beat_id in enumerate(job["beat_ids"], start=1):
        if beat_id in job.get("done", []) or beat_id in (job.get("failed") or {}):
            continue
        if cancelled():
            final = "cancelled"
            break
        try:
            next_cost = float(estimate(project_id, [beat_id])["totals"]["estimated_usd"])
            if not math.isfinite(next_cost) or next_cost < 0:
                raise ValueError("Invalid motion cost estimate")
        except Exception as exc:  # noqa: BLE001 - fail closed when cost cannot be estimated
            log.warning("motion beat %s cost estimate failed: %s", beat_id, exc)
            job = _update(
                project_id,
                job_id,
                failed={**(job.get("failed") or {}), beat_id: f"estimate failed: {exc}"[:500]},
                current=None,
                spent_usd=round(_spent(project_id, run_id), 4),
            )
            final = "budget_stopped"
            break
        max_cap = float(job["max_usd"]) if job.get("max_usd") is not None else env_max_usd()
        totals = build_report(project_id, run_id)["totals"]
        if totals["unknown_cost_calls"]:
            final = "budget_stopped"
            _update(project_id, job_id, status=final, current=None,
                    error="Previous call costs are unknown. Check provider billing before continuing.")
            break
        if not math.isfinite(max_cap) or totals["reported_usd"] + next_cost > max_cap:
            final = "budget_stopped"
            break
        job = _update(project_id, job_id, current=beat_id)
        try:
            with audit_scope(project_id=project_id, run_id=run_id, beat_id=beat_id, beat_order=order, operation="motion"):
                render_beat(project_id, beat_id, override=(job.get("overrides") or {}).get(beat_id),
                            notes=(job.get("notes") or {}).get(beat_id, ""), auto_approve=bool(job.get("auto_approve")),
                            should_cancel=cancelled)
            job = _update(project_id, job_id, done=[*job.get("done", []), beat_id], current=None,
                          spent_usd=round(_spent(project_id, run_id), 4))
        except AuditPersistenceError as exc:
            final = "failed"
            job = _update(project_id, job_id, status=final, current=None,
                          failed={**job.get("failed", {}), beat_id: f"Audit failed: {exc}"[:500]},
                          error="Motion stopped because spending could not be recorded.")
            break
        except MotionCancelled:
            final = "cancelled"
            break
        except Exception as exc:  # noqa: BLE001 - one bad beat must not sink the scene
            log.warning("motion beat %s failed: %s", beat_id, exc)
            job = _update(project_id, job_id, failed={**(job.get("failed") or {}), beat_id: str(exc)[:500]}, current=None,
                          spent_usd=round(_spent(project_id, run_id), 4))
    if final == "completed" and job.get("failed"):
        final = "completed_with_errors"
    _cancelled.discard((project_id, job_id))
    try:
        finish_run(project_id, run_id, status=final)
    except Exception as exc:
        log.exception("Could not finalize motion audit %s", run_id)
        final = "failed"
        _update(project_id, job_id, status=final, error=f"Audit finalization failed: {exc}"[:500])
    return _update(project_id, job_id, status=final, current=None, finished_at=utc_now(), spent_usd=round(_spent(project_id, run_id), 4))


def _loop() -> None:
    while True:
        project_id, job_id = _queue.get()
        try:
            run_job(project_id, job_id)
        except Exception as exc:  # noqa: BLE001
            log.exception("motion job %s crashed", job_id)
            try:
                _update(project_id, job_id, status="failed", error=str(exc)[:500], finished_at=utc_now())
            except Exception:  # noqa: BLE001
                pass
        finally:
            _queue.task_done()


def _ensure_worker() -> None:
    global _worker
    with _worker_guard:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_loop, name="motion-jobs", daemon=True)
            _worker.start()


def resume_jobs() -> int:
    """Re-queue jobs that were queued or running when the server stopped."""
    from writing.draft_store import DRAFT_DIR

    count = 0
    root = Path(DRAFT_DIR)
    if not root.is_dir():
        return 0
    for path in root.glob("*/assets/motion/jobs/motion_*.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if job.get("status") in ACTIVE and job.get("project_id") == path.parents[3].name:
            enqueue(job["project_id"], job["job_id"])
            count += 1
    return count
