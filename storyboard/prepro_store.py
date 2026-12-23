"""Local-first pre-production store under drafts/{project_id}/prepro/."""
from __future__ import annotations

import copy
import json
import os
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator

from writing.draft_store import DRAFT_DIR, validate_project_id

PACKAGE_DIR = Path(__file__).resolve().parent
PLAYBOOKS_DIR = PACKAGE_DIR / "playbooks"
STYLE_TEMPLATES_DIR = PLAYBOOKS_DIR / "style_templates"

SAFE_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")


_PROJECT_LOCKS: dict[str, threading.RLock] = {}
_PROJECT_LOCKS_GUARD = threading.Lock()


def project_write_lock(project_id: str) -> threading.RLock:
    """Serialize bundle read-modify-write operations within the server process."""
    with _PROJECT_LOCKS_GUARD:
        return _PROJECT_LOCKS.setdefault(project_id.strip(), threading.RLock())


def project_root(project_id: str) -> Path:
    pid = validate_project_id(project_id)
    return DRAFT_DIR / pid


def prepro_dir(project_id: str) -> Path:
    d = project_root(project_id) / "prepro"
    d.mkdir(parents=True, exist_ok=True)
    return d


def assets_dir(project_id: str) -> Path:
    d = project_root(project_id) / "assets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_project_assets(project_id: str, shots: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Enumerate on-disk stills / frames / export for the Assets UI."""
    root = assets_dir(project_id)
    shot_rows: list[dict[str, Any]] = []
    for shot in shots or []:
        sid = shot.get("id")
        if not sid or not SAFE_NAME.match(str(sid)):
            continue
        selected = root / "shots" / sid / "selected.png"
        cand_dir = root / "shots" / sid / "candidates"
        candidates: list[dict[str, Any]] = []
        if cand_dir.is_dir():
            for path in sorted(cand_dir.glob("attempt_*.png")):
                rel = f"shots/{sid}/candidates/{path.name}"
                candidates.append(
                    {
                        "name": path.name,
                        "path": rel,
                        "url": f"/api/prepro/asset?project_id={project_id}&path={rel}",
                        "bytes": path.stat().st_size,
                    }
                )
        has_selected = selected.is_file()
        selected_rel = f"shots/{sid}/selected.png" if has_selected else None
        pending = root / "shots" / sid / "pending.png"
        has_pending = pending.is_file()
        pending_rel = f"shots/{sid}/pending.png" if has_pending else None
        selected_is_stub = False
        pending_is_stub = False
        try:
            from storyboard.image_providers import is_stub_image_path

            selected_is_stub = bool(has_selected and is_stub_image_path(selected))
            pending_is_stub = bool(has_pending and is_stub_image_path(pending))
        except Exception:
            selected_is_stub = bool(has_selected and selected.stat().st_size < 50_000)
            pending_is_stub = bool(has_pending and pending.stat().st_size < 50_000)
        shot_rows.append(
            {
                "shot_id": sid,
                "sequence_id": shot.get("sequence_id"),
                "status": shot.get("status")
                or ("accepted" if has_selected else "pending"),
                "action": (shot.get("action") or shot.get("description") or "")[:160],
                "shot_size": shot.get("shot_size"),
                "angle": shot.get("angle"),
                "movement": shot.get("movement"),
                "coverage": shot.get("coverage"),
                "lens_mm": shot.get("lens_mm"),
                "blocking": shot.get("blocking"),
                "has_selected": has_selected,
                "has_pending": has_pending,
                "selected_is_stub": selected_is_stub,
                "pending_is_stub": pending_is_stub,
                "is_stub": selected_is_stub or (pending_is_stub and not has_selected),
                "selected_path": selected_rel,
                "selected_url": (
                    f"/api/prepro/asset?project_id={project_id}&path={selected_rel}"
                    if selected_rel
                    else None
                ),
                "pending_path": pending_rel,
                "pending_url": (
                    f"/api/prepro/asset?project_id={project_id}&path={pending_rel}"
                    if pending_rel
                    else None
                ),
                "preview_url": (
                    f"/api/prepro/asset?project_id={project_id}&path={pending_rel}"
                    if pending_rel
                    else (
                        f"/api/prepro/asset?project_id={project_id}&path={selected_rel}"
                        if selected_rel
                        else None
                    )
                ),
                "selected_bytes": selected.stat().st_size if has_selected else 0,
                "candidates": candidates,
            }
        )

    frames: list[dict[str, Any]] = []
    frames_dir = root / "frames"
    if frames_dir.is_dir():
        for path in sorted(
            p for pattern in ("shot_*.jpg", "shot_*.png", "beat_*.jpg", "beat_*.png") for p in frames_dir.glob(pattern)
        ):
            rel = f"frames/{path.name}"
            frames.append(
                {
                    "name": path.name,
                    "path": rel,
                    "url": f"/api/prepro/asset?project_id={project_id}&path={rel}",
                    "bytes": path.stat().st_size,
                }
            )

    video = None
    mp4 = root / "exports" / "screenplayed.mp4"
    if mp4.is_file():
        rel = "exports/screenplayed.mp4"
        video = {
            "name": "screenplayed.mp4",
            "path": rel,
            "url": f"/api/prepro/asset?project_id={project_id}&path={rel}",
            "bytes": mp4.stat().st_size,
        }

    exports: list[dict[str, Any]] = []
    for kind, folder in (("scene", root / "exports" / "scenes"), ("motion", root / "exports" / "motion")):
        if folder.is_dir():
            for path in sorted(folder.glob("*.mp4")):
                rel = f"exports/{folder.name}/{path.name}"
                exports.append({
                    "kind": kind,
                    "name": path.name,
                    "path": rel,
                    "url": f"/api/prepro/asset?project_id={project_id}&path={rel}",
                    "bytes": path.stat().st_size,
                })

    checkpoint = None
    checkpoint_path = root / "generation_checkpoint.json"
    if checkpoint_path.is_file():
        try:
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            checkpoint = None

    return {
        "likeness": [],
        "locations": [],
        "shots": shot_rows,
        "frames": frames,
        "video": video,
        "exports": exports,
        "generation_checkpoint": checkpoint,
        "counts": {
            "shots_total": len(shot_rows),
            "shots_with_image": sum(
                1 for s in shot_rows if s.get("has_selected") and not s.get("selected_is_stub")
            ),
            "shots_with_stub": sum(1 for s in shot_rows if s.get("selected_is_stub")),
            "frames": len(frames),
            "has_video": bool(video),
        },
    }


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    from storyboard.atomic_store import publish_json

    publish_json(path, data)


_ACTIVE_PROJECT: ContextVar[str] = ContextVar("storyboard_active_project", default="")


def set_active_project(project_id: str) -> None:
    """Scope playbook loading to one project's story pack for the rest of this request."""
    _ACTIVE_PROJECT.set(validate_project_id(project_id) if project_id else "")


@contextmanager
def active_project(project_id: str) -> Iterator[None]:
    token = _ACTIVE_PROJECT.set(validate_project_id(project_id) if project_id else "")
    try:
        yield
    finally:
        _ACTIVE_PROJECT.reset(token)


def story_pack_dir(project_id: str | None = None) -> Path | None:
    """Private, per-screenplay playbook overrides (never committed).

    ``drafts/<project>/story_pack/`` holds hand edits; the story analysis writes its
    output to ``generated/`` inside it. ``SCRIPTBOX_STORY_PACK_DIR`` replaces the project
    folder (tests, one-off runs).
    """
    configured = (os.environ.get("SCRIPTBOX_STORY_PACK_DIR") or "").strip()
    if configured:
        return Path(configured).expanduser()
    pid = project_id or _ACTIVE_PROJECT.get()
    return project_root(pid) / "story_pack" if pid else None


def generated_story_pack_dir(project_id: str) -> Path:
    return project_root(project_id) / "story_pack" / "generated"


def story_pack_layers() -> list[tuple[str, Path]]:
    """Directories overlaid on the base playbooks, lowest precedence first."""
    configured = (os.environ.get("SCRIPTBOX_STORY_PACK_DIR") or "").strip()
    if configured:
        return [("story_pack", Path(configured).expanduser())]
    pid = _ACTIVE_PROJECT.get()
    if not pid:
        return []
    return [("generated", generated_story_pack_dir(pid)), ("manual", project_root(pid) / "story_pack")]


def _merge_playbook(base: Any, overlay: Any) -> Any:
    """Dicts merge recursively; lists and scalars from the overlay replace the base."""
    if isinstance(base, dict) and isinstance(overlay, dict):
        out = dict(base)
        for key, value in overlay.items():
            out[key] = _merge_playbook(base[key], value) if key in base else value
        return out
    return overlay


_PLAYBOOK_CACHE: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}


def _file_stamp(path: Path) -> tuple[Any, ...]:
    try:
        stat = path.stat()
    except OSError:
        return (str(path), None)
    return (str(path), stat.st_mtime_ns, stat.st_size)


def _playbook_paths(name: str) -> list[tuple[str, Path]]:
    return [("base", PLAYBOOKS_DIR / name), *((label, root / name) for label, root in story_pack_layers())]


def load_playbook_shared(name: str) -> dict[str, Any]:
    """Base playbook merged with the active project's story pack layers. Shared cached object: do not mutate."""
    paths = _playbook_paths(name)
    stamp = tuple(_file_stamp(path) for _, path in paths)
    cache_key = "|".join(str(path) for _, path in paths)
    cached = _PLAYBOOK_CACHE.get(cache_key)
    if cached and cached[0] == stamp:
        return cached[1]
    data: dict[str, Any] = {}
    for _, path in paths:
        if path.is_file():
            data = _merge_playbook(data, json.loads(path.read_text(encoding="utf-8")))
    _PLAYBOOK_CACHE[cache_key] = (stamp, data)
    return data


def load_playbook(name: str) -> dict[str, Any]:
    return copy.deepcopy(load_playbook_shared(name))


def load_base_playbook(name: str) -> dict[str, Any]:
    """The shared playbook alone, without any story pack."""
    path = PLAYBOOKS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def playbook_sources(name: str) -> list[str]:
    """Which layers (base, generated, manual) contributed to a resolved playbook."""
    return [label for label, path in _playbook_paths(name) if path.is_file()]


def story_pack_files() -> list[tuple[str, Path]]:
    """(layer, path) for every story-pack playbook file that applies to the active project."""
    out: list[tuple[str, Path]] = []
    for label, root in story_pack_layers():
        if root.is_dir():
            out.extend((label, p) for p in sorted(root.glob("*.json")) if p.is_file())
    return out


def list_style_templates() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not STYLE_TEMPLATES_DIR.is_dir():
        return out
    for path in sorted(STYLE_TEMPLATES_DIR.glob("*.json")):
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return out


def read_bundle(project_id: str) -> dict[str, Any]:
    d = prepro_dir(project_id)
    return {
        "bible": _read_json(d / "bible.json", {"characters": [], "locations": []}),
        "sequences": _read_json(d / "sequences.json", {"sequences": []}),
        "shot_plan": _read_json(d / "shot_plan.json", {"shots": []}),
        "continuity": _read_json(d / "continuity.json", {"locks": []}),
        "aesthetic": _read_json(
            d / "aesthetic.json",
            {
                "style_template_id": "96",
                "custom": None,
                "selected_image_model": os.environ.get(
                    "PREPRO_DEFAULT_IMAGE_PROVIDER", "auto"
                ),
            },
        ),
        "production_board": _read_json(d / "production_board.json", {}),
        "prompts": _read_json(d / "prompts.json", {"by_shot": {}}),
        "verify": _read_json(d / "verify.json", {"by_shot": {}}),
        "assemble": _read_json(d / "assemble.json", {"layout": "horizontal", "items": []}),
        "wardrobe": _read_json(
            d / "wardrobe.json",
            {
                "schema_version": "screenplay-wardrobe-v1",
                "analysis": {"status": "pending"},
                "items": [],
                "tryons": [],
            },
        ),
    }


def write_bundle(project_id: str, bundle: dict[str, Any]) -> dict[str, Any]:
    d = prepro_dir(project_id)
    mapping = {
        "bible": "bible.json",
        "sequences": "sequences.json",
        "shot_plan": "shot_plan.json",
        "continuity": "continuity.json",
        "aesthetic": "aesthetic.json",
        "production_board": "production_board.json",
        "prompts": "prompts.json",
        "verify": "verify.json",
        "assemble": "assemble.json",
        "wardrobe": "wardrobe.json",
    }
    for key, filename in mapping.items():
        if key in bundle:
            _write_json(d / filename, bundle[key])
    return read_bundle(project_id)


def merge_preserve_manual(
    old: dict[str, Any], new: dict[str, Any]
) -> dict[str, Any]:
    """Recompute fills derived fields; preserve likeness paths, notes, visual_desc, style choice."""
    out = dict(new)
    old_chars = {
        c.get("name", "").upper(): c for c in (old.get("bible") or {}).get("characters") or []
    }
    merged_chars = []
    seen_names: set[str] = set()
    for c in (new.get("bible") or {}).get("characters") or []:
        prev = old_chars.get((c.get("name") or "").upper(), {})
        merged = dict(c)
        for field in (
            "likeness_paths", "grooming_calibration_paths", "profile", "profile_auto_desc", "notes", "visual_desc", "likeness_actor", "actor_name", "costume_lock", "manual",
            "voice", "seedance_assets",
        ):
            if prev.get(field) not in (None, "", [], {}):
                merged[field] = prev[field]
        merged_chars.append(merged)
        seen_names.add((merged.get("name") or "").upper())
    # Keep manually added cast that recompute did not rediscover
    for name, prev in old_chars.items():
        if name and name not in seen_names and prev.get("manual"):
            merged_chars.append(dict(prev))
    out["bible"] = {
        **(new.get("bible") or {}),
        "characters": merged_chars,
        "locations": (new.get("bible") or {}).get("locations") or [],
    }
    # Preserve location visual_desc / refs by canonical
    old_locs = {
        (l.get("canonical_name") or "").upper(): l
        for l in (old.get("bible") or {}).get("locations") or []
    }
    locs = []
    for loc in out["bible"]["locations"]:
        prev = old_locs.get((loc.get("canonical_name") or "").upper(), {})
        m = dict(loc)
        if prev.get("visual_desc"):
            m["visual_desc"] = prev["visual_desc"]
        if prev.get("refs"):
            m["refs"] = prev["refs"]
        locs.append(m)
    out["bible"]["locations"] = locs

    old_aes = old.get("aesthetic") or {}
    new_aes = dict(new.get("aesthetic") or {})
    if old_aes.get("style_template_id"):
        new_aes["style_template_id"] = old_aes["style_template_id"]
    if old_aes.get("custom"):
        new_aes["custom"] = old_aes["custom"]
    if old_aes.get("selected_image_model"):
        new_aes["selected_image_model"] = old_aes["selected_image_model"]
    if old_aes.get("lut_id"):
        new_aes["lut_id"] = old_aes["lut_id"]
    for field in (
        "look_ref_paths",
        "look_detail_summary",
        "look_detail_clauses",
        "look_detail_status",
        "look_detail_source_paths",
        "look_movie_name",
        "look_youtube_url",
        "look_mood",
        "look_refs_as_images",
    ):
        if old_aes.get(field) not in (None, "", []):
            new_aes[field] = old_aes[field]
    out["aesthetic"] = new_aes

    # Preserve custom scene headings + scene look refs across recompute
    old_seqs = list((old.get("sequences") or {}).get("sequences") or [])
    new_seqs = list((new.get("sequences") or {}).get("sequences") or [])
    if old_seqs and new_seqs:
        by_id = {s.get("id"): s for s in old_seqs if s.get("id")}
        by_default = {
            (s.get("default_scene_heading") or s.get("scene_heading") or "").strip().upper(): s
            for s in old_seqs
        }
        look_fields = (
            "location_master_plate_path",
            "camera_axis",
            "look_ref_paths",
            "look_detail_summary",
            "look_detail_clauses",
            "look_detail_status",
            "look_detail_source_paths",
            "look_movie_name",
            "look_youtube_url",
            "look_mood",
            "look_feel",
            "costume_by_character",
            "wardrobe_kit",
            "wardrobe_day_id",
            "wardrobe_plate_path",
            "continued_from_sequence_id",
            "wardrobe_continuity_id",
            "wardrobe_continued_from",
            "wardrobe_inherited_character_ids",
            "wardrobe_assignments",
            "wardrobe_plate_paths_by_character",
        )
        merged_seqs = []
        for seq in new_seqs:
            row = dict(seq)
            default_h = (row.get("default_scene_heading") or row.get("scene_heading") or "").strip()
            source_h = (row.get("source_scene_heading") or "").strip()
            row["default_scene_heading"] = default_h
            if source_h:
                row["source_scene_heading"] = source_h
            prev = by_id.get(row.get("id")) or by_default.get(default_h.upper())
            if not prev and source_h:
                prev = by_default.get(source_h.upper())
            if prev:
                custom = (prev.get("scene_heading") or "").strip()
                prev_default = (
                    prev.get("default_scene_heading") or prev.get("scene_heading") or ""
                ).strip()
                prev_source = (
                    prev.get("source_scene_heading") or prev.get("default_scene_heading") or ""
                ).strip()
                # Keep a custom label only when it differs from the prior default/source slug.
                if (
                    custom
                    and custom.upper() != prev_default.upper()
                    and custom.upper() != prev_source.upper()
                ):
                    row["scene_heading"] = custom
                else:
                    row["scene_heading"] = default_h
                if not row.get("source_scene_heading") and prev_source:
                    row["source_scene_heading"] = prev_source
                for field in look_fields:
                    if prev.get(field) not in (None, "", []):
                        row[field] = prev[field]
            merged_seqs.append(row)
        out["sequences"] = {"sequences": merged_seqs}

    # Preserve verify attempt history and assemble picks
    out["verify"] = old.get("verify") or new.get("verify") or {"by_shot": {}}
    out["assemble"] = old.get("assemble") or new.get("assemble") or {
        "layout": "horizontal",
        "items": [],
    }
    out["wardrobe"] = old.get("wardrobe") or new.get("wardrobe") or {
        "schema_version": "screenplay-wardrobe-v1",
        "analysis": {"status": "pending"},
        "items": [],
        "tryons": [],
    }
    # Critical: rebuild prompts so costume_lock / likeness / notes reach Cast lines
    try:
        from storyboard.prepro_compute import rebuild_all_prompts

        out = rebuild_all_prompts(out)
    except Exception:
        pass
    return out
