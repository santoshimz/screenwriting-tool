"""Scene continuity ledger, master-plate authority, generation waves, and contact-sheet audit."""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any

from storyboard import cost_audit
from storyboard.llm_client import gemini_verifier_model, build_chat_client, resolve_llm_provider
from storyboard.offline_mode import offline_mode
from storyboard.prepro_store import _read_json, _write_json, assets_dir, prepro_dir, read_bundle

_GARMENTS = (
    "shirt|t-shirt|tshirt|kurti|kurta|saree|sari|dress|jacket|coat|sweater|hoodie|salwar|suit|"
    "uniform|apron|vest|shawl|scarf|jeans|blouse|lehenga|sherwani|cap|turban|raincoat|top"
)
_SILENT_DESC_RE = re.compile(
    r"\b((?:elderly|old|young|middle-aged)\s+)?"
    r"(man|woman|boy|girl|waiter|server|barista|cashier|shopkeeper|clerk|driver|vendor|patron|customer|stranger|men|women|couple)"
    r"\s+(?:in|wearing)\s+(?:a|an|the)?\s*((?:[a-z][a-z\-]*\s+){0,2}?(?:" + _GARMENTS + r"))\b",
    re.IGNORECASE,
)

_SILENT_ROLE_RE = re.compile(
    r"\b(waiter|server|barista|cashier|shopkeeper|vendor|elderly\s+men|elderly\s+women|elderly\s+couple|old\s+couple|young\s+couple|stranger\s+couple|strangers?|couple)\b",
    re.IGNORECASE,
)

_EXIT_VERBS = (
    r"leaves(?!\s+behind)|left\s+(?:the|through|via)|walks?\s+out|walked\s+out|exits?|exited|departs?|departed|"
    r"steps?\s+out|stepped\s+out|heads?\s+out|headed\s+out|goes\s+out|went\s+out|"
    r"follows?\s+(?:him|her|them|the\s+\w+)\s+out|leaving(?!\s+behind)"
)
_EXIT_RE = re.compile(rf"\b(?:{_EXIT_VERBS})\b", re.IGNORECASE)

_ARRIVE_PROP_RE = re.compile(
    r"\b(?:sets?\s+down|set\s+down|serves?|served|serving|brings?|brought|places?|placed|placing|"
    r"puts?\s+down|put\s+down|pours?|poured|lays?\s+down|laid\s+down|hands?\s+over|handed\s+over)"
    r"\s+(?:a|an|the|two|three|pair\s+of|couple\s+of)?\s*"
    r"([a-z][a-z0-9\-]*(?:\s+(?:of\s+)?[a-z][a-z0-9\-]*){0,3})",
    re.IGNORECASE,
)

_DEPLETE_PROP_RE = re.compile(
    r"\b(?:empties|emptied|finishes|finished|leaves?\s+behind|left\s+behind|drinks?\s+up|drank)"
    r"\s+(?:the|his|her|their|both|all|two|a|an)?\s*"
    r"([a-z][a-z0-9\-]*(?:\s+(?:of\s+)?[a-z][a-z0-9\-]*){0,3})",
    re.IGNORECASE,
)

_CLEAR_PROP_RE = re.compile(
    r"\b(?:clears?|cleared|takes?\s+away|took\s+away|removes?|removed|puts?\s+away|put\s+away)"
    r"\s+(?:the|his|her|their|both|all|two|a|an)?\s*"
    r"([a-z][a-z0-9\-]*(?:\s+(?:of\s+)?[a-z][a-z0-9\-]*){0,3})",
    re.IGNORECASE,
)

_TRACKED_PROP_NOUNS = (
    "chai",
    "tea",
    "coffee",
    "cup",
    "cups",
    "glass",
    "glasses",
    "saucer",
    "saucers",
    "plate",
    "plates",
    "bill",
    "check",
    "menu",
    "menus",
    "tray",
    "trays",
    "bottle",
    "bottles",
    "water",
    "biscuit",
    "biscuits",
    "bun",
    "buns",
    "cigarette",
    "phone",
    "umbrella",
    "helmet",
    "tote",
    "bag",
    "keys",
    "letter",
    "envelope",
    "newspaper",
    "book",
    "wallet",
    "money",
    "cash",
    "coins",
    "ticket",
    "ring",
    "flower",
    "flowers",
)

_STOP_TAIL = {
    "on", "in", "at", "by", "to", "for", "with", "from", "and", "or", "but", "then", "as", "while",
    "beside", "before", "after", "near", "onto", "into", "under", "over", "between", "across",
}

_TIME_GRADE_BY_LABEL = {
    "s1_early": "warm morning-afternoon practical light; clean sunlit bounce, gentle shadows",
    "s1_mid": "late-afternoon warming tungsten/amber mix; slightly longer shadows, lived-in air",
    "s1_late": "deepening golden-dusk warmth inside; cooler exterior shadows outside windows/doorway",
    "s2_early": "overcast pre-dusk twilight; soft slate sky, balanced practicals emerging",
    "s2_mid": "steady blue-hour rain/evening; wet specular highlights, cool fill vs warm shopfronts",
    "s2_finale": "deep dusk/nightfall finale; high-contrast warm interior glow against cool wet exterior",
}

_NEAR_DUP_MAE_THRESHOLD = 4.0
_EXTREME_JUMP_MAE_THRESHOLD = 75.0
_SAFE_SEQ_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _slug(value: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return out or "entity"


def _normalize_rel_path(rel_path: str) -> str:
    raw = str(rel_path or "").strip()
    if not raw:
        raise ValueError("path must not be empty")
    if raw.startswith(("/", "\\")) or Path(raw).is_absolute():
        raise ValueError(f"absolute paths are not allowed: {rel_path!r}")
    normalized = raw.replace("\\", "/")
    if re.match(r"^[A-Za-z]:", normalized):
        raise ValueError(f"drive-prefixed paths are not allowed: {rel_path!r}")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"path traversal is not allowed: {rel_path!r}")
    return "/".join(parts)


def _find_sequence(bundle: dict[str, Any], sequence_id: str) -> tuple[int, dict[str, Any]]:
    seqs = list((bundle.get("sequences") or {}).get("sequences") or [])
    for idx, seq in enumerate(seqs):
        if str(seq.get("id") or "") == str(sequence_id):
            return idx, seq
    return -1, {}


def _sequence_shots(bundle: dict[str, Any], sequence_id: str) -> list[dict[str, Any]]:
    shots = [
        row
        for row in ((bundle.get("shot_plan") or {}).get("shots") or [])
        if str(row.get("sequence_id") or "") == str(sequence_id)
    ]
    return shots


def _trim_phrase(phrase: str) -> str:
    words = [w.strip(".,;:!?\"'()[]{}") for w in _clean(phrase).split()]
    out: list[str] = []
    for word in words:
        if not word:
            continue
        if out and word.lower() in _STOP_TAIL:
            break
        out.append(word)
    return " ".join(out).strip()


def _extract_silent_entity_labels(text: str) -> list[str]:
    """Extract descriptive silent background roles from one action line."""
    clean_text = _clean(text)
    if not clean_text:
        return []
    found: list[tuple[int, int, str]] = []
    for match in _SILENT_DESC_RE.finditer(clean_text):
        adj = _clean(match.group(1)).lower()
        noun = match.group(2).lower()
        outfit = _clean(match.group(3)).lower()
        verb = "wearing" if " wearing " in f" {match.group(0).lower()} " else "in"
        label = _clean(f"{adj} {noun} {verb} {'an' if outfit[:1] in 'aeiou' else 'a'} {outfit}")
        found.append((match.start(), match.end(), label))
    for match in _SILENT_ROLE_RE.finditer(clean_text):
        start, end = match.start(), match.end()
        if any(start >= s and end <= e for s, e, _ in found):
            continue
        raw = _clean(match.group(1)).lower()
        found.append((start, end, raw))
    ordered: list[str] = []
    for _, _, label in sorted(found, key=lambda row: row[0]):
        if label and label not in ordered:
            ordered.append(label)
    return ordered


_BEVERAGES = ("chai", "chais", "tea", "teas", "coffee", "coffees", "water")
_VESSELS = ("cup", "cups", "glass", "glasses", "saucer", "saucers")


def _prop_key(phrase: str, known: list[str] | None = None) -> str:
    words = re.findall(r"[a-z]+", phrase.lower())
    for bev in _BEVERAGES:
        if bev in words:
            return bev
    if any(w in _VESSELS for w in words):
        beverages = [k for k in (known or []) if k in _BEVERAGES]
        return beverages[-1] if beverages else "cup"
    for noun in _TRACKED_PROP_NOUNS:
        if noun in words:
            if noun.endswith("s") and noun[:-1] in _TRACKED_PROP_NOUNS:
                return noun[:-1]
            return noun
    return ""


def _extract_prop_events(text: str, known: list[str] | None = None) -> list[tuple[str, str, str]]:
    """Return list of (kind, prop_key, clean_label) found in one action line."""
    clean_text = _clean(text)
    if not clean_text:
        return []
    events: list[tuple[str, str, str]] = []
    for kind, pattern in (
        ("arrive", _ARRIVE_PROP_RE),
        ("deplete", _DEPLETE_PROP_RE),
        ("clear", _CLEAR_PROP_RE),
    ):
        for match in pattern.finditer(clean_text):
            phrase = _trim_phrase(match.group(1)).lower()
            key = _prop_key(phrase, known)
            if not key:
                continue
            label = re.sub(r"^(?:a|an|the)\s+", "", phrase).strip() or key
            events.append((kind, key, label))
    # Also detect passive "<prop> cleared" / "<prop> emptied" / "<prop> are empty"
    lower = clean_text.lower()
    for noun in _TRACKED_PROP_NOUNS:
        if re.search(rf"\b{re.escape(noun)}\b[^.;]{{0,24}}\b(?:cleared|removed|taken\s+away)\b", lower):
            key = _prop_key(noun, known)
            if key and not any(k == "clear" and pk == key for k, pk, _ in events):
                events.append(("clear", key, noun))
        elif re.search(rf"\b{re.escape(noun)}\b[^.;]{{0,24}}\b(?:empty|emptied|finished|half-empty|drunk)\b", lower):
            key = _prop_key(noun, known)
            if key and not any(k == "deplete" and pk == key for k, pk, _ in events):
                events.append(("deplete", key, noun))
    return events


def _entity_matches_clause(label: str, clause: str) -> bool:
    low_clause = clause.lower()
    if label in low_clause:
        return True
    tokens = [t for t in re.findall(r"[a-z]+", label) if t not in ("a", "an", "the", "in", "wearing", "of")]
    if not tokens:
        return False
    head = tokens[0]
    if head in ("elderly", "old", "young", "middle") and len(tokens) > 1:
        head = tokens[1]
    return bool(re.search(rf"\b{re.escape(head)}\b", low_clause))


# Keep prompt text readable and resolve it to a video preset at render time.
_SCENE_LIGHTING = {
    "dawn": ("soft dawn light", "s2_early"),
    "morning": ("gentle morning light", "s1_early"),
    "day": ("natural daylight", "s1_early"),
    "noon": ("bright midday light", "s1_early"),
    "afternoon": ("warm afternoon light", "s1_mid"),
    "sunset": ("low golden sunset light", "s1_late"),
    "dusk": ("soft twilight", "s2_early"),
    "evening": ("cool evening light", "s2_mid"),
    "night": ("night lighting with deep shadows", "s2_finale"),
}
_TIME_GRADE_BY_LABEL.update({key: desc for key, (desc, _) in _SCENE_LIGHTING.items()})
_VIDEO_GRADES = {desc: key for key, desc in _TIME_GRADE_BY_LABEL.items()}
_VIDEO_GRADES.update({desc: preset for desc, preset in _SCENE_LIGHTING.values()})


def video_grade_id(grade: str) -> str:
    key = grade.strip().lower()
    if key in _SCENE_LIGHTING:
        return _SCENE_LIGHTING[key][1]
    return _VIDEO_GRADES.get(key, key)


def _scene_time(seq: dict[str, Any]) -> str:
    aliases = {"sunrise": "dawn", "midday": "noon", "twilight": "dusk", "midnight": "night"}
    for value in (seq.get("tod"), seq.get("source_scene_heading"), seq.get("scene_heading")):
        suffix = re.split(r"\s*[-–—]\s*", _clean(value).lower())[-1]
        for word in reversed(re.findall(r"[a-z]+", suffix)):
            label = aliases.get(word, word)
            if label in _SCENE_LIGHTING:
                return label
    return ""


def get_sequence_master_plate(bundle: dict[str, Any], sequence_id: str) -> str:
    """Return canonical location_master_plate_path (falling back to blocking_plate_path)."""
    _, seq = _find_sequence(bundle, sequence_id)
    if not seq:
        return ""
    return str(seq.get("location_master_plate_path") or seq.get("blocking_plate_path") or "").strip()


def set_sequence_master_plate(
    project_id: str,
    sequence_id: str,
    rel_path: str,
    *,
    camera_axis: str = "",
) -> dict[str, Any]:
    """Persist location_master_plate_path and optional camera_axis on sequences.json."""
    normalized = _normalize_rel_path(rel_path)
    root = assets_dir(project_id).resolve()
    target = (root / normalized).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"path escapes project assets directory: {rel_path!r}")

    seq_path = prepro_dir(project_id) / "sequences.json"
    data = _read_json(seq_path, {"sequences": []})
    sequences = list(data.get("sequences") or [])
    matched: dict[str, Any] | None = None
    for row in sequences:
        if str(row.get("id") or "") == str(sequence_id):
            row["location_master_plate_path"] = normalized
            if _clean(camera_axis):
                row["camera_axis"] = _clean(camera_axis)
            matched = dict(row)
            break
    if matched is None:
        raise KeyError(f"Sequence not found: {sequence_id!r}")
    data["sequences"] = sequences
    _write_json(seq_path, data)
    return matched


def resolve_safe_camera_framing(
    shot: dict[str, Any],
    has_straight_on_master: bool,
    has_reverse_plate: bool,
) -> dict[str, Any]:
    """Downgrade fake OTS requests to two-shot-rack-focus when no reverse plate exists."""
    coverage = _clean(shot.get("coverage"))
    low = coverage.lower().replace("_", "-")
    is_ots = (
        low in ("ots", "over-the-shoulder", "over the shoulder")
        or "over-the-shoulder" in low
        or "over the shoulder" in low
        or bool(re.search(r"\bots\b", low))
    )
    if is_ots and has_straight_on_master and not has_reverse_plate:
        return {
            "safe_coverage": "two-shot-rack-focus",
            "adjusted": True,
            "guidance": (
                "Downgraded over-the-shoulder framing to two-shot-rack-focus: only a "
                "straight-on master plate is available without a reverse plate; avoids "
                "fake-OTS corner chair slides."
            ),
        }
    return {"safe_coverage": coverage, "adjusted": False, "guidance": ""}


def build_scene_continuity_ledger(bundle: dict[str, Any], sequence_id: str) -> dict[str, Any]:
    """Build deterministic silent-cast, prop-state, camera-axis, and time-grade ledger."""
    _, seq = _find_sequence(bundle, sequence_id)
    shots = _sequence_shots(bundle, sequence_id)
    master_plate = get_sequence_master_plate(bundle, sequence_id)
    has_reverse = bool(
        str(seq.get("reverse_plate_path") or seq.get("location_reverse_plate_path") or "").strip()
    )
    camera_axis = _clean(seq.get("camera_axis") or "")

    # 1. Extract silent recurring entities & enter/exit spans.
    entities_by_label: dict[str, dict[str, Any]] = {}

    # Seed from explicit sequence metadata if provided.
    for row in seq.get("silent_entities") or seq.get("elements") or []:
        raw_label = row.get("label") or row.get("name") if isinstance(row, dict) else row
        label = _clean(raw_label).lower()
        if not label:
            continue
        entities_by_label.setdefault(
            label,
            {
                "id": _slug(label),
                "label": label,
                "enter_beat_index": 0,
                "exit_beat_index": None,
                "first_shot_id": str(shots[0].get("id") or "") if shots else "",
                "exit_shot_id": None,
                "exited": False,
                "seeded": True,
            },
        )

    for idx, shot in enumerate(shots):
        sid = str(shot.get("id") or f"beat_{idx + 1}")
        action = _clean(shot.get("action"))
        if not action:
            continue
        labels = _extract_silent_entity_labels(action)
        for label in labels:
            entry = entities_by_label.get(label)
            if entry is None:
                entities_by_label[label] = {
                    "id": _slug(label),
                    "label": label,
                    "enter_beat_index": idx,
                    "exit_beat_index": None,
                    "first_shot_id": sid,
                    "exit_shot_id": None,
                    "exited": False,
                    "seeded": False,
                }
            elif entry.get("seeded") and not entry.get("seen_in_action"):
                entry["enter_beat_index"] = idx
                entry["first_shot_id"] = sid
                entry["seen_in_action"] = True

        # Check exit cues clause by clause.
        clauses = re.split(r"[.;!?]+", action)
        for clause in clauses:
            if not _EXIT_RE.search(clause):
                continue
            for label, entry in entities_by_label.items():
                if entry["exit_beat_index"] is not None:
                    continue
                if idx < entry["enter_beat_index"]:
                    continue
                if _entity_matches_clause(label, clause):
                    entry["exit_beat_index"] = idx
                    entry["exit_shot_id"] = sid
                    entry["exited"] = True

    silent_entities: list[dict[str, Any]] = []
    for entry in entities_by_label.values():
        silent_entities.append(
            {
                "id": entry["id"],
                "label": entry["label"],
                "enter_beat_index": entry["enter_beat_index"],
                "exit_beat_index": entry["exit_beat_index"],
                "first_shot_id": entry["first_shot_id"],
                "exit_shot_id": entry["exit_shot_id"],
                "exited": entry["exited"],
            }
        )

    # 2. Extract table/prop arrival, depletion, and clear events.
    prop_timeline: dict[str, dict[str, Any]] = {}
    for idx, shot in enumerate(shots):
        sid = str(shot.get("id") or f"beat_{idx + 1}")
        action = _clean(shot.get("action"))
        for kind, key, label in _extract_prop_events(action, list(prop_timeline)):
            bucket = prop_timeline.setdefault(
                key,
                {
                    "key": key,
                    "label": label,
                    "events": [],
                    "first_arrival_index": None,
                    "first_arrival_label": label,
                },
            )
            bucket["events"].append(
                {
                    "kind": kind,
                    "beat_index": idx,
                    "shot_id": sid,
                    "label": label,
                }
            )
            if kind == "arrive" and bucket["first_arrival_index"] is None:
                bucket["first_arrival_index"] = idx
                bucket["first_arrival_label"] = label

    # Keep lighting consistent until the screenplay specifies a change.
    scene_time = _scene_time(seq)
    beats: dict[str, dict[str, Any]] = {}
    for idx, shot in enumerate(shots):
        sid = str(shot.get("id") or f"beat_{idx + 1}")
        present_silent: list[str] = []
        absent_silent: list[str] = []
        must_show: list[str] = []
        must_not_show: list[str] = []

        for entity in silent_entities:
            enter_idx = entity["enter_beat_index"]
            exit_idx = entity["exit_beat_index"]
            label = entity["label"]
            if idx < enter_idx:
                absent_silent.append(label)
            elif exit_idx is not None and idx > exit_idx:
                absent_silent.append(label)
            else:
                present_silent.append(label)

        for key, bucket in prop_timeline.items():
            arr_idx = bucket["first_arrival_index"]
            prop_label = bucket["first_arrival_label"]
            state = "absent"
            active_label = prop_label
            if arr_idx is None:
                continue
            if idx < arr_idx:
                must_not_show.append(prop_label)
                continue
            for ev in bucket["events"]:
                if ev["beat_index"] > idx:
                    break
                if ev["kind"] == "arrive":
                    state = "present"
                    active_label = ev["label"]
                elif ev["kind"] == "deplete":
                    state = "depleted"
                elif ev["kind"] == "clear":
                    state = "cleared" if ev["beat_index"] < idx else "clearing"
            if state == "present":
                must_show.append(active_label)
            elif state == "depleted":
                must_show.append(f"empty/used {active_label}")
                must_not_show.append(f"full/untouched {active_label}")
            elif state == "cleared":
                must_not_show.append(prop_label)

        story_time = _clean(shot.get("story_time")) or scene_time
        time_grade = _clean(shot.get("time_grade")) or _TIME_GRADE_BY_LABEL.get(story_time.lower(), "")
        framing = resolve_safe_camera_framing(
            shot,
            has_straight_on_master=bool(master_plate),
            has_reverse_plate=has_reverse,
        )
        beats[sid] = {
            "must_show": list(dict.fromkeys(must_show)),
            "must_not_show": list(dict.fromkeys(must_not_show)),
            "present_silent_entities": present_silent,
            "absent_silent_entities": absent_silent,
            "story_time": story_time,
            "time_grade": time_grade,
            "camera_compatibility_note": framing["guidance"],
        }

    return {
        "sequence_id": str(sequence_id),
        "location_master_plate": master_plate,
        "camera_axis": camera_axis,
        "silent_entities": silent_entities,
        "beats": beats,
    }


def plan_generation_waves(
    shots: list[dict[str, Any]],
    ledger: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    """Split shots into wave_1 (anchors & milestones) and wave_2 (fill-in beats)."""
    wave_1_ids: set[str] = set()
    first_by_seq: set[str] = set()

    if ledger:
        for entity in ledger.get("silent_entities") or []:
            first_sid = str(entity.get("first_shot_id") or "")
            exit_sid = str(entity.get("exit_shot_id") or "")
            if first_sid:
                wave_1_ids.add(first_sid)
            if exit_sid:
                wave_1_ids.add(exit_sid)
        beats = ledger.get("beats") or {}
        prev_must_show: set[str] = set()
        prev_must_not: set[str] = set()
        for shot in shots:
            sid = str(shot.get("id") or "")
            if not sid:
                continue
            b = beats.get(sid) or {}
            cur_show = set(b.get("must_show") or [])
            cur_not = set(b.get("must_not_show") or [])
            if cur_show != prev_must_show or cur_not != prev_must_not:
                if prev_must_show or prev_must_not or cur_show:
                    wave_1_ids.add(sid)
            prev_must_show = cur_show
            prev_must_not = cur_not

    seen_silent: set[str] = set()
    for shot in shots:
        sid = str(shot.get("id") or "")
        if not sid:
            continue
        seq_id = str(shot.get("sequence_id") or "")
        if seq_id not in first_by_seq:
            first_by_seq.add(seq_id)
            wave_1_ids.add(sid)
        coverage = _clean(shot.get("coverage")).lower()
        if coverage in ("establishing", "master"):
            wave_1_ids.add(sid)
        if not ledger:
            action = _clean(shot.get("action"))
            for label in _extract_silent_entity_labels(action):
                if label not in seen_silent:
                    seen_silent.add(label)
                    wave_1_ids.add(sid)
            if _extract_prop_events(action, []) or _EXIT_RE.search(action):
                wave_1_ids.add(sid)

    wave_1: list[str] = []
    wave_2: list[str] = []
    emitted: set[str] = set()
    for shot in shots:
        sid = str(shot.get("id") or "")
        if not sid or sid in emitted:
            continue
        emitted.add(sid)
        if sid in wave_1_ids:
            wave_1.append(sid)
        else:
            wave_2.append(sid)
    return {"wave_1": wave_1, "wave_2": wave_2}


def _dhash(img: Any) -> int:
    small = img.convert("L").resize((9, 8))
    pixels = list(small.tobytes())
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] < pixels[offset + col + 1] else 0)
    return bits


def _thumb_vec(img: Any) -> list[int]:
    return list(img.convert("L").resize((16, 9)).tobytes())


def _vec_mae(a: list[int], b: list[int]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return sum(abs(x - y) for x, y in zip(a, b)) / float(len(a))


def build_sequence_contact_sheet(
    project_id: str,
    sequence_id: str,
    *,
    out_path: Path | None = None,
    cols: int = 6,
) -> dict[str, Any]:
    """Render a labeled contact sheet JPG and compute adjacent-cut image diffs."""
    from PIL import Image, ImageDraw

    bundle = read_bundle(project_id)
    root = assets_dir(project_id).resolve()
    seq_shots = _sequence_shots(bundle, sequence_id)
    safe_seq = sequence_id if _SAFE_SEQ_RE.match(str(sequence_id or "")) else _slug(str(sequence_id))
    target = Path(out_path) if out_path is not None else (root / "continuity" / f"{safe_seq}_contact.jpg")
    target.parent.mkdir(parents=True, exist_ok=True)

    cols = max(1, int(cols))
    tile_w, tile_h, label_h = 320, 180, 28
    rows = max(1, (max(1, len(seq_shots)) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)

    missing_shots: list[str] = []
    dimensions: dict[str, list[int]] = {}
    metrics_by_shot: list[tuple[str, list[int] | None, int | None]] = []
    present_count = 0

    for idx, shot in enumerate(seq_shots):
        sid = str(shot.get("id") or f"beat_{idx + 1}")
        selected = root / "shots" / sid / "selected.png"
        pending = root / "shots" / sid / "pending.png"
        src = selected if selected.is_file() else (pending if pending.is_file() else None)
        col = idx % cols
        row = idx // cols
        x0 = col * tile_w
        y0 = row * (tile_h + label_h)
        if src is not None:
            try:
                with Image.open(src) as im:
                    rgb = im.convert("RGB")
                    dimensions[sid] = [rgb.width, rgb.height]
                    metrics_by_shot.append((sid, _thumb_vec(rgb), _dhash(rgb)))
                    thumb = rgb.copy()
                    thumb.thumbnail((tile_w, tile_h))
                    px = x0 + (tile_w - thumb.width) // 2
                    py = y0 + (tile_h - thumb.height) // 2
                    sheet.paste(thumb, (px, py))
                    present_count += 1
                    status_tag = "SEL" if src == selected else "PND"
            except OSError:
                missing_shots.append(sid)
                metrics_by_shot.append((sid, None, None))
                draw.rectangle((x0 + 2, y0 + 2, x0 + tile_w - 2, y0 + tile_h - 2), outline=(180, 60, 60), width=2)
                status_tag = "ERR"
        else:
            missing_shots.append(sid)
            metrics_by_shot.append((sid, None, None))
            draw.rectangle((x0 + 2, y0 + 2, x0 + tile_w - 2, y0 + tile_h - 2), fill=(32, 34, 42), outline=(120, 70, 70), width=1)
            draw.text((x0 + 12, y0 + tile_h // 2 - 6), "MISSING", fill=(210, 120, 120))
            status_tag = "MISS"
        draw.rectangle((x0, y0 + tile_h, x0 + tile_w, y0 + tile_h + label_h), fill=(26, 28, 36))
        draw.text((x0 + 8, y0 + tile_h + 7), f"#{idx + 1:02d} {sid} [{status_tag}]", fill=(230, 232, 240))

    sheet.save(target, format="JPEG", quality=85)

    adjacent_diffs: list[dict[str, Any]] = []
    for i in range(len(metrics_by_shot) - 1):
        sid_a, vec_a, hash_a = metrics_by_shot[i]
        sid_b, vec_b, hash_b = metrics_by_shot[i + 1]
        if vec_a is None or vec_b is None or hash_a is None or hash_b is None:
            continue
        adjacent_diffs.append(
            {
                "from_shot": sid_a,
                "to_shot": sid_b,
                "mae": round(_vec_mae(vec_a, vec_b), 2),
                "dhash_distance": int((hash_a ^ hash_b).bit_count()),
            }
        )

    rel_path = ""
    try:
        resolved = target.resolve()
        if resolved.is_relative_to(root):
            rel_path = resolved.relative_to(root).as_posix()
    except OSError:
        rel_path = ""

    return {
        "sequence_id": str(sequence_id),
        "contact_sheet_path": str(target),
        "relative_path": rel_path,
        "shot_count": len(seq_shots),
        "present_count": present_count,
        "missing_shots": missing_shots,
        "dimensions": dimensions,
        "adjacent_diffs": adjacent_diffs,
    }


def _vision_audit_contact_sheet(
    provider: str,
    contact_sheet_path: Path,
    sequence_id: str,
) -> list[dict[str, Any]]:
    raw = contact_sheet_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    client = build_chat_client(provider)
    model = (
        os.environ.get("OPENAI_TEXT_MODEL", "gpt-4o-mini")
        if provider == "openai"
        else gemini_verifier_model()
    )
    prompt = (
        f"Audit this labeled storyboard contact sheet for sequence {sequence_id!r}. "
        "Report ONLY concrete continuity defects as JSON: "
        '{"findings": [{"shot_id": "...", "code": "set_jump|axis_flip|missing_bg_cast|fake_ots|prop_regression|floating_object", '
        '"severity": "warning|error", "message": "..."}]}. '
        "Check for: set jumps, 180-degree axis flips, disappearing background cast, "
        "fake-OTS corner chair slides, prop regressions, and floating-object glitches."
    )
    audit = dict(provider=provider, endpoint="chat.completions", model=model,
                 request={"purpose": "sequence_continuity", "sequence_id": sequence_id})
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
            response_format={"type": "json_object"},
            max_tokens=800,
        )
    except Exception as exc:
        cost_audit.record_call(**audit, status="error", error=str(exc))
        raise
    cost_audit.record_call(**audit, status="completed", response=resp)
    content = (resp.choices[0].message.content or "{}").strip()
    parsed = json.loads(content)
    rows = parsed.get("findings") if isinstance(parsed, dict) else []
    return [row for row in (rows or []) if isinstance(row, dict)]


def verify_sequence_continuity(project_id: str, sequence_id: str) -> dict[str, Any]:
    """Build contact sheet and run deterministic (+ optional vision) continuity checks."""
    bundle = read_bundle(project_id)
    master_plate = get_sequence_master_plate(bundle, sequence_id)
    sheet = build_sequence_contact_sheet(project_id, sequence_id)
    issues: list[dict[str, Any]] = []

    if not master_plate:
        issues.append(
            {
                "severity": "warning",
                "code": "missing_master_plate",
                "shot_id": "",
                "message": f"Sequence {sequence_id!r} has no location_master_plate_path or blocking_plate_path configured.",
            }
        )

    for sid in sheet.get("missing_shots") or []:
        issues.append(
            {
                "severity": "error",
                "code": "missing_frame",
                "shot_id": sid,
                "message": f"No selected.png or pending.png found for shot {sid!r}.",
            }
        )

    unique_dims = {tuple(dim) for dim in (sheet.get("dimensions") or {}).values()}
    if len(unique_dims) > 1:
        issues.append(
            {
                "severity": "warning",
                "code": "dimension_mismatch",
                "shot_id": "",
                "message": f"Inconsistent frame dimensions in sequence {sequence_id!r}: {sorted(unique_dims)}.",
            }
        )

    for diff in sheet.get("adjacent_diffs") or []:
        mae = float(diff.get("mae") or 0.0)
        pair = f"{diff.get('from_shot')}->{diff.get('to_shot')}"
        if mae < _NEAR_DUP_MAE_THRESHOLD:
            issues.append(
                {
                    "severity": "warning",
                    "code": "near_duplicate_pose",
                    "shot_id": str(diff.get("to_shot") or ""),
                    "message": f"Adjacent shots {pair} appear nearly identical (MAE={mae:.2f}).",
                }
            )
        elif mae > _EXTREME_JUMP_MAE_THRESHOLD:
            issues.append(
                {
                    "severity": "warning",
                    "code": "extreme_adjacent_jump",
                    "shot_id": str(diff.get("to_shot") or ""),
                    "message": f"Extreme visual jump between adjacent shots {pair} (MAE={mae:.2f}).",
                }
            )

    run_id = None
    vision_status = "skipped"
    vision_findings: list[dict[str, Any]] = []
    vision_error = ""
    if offline_mode():
        vision_status = "skipped_offline"
    else:
        provider = resolve_llm_provider()
        if provider not in ("openai", "gemini"):
            vision_status = "skipped_unavailable"
        elif sheet.get("present_count", 0) > 0:
            run_id = cost_audit.start_run(project_id, {"label": "Sequence continuity", "sequence_id": sequence_id})["run_id"]
            try:
                with cost_audit.audit_scope(project_id=project_id, run_id=run_id):
                    vision_findings = _vision_audit_contact_sheet(
                        provider, Path(sheet["contact_sheet_path"]), sequence_id,
                    )
                vision_status = "completed"
                issues.extend(vision_findings)
            except cost_audit.AuditPersistenceError:
                vision_status = "error"
                raise
            except Exception as exc:
                vision_status = "error"
                vision_error = cost_audit.redact_error(f"{type(exc).__name__}: {exc}")
            finally:
                cost_audit.finish_run(project_id, run_id, vision_status)

    return {
        "sequence_id": str(sequence_id),
        "ok": not any(str(row.get("severity") or "").lower() == "error" for row in issues),
        "master_plate": master_plate,
        "contact_sheet": sheet,
        "audit_run_id": run_id,
        "issues": issues,
        "vision_status": vision_status,
        "vision_findings": vision_findings,
        "vision_error": vision_error,
    }
