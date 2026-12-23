"""Scene wardrobe + look-feel from day-arc kits (Codex-style continuity).

Likeness photos are face identity only. A day-arc wardrobe kit locks signature
garments/accessories; each scene adds a layer delta (open jacket, scarf drape,
restaurant polish) without resetting to pitch-deck clothes.
"""
from __future__ import annotations

import copy
import re
from typing import Any


CONTINUED_SCENE_RE = re.compile(r"(?i)\b(?:CONTINUED|CONTINUOUS)\b")


def _has_word(blob: str, *words: str) -> bool:
    """Whole-word match so 'ward' does not hit 'toward'."""
    for word in words:
        if re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", blob):
            return True
    return False


def is_continued_scene(seq: dict[str, Any]) -> bool:
    """Return True only when the screenplay explicitly marks this scene continuous.

    A repeated location or a nearby scene is not enough: those can happen on another
    day and must remain free to establish a different costume.
    """
    if seq.get("continued_from_sequence_id"):
        return True
    text = " ".join(
        str(seq.get(key) or "")
        for key in ("source_scene_heading", "scene_heading", "scene_heading_base", "default_scene_heading")
    )
    tods = {str(seq.get(key) or "").upper() for key in ("tod", "heading_tod")}
    return "CONTINUOUS" in tods or bool(
        CONTINUED_SCENE_RE.search(text)
    )


def synchronize_continued_wardrobe_sequences(
    sequences: list[dict[str, Any]],
    *,
    characters: list[dict[str, Any]],
    locations: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Annotate scene continuity groups and materialize inherited wardrobe locks.

    Every scene owns a wardrobe group. An explicitly CONTINUED/CONTINUOUS scene joins
    the immediately preceding group. For characters present in both segments, the
    first segment's exact effective costume wins. A wardrobe plate is inherited too.
    """
    rows = [dict(seq) for seq in sequences]
    for row in rows:
        if "wardrobe_kit" in row:
            row["wardrobe_kit"] = copy.deepcopy(row["wardrobe_kit"])
    chars = {str(c.get("id") or ""): c for c in characters if c.get("id")}
    ids = [str(seq.get("id") or f"sequence_{index + 1}") for index, seq in enumerate(rows)]
    index_by_id = {str(seq.get("id") or ""): index for index, seq in enumerate(rows) if seq.get("id")}

    def _raw_parent_idx(idx: int) -> int | None:
        seq = rows[idx]
        sid = ids[idx]
        explicit_parent = str(seq.get("continued_from_sequence_id") or "").strip()
        if explicit_parent:
            if explicit_parent == sid:
                return None
            return index_by_id.get(explicit_parent)
        if idx > 0 and is_continued_scene(seq):
            return idx - 1
        return None

    resolved: dict[int, tuple[int, int | None]] = {}
    for idx in range(len(rows)):
        parent_idx = _raw_parent_idx(idx)
        if parent_idx is None:
            resolved[idx] = (idx, None)
            continue
        chain = [idx]
        visited = {idx: 0}
        cur: int | None = parent_idx
        while cur is not None:
            if cur in visited:
                cycle = chain[visited[cur]:]
                root_idx = min(cycle)
                resolved[idx] = (root_idx, None if idx == root_idx else parent_idx)
                break
            visited[cur] = len(chain)
            chain.append(cur)
            cur = _raw_parent_idx(cur)
        else:
            resolved[idx] = (chain[-1], parent_idx)

    depths: dict[int, int] = {}

    def _depth(idx: int) -> int:
        if idx not in depths:
            _, parent_idx = resolved[idx]
            depths[idx] = 0 if parent_idx is None else _depth(parent_idx) + 1
        return depths[idx]

    for index in sorted(range(len(rows)), key=lambda i: (_depth(i), i)):
        seq = rows[index]
        sid = ids[index]
        root_idx, parent_idx = resolved[index]
        if parent_idx is None:
            seq["wardrobe_continuity_id"] = sid
            seq.pop("wardrobe_continued_from", None)
            seq.pop("wardrobe_inherited_character_ids", None)
            continue

        parent = rows[parent_idx]
        parent_id = ids[parent_idx]
        group_id = ids[root_idx]
        seq["wardrobe_continuity_id"] = group_id
        seq["wardrobe_continued_from"] = parent_id

        parent_cast_ids = set(parent.get("character_ids") or [])
        shared_ids = [cid for cid in (seq.get("character_ids") or []) if cid in parent_cast_ids]
        parent_cast = [chars[cid] for cid in shared_ids if cid in chars]
        inherited: dict[str, str] = {}
        if parent_cast:
            parent_costumes = effective_costume_map(
                parent, parent_cast, locations.get(parent.get("location_id"))
            )
            inherited = {
                cid: str(info.get("effective") or "").strip()
                for cid, info in parent_costumes.items()
                if str(info.get("effective") or "").strip()
            }
        child_costumes = dict(seq.get("costume_by_character") or {})
        child_costumes.update(inherited)
        if child_costumes:
            seq["costume_by_character"] = child_costumes
        seq["wardrobe_inherited_character_ids"] = list(inherited)

        for key in ("wardrobe_day_id", "wardrobe_kit", "wardrobe_plate_path"):
            if parent.get(key) not in (None, "", {}, []):
                seq[key] = copy.deepcopy(parent[key]) if key == "wardrobe_kit" else parent[key]
    return rows


def synchronize_continued_wardrobe_on_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Apply continued-scene wardrobe inheritance to a pre-production bundle."""
    out = dict(bundle)
    seq_wrap = dict(out.get("sequences") or {})
    sequences = list(seq_wrap.get("sequences") or [])
    bible = out.get("bible") or {}
    locations = {
        str(loc.get("id") or ""): loc for loc in (bible.get("locations") or []) if loc.get("id")
    }
    seq_wrap["sequences"] = synchronize_continued_wardrobe_sequences(
        sequences,
        characters=list(bible.get("characters") or []),
        locations=locations,
    )
    out["sequences"] = seq_wrap
    return out


# Day arcs, location remaps and name hints are screenplay-specific, so they live
# in the private story pack (``story_rules.json``), not in code.
NIGHTISH_TODS = ("NIGHT", "EVENING")


def _story_rules() -> dict[str, Any]:
    from storyboard.prepro_store import load_playbook_shared

    return load_playbook_shared("story_rules.json")


def _day_arcs() -> list[dict[str, Any]]:
    return [
        arc
        for arc in (_story_rules().get("day_arcs") or [])
        if isinstance(arc, dict) and str(arc.get("id") or "").strip()
    ]


def day_arc_for_sequence(seq: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return the configured day arc that owns this sequence id, if any."""
    sid = str((seq or {}).get("id") or "").lower()
    if not sid:
        return None
    for arc in _day_arcs():
        if sid in {str(s).lower() for s in (arc.get("sequence_ids") or [])}:
            return arc
    return None


def _day_arc_by_id(day_id: Any) -> dict[str, Any] | None:
    wanted = str(day_id or "").strip()
    if not wanted:
        return None
    return next((arc for arc in _day_arcs() if arc.get("id") == wanted), None)


def _default_day_id(seq: dict[str, Any]) -> str:
    arc = day_arc_for_sequence(seq) or next(iter(_day_arcs()), None)
    return str((arc or {}).get("id") or "")


def day_arc_kits(arc: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    kits = (arc or {}).get("kits") or {}
    return kits if isinstance(kits, dict) else {}


def _blob_for_sequence(seq: dict[str, Any], location: dict[str, Any] | None) -> str:
    parts = [
        str(seq.get("scene_heading") or ""),
        str(seq.get("source_scene_heading") or ""),
        str(seq.get("beat_summary") or ""),
        str(seq.get("id") or ""),
        str((location or {}).get("canonical_name") or ""),
        str((location or {}).get("visual_desc") or ""),
        " ".join(str(t) for t in ((location or {}).get("space_tags") or [])),
    ]
    for el in seq.get("elements") or []:
        if el.get("type") in ("action", "dialogue", "parenthetical"):
            parts.append(str(el.get("text") or ""))
    return " ".join(parts).lower()


def _setting_blob(seq: dict[str, Any], location: dict[str, Any] | None) -> str:
    """Heading + location only — avoid dialogue words (meeting, party, toward→ward)."""
    parts = [
        str(seq.get("scene_heading") or ""),
        str(seq.get("source_scene_heading") or ""),
        str(seq.get("id") or ""),
        str(seq.get("slug") or ""),
        str((location or {}).get("canonical_name") or ""),
        str((location or {}).get("visual_desc") or ""),
        " ".join(str(t) for t in ((location or {}).get("space_tags") or [])),
    ]
    return " ".join(parts).lower()


def _looks_feminine(character: dict[str, Any]) -> bool | None:
    name = str(character.get("name") or "").upper()
    notes = f"{character.get('notes') or ''} {character.get('visual_desc') or ''}".lower()
    if any(k in notes for k in ("woman", "female", "girl", "she/", "her ")):
        return True
    if any(k in notes for k in ("man", "male", "boy", "he/", "his ")):
        return False
    hints = _story_rules().get("name_gender_hints") or {}
    feminine = (
        *(str(n).upper() for n in hints.get("female") or []),
        "MOTHER",
        "WIFE",
        "GIRL",
        "AUNT",
        "SISTER",
        "DAUGHTER",
    )
    masculine = (
        *(str(n).upper() for n in hints.get("male") or []),
        "FATHER",
        "DAD",
        "BROTHER",
        "SON",
    )
    if any(tok in name for tok in feminine):
        return True
    if any(tok in name for tok in masculine):
        return False
    return None


def _layer_rule_matches(rule: dict[str, Any], blob: str, sid: str, tod: str) -> bool:
    if any(str(tok).lower() in sid for tok in rule.get("sequence_id_contains") or []):
        return True
    tods = {str(t).upper() for t in rule.get("tod_any") or []}
    if tods and tod not in tods:
        return False
    if any(str(tok).lower() in blob for tok in rule.get("text_contains") or []):
        return True
    words = [str(w).lower() for w in rule.get("text_words") or []]
    return bool(words) and _has_word(blob, *words)


def scene_layer_key(seq: dict[str, Any], location: dict[str, Any] | None = None) -> str:
    """Day-arc layer only. Empty for sequences outside every configured arc."""
    arc = day_arc_for_sequence(seq)
    if not arc:
        return ""
    blob = _blob_for_sequence(seq, location)
    tod = str(seq.get("tod") or "DAY").upper()
    sid = str(seq.get("id") or "").lower()
    for rule in arc.get("layer_rules") or []:
        if isinstance(rule, dict) and rule.get("layer") and _layer_rule_matches(rule, blob, sid, tod):
            return str(rule["layer"])
    if tod in NIGHTISH_TODS:
        return str(arc.get("night_layer") or "")
    return str(arc.get("day_layer") or "")


def clear_day_arc_if_misfit(seq: dict[str, Any]) -> dict[str, Any]:
    """Strip day-arc kit and leaked arc look_feel from sequences outside every arc."""
    row = dict(seq)
    if day_arc_for_sequence(row):
        return row
    arcs = _day_arcs()
    if (row.get("wardrobe_day_id") or "").strip() in {arc["id"] for arc in arcs}:
        row.pop("wardrobe_day_id", None)
        row.pop("wardrobe_kit", None)
        row.pop("wardrobe_kit_suggested", None)
        # Drop kit-composed overrides so non-date scenes get normal suggestions again.
        row.pop("costume_by_character", None)
        row.pop("costume_suggested", None)
        row.pop("costume_effective", None)
        row.pop("costume_rows", None)
    stale = [str(tok) for arc in arcs for tok in (arc.get("stale_look_tokens") or []) if str(tok)]
    look = str(row.get("look_feel") or "")
    if any(tok in look for tok in stale):
        row.pop("look_feel", None)
    return row


def compact_costume_for_character(
    character: dict[str, Any],
    *,
    seq: dict[str, Any] | None = None,
) -> str:
    """Short mandatory wardrobe phrase that survives provider truncation."""
    cid = str(character.get("id") or "")
    if not seq:
        arc = next((a for a in _day_arcs() if cid in (a.get("compact") or {})), None)
    else:
        arc = day_arc_for_sequence(seq) or _day_arc_by_id(seq.get("wardrobe_day_id"))
    compact = (arc or {}).get("compact") or {}
    if cid in compact:
        return str(compact[cid])
    full = (character.get("costume_lock") or "").strip()
    if not full:
        return ""
    # Keep first two semicolon chunks (base + accessories).
    chunks = [c.strip() for c in full.split(";") if c.strip()]
    short = "; ".join(chunks[:2]) if chunks else full
    return short[:220]


def wardrobe_lock_header(characters: list[dict[str, Any]], seq: dict[str, Any] | None = None) -> str:
    """Mandatory day-arc wardrobe block placed early in prompts."""
    bits: list[str] = []
    for character in characters:
        name = str(character.get("name") or character.get("id") or "").strip()
        compact = compact_costume_for_character(character, seq=seq)
        if not name or not compact:
            continue
        bits.append(f"{name}: {compact}")
    if not bits:
        return ""
    scope = "scene continuity group"
    arc = day_arc_for_sequence(seq) if seq else None
    if seq and (seq.get("wardrobe_day_id") or arc):
        scope = f"day-arc={seq.get('wardrobe_day_id') or (arc or {}).get('id')}"
    elif seq and seq.get("wardrobe_continuity_id"):
        scope = f"scene continuity group={seq.get('wardrobe_continuity_id')}"
    return (
        f"WARDROBE LOCK (mandatory {scope} — identical garments/accessories on EVERY beat "
        "of this scene and its explicitly continued segments; only scripted or "
        "scene-motivated layer deltas; NEVER invent formal suit, "
        "tuxedo, cocktail gown, heels, or likeness-photo wardrobe; text lock wins over "
        "any reference image clothing):\n" + " | ".join(bits)
    )


def wardrobe_kit_for_character(
    character: dict[str, Any],
    *,
    seq: dict[str, Any],
    location: dict[str, Any] | None = None,
) -> dict[str, str] | None:
    """Return base/accessories/layer for this character in the sequence's day arc."""
    cid = str(character.get("id") or "")
    stored = dict(seq.get("wardrobe_kit") or {})
    if cid in stored and isinstance(stored[cid], dict):
        kit = dict(stored[cid])
        layer_key = scene_layer_key(seq, location)
        layers = kit.get("layers") if isinstance(kit.get("layers"), dict) else {}
        return {
            "base": str(kit.get("base") or ""),
            "accessories": str(kit.get("accessories") or ""),
            "layer": str(layers.get(layer_key) or kit.get("layer") or ""),
            "layer_key": layer_key,
            "day_id": str(seq.get("wardrobe_day_id") or _default_day_id(seq)),
        }

    arc = day_arc_for_sequence(seq)
    if not arc:
        return None
    default = day_arc_kits(arc).get(cid)
    if not default:
        return None
    layer_key = scene_layer_key(seq, location)
    layers = default.get("layers") or {}
    return {
        "base": str(default.get("base") or ""),
        "accessories": str(default.get("accessories") or ""),
        "layer": str(layers.get(layer_key) or ""),
        "layer_key": layer_key,
        "day_id": str(arc["id"]),
    }


def compose_costume_from_kit(kit: dict[str, str]) -> str:
    parts = [p for p in (kit.get("base"), kit.get("accessories"), kit.get("layer")) if p]
    return "; ".join(parts)


def suggest_look_feel(
    seq: dict[str, Any],
    location: dict[str, Any] | None = None,
) -> str:
    """Short scene atmosphere line for prompts + Review UI."""
    existing = (seq.get("look_feel") or "").strip()
    if existing:
        return existing
    if (seq.get("look_detail_summary") or "").strip():
        return str(seq["look_detail_summary"]).strip()
    clauses = [str(c).strip() for c in (seq.get("look_detail_clauses") or []) if str(c).strip()]
    if clauses:
        return "; ".join(clauses[:4])

    # Day-arc looks only when this sequence is actually in that arc.
    layer = scene_layer_key(seq, location)
    if layer:
        arc_look = ((day_arc_for_sequence(seq) or {}).get("look_feel_by_layer") or {}).get(layer)
        if arc_look:
            return str(arc_look)

    tod = str(seq.get("tod") or "DAY").upper()
    loc_name = str((location or {}).get("canonical_name") or "location")
    bits = [f"{loc_name} production still, naturalistic motivated light"]
    if tod in ("NIGHT", "EVENING", "DUSK"):
        bits.append("night/dusk grade, cooler shadows, warm practical accents")
    else:
        bits.append("daylight naturalistic grade, soft grain")
    return "; ".join(bits)


def suggest_costume_for_character(
    character: dict[str, Any],
    *,
    seq: dict[str, Any],
    location: dict[str, Any] | None = None,
) -> str:
    """Costume + accessories for this scene — kit first, else heuristic."""
    kit = wardrobe_kit_for_character(character, seq=seq, location=location)
    if kit and (kit.get("base") or kit.get("accessories")):
        return compose_costume_from_kit(kit)

    blob = _setting_blob(seq, location)
    tod = str(seq.get("tod") or "DAY").upper()
    fem = _looks_feminine(character)
    sid = str(seq.get("id") or "").lower()
    formal = _has_word(blob, "office", "meeting", "boardroom", "interview") or "office" in sid
    college = _has_word(blob, "college", "campus", "exam", "hostel") or "college" in sid
    hospital = _has_word(blob, "hospital", "ward", "clinic", "icu") or "hospital" in sid
    rules = _story_rules()
    street_words = (
        "stall",
        "vendor",
        "market",
        "street",
        "streets",
        *(str(w).lower() for w in rules.get("street_keywords") or []),
    )
    street_text = (rules.get("costume_text") or {}).get("street") or {}
    street_food = (
        _has_word(blob, *street_words)
        or "street food" in blob
        or "streets" in sid
    )
    dinner = _has_word(blob, "restaurant", "dinner", "dining") or "restaurant" in sid
    home = (
        _has_word(blob, "bedroom", "home", "apartment", "house", "room")
        or any(tok in sid for tok in ("_room", "_house", "apartment"))
    ) and not street_food

    if hospital:
        return (
            "simple cotton kurta/salwar or plain shirt and trousers, soft cardigan, flats — hospital visitor"
            if fem
            else "plain shirt and trousers, light sweater, closed shoes — hospital visitor, no formal suit"
        )
    if formal:
        return (
            "office-appropriate blouse and trousers; minimal jewelry — workplace"
            if fem
            else "office-appropriate shirt and trousers; closed shoes — workplace, no formal tuxedo"
        )
    if college:
        return "campus casual with jacket and closed shoes"
    if street_food:
        if fem:
            return str(
                street_text.get("female")
                or "casual street layers: kurti or top with jeans, light jacket, crossbody, flats — NOT formal dress"
            )
        return str(
            street_text.get("male")
            or "casual street layers: shirt or sweater, jacket, jeans, closed shoes — NOT formal wear"
        )
    if dinner:
        return (
            "smart-casual dining outfit — NOT a gown"
            if fem
            else "smart-casual jacket or sweater for dining — NOT a tuxedo"
        )
    if home and tod in ("NIGHT", "EVENING"):
        return "at-home night clothes; slippers — no outdoor jacket" if fem else "lounge t-shirt and pants; slippers"
    if home:
        return (
            "casual at-home day clothes; flats"
            if fem
            else "casual at-home day clothes; closed shoes"
        )
    return "scene-appropriate everyday wear for this location — never copy likeness-photo wardrobe"


def suggest_costumes_for_sequence(
    seq: dict[str, Any],
    characters: list[dict[str, Any]],
    location: dict[str, Any] | None = None,
) -> dict[str, str]:
    out: dict[str, str] = {}
    names: dict[str, str] = {}
    for character in characters:
        cid = str(character.get("id") or "")
        if not cid:
            continue
        out[cid] = suggest_costume_for_character(character, seq=seq, location=location)
        names[cid] = str(character.get("name") or cid)
    # Generic suggestions repeat per gender/location; principals must not share an outfit.
    palettes = (
        "deep navy", "warm rust", "olive green", "charcoal grey",
        "maroon", "mustard", "teal", "ivory",
    )
    groups: dict[str, list[str]] = {}
    for cid, text in out.items():
        groups.setdefault(text, []).append(cid)
    for text, cids in groups.items():
        if len(cids) < 2:
            continue
        for index, cid in enumerate(cids):
            others = ", ".join(names[o] for o in cids if o != cid)
            out[cid] = (
                f"{text}; {palettes[index % len(palettes)]} palette — visibly different "
                f"garments and colors from {others}"
            )
    return out


def effective_costume_map(
    seq: dict[str, Any],
    characters: list[dict[str, Any]],
    location: dict[str, Any] | None = None,
) -> dict[str, dict[str, str]]:
    """Per character: suggested, override, accessories, and effective costume strings."""
    suggested = suggest_costumes_for_sequence(seq, characters, location)
    overrides = {
        str(k): str(v).strip()
        for k, v in dict(seq.get("costume_by_character") or {}).items()
        if str(v).strip()
    }
    rows: dict[str, dict[str, str]] = {}
    for character in characters:
        cid = str(character.get("id") or "")
        if not cid:
            continue
        kit = wardrobe_kit_for_character(character, seq=seq, location=location) or {}
        sug = suggested.get(cid) or ""
        over = overrides.get(cid) or ""
        accessories = str(kit.get("accessories") or "")
        assignment = dict((seq.get("wardrobe_assignments") or {}).get(cid) or {})
        rows[cid] = {
            "name": str(character.get("name") or cid),
            "suggested": sug,
            "override": over,
            "accessories": accessories,
            "kit_base": str(kit.get("base") or ""),
            "kit_layer": str(kit.get("layer") or ""),
            "layer_key": str(kit.get("layer_key") or ""),
            "day_id": str(kit.get("day_id") or seq.get("wardrobe_day_id") or ""),
            "effective": over or sug or str(character.get("costume_lock") or ""),
            "source": "override" if over else ("kit" if kit.get("base") else ("suggested" if sug else "bible")),
            "wardrobe_id": str(assignment.get("wardrobe_id") or ""),
            "tryon_path": str(assignment.get("tryon_path") or ""),
            "continuity_group_id": str(
                assignment.get("continuity_group_id")
                or seq.get("wardrobe_continuity_id")
                or seq.get("id")
                or ""
            ),
        }
    return rows


def apply_scene_wardrobe_to_cast(
    cast: list[dict[str, Any]],
    seq: dict[str, Any],
    location: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return cast copies with costume_lock + accessories_lock from scene kit/override."""
    rows = effective_costume_map(seq, cast, location)
    out: list[dict[str, Any]] = []
    for character in cast:
        row = dict(character)
        cid = str(row.get("id") or "")
        info = rows.get(cid) or {}
        costume = (info.get("effective") or "").strip()
        accessories = (info.get("accessories") or "").strip()
        if costume:
            row["costume_lock"] = costume
            row["costume_source"] = info.get("source") or "suggested"
        if info.get("wardrobe_id"):
            row["wardrobe_id"] = info["wardrobe_id"]
        if info.get("tryon_path"):
            row["wardrobe_tryon_path"] = info["tryon_path"]
        if info.get("continuity_group_id"):
            row["wardrobe_continuity_id"] = info["continuity_group_id"]
        if accessories:
            row["accessories_lock"] = accessories
        out.append(row)
    return out


def enrich_sequence_wardrobe_fields(
    seq: dict[str, Any],
    *,
    characters: list[dict[str, Any]],
    location: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach suggested/effective wardrobe fields for UI without wiping overrides."""
    row = dict(seq)
    cast = [
        c
        for c in characters
        if c.get("id") in set(row.get("character_ids") or [])
    ]
    if not cast:
        cast = characters
    cmap = effective_costume_map(row, cast, location)
    row["costume_suggested"] = {cid: info["suggested"] for cid, info in cmap.items()}
    row["costume_effective"] = {cid: info["effective"] for cid, info in cmap.items()}
    row["costume_rows"] = [
        {"character_id": cid, **info} for cid, info in cmap.items()
    ]
    arc = day_arc_for_sequence(row)
    if arc and not row.get("wardrobe_day_id"):
        row["wardrobe_day_id"] = arc["id"]
    if arc and not row.get("wardrobe_kit"):
        kits = day_arc_kits(arc)
        row["wardrobe_kit_suggested"] = {
            cid: kits[cid] for cid in (row.get("character_ids") or []) if cid in kits
        }
    look = (row.get("look_feel") or "").strip()
    suggested_look = suggest_look_feel({**row, "look_feel": ""}, location)
    row["look_feel_suggested"] = suggested_look
    row["look_feel_effective"] = look or suggested_look
    row["scene_layer_key"] = scene_layer_key(row, location)
    return row


def seed_day_arc_on_sequence(
    seq: dict[str, Any],
    *,
    characters: list[dict[str, Any]] | None = None,
    location: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Persist wardrobe_day_id, kit, costumes, and look_feel for day-arc scenes."""
    row = dict(seq)
    arc = day_arc_for_sequence(row)
    if not arc:
        if not force:
            return row
        arc = next(iter(_day_arcs()), None)
        if not arc:
            return row
    kits = day_arc_kits(arc)
    row["wardrobe_day_id"] = arc["id"]
    cast_ids = [str(c) for c in (row.get("character_ids") or [])]
    if characters:
        for character in characters:
            cid = str(character.get("id") or "")
            if cid and cid not in cast_ids and cid in kits:
                cast_ids.append(cid)
    kit: dict[str, Any] = {}
    costumes: dict[str, str] = {}
    for cid in cast_ids:
        if cid not in kits:
            continue
        kit[cid] = kits[cid]
        fake = {"id": cid, "name": cid}
        for character in characters or []:
            if str(character.get("id") or "") == cid:
                fake = character
                break
        costumes[cid] = suggest_costume_for_character(fake, seq=row, location=location)
    if kit:
        row["wardrobe_kit"] = kit
        # Keep day-arc costumes locked to the kit (UI can still edit later).
        row["costume_by_character"] = costumes
    if not (row.get("look_feel") or "").strip():
        row["look_feel"] = suggest_look_feel({**row, "look_feel": ""}, location)
    row["scene_layer_key"] = scene_layer_key(row, location)
    return row


def apply_location_remaps(bundle: dict[str, Any]) -> dict[str, Any]:
    """Point configured sequences (and their shots) at a replacement location.

    Each ``story_rules.location_remaps`` entry names a ``sequence_id`` and the
    ``location`` to use; the location definition is always persisted in the bible.
    """
    remaps = [
        r
        for r in (_story_rules().get("location_remaps") or [])
        if isinstance(r, dict)
        and r.get("sequence_id")
        and isinstance(r.get("location"), dict)
        and (r["location"].get("id"))
    ]
    out = dict(bundle)
    if not remaps:
        return out
    bible = dict(out.get("bible") or {})
    locations = list(bible.get("locations") or [])
    seq_wrap = dict(out.get("sequences") or {})
    sequences = list(seq_wrap.get("sequences") or [])
    shots_wrap = dict(out.get("shot_plan") or {})
    shots = list(shots_wrap.get("shots") or [])
    changed = False

    for remap in remaps:
        target = str(remap["sequence_id"])
        spec = remap["location"]
        loc_id = str(spec["id"])
        target_loc = next((loc for loc in locations if loc.get("id") == loc_id), None)
        if not target_loc:
            target_loc = {
                **copy.deepcopy(spec),
                "refs": [],
                "sequence_ids": [target],
                "scene_count": 1,
            }
            locations.append(target_loc)
        else:
            for key, value in spec.items():
                if key not in ("id", "aliases"):
                    target_loc[key] = copy.deepcopy(value)
            seq_ids = [str(s) for s in (target_loc.get("sequence_ids") or []) if s]
            if target not in seq_ids:
                seq_ids.append(target)
            target_loc["sequence_ids"] = seq_ids
            target_loc["scene_count"] = len(seq_ids)

        rewrite = remap.get("heading_rewrite") or {}
        refresh_tokens = [str(t).lower() for t in remap.get("refresh_look_when_contains") or []]
        for seq in sequences:
            if str(seq.get("id") or "") != target:
                continue
            if seq.get("location_id") != loc_id:
                seq["location_id"] = loc_id
                changed = True
            heading = str(seq.get("scene_heading") or "").upper()
            when = str(rewrite.get("when_contains") or "").upper()
            unless = str(rewrite.get("unless_contains") or "").upper()
            if rewrite.get("to") and when and when in heading and not (unless and unless in heading):
                seq["scene_heading"] = str(rewrite["to"])
                changed = True
            look = (seq.get("look_feel") or "").strip()
            if not look or any(tok in look.lower() for tok in refresh_tokens):
                seq["look_feel"] = suggest_look_feel({**seq, "look_feel": ""}, target_loc)
                changed = True
            if remap.get("scene_layer_key"):
                seq["scene_layer_key"] = str(remap["scene_layer_key"])

        for shot in shots:
            if shot.get("sequence_id") != target:
                continue
            if shot.get("location_id") != loc_id:
                shot["location_id"] = loc_id
                changed = True

    bible["locations"] = locations
    out["bible"] = bible
    if changed:
        seq_wrap["sequences"] = sequences
        out["sequences"] = seq_wrap
        shots_wrap["shots"] = shots
        out["shot_plan"] = shots_wrap
    return out


def seed_story_day_arcs_on_bundle(
    bundle: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Apply location remaps, seed day-arc sequences, and strip misfit kits elsewhere."""
    out = apply_location_remaps(dict(bundle))
    seq_wrap = dict(out.get("sequences") or {})
    sequences = list(seq_wrap.get("sequences") or [])
    characters = list((out.get("bible") or {}).get("characters") or [])
    locations = {
        loc.get("id"): loc
        for loc in ((out.get("bible") or {}).get("locations") or [])
    }
    new_seqs: list[dict[str, Any]] = []
    for seq in sequences:
        seq = clear_day_arc_if_misfit(seq)
        arc = day_arc_for_sequence(seq)
        if not arc:
            new_seqs.append(seq)
            continue
        loc = locations.get(seq.get("location_id"))
        already = (seq.get("wardrobe_day_id") or "").strip() == arc["id"] and bool(
            seq.get("costume_by_character")
        )
        if already and not force:
            new_seqs.append(seq)
            continue
        new_seqs.append(
            seed_day_arc_on_sequence(seq, characters=characters, location=loc, force=True)
        )
    seq_wrap["sequences"] = new_seqs
    out["sequences"] = seq_wrap
    return out
