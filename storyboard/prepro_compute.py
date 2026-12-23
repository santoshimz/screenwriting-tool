"""Deterministic pre-production compute: draft → bible, sequences, shots, board, prompts."""
from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from typing import Any, Iterator

from storyboard.character_locks import resolve_face_visibility_lock
from storyboard.codex_prompt_compiler import is_unpopulated_establishing
from storyboard.generation_policy import (
    TEXT_FREE_CATEGORY,
    dialogue_delivery_invariant,
    framing_criterion,
    grooming_edit_invariant,
    surface_finish_repair_invariant,
    text_free_criterion,
)
from storyboard.prepro_store import list_style_templates, load_playbook, load_playbook_shared

SCENE_RE = re.compile(
    r"(?i)^(INT\.?|EXT\.?|I\s*/\s*E\.?)\.?\s*(.+?)\s*[-–—]\s*"
    r"(DAY|NIGHT|EVENING|MORNING|AFTERNOON|CONTINUOUS|LATER|DAWN|DUSK)\s*$"
)
SCENE_LOOSE_RE = re.compile(
    r"(?i)^(INT\.?|EXT\.?|I\s*/\s*E\.?)\.?\s+(.+?)\s*$"
)
CHAR_CONT = re.compile(r"\s*\(.*?\)\s*$")
SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")
STRONG_BEAT_BREAK_RE = re.compile(
    r"\s*(?:;|\band then\b|\bthen\b)\s*", re.IGNORECASE
)
ORPHAN_BEAT_RE = re.compile(
    r"^(?:he|she|they|it|we|and|but|with|as|while|then|or|of|to|in|on|at|from|into|for)$",
    re.IGNORECASE,
)
ACTIVE_BEAT_RE = re.compile(
    r"\b(?:walks?|runs?|turns?|looks?|stares?|opens?|closes?|raises?|slams?|"
    r"pockets?|checks?|nods?|smiles?|freezes?|leaves?|enters?|sits?|stands?|"
    r"grabs?|throws?|hits?|calls?|whispers?|shouts?|cries?|kisses?|drives?|"
    r"arrives?|collapses?|reaches?|pulls?|pushes?|watches?|sees?|hears?)\b",
    re.IGNORECASE,
)
# Headings whose time of day is relative; story analysis resolves them per scene.
AMBIGUOUS_TODS = frozenset(
    {"CONTINUOUS", "LATER", "MOMENTS LATER", "SAME", "SAME TIME", "CONTINUED", "CONT'D", "CONT"}
)
CAR_CABIN_BEAT_RE = re.compile(
    r"(?i)\b(?:in the car|on the way home|starting the engine|starts? the engine|"
    r"drives? (?:home|away|off)|seatbelt|dashboard|steering)\b"
)
DRIVE_HOME_RE = re.compile(r"(?i)\b(?:way home|drives? (?:home|away)|starting the engine)\b")
_MICRO_ATMOSPHERE_CACHE: dict[tuple[str, ...], re.Pattern[str] | None] = {}


def _micro_atmosphere_re() -> re.Pattern[str] | None:
    """Tiny establishing crumbs (``beat_rules.micro_atmosphere_phrases``) that should not be solo stills."""
    phrases = tuple(
        str(p).strip()
        for p in (load_playbook_shared("beat_rules.json").get("micro_atmosphere_phrases") or [])
        if str(p).strip()
    )
    if phrases not in _MICRO_ATMOSPHERE_CACHE:
        _MICRO_ATMOSPHERE_CACHE[phrases] = (
            re.compile(r"(?i)^(" + "|".join(re.escape(p) for p in phrases) + r")\.?$")
            if phrases
            else None
        )
    return _MICRO_ATMOSPHERE_CACHE[phrases]


def _story_rules() -> dict[str, Any]:
    return load_playbook_shared("story_rules.json")


def _slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().upper()).strip("_")
    return s[:48] or "X"


def character_slug(name: str) -> str:
    """Keep conventional cast IDs while distinguishing lossy name conversions."""
    normalized = " ".join(name.upper().split())
    slug = _slug(normalized).lower()
    if re.fullmatch(r"[A-Z0-9]+(?: [A-Z0-9]+)*", normalized) and len(normalized) <= 48:
        return slug
    suffix = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    return f"{slug[:30]}__{suffix}"


def _norm_elements(beat: dict[str, Any]) -> list[dict[str, str]]:
    if isinstance(beat.get("elements"), list):
        out = []
        for el in beat["elements"]:
            if not isinstance(el, dict):
                continue
            t = str(el.get("type") or "").strip().lower()
            text = str(el.get("text") or "").strip()
            if t and text:
                out.append({"type": t, "text": text})
        return out
    order = ("scene", "action", "character", "parenthetical", "dialogue", "transition")
    out = []
    for t in order:
        text = str(beat.get(t) or "").strip()
        if text:
            out.append({"type": t, "text": text})
    return out


def flatten_draft(draft: dict[str, Any]) -> list[dict[str, Any]]:
    """Flat list of elements, each tagged with ``source_block_index``.

    That is the element's position in the draft's editor blocks (``draft["beats"]``),
    not a storyboard beat: one block can become several storyboard beats, and a
    character cue block merges with the following dialogue block.
    """
    flat: list[dict[str, Any]] = []
    for block_index, block in enumerate(draft.get("beats") or []):
        for el in _norm_elements(block if isinstance(block, dict) else {}):
            flat.append({**el, "source_block_index": block_index})
    return flat


def attach_orphan_dialogue_cues(flat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recover a character cue that an import glued onto the end of the preceding action.

    ``...speaks first.\\n\\nMAYA'S MOTHER`` followed by a cue-less dialogue block becomes
    the trimmed action, a character element, and the dialogue.
    """
    from writing.screenplay_import import looks_like_character

    out: list[dict[str, Any]] = []
    for el in flat:
        prev = out[-1] if out else None
        if el.get("type") == "dialogue" and prev and prev.get("type") == "action":
            lines = [ln for ln in str(prev.get("text") or "").split("\n") if ln.strip()]
            cue = lines[-1].strip() if lines else ""
            if cue and looks_like_character(cue):
                remaining = str(prev["text"]).rstrip()
                remaining = remaining[: len(remaining) - len(cue)].rstrip()
                if remaining:
                    prev["text"] = remaining
                else:
                    out.pop()
                out.append({"type": "character", "text": cue, "source_block_index": prev["source_block_index"]})
        out.append(el)
    return out


def _action_lines(text: str) -> list[str]:
    """Rejoin PDF line wraps; each returned line ends where the writer ended it.

    A short line set on its own (``Wait`` / ``Don't look`` / ``Knock``) is a beat, not a wrap.
    """
    raw = (text or "").replace("\r\n", "\n").strip()
    lines: list[str] = []
    for line in re.split(r"\n+", raw):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            continue
        if not lines:
            lines.append(line)
            continue
        prev = lines[-1]
        if prev.endswith((".", "!", "?", "…", ":", ";", "|")):
            lines.append(line)
        elif (
            line[:1].islower()
            or ORPHAN_BEAT_RE.match(line.split(" ", 1)[0])
            or ORPHAN_BEAT_RE.match(prev.rsplit(" ", 1)[-1])
        ):
            lines[-1] = f"{prev} {line}"
        elif len(prev.split()) <= 3:
            lines.append(line)
        else:
            lines[-1] = f"{prev} {line}"
    return lines


def _is_orphan_fragment(text: str, *, whole: bool = False) -> bool:
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    if not words:
        return True
    micro = _micro_atmosphere_re()
    if micro and micro.match(text.strip()):
        return True
    if whole:
        return False
    # Long clauses are beats even without spaces/punctuation (tests / stylized prose)
    if len(text.strip()) >= 40:
        return False
    if len(words) <= 2 and not text.rstrip().endswith((".", "!", "?")):
        return True
    # A complete sentence is a drawable beat however short ("Call ends.", "Knife still.").
    if text.rstrip().endswith((".", "!", "?", "…")):
        return False
    if ORPHAN_BEAT_RE.match(words[0]) and len(words) <= 3:
        return True
    if (
        len(words) <= 4
        and not ACTIVE_BEAT_RE.search(text)
        and not text.rstrip().endswith((".", "!", "?"))
    ):
        return True
    return False


def _normalize_beat_key(text: str) -> str:
    t = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", t).strip()


def _merge_orphan_beats(parts: list[str], whole: frozenset[str] = frozenset()) -> list[str]:
    """Merge crumbs into neighbors so each beat is a drawable unit of change.

    ``whole`` holds parts the writer ended with a line break; they are never crumbs.
    """
    if not parts:
        return []
    merged: list[str] = [parts[0]]
    for part in parts[1:]:
        prev = merged[-1]
        if _is_orphan_fragment(part, whole=part in whole) or _is_orphan_fragment(prev, whole=prev in whole):
            glue = "" if prev.endswith("-") else " "
            merged[-1] = f"{prev}{glue}{part}".strip()
        else:
            merged.append(part)
    return merged


def coalesce_visual_beats(
    parts: list[str],
    *,
    max_beats: int | None = None,
    whole: frozenset[str] = frozenset(),
) -> list[str]:
    """Dedupe near-identical beats and optionally cap count by merging neighbors."""
    parts = [p for p in parts if str(p).strip()]
    if not parts:
        return []

    # Drop consecutive exact/near-exact duplicates BEFORE orphan merges,
    # so "Menus open." ×2 cannot glue into one line twice.
    deduped: list[str] = []
    for part in parts:
        key = _normalize_beat_key(part)
        if deduped and _normalize_beat_key(deduped[-1]) == key:
            continue
        deduped.append(part)

    parts = _merge_orphan_beats(deduped, whole)

    # Drop later repeats of the same short/medium dramatic line (script rewrites).
    unique: list[str] = []
    seen: set[str] = set()
    for part in parts:
        key = _normalize_beat_key(part)
        fingerprint = key if len(key) <= 96 else key[:96]
        if fingerprint in seen and len(key) < 140:
            continue
        seen.add(fingerprint)
        unique.append(part)

    def _merge_score(a: str, b: str) -> tuple[int, int]:
        # Prefer merging short / passive neighbors.
        return (len(a) + len(b), 0 if ACTIVE_BEAT_RE.search(a + " " + b) else -1)

    while max_beats is not None and len(unique) > max_beats and len(unique) >= 2:
        best_i = 0
        best_score = _merge_score(unique[0], unique[1])
        for i in range(1, len(unique) - 1):
            score = _merge_score(unique[i], unique[i + 1])
            if score < best_score:
                best_score = score
                best_i = i
        unique[best_i] = f"{unique[best_i]} {unique[best_i + 1]}".strip()
        del unique[best_i + 1]

    return unique


def split_action_into_visual_beats(text: str, *, granular: bool = True) -> list[str]:
    """Split action prose into screenwriting visual beats (drawable units of change).

    Hollywood beat sense (McKee / coverage craft), not every sentence fragment:
    - A beat is a unit of change — intention, power, information, emotion, or blocking.
    - Dialogue is a first-class beat elsewhere (the spoken turn / reaction frame).
    - Establishing atmosphere can stay one beat; new physical or dramatic moves split.
    - PDF line wraps and orphan crumbs are rejoined so we never board \"He\" alone.
    """
    lines = _action_lines(text)
    if not lines:
        return []
    cleaned = " ".join(lines)
    if not granular:
        return [cleaned]

    candidates: list[str] = []
    whole: set[str] = set()
    for line in lines:
        sentences = [s.strip() for s in SENTENCE_BREAK_RE.split(line) if s.strip()]
        for sentence in sentences:
            if len(sentence) >= 160 and STRONG_BEAT_BREAK_RE.search(sentence):
                pieces = STRONG_BEAT_BREAK_RE.split(sentence)
                candidates.extend(piece.strip(" ,") for piece in pieces if piece.strip(" ,"))
            else:
                candidates.append(sentence)
        # The writer ended this line, so its last sentence is complete even without a full stop.
        if sentences and sentences[-1][:1].isupper():
            whole.add(candidates[-1])

    return coalesce_visual_beats(candidates, whole=frozenset(whole)) or [cleaned]


def _expand_action_elements(
    elements: list[dict[str, Any]], *, granular: bool
) -> list[dict[str, Any]]:
    """Expand action prose into visual beats; dialogue blocks stay intact upstream."""
    expanded: list[dict[str, Any]] = []
    for el in elements:
        if el.get("type") != "action":
            expanded.append(el)
            continue
        parts = split_action_into_visual_beats(str(el.get("text") or ""), granular=granular)
        for part_index, part in enumerate(parts):
            expanded.append(
                {
                    **el,
                    "text": part,
                    "source_action_part": part_index,
                    "source_action_parts": len(parts),
                }
            )
    return expanded


def parse_heading(text: str) -> dict[str, str] | None:
    """Parse a scene slug into INT/EXT, place, and time of day."""
    raw = (text or "").strip()
    if not raw:
        return None
    m = SCENE_RE.match(raw)
    if m:
        ie = re.sub(r"\s+", "", m.group(1).upper()).replace(".", "")
        if ie in ("IE", "I/E"):
            ie = "I/E"
        return {
            "ie": ie,
            "place_raw": m.group(2).strip(),
            "tod": m.group(3).upper(),
            "heading": raw,
        }
    m2 = SCENE_LOOSE_RE.match(raw)
    if not m2:
        return None
    place = m2.group(2).strip()
    tod = "DAY"
    # Trailing TOD without a dash: "INT. OFFICE NIGHT"
    tod_m = re.search(
        r"(?i)\b(DAY|NIGHT|EVENING|MORNING|AFTERNOON|CONTINUOUS|LATER|DAWN|DUSK)\s*$",
        place,
    )
    if tod_m:
        tod = tod_m.group(1).upper()
        place = place[: tod_m.start()].strip(" -–—")
    ie = re.sub(r"\s+", "", m2.group(1).upper()).replace(".", "")
    if ie in ("IE", "I/E"):
        ie = "I/E"
    if not place:
        return None
    return {
        "ie": ie,
        "place_raw": place,
        "tod": tod,
        "heading": raw,
    }


def _format_ie(ie: str) -> str:
    u = (ie or "INT").upper()
    if u in ("I/E", "IE"):
        return "I/E."
    if u.startswith("EXT"):
        return "EXT."
    return "INT."


def build_default_scene_heading(
    *,
    parsed: dict[str, str],
    canonical_place: str,
    elements: list[dict[str, Any]] | None = None,
    cast_names: list[str] | None = None,
    summary: str | None = None,
) -> str:
    """Return a short scene title. Prefers ``summary``; otherwise the slug base.

    Slug form (INT/EXT) is stored separately as ``scene_heading_base`` / source.
    """
    text = (summary or "").strip()
    if text:
        from storyboard.scene_summary import format_heading_with_summary

        return format_heading_with_summary("", text)
    place = (canonical_place or parsed.get("place_raw") or "LOCATION").strip()
    place = re.sub(r"\s+", " ", place).upper()
    tod = (parsed.get("tod") or "DAY").strip().upper() or "DAY"
    return f"{_format_ie(parsed.get('ie') or 'INT')} {place} - {tod}"


def _normalize_place(place_raw: str, identity: dict[str, Any]) -> dict[str, Any]:
    raw = place_raw.strip()
    cleaned = raw
    for pat in identity.get("strip_patterns") or []:
        cleaned = re.sub(pat, " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().upper()
    best: dict[str, Any] | None = None
    best_score = -1
    for group in identity.get("alias_groups") or []:
        canon = str(group.get("canonical") or "").upper()
        aliases = [str(a).upper() for a in (group.get("aliases") or [])]
        tokens = cleaned.split()
        score = -1
        if cleaned == canon or cleaned in aliases:
            score = 1000 + max(len(cleaned), len(canon))
        else:
            for a in aliases:
                if not a:
                    continue
                # Prefer more specific alias contained in the cleaned place
                # (e.g. "MAYA'S HOUSE" contains alias "MAYA'S HOUSE";
                # do NOT match bare "HOUSE" upward into longer place names).
                if a == cleaned:
                    score = max(score, 1000 + len(a))
                elif a in cleaned:
                    score = max(score, len(a))
            if any(tok == canon for tok in tokens):
                score = max(score, len(canon))
        if score > best_score:
            best_score = score
            best = {
                "canonical_name": canon,
                "aliases": list({*aliases, cleaned, raw.upper()}),
                "space_tags": list(group.get("space_tags") or []),
                "visual_desc": str(group.get("visual_desc") or ""),
            }
    if best is not None and best_score >= 0:
        return best
    return {
        "canonical_name": cleaned or raw.upper(),
        "aliases": [cleaned or raw.upper()],
        "space_tags": [],
        "visual_desc": cleaned.title() if cleaned else raw,
    }


def _clean_character(name: str) -> str:
    n = CHAR_CONT.sub("", (name or "").strip()).strip()
    n = re.sub(r"\s+", " ", n)
    n = n.rstrip(":").strip()
    return n.upper()


def _is_real_character_name(name: str) -> bool:
    """Drop slug/direction false positives that leaked in as character cues."""
    n = _clean_character(name)
    if not n or len(n) < 2:
        return False
    if re.match(
        r"^(?:CUT\s+TO|FADE|TITLE\s+CARD|NOW\s+BACK|FLASHBACK|INTERMISSION|"
        r"THE\s+END|CONTINUED|OMITTED|TITLE\s*:)",
        n,
        re.I,
    ):
        return False
    if len(n.split()) > 5:
        return False
    return True


def iter_beats(els: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """One storyboard beat per action unit or dialogue turn, in script order.

    Shared by compute and story analysis so both number the same beats.
    """
    i = 0
    while i < len(els):
        el = els[i]
        beat = {"el": el, "action": "", "dialogue": "", "speaker": "", "parenthetical": "",
                "speaker_extension": "", "block_index": el["source_block_index"]}
        if el["type"] == "action":
            beat["action"] = el["text"]
            i += 1
        elif el["type"] == "character":
            beat["speaker"] = _clean_character(el["text"])
            ext = CHAR_CONT.search(str(el.get("text") or "").strip())
            beat["speaker_extension"] = ext.group(0).strip().strip("()").strip().upper() if ext else ""
            if i + 1 < len(els) and els[i + 1]["type"] == "parenthetical":
                beat["parenthetical"] = str(els[i + 1].get("text") or "").strip()
                i += 1
            if i + 1 < len(els) and els[i + 1]["type"] == "dialogue":
                beat["dialogue"] = els[i + 1]["text"]
                beat["block_index"] = els[i + 1]["source_block_index"]
                i += 2
            else:
                i += 1
                continue
        elif el["type"] == "dialogue":
            # Cue-less dialogue (import miss): keep the spoken line, flag the speaker.
            beat["dialogue"] = str(el.get("text") or "")
            i += 1
        else:
            i += 1
            continue
        yield beat


_TURN_CUE_RE = re.compile(r"^([A-Z][A-Z0-9 .'\-]{1,30}):\s+(.+)$")


def parse_dialogue_turns(speaker: str, dialogue: str) -> list[dict[str, str]]:
    """Parse dialogue into structured ``[{speaker, text}]`` turns.

    Handles both single-speaker multi-line blocks and embedded ``SPEAKER: line``
    multi-speaker exchanges without mutating legacy ``speaker``/``dialogue`` fields.
    """
    raw = str(dialogue or "").replace("\r\n", "\n").strip()
    if not raw:
        return []
    default_spk = _clean_character(speaker) if speaker else ""
    turns: list[dict[str, str]] = []
    for line in raw.split("\n"):
        clean = re.sub(r"[ \t]+", " ", line).strip()
        if not clean:
            continue
        m = _TURN_CUE_RE.match(clean)
        if m:
            cue = _clean_character(m.group(1))
            text = m.group(2).strip()
            if cue and text:
                turns.append({"speaker": cue, "text": text})
                continue
        if turns and not _TURN_CUE_RE.match(clean):
            turns[-1]["text"] = f"{turns[-1]['text']} {clean}".strip()
        else:
            turns.append({"speaker": default_spk, "text": clean})
    return turns


def beat_key(action: str, dialogue: str) -> str:
    """How story-pack beat entries find their beat: the beat's own normalized text."""
    return _kw_norm(action or dialogue)


def draft_granular_beats(draft: dict[str, Any]) -> bool:
    granularity = str(
        draft.get("storyboard_granularity")
        or os.environ.get("PREPRO_STORYBOARD_GRANULARITY", "beat")
    ).strip().lower()
    return granularity not in ("scene", "compact", "legacy")


def script_scene_beats(draft: dict[str, Any]) -> list[dict[str, Any]]:
    """Beats per scene exactly as compute will draw them, with ids and lookup keys."""
    granular = draft_granular_beats(draft)
    scenes: list[dict[str, Any]] = []
    for el in attach_orphan_dialogue_cues(flatten_draft(draft)):
        if el["type"] == "scene":
            if parse_heading(el["text"]):
                scenes.append({"scene_index": len(scenes) + 1, "elements": []})
            continue
        if not scenes or (el["type"] == "character" and not _is_real_character_name(el["text"])):
            continue
        scenes[-1]["elements"].append(el)
    out = []
    for scene in scenes:
        beats, seen = [], Counter()
        for n, beat in enumerate(iter_beats(_expand_action_elements(scene["elements"], granular=granular)), start=1):
            key = beat_key(beat["action"], beat["dialogue"])
            seen[key] += 1
            beats.append(
                {
                    "id": f"b{n}",
                    "kind": "dialogue" if beat["dialogue"] else "action",
                    "speaker": beat["speaker"],
                    "parenthetical": beat["parenthetical"],
                    "text": beat["dialogue"] or beat["action"],
                    "key": key,
                    "occurrence": seen[key],
                }
            )
        out.append({"scene_index": scene["scene_index"], "beats": beats})
    return out


def _character_aliases() -> dict[str, str]:
    raw = _story_rules().get("character_aliases") or {}
    return {
        _clean_character(a): _clean_character(c)
        for a, c in (raw.items() if isinstance(raw, dict) else [])
        if _clean_character(a) and _clean_character(c) and _clean_character(a) != _clean_character(c)
    }


def _canonical_character(name: str, aliases: dict[str, str]) -> str:
    key = _clean_character(name)
    return aliases.get(key, key)


def _scene_plan_beats(scene_plan: dict[str, Any], scene_index: int | None) -> dict[tuple[str, int], dict[str, Any]]:
    scene = (scene_plan.get(str(scene_index)) or {}) if scene_index else {}
    return {
        (str(b.get("key") or ""), int(b.get("occurrence") or 1)): b
        for b in scene.get("beats") or []
        if isinstance(b, dict) and b.get("key")
    }


def _pick_shot_assign(action: str, dialogue: str, is_scene_open: bool, vocab: dict) -> dict:
    text = f"{action} {dialogue}".lower()
    for rule in vocab.get("rules") or []:
        when = rule.get("when") or {}
        if when.get("is_scene_open") and not is_scene_open:
            continue
        if when.get("has_dialogue") and not dialogue:
            continue
        if when.get("has_action") and not action:
            continue
        kws = when.get("action_keywords") or []
        if kws and not any(k.lower() in text for k in kws):
            continue
        if when.get("is_scene_open") or when.get("has_dialogue") or kws or when.get("has_action"):
            return dict(rule.get("assign") or {})
    return {"shot_size": "MS", "coverage": "master", "angle": "eye-level", "movement": "static"}


def _kw_norm(text: str) -> str:
    """Lowercase with hyphens/underscores as spaces so "mother-in-law" matches "MOTHER IN LAW"."""
    return " ".join(re.sub(r"[-_\u2010-\u2015]", " ", str(text or "").lower()).split())


def scene_context(
    texts: list[str], cast_names: list[str], index: int | None = None
) -> dict[str, Any]:
    """Scene-wide facts for rules scoped to a whole scene rather than one beat.

    ``index`` is the scene's 1-based position among the script's scene headings, the key
    story-analysis rules use (``scene_indexes``).
    """
    return {
        "text": _kw_norm(" ".join([*texts, *cast_names])),
        "cast": {str(n).strip().upper() for n in cast_names if str(n).strip()},
        "index": index,
    }


def sequence_scene_index(seq: dict[str, Any]) -> int | None:
    if seq.get("scene_index"):
        return int(seq["scene_index"])
    m = re.match(r"^seq_(\d+)_", str(seq.get("id") or ""))
    return int(m.group(1)) if m else None


def scene_space_tags(location: dict[str, Any] | None, seq: dict[str, Any] | None) -> list[str]:
    """Location tags with interior/exterior taken from this scene's own INT./EXT. slug."""
    tags = [t for t in ((location or {}).get("space_tags") or []) if t not in ("interior", "exterior")]
    ie = str((seq or {}).get("ie") or "").upper()
    if not ie:
        return list((location or {}).get("space_tags") or [])
    if ie.startswith("INT") or ie == "I/E":
        tags.append("interior")
    if ie.startswith("EXT") or ie == "I/E":
        tags.append("exterior")
    return tags


def _scene_scope_ok(rule: dict[str, Any], scene: dict[str, Any] | None) -> bool:
    """Evaluate optional scene-scoped rule fields.

    ``scene_indexes`` limits a rule to specific scenes (1-based heading order);
    ``require_cast`` / ``forbid_cast`` compare against the scene cast (character names);
    ``scene_require_keywords`` / ``scene_forbid_keywords`` against all scene text, so a
    family dinner stays a family dinner on beats that never say "in-law".
    ``after_cue`` / ``until_cue`` bound a rule to part of a scene: it applies from the beat
    whose text completes ``after_cue`` up to (not including) the beat that completes
    ``until_cue``, judged on ``so_far`` (scene text up to and including this beat).
    Without ``so_far`` only the opening phase (no ``after_cue``) applies.
    """
    indexes = rule.get("scene_indexes")
    if indexes and (not scene or scene.get("index") not in {int(i) for i in indexes}):
        return False
    after, until = _kw_norm(rule.get("after_cue") or ""), _kw_norm(rule.get("until_cue") or "")
    so_far = (scene or {}).get("so_far")
    if after and (so_far is None or after not in so_far):
        return False
    if until and so_far is not None and until in so_far:
        return False
    if not scene:
        return True
    cast = scene.get("cast") or set()
    text = scene.get("text") or ""
    required_cast = [str(n).strip().upper() for n in rule.get("require_cast") or [] if str(n).strip()]
    if required_cast and not all(n in cast for n in required_cast):
        return False
    if any(str(n).strip().upper() in cast for n in rule.get("forbid_cast") or []):
        return False
    required_kw = [_kw_norm(k) for k in rule.get("scene_require_keywords") or [] if _kw_norm(k)]
    if required_kw and not any(k in text for k in required_kw):
        return False
    if any(_kw_norm(k) and _kw_norm(k) in text for k in rule.get("scene_forbid_keywords") or []):
        return False
    return True


def _blocking_template_matches(
    tmpl: dict[str, Any], low: str, tags: set[str], car_cabin: bool
) -> bool:
    """Evaluate one declarative blocking template (see playbooks/blocking.json).

    Optional fields, checked in order:
    ``scene_wide`` (story-analysis staging: every beat of its scenes, except car-cabin beats
    when ``skip_car_cabin_beats``), ``match_car_cabin_beat`` (win on car-cabin beats),
    ``forbid_keywords_on_car_cabin_beat``,
    ``forbid_keywords``, ``require_keywords``, ``space_tags`` with ``space_tags_mode``
    (``require`` | ``prefer``), ``return_on_space_match``, ``fallback_require_keywords``
    (used when ``prefer`` tags miss), then the template ``keywords``. Scene-scoped fields
    (``require_cast``, ``forbid_cast``, ``scene_require_keywords``, ``scene_forbid_keywords``)
    are checked first by ``_scene_scope_ok``.
    """
    if tmpl.get("scene_wide"):
        return not (car_cabin and tmpl.get("skip_car_cabin_beats"))
    if tmpl.get("match_car_cabin_beat") and car_cabin:
        return True
    if car_cabin and any(k in low for k in tmpl.get("forbid_keywords_on_car_cabin_beat") or []):
        return False
    if any(k in low for k in tmpl.get("forbid_keywords") or []):
        return False
    required = tmpl.get("require_keywords") or []
    if required and not any(k in low for k in required):
        return False
    space = set(tmpl.get("space_tags") or [])
    if space:
        hit = bool(space & tags)
        mode = str(tmpl.get("space_tags_mode") or "require")
        if mode == "require" and not hit:
            return False
        if hit and tmpl.get("return_on_space_match"):
            return True
        if not hit and mode == "prefer":
            fallback = tmpl.get("fallback_require_keywords") or []
            if fallback and not any(k in low for k in fallback):
                return False
    return any(str(k).lower() in low for k in tmpl.get("keywords") or [])


def _blocking_for(
    text: str,
    blocking_pb: dict,
    space_tags: list[str] | None = None,
    scene: dict[str, Any] | None = None,
) -> str:
    low = text.lower()
    tags = set(space_tags or [])
    car_cabin = bool(CAR_CABIN_BEAT_RE.search(low))
    scene = scene or scene_context([text], [])
    for tmpl in blocking_pb.get("templates") or []:
        if not tmpl.get("keywords") and not tmpl.get("scene_wide"):
            continue
        if not _scene_scope_ok(tmpl, scene):
            continue
        if _blocking_template_matches(tmpl, low, tags, car_cabin):
            return str(tmpl.get("text") or "")
    for tmpl in blocking_pb.get("templates") or []:
        if not tmpl.get("keywords") and not tmpl.get("scene_wide"):
            return str(tmpl.get("text") or "")
    return "Motivated blocking from action."


def _mentions(text_upper: str, name: str, row: dict[str, Any]) -> bool:
    return any(
        re.search(rf"(?<![A-Z0-9]){re.escape(token.upper())}(?![A-Z0-9])", text_upper)
        for token in [name, *(row.get("aliases") or [])]
        if token and len(token) >= 3
    )


def _cast_ids_for_text(
    text: str,
    char_stats: dict[str, dict[str, Any]],
    base_ids: list[str] | None = None,
) -> list[str]:
    """Characters for one beat.

    Prefer names actually mentioned in the beat (action/dialogue), but when a
    scene cast is set, never promote off-scene name-drops onto camera.
    Example: joking about an absent friend at a two-top keeps the couple on set.
    Scene/base cast is the fallback when the beat names nobody in-scene.
    """
    mentioned: list[str] = []
    low = (text or "").upper()
    names = sorted(char_stats.keys(), key=len, reverse=True)
    for name in names:
        if not name or len(name) < 3:
            continue
        # Word-ish boundary so FRIEND does not match "friends".
        if not _mentions(low, name, char_stats[name]):
            continue
        cid = char_stats[name]["id"]
        if cid not in mentioned:
            mentioned.append(cid)
    base = list(base_ids or [])
    if not mentioned:
        return base
    if not base:
        # No scene cast configured — legacy: mentions define the beat cast.
        return mentioned
    # Scene cast is authoritative for who may appear on camera.
    on_camera = [cid for cid in mentioned if cid in base]
    if on_camera:
        # Keep scene order for continuity (e.g. leads before guests).
        ordered = [cid for cid in base if cid in on_camera]
        for cid in on_camera:
            if cid not in ordered:
                ordered.append(cid)
        return ordered
    # Off-scene name-drop only (joke / reference) → keep the scene leads.
    return base


def _off_camera_mentions(
    text: str,
    char_stats: dict[str, dict[str, Any]],
    on_camera_ids: list[str],
) -> list[str]:
    """Names mentioned in beat text who are not in the on-camera cast."""
    mentioned: list[str] = []
    low = (text or "").upper()
    on_set = set(on_camera_ids or [])
    names = sorted(char_stats.keys(), key=len, reverse=True)
    for name in names:
        if not name or len(name) < 3:
            continue
        if not _mentions(low, name, char_stats[name]):
            continue
        cid = char_stats[name]["id"]
        if cid in on_set:
            continue
        if name not in mentioned:
            mentioned.append(name)
    return mentioned


def _cast_ids_for_beat(
    text: str,
    char_stats: dict[str, dict[str, Any]],
    *,
    scene_ids: list[str] | None = None,
    speaker: str | None = None,
) -> list[str]:
    """Resolve per-beat cast from dialogue/action; fall back to scene cast."""
    scene = list(scene_ids or [])
    cast_ids = _cast_ids_for_text(text, char_stats, scene)
    if speaker:
        sp = (speaker or "").upper().strip()
        for c in char_stats.values():
            if (c.get("name") or "").upper() != sp:
                continue
            cid = c["id"]
            # Do not add an off-scene speaker onto camera when scene cast is set.
            if scene and cid not in scene:
                break
            if cid not in cast_ids:
                cast_ids.append(cid)
            break
    return cast_ids


def _chars_by_ids(
    char_lookup: dict[str, dict[str, Any]], ids: list[str]
) -> list[dict[str, Any]]:
    return [char_lookup[cid] for cid in ids if cid in char_lookup]


def _lens_mm(size: str, space_tags: list[str], lenses: dict) -> int:
    defaults = lenses.get("defaults") or {}
    by_space = lenses.get("by_space") or {}
    for tag in space_tags:
        table = by_space.get(tag) or {}
        if size in table:
            return int(table[size])
    return int(defaults.get(size) or 40)


_NEGATORS = {"no", "not", "never", "without", "nobody", "none", "nor", "neither", "cannot"}


def _phrase_hit(keyword: str, text_norm: str) -> int:
    """Length of a whole-word, non-negated match of ``keyword`` in ``text_norm`` (0 if none).

    Allows simple inflections ("laugh" → "laughs", "smile" → "smiled"); a match preceded
    within three words by a negator ("no one touches") does not count.
    """
    kw = _kw_norm(keyword)
    if not kw:
        return 0
    pattern = rf"(?<![a-z0-9]){re.escape(kw)}(?:s|es|d|ed|ing)?(?![a-z0-9])"
    for m in re.finditer(pattern, text_norm):
        before = re.findall(r"[a-z0-9']+", text_norm[: m.start()])[-3:]
        if any(w in _NEGATORS or w.endswith("n't") for w in before):
            continue
        return len(kw)
    return 0


def _expression_rule_text(rule: dict[str, Any]) -> str:
    """Human-readable verifier criterion for an expression rule."""
    if str(rule.get("rule") or "").strip():
        return str(rule["rule"]).strip()
    clause = str(rule.get("prompt_clause") or "").strip()
    clause = re.sub(r"^EXPRESSION\s*(\([^)]*\))?\s*:\s*", "", clause, flags=re.I)
    who = re.match(r"^EXPRESSION\s*\(([^)]*)\)", str(rule.get("prompt_clause") or ""), re.I)
    prefix = f"Expression ({who.group(1)})" if who else "Expression"
    return f"{prefix}: {clause}" if clause else f"{prefix}: {rule.get('id')}"


def _match_expression_rules(rules: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Expression rules hit by this beat, with ``conflicts_with`` resolved by specificity."""
    text_norm = _kw_norm(text)
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for order, rule in enumerate(rules):
        best = max((_phrase_hit(k, text_norm) for k in rule.get("keywords") or []), default=0)
        if best:
            scored.append((best, order, rule))
    kept: list[tuple[int, int, dict[str, Any]]] = []
    for best, order, rule in sorted(scored, key=lambda row: (-row[0], row[1])):
        rid = str(rule.get("id") or "")
        clash = any(
            rid in (other.get("conflicts_with") or []) or str(other.get("id")) in (rule.get("conflicts_with") or [])
            for _b, _o, other in kept
        )
        if not clash:
            kept.append((best, order, rule))
    return [rule for _b, _o, rule in sorted(kept, key=lambda row: row[1])]


def _physics_locks(
    text: str,
    physics: dict,
    continuity: dict,
    space_tags: list[str],
    scene: dict[str, Any] | None = None,
    *,
    beat_plan: dict[str, Any] | None = None,
    beat_id: str = "",
) -> list[dict]:
    """Physics and continuity locks for one beat.

    A story-pack ``beat_plan`` with performances replaces the keyword guesses for
    expression, eyeline and posture on that beat.
    """
    locks: list[dict] = []
    low = (text or "").lower()
    planned = _beat_plan_locks(beat_plan, beat_id or "beat")
    scene = scene or scene_context([text or ""], [])
    effective_tags = list(space_tags or [])
    # Drive-home / cabin beats on an exterior sequence still need car laterality locks.
    if CAR_CABIN_BEAT_RE.search(low) and "car" not in effective_tags:
        effective_tags = [*effective_tags, "car", "vehicle"]
    for a in physics.get("anatomy") or []:
        locks.append(
            {
                "id": a["id"],
                "kind": "anatomy",
                "scope": "character",
                "rule": a["rule"],
                "prompt_clause": a["prompt_clause"],
            }
        )
    # Always apply: expression follows the beat — never copy likeness stare
    expr_default = physics.get("expression_default") or {}
    keyword_expr: list[dict] = []
    locks.extend(planned)
    expression_rules = [] if planned else [
        p for p in physics.get("expression_keywords") or [] if _scene_scope_ok(p, scene)
    ]
    for p in _match_expression_rules(expression_rules, text):
        keyword_expr.append(
            {
                "id": p["id"],
                "kind": "expression",
                "scope": "shot",
                "rule": _expression_rule_text(p),
                "prompt_clause": p["prompt_clause"],
            }
        )
    # Beat-specific expression locks first so they win over the generic default.
    locks.extend(keyword_expr)
    if expr_default:
        locks.append(
            {
                "id": expr_default.get("id") or "beat_motivated_expression",
                "kind": "expression",
                "scope": "shot",
                "rule": expr_default.get("rule") or "Expression follows scene",
                "prompt_clause": expr_default.get("prompt_clause")
                or "EXPRESSION motivated by scene — never default serious likeness stare",
            }
        )
    # Always apply: no unscripted glasses/specs
    acc_default = physics.get("accessory_default") or {}
    if acc_default:
        locks.append(
            {
                "id": acc_default.get("id") or "no_unscripted_glasses",
                "kind": "accessory",
                "scope": "shot",
                "rule": acc_default.get("rule") or "No unscripted glasses",
                "prompt_clause": acc_default.get("prompt_clause")
                or "no eyeglasses unless scripted",
            }
        )
    for p in physics.get("accessory_keywords") or []:
        if not _scene_scope_ok(p, scene):
            continue
        if any(k.lower() in low for k in (p.get("keywords") or [])):
            locks.append(
                {
                    "id": p["id"],
                    "kind": "accessory",
                    "scope": "shot",
                    "rule": f"Accessory: {p['id']}",
                    "prompt_clause": p["prompt_clause"],
                }
            )
    for p in [] if planned else physics.get("eyeline_facing") or []:
        if not _scene_scope_ok(p, scene):
            continue
        if any(k.lower() in low for k in (p.get("keywords") or [])):
            locks.append(
                {
                    "id": p["id"],
                    "kind": "eyeline",
                    "scope": "shot",
                    "rule": f"Eyeline/facing: {p['id']}",
                    "prompt_clause": p["prompt_clause"],
                }
            )
    restaurantish = "restaurant" in effective_tags or "dining" in effective_tags
    for p in [] if planned else physics.get("posture_keywords") or []:
        if not _scene_scope_ok(p, scene):
            continue
        # Avoid walking/standing keyword bleed on seated dinner table beats.
        if restaurantish and any(
            str(k).lower() in low for k in (p.get("suppress_in_dining_when") or [])
        ):
            continue
        if any(k.lower() in low for k in (p.get("keywords") or [])):
            locks.append(
                {
                    "id": p["id"],
                    "kind": "posture",
                    "scope": "shot",
                    "rule": f"Posture: {p['id']}",
                    "prompt_clause": p["prompt_clause"],
                }
            )
    # Seated dinner default when restaurant tags and no standing exit language.
    if restaurantish and not planned and not any(lk.get("id") == "seated" for lk in locks):
        if not any(k in low for k in ("stand", "stands", "leaves", "walks out")):
            locks.append(
                {
                    "id": "seated",
                    "kind": "posture",
                    "scope": "shot",
                    "rule": "Posture: seated",
                    "prompt_clause": "characters seated at their table unless this beat explicitly stands them up",
                }
            )
    for p in physics.get("prop_keywords") or []:
        if not _scene_scope_ok(p, scene):
            continue
        if any(k.lower() in low for k in (p.get("keywords") or [])):
            locks.append(
                {
                    "id": p["id"],
                    "kind": "prop",
                    "scope": "shot",
                    "rule": f"Prop: {p['id']}",
                    "prompt_clause": p["prompt_clause"],
                }
            )
    # A scene with its own staging lock (story analysis) drops generic seating/eyeline guesses.
    scene_staged = any(
        lock.get("supersedes_generic") and lock.get("scene_indexes") and _scene_scope_ok(lock, scene)
        for lock in continuity.get("locks") or []
    )
    for lock in continuity.get("locks") or []:
        if scene_staged and lock.get("generic_fallback"):
            continue
        lock_tags = lock.get("space_tags") or []
        if lock_tags and not any(t in effective_tags for t in lock_tags):
            continue
        if not _scene_scope_ok(lock, scene):
            continue
        low_norm = _kw_norm(low)
        require = [_kw_norm(k) for k in (lock.get("require_keywords") or []) if _kw_norm(k)]
        forbid = [_kw_norm(k) for k in (lock.get("forbid_keywords") or []) if _kw_norm(k)]
        if require and not any(k in low_norm for k in require):
            continue
        if forbid and any(k in low_norm for k in forbid):
            continue
        locks.append(
            {
                "id": lock["id"],
                "kind": "blocking_side",
                "scope": "sequence",
                "rule": lock["rule"],
                "prompt_clause": lock["prompt_clause"],
            }
        )
    return locks


def _stage_lock_ids() -> set[str]:
    """Continuity locks flagged ``promote_as_stage_lock`` are placed early in prompts."""
    return {
        str(lock.get("id"))
        for lock in (load_playbook_shared("continuity_locks.json").get("locks") or [])
        if lock.get("promote_as_stage_lock") and lock.get("id")
    }


def _aesthetic_clauses(
    space_tags: list[str], tod: str, aesthetic: dict, scene: dict[str, Any] | None = None
) -> list[str]:
    clauses = list(aesthetic.get("default_clauses") or [])
    for pack in aesthetic.get("packs") or []:
        if not _scene_scope_ok(pack, scene):
            continue
        spaces = pack.get("match_space") or []
        tods = pack.get("match_tod") or []
        if spaces and not any(s in space_tags for s in spaces):
            continue
        if tods and tod not in tods:
            continue
        clauses.extend(pack.get("prompt_clauses") or [])
        break
    return clauses


def _has_identity_reference(character: dict[str, Any]) -> bool:
    from storyboard.character_profiles import identity_reference_count

    return identity_reference_count(character) > 0


def _current_grooming_lock(
    character: dict[str, Any],
    shot: dict[str, Any],
    seq: dict[str, Any] | None,
) -> tuple[str, str]:
    """Resolve grooming from the narrowest current timeline scope.

    A period-specific override must not leak into later scenes. Beat and sequence
    maps therefore outrank a character baseline, and generated continuity frames
    are deliberately not consulted. Explicit volume-only edits retain untargeted
    grooming context from the next current scope rather than erase its facts.
    """
    character_id = str(character.get("id") or "")
    character_name = str(character.get("name") or "")
    keys = [key for key in (character_id, character_name, character_name.upper()) if key]
    scoped_locks: list[tuple[str, str]] = []
    for scope_name, scope in (("beat", shot), ("scene", seq or {})):
        mapping = scope.get("grooming_lock_by_character") or scope.get("grooming_by_character")
        if not isinstance(mapping, dict):
            continue
        for key in keys:
            value = str(mapping.get(key) or "").strip()
            if value:
                scoped_locks.append((value, scope_name))
                break
    baseline = str(character.get("grooming_lock") or "").strip()
    if baseline:
        scoped_locks.append((baseline, "character"))
    if _has_identity_reference(character):
        scoped_locks.append(
            (
                "match the canonical likeness reference's scalp and facial hair exactly; "
                "do not invent, remove, or restyle hair without an explicit current beat, "
                "scene, or character grooming override",
                "likeness baseline",
            )
        )
    if not scoped_locks:
        return "", ""

    value, scope_name = scoped_locks[-1]
    for override, override_scope in reversed(scoped_locks[:-1]):
        volume_only = re.search(
            r"\b(?:volume|silhouette|perimeter)[ -]only\b|"
            r"\bonly\b[^.;:\n]{0,48}\b(?:volume|silhouette|perimeter)\b",
            override,
            re.IGNORECASE,
        )
        if volume_only:
            value = (
                f"{override}; untargeted grooming context ({scope_name}, current timeline only): "
                f"{value}; preserve those untargeted traits, while this {override_scope} lock "
                "wins for every explicitly authorized trait change"
            )
        else:
            value = override
        scope_name = override_scope
    return value, scope_name


def build_prompt(
    *,
    shot: dict[str, Any],
    location: dict[str, Any] | None,
    characters: list[dict[str, Any]],
    style: dict[str, Any] | None,
    aesthetic_clauses: list[str],
    locks: list[dict[str, Any]],
    prompt_pb: dict[str, Any],
    seq: dict[str, Any] | None = None,
    off_camera_names: list[str] | None = None,
) -> str:
    parts: list[str] = []
    openers = list(prompt_pb.get("openers") or [])
    if openers:
        parts.extend(str(o) for o in openers if str(o).strip())
    else:
        parts.append("Asset type: one cinematic storyboard image for one screenplay beat")
        parts.append(
            "Beat scope: depict only the action, dialogue, or reaction named below; "
            "do not combine it with earlier or later beats"
        )
    # Wardrobe + expression first so short provider limits never drop them.
    from storyboard.scene_wardrobe import wardrobe_lock_header

    wardrobe_header = wardrobe_lock_header(characters, seq)
    if wardrobe_header:
        parts.append(wardrobe_header)
    expr_early = ""
    for lock in locks:
        if lock.get("kind") == "expression":
            expr_early = str(lock.get("prompt_clause") or "").strip()
            if expr_early:
                break
    if not expr_early:
        expr_early = str(
            prompt_pb.get("expression_lock_opener")
            or "EXPRESSION LOCK: beat-motivated only — never copy likeness-photo smile/expression"
        )
    parts.append(expr_early)
    if off_camera_names:
        on_names = [str(c.get("name") or "").upper() for c in (characters or []) if c.get("name")]
        if on_names:
            parts.append(
                "CAST LOCK (on-camera only): "
                + " + ".join(on_names)
                + " — depict ONLY these people; ignore any other character names in the beat text"
            )
        parts.append(
            "OFF-CAMERA ONLY (do NOT depict): "
            + ", ".join(off_camera_names)
            + " — dialogue/joke reference only; NEVER seat, stand, or show them in this frame"
        )
    # Promote stage locks early so providers cannot drop geography.
    stage_ids = _stage_lock_ids()
    for lock in locks:
        if lock.get("id") in stage_ids:
            clause = str(lock.get("prompt_clause") or "").strip()
            if clause:
                parts.append(clause if clause.startswith("STAGE LOCK") else f"STAGE LOCK: {clause}")
    if style:
        parts.append(f"Style template: {style.get('name') or style.get('movie_name')}")
        parts.extend(style.get("prompt_clauses") or [])
    parts.extend(aesthetic_clauses)
    parts.append(
        f"Shot: {shot.get('shot_size')} / {shot.get('angle')} / {shot.get('movement')} / "
        f"{shot.get('coverage')} / {shot.get('lens_mm')}mm"
    )
    if shot.get("composition"):
        parts.append(f"Composition: {shot['composition']}")
    parts.append(f"Blocking: {shot.get('blocking')}")
    if location:
        parts.append(
            f"Location: {location.get('canonical_name')} — {location.get('visual_desc')}"
        )
    if characters:
        cast_bits = []
        likeness_clause = str(
            prompt_pb.get("cast_likeness_clause")
            or " [FACE IDENTITY ONLY from likeness refs — do not copy ref pose/wardrobe/backdrop]"
        )
        no_glasses = str(
            prompt_pb.get("cast_no_eyeglasses_clause")
            or " [NO EYEGLASSES — omit specs even if the likeness photo shows glasses]"
        )
        for c in characters:
            bit = c.get("name") or ""
            actor = c.get("likeness_actor") or c.get("actor_name")
            if actor:
                bit += f" — likeness of {actor}"
            if c.get("visual_desc") or c.get("script_desc"):
                bit += f" ({c.get('visual_desc') or c['script_desc']})"
            if c.get("costume_lock"):
                src = c.get("costume_source") or "scene"
                bit += f" [COSTUME LOCK ({src}): {c['costume_lock']}]"
            if c.get("wardrobe_id"):
                bit += f" [WARDROBE CATALOG: {c['wardrobe_id']}]"
            accessories = (c.get("accessories_lock") or "").strip()
            costume = (c.get("costume_lock") or "").strip().lower()
            # Avoid duplicating accessories already composed into costume_lock.
            if accessories and accessories.lower() not in costume:
                bit += f" [ACCESSORIES: {accessories}]"
            notes = (c.get("notes") or "").strip()
            if notes:
                bit += f" [NOTES: {notes}]"
            grooming_lock, grooming_scope = _current_grooming_lock(c, shot, seq)
            if grooming_lock:
                bit += (
                    f" [GROOMING LOCK ({grooming_scope}, current timeline only): "
                    f"{grooming_lock}; do not import grooming from another period or scene]"
                )
            face_visibility, face_visibility_scope = resolve_face_visibility_lock(c, shot, seq)
            if face_visibility:
                bit += (
                    f" [FACE VISIBILITY LOCK ({face_visibility_scope}): {face_visibility}; "
                    "this explicit lock outranks generic identity-safe occlusion and inferred "
                    "rear/profile staging; do not turn away, crop, shadow, cover with a phone, "
                    "or otherwise hide the face as an identity shortcut]"
                )
            if _has_identity_reference(c):
                bit += likeness_clause
                vd = f"{c.get('visual_desc') or ''} {notes}".lower()
                if "no eyeglass" in vd or "no glasses" in vd or "ignore glasses" in vd:
                    bit += no_glasses
            cast_bits.append(bit)
        parts.append("Cast: " + "; ".join(cast_bits))
    # Scrub off-camera names from Action so image models do not summon them.
    action_text = str(shot.get("action") or "")
    if off_camera_names and action_text:
        scrubbed = action_text
        for name in sorted(off_camera_names, key=len, reverse=True):
            scrubbed = re.sub(
                rf"(?i)\b{re.escape(name)}\b",
                "his friend (off-camera — do not show)",
                scrubbed,
            )
        action_text = scrubbed
    if action_text:
        parts.append(f"Action: {action_text}")
    if shot.get("dialogue"):
        sp = shot.get("speaker") or ""
        parts.append(f"Dialogue: {sp}: {shot['dialogue']}" if sp else f"Dialogue: {shot['dialogue']}")
        parts.append(
            str(
                prompt_pb.get("dialogue_overlay")
                or "Dialogue performance: act the line above; never draw dialogue, captions, or subtitles in the image"
            )
        )
        parts.append(dialogue_delivery_invariant(sp))
    for lock in locks:
        clause = str(lock.get("prompt_clause") or "").strip()
        # Already injected early as EXPRESSION LOCK / STAGE LOCK opener — skip duplicate.
        if lock.get("kind") == "expression" and clause and clause == expr_early:
            continue
        if lock.get("id") in stage_ids:
            continue
        parts.append(f"Lock: {clause}")
    if grooming_edit_invariant() and any(
        _current_grooming_lock(character, shot, seq)[0] for character in characters
    ):
        parts.append(grooming_edit_invariant())
    parts.append(
        str(
            prompt_pb.get("continuity_clause")
            or "Continuity: preserve face, costume, props, and location from references"
        )
    )
    parts.append(
        str(
            prompt_pb.get("anatomy_clause")
            or "Anatomy/physics: exactly two arms and two natural hands per character"
        )
    )
    if shot.get("dialogue"):
        parts.append(
            str(
                prompt_pb.get("output_with_dialogue")
                or "Output: one coherent photorealistic cinematic frame only; no captions, subtitles, or lower-thirds"
            )
        )
    else:
        parts.append(
            str(
                prompt_pb.get("output_action_only")
                or "Output: one coherent photorealistic cinematic frame only; no captions"
            )
        )
    parts.append(surface_finish_repair_invariant())
    parts.extend(prompt_pb.get("boilerplate") or [])
    text = "\n".join(p for p in parts if p)
    return text


def build_verify_checklist(
    shot: dict[str, Any],
    location: dict[str, Any] | None,
    characters: list[dict[str, Any]],
    locks: list[dict[str, Any]],
    seq: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    items = []
    for lock in locks:
        criterion = str(lock.get("rule") or "")
        if lock.get("kind") == "anatomy":
            cat = "physics"
        elif lock.get("kind") == "accessory":
            cat = "accessory"
            criterion += (
                "; preserve the locked count and placement and do not duplicate it on another body region; "
                "evaluate placement only when the relevant body region is visible in the locked "
                "camera crop—off-frame is not absence unless this beat explicitly requires the accessory visible"
            )
        elif lock.get("kind") in ("expression", "eyeline"):
            cat = "physics"
        elif lock.get("kind") in ("posture", "prop", "blocking_side"):
            cat = "continuity"
        else:
            cat = "continuity"
        items.append(
            {
                "id": f"v_{lock.get('id')}",
                "category": cat,
                "required": True,
                "criterion": criterion,
                "pass": None,
                "notes": "",
            }
        )
    if location:
        items.append(
            {
                "id": "v_location",
                "category": "location",
                "required": True,
                "criterion": f"Matches {location.get('canonical_name')}: {location.get('visual_desc')}",
                "pass": None,
                "notes": "",
            }
        )
    for character in characters:
        face_visibility, face_visibility_scope = resolve_face_visibility_lock(
            character, shot, seq
        )
        if face_visibility:
            name = character.get("name") or character.get("id") or "character"
            items.append(
                {
                    "id": f"v_face_visibility_{character.get('id') or name}",
                    "category": "likeness",
                    "required": True,
                    "criterion": (
                        f"Explicit {face_visibility_scope} face-visibility lock for {name}: "
                        f"{face_visibility}. The face must be naturally visible and immediately "
                        "recognizable from canonical geometry; reject rear-only/profile-hidden "
                        "staging, cropping, darkness, phone/hand coverage, foreground occlusion, "
                        "or any other identity-avoidance shortcut."
                    ),
                    "pass": None,
                    "notes": "",
                }
            )
        grooming_lock, grooming_scope = _current_grooming_lock(character, shot, seq)
        if grooming_lock:
            name = character.get("name") or character.get("id") or "character"
            items.append(
                {
                    "id": f"v_grooming_{character.get('id') or name}",
                    "category": "continuity",
                    "required": True,
                    "criterion": (
                        f"Current {grooming_scope} grooming for {name}: {grooming_lock}; "
                        "do not carry facial or scalp hair from another timeline period or scene"
                    ) + (f"; {grooming_edit_invariant()}" if grooming_edit_invariant() else ""),
                    "pass": None,
                    "notes": "",
                }
            )
        costume = (character.get("costume_lock") or "").strip()
        if not costume:
            continue
        name = character.get("name") or character.get("id") or "character"
        wardrobe_id = str(character.get("wardrobe_id") or "").strip()
        wardrobe_label = f" [{wardrobe_id}]" if wardrobe_id else ""
        items.append(
            {
                "id": f"v_wardrobe_{character.get('id') or name}",
                "category": "continuity",
                "required": True,
                "criterion": (
                    f"Wardrobe match for {name}{wardrobe_label}: "
                    f"{costume[:220]} "
                    "(same garments/accessories throughout this scene and any "
                    "explicitly continued scene segments; no wardrobe drift)"
                ),
                "pass": None,
                "notes": "",
            }
        )
    wardrobe_crowd_cues = (
        "crowd", "employees", "colleagues", "family", "friends", "festival",
        "wedding", "group", "people",
        *(
            str(k).lower()
            for k in (load_playbook_shared("beat_rules.json").get("extra_crowd_keywords") or [])
        ),
    )
    beat_text = " ".join(
        str(shot.get(field) or "") for field in ("action", "dialogue", "speaker")
    ).lower()
    if len(characters) > 1 or any(cue in beat_text for cue in wardrobe_crowd_cues):
        items.append(
            {
                "id": "v_wardrobe_distinct_principals",
                "category": "continuity",
                "required": True,
                "criterion": (
                    "Visible principals and background people have differentiated wardrobe: "
                    "no cloned shirts, kurtas, jackets, saris, colors, or patterns. Matching "
                    "ceremonial/uniform clothing is allowed only when screenplay-required and "
                    "must still differ through weave, border, cut, layer, sleeve, or accessories."
                ),
                "pass": None,
                "notes": "",
            }
        )
    from storyboard.character_profiles import identity_reference_count

    for c in characters:
        # Without a likeness photo or approved profile there is nothing to verify identity against.
        ref_count = identity_reference_count(c)
        if not ref_count:
            continue
        actor = c.get("likeness_actor") or c.get("actor_name") or ""
        crit = f"Likeness for {c.get('name')}"
        if actor:
            crit += f" matches {actor}"
        if c.get("visual_desc"):
            crit += f": {c['visual_desc']}"
        crit += f" (use {ref_count} ref image(s))"
        items.append(
            {
                "id": f"v_like_{c.get('id') or character_slug(c.get('name') or '')}",
                "character_id": c.get("id"),
                "category": "likeness",
                "required": True,
                "criterion": crit,
                "pass": None,
                "notes": "",
            }
        )
    items.extend(
        [
            {
                "id": "v_anatomy_global", "category": "physics", "required": True,
                "criterion": "Every visible person has natural anatomy: exactly two arms and two hands, plausible fingers and joints, no duplicated limbs or merged bodies",
                "pass": None, "notes": "",
            },
            {
                "id": "v_world_physics", "category": "physics", "required": True,
                "criterion": "Blocking, seating, eyelines, reflections, doors, props, gravity, contact, and object trajectories obey real-world physics and the stated screen direction",
                "pass": None, "notes": "",
            },
            {
                "id": "v_single_frame", "category": "framing", "required": True,
                "criterion": "One complete coherent image, not a collage, split frame, torn crop, blurry-background letterbox treatment, or decapitation-like headless body; identity-safe face occlusion must use a motivated frame-edge crop, rear view, foreground block, shadow, or natural pose with plausible neck/head anatomy",
                "pass": None, "notes": "",
            },
        ]
    )
    plan = shot.get("beat_plan") or {}
    # Inferred by story analysis, so advisory: they inform the verifier but never force a retry.
    for n, detail in enumerate(plan.get("must_show") or [], start=1):
        items.append({"id": f"v_plan_show_{n}", "category": "action_text", "required": False,
                      "criterion": f"Shows: {detail}", "pass": None, "notes": ""})
    for n, detail in enumerate(plan.get("must_not_show") or [], start=1):
        items.append({"id": f"v_plan_avoid_{n}", "category": "action_text", "required": False,
                      "criterion": f"Does not show: {detail}", "pass": None, "notes": ""})
    if shot.get("dialogue"):
        items.append(
            {
                "id": "v_no_text", "category": TEXT_FREE_CATEGORY, "required": True,
                "criterion": text_free_criterion(shot.get("speaker") or ""),
                "pass": None, "notes": "",
            }
        )
    items.append(
        {
            "id": "v_framing",
            "category": "framing",
            "required": True,
            "criterion": framing_criterion(f"{shot.get('shot_size')} {shot.get('coverage')} {shot.get('angle')}"),
            "pass": None,
            "notes": "",
        }
    )
    return items


def _look_clause_header(kind: str) -> str:
    try:
        pb = load_playbook("prompt_templates.json")
        if kind == "scene":
            return str(
                pb.get("look_scene_header")
                or "Scene look from reference stills (aesthetic only — do not copy frames):"
            )
        return str(
            pb.get("look_extracted_header")
            or "Look extracted from reference stills (aesthetic only — do not copy frames):"
        )
    except Exception:  # noqa: BLE001
        if kind == "scene":
            return "Scene look from reference stills (aesthetic only — do not copy frames):"
        return "Look extracted from reference stills (aesthetic only — do not copy frames):"


def _append_look_clauses(
    aesthetic_clauses: list[str],
    source: dict[str, Any] | None,
    *,
    kind: str,
) -> list[str]:
    src = source or {}
    look_details = [
        str(c).strip() for c in (src.get("look_detail_clauses") or []) if str(c).strip()
    ]
    out = list(aesthetic_clauses)
    if look_details:
        out.extend([_look_clause_header(kind), *look_details])
    elif src.get("look_detail_summary"):
        label = "Scene look" if kind == "scene" else "Look"
        out.append(f"{label}: {src['look_detail_summary']}")
    return out


def _current_beat_plan(shot: dict[str, Any]) -> dict[str, Any] | None:
    """The shot's story-pack plan, dropped once the beat text has been edited."""
    plan = shot.get("beat_plan")
    if not isinstance(plan, dict):
        return None
    text = shot.get("dialogue") if shot.get("beat_kind") == "dialogue" else shot.get("action")
    return plan if _kw_norm(str(text or "")) == plan.get("key") else None


def rebuild_shot_prompt(bundle: dict[str, Any], shot_id: str) -> dict[str, Any]:
    """Rebuild prompt + checklist for one shot after manual shot-list edits."""
    physics = load_playbook("physics_continuity.json")
    continuity = load_playbook("continuity_locks.json")
    aesthetic = load_playbook("cinematic_aesthetic.json")
    prompt_pb = load_playbook("prompt_templates.json")
    blocking_pb = load_playbook("blocking.json")
    styles = {t.get("id"): t for t in list_style_templates()}

    shots = list((bundle.get("shot_plan") or {}).get("shots") or [])
    shot = next((s for s in shots if s.get("id") == shot_id), None)
    if not shot:
        raise KeyError(shot_id)

    locs = {
        loc.get("id"): loc
        for loc in ((bundle.get("bible") or {}).get("locations") or [])
    }
    chars_by_id = {
        c.get("id"): c for c in ((bundle.get("bible") or {}).get("characters") or [])
    }
    chars_by_name = {
        (c.get("name") or "").upper(): c
        for c in ((bundle.get("bible") or {}).get("characters") or [])
        if c.get("name")
    }
    seqs = {
        s.get("id"): s
        for s in ((bundle.get("sequences") or {}).get("sequences") or [])
    }
    loc = locs.get(shot.get("location_id"))
    seq = seqs.get(shot.get("sequence_id")) or {}
    space_tags = scene_space_tags(loc, seq)
    text_blob = f"{shot.get('action') or ''} {shot.get('dialogue') or ''}"
    # Prefer names in this beat; fall back to sequence cast when none are named.
    # Do not stamp the entire scene cast onto every still.
    name_stats = {
        name: {"id": c["id"], "name": name, "aliases": c.get("aliases") or []}
        for name, c in chars_by_name.items()
    }
    plan = _current_beat_plan(shot)
    if not plan:
        shot.pop("beat_plan", None)
    cast_ids = _cast_ids_for_beat(
        text_blob,
        name_stats,
        scene_ids=list(seq.get("character_ids") or []),
        speaker=str(shot.get("speaker") or "") or None,
    )
    if not _cast_ids_for_text(text_blob, name_stats, []) and is_unpopulated_establishing(shot):
        cast_ids = []
    # Solo drive-home: the passenger has exited — only the configured driver in cabin.
    if CAR_CABIN_BEAT_RE.search(text_blob) and DRIVE_HOME_RE.search(text_blob):
        driver_name = str(_story_rules().get("solo_drive_home_driver") or "").strip().upper()
        driver_id = next(
            (
                c.get("id")
                for c in chars_by_id.values()
                if driver_name and (c.get("name") or "").upper() == driver_name
            ),
            None,
        )
        if driver_id:
            cast_ids = [driver_id]
        if "car" not in space_tags:
            space_tags = [*space_tags, "car", "vehicle"]
    if plan and plan.get("on_screen") is not None:
        cast_ids = _plan_cast_ids(plan, name_stats, _character_aliases())
    shot["character_ids"] = cast_ids
    cast = _chars_by_ids(chars_by_id, cast_ids)
    off_camera = _beat_off_camera(text_blob, name_stats, cast_ids, plan)
    from storyboard.scene_wardrobe import (
        apply_scene_wardrobe_to_cast,
        suggest_look_feel,
    )

    cast = apply_scene_wardrobe_to_cast(cast, seq, loc)
    scene = scene_context(
        [
            str(s.get(field) or "")
            for s in shots
            if s.get("sequence_id") == shot.get("sequence_id")
            for field in ("action", "speaker", "parenthetical", "dialogue")
        ],
        [
            str(chars_by_id[cid].get("name") or "")
            for cid in seq.get("character_ids") or []
            if cid in chars_by_id
        ],
        sequence_scene_index(seq),
    )
    same_seq = [s for s in shots if s.get("sequence_id") == shot.get("sequence_id")]
    upto = next((n for n, s in enumerate(same_seq) if s.get("id") == shot.get("id")), len(same_seq) - 1)
    scene["so_far"] = _kw_norm(
        " ".join(
            str(s.get(field) or "")
            for s in same_seq[: upto + 1]
            for field in ("action", "parenthetical", "dialogue")
        )
    )
    # Refresh blocking with space-aware templates
    shot["blocking"] = _with_background(_blocking_for(text_blob, blocking_pb, space_tags, scene), plan)
    locks = _physics_locks(text_blob, physics, continuity, space_tags, scene, beat_plan=plan, beat_id=str(shot_id))
    shot["continuity_lock_ids"] = [lk["id"] for lk in locks]
    aes = bundle.get("aesthetic") or {}
    style = styles.get(aes.get("style_template_id") or "96") or aes.get("custom")
    tod = (seq.get("tod") or "DAY").upper()
    aesthetic_clauses = _aesthetic_clauses(space_tags, tod, aesthetic, scene)
    # Global script look, then optional scene-level look on top
    aesthetic_clauses = _append_look_clauses(aesthetic_clauses, aes, kind="global")
    aesthetic_clauses = _append_look_clauses(aesthetic_clauses, seq, kind="scene")
    look_feel = (seq.get("look_feel") or "").strip() or suggest_look_feel(seq, loc)
    if look_feel:
        aesthetic_clauses.append(f"Scene look & feel: {look_feel}")
    prompt = build_prompt(
        shot=shot,
        location=loc,
        characters=cast,
        style=style,
        aesthetic_clauses=aesthetic_clauses,
        locks=locks,
        prompt_pb=prompt_pb,
        seq=seq,
        off_camera_names=off_camera,
    )
    checklist = build_verify_checklist(shot, loc, cast, locks, seq)
    prompts = dict((bundle.get("prompts") or {}).get("by_shot") or {})
    prompts[shot_id] = {
        "shot_id": shot_id,
        "prompt": prompt,
        "checklist": checklist,
        "lock_ids": [lk["id"] for lk in locks],
    }
    bundle["prompts"] = {"by_shot": prompts}
    bundle["shot_plan"] = {"shots": shots}
    return bundle


def rebuild_all_prompts(bundle: dict[str, Any]) -> dict[str, Any]:
    """Rebuild every shot prompt from current bible (costume/likeness/notes)."""
    shots = list((bundle.get("shot_plan") or {}).get("shots") or [])
    for shot in shots:
        sid = shot.get("id")
        if sid:
            bundle = rebuild_shot_prompt(bundle, sid)
    return bundle


_PLAN_SHOT_FIELDS = ("shot_size", "angle", "movement", "coverage", "lens_mm", "composition", "reason")


def _plan_shot(plan: dict[str, Any] | None) -> dict[str, Any]:
    shot = (plan or {}).get("shot") or {}
    return {k: shot[k] for k in _PLAN_SHOT_FIELDS if shot.get(k)}


def _with_background(blocking: str, plan: dict[str, Any] | None) -> str:
    background = str((plan or {}).get("background") or "").strip()
    return f"{blocking} Background: {background.rstrip('.')}." if background else blocking


def _plan_cast_ids(
    plan: dict[str, Any], char_stats: dict[str, dict[str, Any]], aliases: dict[str, str]
) -> list[str]:
    ids = []
    for name in plan.get("on_screen") or []:
        row = char_stats.get(_canonical_character(str(name), aliases))
        if row and row["id"] not in ids:
            ids.append(row["id"])
    return ids


def _beat_off_camera(
    text: str, char_stats: dict[str, dict[str, Any]], cast_ids: list[str], plan: dict[str, Any] | None
) -> list[str]:
    names = _off_camera_mentions(text, char_stats, cast_ids)
    on_names = {name for name, row in char_stats.items() if row["id"] in set(cast_ids)}
    for name in (plan or {}).get("off_screen") or []:
        name = _clean_character(str(name))
        if name and name not in on_names and name not in names:
            names.append(name)
    return names


def _beat_plan_locks(plan: dict[str, Any] | None, beat_id: str) -> list[dict[str, Any]]:
    """Performance for this beat from the story pack (expression first, then body)."""
    performances = [p for p in (plan or {}).get("performances") or [] if isinstance(p, dict) and p.get("name")]
    locks = []
    expression = "; ".join(f"{p['name']} — {p['expression']}" for p in performances if p.get("expression"))
    if expression:
        locks.append({"id": f"{beat_id}_expression", "kind": "expression", "scope": "shot",
                      "rule": f"Expression: {expression}", "prompt_clause": f"EXPRESSION LOCK (this beat): {expression}"})
    body = []
    for p in performances:
        bits = [
            str(p.get("posture") or ""),
            f"looking at {p['eyeline']}" if p.get("eyeline") else "",
            f"hands: {p['hands']}" if p.get("hands") else "",
        ]
        bits = [b for b in bits if b]
        if bits:
            body.append(f"{p['name']} {', '.join(bits)}")
    if body:
        locks.append({"id": f"{beat_id}_body", "kind": "posture", "scope": "shot",
                      "rule": f"Body: {'; '.join(body)}", "prompt_clause": f"BODY (this beat): {'; '.join(body)}"})
    return locks


def compute_from_draft(
    draft: dict[str, Any], *, existing_cast: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    identity = load_playbook("location_identity.json")
    vocab = load_playbook("cinematic_shot_vocab.json")
    lenses = load_playbook("lenses.json")
    blocking_pb = load_playbook("blocking.json")
    physics = load_playbook("physics_continuity.json")
    continuity = load_playbook("continuity_locks.json")
    aesthetic = load_playbook("cinematic_aesthetic.json")
    prompt_pb = load_playbook("prompt_templates.json")
    cluster_pb = load_playbook("production_clustering.json")
    # Names that appear in action lines without a dialogue cue (story pack).
    action_mention_names = [
        str(n).strip().upper()
        for n in (_story_rules().get("action_mention_characters") or [])
        if str(n).strip()
    ]
    rules = _story_rules()
    aliases = _character_aliases()
    sheets = {
        _clean_character(k): v for k, v in (rules.get("character_sheets") or {}).items() if isinstance(v, dict)
    }
    scene_times = {str(k): str(v).upper() for k, v in (rules.get("scene_times") or {}).items() if v}
    scene_plan = load_playbook("scene_plan.json").get("scenes") or {}

    flat = attach_orphan_dialogue_cues(flatten_draft(draft))
    granular_beats = draft_granular_beats(draft)

    # Split into sequences at scene headings
    sequences: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    locations_map: dict[str, dict[str, Any]] = {}
    char_stats: dict[str, dict[str, Any]] = {}

    # Keep existing asset directories and wardrobe keys stable on recompute.
    # Never reuse an ambiguous legacy ID for either of its former owners.
    prior = {str(c.get("name") or "").upper(): c["id"] for c in existing_cast or [] if c.get("id")}
    reserved = Counter(prior.values())

    def cast_id(key: str) -> str:
        existing = prior.get(key)
        if existing and reserved[existing] == 1:
            return existing
        base = f"char_{character_slug(key)}"
        candidate = base
        index = 1
        while candidate in reserved:
            index += 1
            candidate = f"{base}_{index}"
        reserved[candidate] = 1
        return candidate

    def ensure_char(name: str, seq_id: str) -> None:
        if not _is_real_character_name(name):
            return
        key = _canonical_character(name, aliases)
        if not key or key in ("V.O.", "O.S.", "CONT'D"):
            return
        if key not in char_stats:
            sheet = sheets.get(key) or {}
            char_stats[key] = {
                "id": cast_id(key),
                "name": key,
                "aliases": [],
                "dialogue_count": 0,
                "sequence_ids": [],
                "likeness_paths": [],
                "notes": "",
                "physics_profile": {"hands": 2, "default_posture": "standing"},
                "visual_desc": "",
                "script_desc": str(sheet.get("description") or ""),
                "tier": str(sheet.get("tier") or ""),
            }
        if seq_id not in char_stats[key]["sequence_ids"]:
            char_stats[key]["sequence_ids"].append(seq_id)

    for el in flat:
        if el["type"] == "scene":
            parsed = parse_heading(el["text"])
            if not parsed:
                continue
            loc_info = _normalize_place(parsed["place_raw"], identity)
            canon = loc_info["canonical_name"]
            loc_id = f"loc_{_slug(canon).lower()}"
            if loc_id not in locations_map:
                locations_map[loc_id] = {
                    "id": loc_id,
                    "canonical_name": canon,
                    "aliases": loc_info["aliases"],
                    "interior": parsed["ie"].startswith("INT"),
                    "space_tags": loc_info["space_tags"],
                    "visual_desc": loc_info["visual_desc"],
                    "refs": [],
                    "sequence_ids": [],
                    "scene_count": 0,
                }
            seq_id = f"seq_{len(sequences)+1}_{_slug(canon).lower()}_{parsed['tod'].lower()}"
            resolved_tod = scene_times.get(str(len(sequences) + 1)) if parsed["tod"] in AMBIGUOUS_TODS else None
            if seq_id not in locations_map[loc_id]["sequence_ids"]:
                locations_map[loc_id]["sequence_ids"].append(seq_id)
                locations_map[loc_id]["scene_count"] += 1
            current = {
                "id": seq_id,
                "scene_index": len(sequences) + 1,
                "ie": parsed["ie"],
                "source_scene_heading": el["text"].strip(),
                "scene_heading": el["text"].strip(),
                "default_scene_heading": el["text"].strip(),
                "tod": resolved_tod or parsed["tod"],
                **({"heading_tod": parsed["tod"]} if resolved_tod else {}),
                "location_id": loc_id,
                "character_ids": [],
                "cast_count": 0,
                "source_block_indices": [el["source_block_index"]],
                "elements": [],
                "beat_summary": "",
                "_parsed_heading": parsed,
            }
            sequences.append(current)
            continue
        if current is None:
            continue
        if el["type"] == "character" and not _is_real_character_name(el["text"]):
            continue
        current["elements"].append(el)
        if el["source_block_index"] not in current["source_block_indices"]:
            current["source_block_indices"].append(el["source_block_index"])
        if el["type"] == "character":
            ensure_char(el["text"], current["id"])
            key = _canonical_character(el["text"], aliases)
            if key not in char_stats:
                continue
            cid = char_stats[key]["id"]
            if cid not in current["character_ids"]:
                current["character_ids"].append(cid)
        if el["type"] == "action":
            action_u = (el["text"] or "").upper()
            for known in [*action_mention_names, *aliases]:
                if known.upper() in action_u:
                    ensure_char(known, current["id"])
                    if _canonical_character(known, aliases) not in char_stats:
                        continue
                    cid = char_stats[_canonical_character(known, aliases)]["id"]
                    if cid not in current["character_ids"]:
                        current["character_ids"].append(cid)
        if el["type"] == "dialogue":
            # attribute to last character in this sequence elements
            for prev in reversed(current["elements"][:-1]):
                if prev["type"] == "character":
                    key = _canonical_character(prev["text"], aliases)
                    if key in char_stats:
                        char_stats[key]["dialogue_count"] += 1
                    break

    for alias, canonical in aliases.items():
        if canonical in char_stats and alias not in char_stats[canonical]["aliases"]:
            char_stats[canonical]["aliases"].append(alias)

    for seq in sequences:
        seq["cast_count"] = len(seq["character_ids"])
        actions = [e["text"] for e in seq["elements"] if e["type"] == "action"]
        seq["beat_summary"] = (actions[0][:120] + "…") if actions and len(actions[0]) > 120 else (actions[0] if actions else "")
        loc = locations_map.get(seq["location_id"]) or {}
        parsed = seq.pop("_parsed_heading", None) or {
            "ie": "INT" if loc.get("interior", True) else "EXT",
            "place_raw": loc.get("canonical_name") or "LOCATION",
            "tod": seq.get("tod") or "DAY",
        }
        base = build_default_scene_heading(
            parsed=parsed,
            canonical_place=str(loc.get("canonical_name") or parsed.get("place_raw") or ""),
        )
        source = (seq.get("source_scene_heading") or "").strip()
        seq["source_scene_heading"] = source or (parsed.get("heading") or base)
        seq["scene_heading_base"] = base
        # Placeholder until ML/heuristic enrichment (see apply_scene_heading_summaries).
        seq["default_scene_heading"] = base
        seq["scene_heading"] = base

    from storyboard.scene_summary import enrich_sequences_with_summaries

    # Heuristic summaries here; routes may re-run with prior cache + OpenAI.
    sequences[:] = enrich_sequences_with_summaries(sequences, use_ml=False)
    from storyboard.scene_summary import format_heading_with_summary

    for seq in sequences:
        scene_notes = scene_plan.get(str(seq["scene_index"])) or {}
        for field in ("story_day", "scene_type", "weather", "background", "breakdown"):
            if scene_notes.get(field):
                seq[field] = scene_notes[field]
        if scene_notes.get("summary"):
            seq["scene_summary"] = scene_notes["summary"]
            seq["scene_summary_status"] = "story_pack"
            seq["default_scene_heading"] = format_heading_with_summary(seq["scene_heading_base"], scene_notes["summary"])
            seq["scene_heading"] = seq["default_scene_heading"]

    # A CONTINUOUS/CONTINUED slug is a new coverage segment, not a costume reset.
    # Materialize the inherited lock before prompts and verifier criteria are built.
    from storyboard.scene_wardrobe import synchronize_continued_wardrobe_sequences

    sequences[:] = synchronize_continued_wardrobe_sequences(
        sequences,
        characters=list(char_stats.values()),
        locations=locations_map,
    )

    for c in char_stats.values():
        c["scene_count"] = len(c["sequence_ids"])

    # Beatboard: one still per dramatic/visual beat (action unit OR dialogue turn).
    shots: list[dict[str, Any]] = []
    all_locks: list[dict[str, Any]] = []
    prompts_by_shot: dict[str, Any] = {}
    scenes_by_seq: dict[str, dict[str, Any]] = {}

    for seq in sequences:
        loc = locations_map.get(seq["location_id"])
        space_tags = scene_space_tags(loc, seq)
        els = _expand_action_elements(seq["elements"], granular=granular_beats)
        id_to_name = {c["id"]: name for name, c in char_stats.items()}
        scene = scene_context(
            [str(e.get("text") or "") for e in els],
            [id_to_name[cid] for cid in seq["character_ids"] if cid in id_to_name],
            seq["scene_index"],
        )
        scenes_by_seq[seq["id"]] = scene
        so_far: list[str] = []
        scene_open = True
        plan_beats = _scene_plan_beats(scene_plan, seq["scene_index"])
        seen_keys: Counter[str] = Counter()
        for beat in iter_beats(els):
            el = beat["el"]
            action, dialogue, parenthetical = beat["action"], beat["dialogue"], beat["parenthetical"]
            speaker = _canonical_character(beat["speaker"], aliases) if beat["speaker"] else ""
            block_index = beat["block_index"]
            key = beat_key(action, dialogue)
            seen_keys[key] += 1
            plan = plan_beats.get((key, seen_keys[key]))

            assign = {**_pick_shot_assign(action, dialogue, scene_open, vocab), **_plan_shot(plan)}
            scene_open = False
            size = assign.get("shot_size") or "MS"
            text_blob = f"{action} {parenthetical} {dialogue}"
            so_far.append(text_blob)
            beat_scene = {**scene, "so_far": _kw_norm(" ".join(so_far))}
            id_prefix = "beat" if granular_beats else "shot"
            number_width = 3 if granular_beats else 2
            shot_id = f"{id_prefix}_{len(shots)+1:0{number_width}d}"
            blocking = _with_background(_blocking_for(text_blob, blocking_pb, space_tags, beat_scene), plan)
            lens = int(assign.get("lens_mm") or 0) or _lens_mm(size, space_tags, lenses)
            locks = _physics_locks(text_blob, physics, continuity, space_tags, beat_scene, beat_plan=plan, beat_id=shot_id)
            for lk in locks:
                if not any(x["id"] == lk["id"] for x in all_locks):
                    all_locks.append(lk)
            # Do not auto-expand sequence cast from every beat mention — that
            # stamps guests (watchman, friend, etc.) onto the whole scene.
            # Guests still appear on shots where they are named in the beat text.
            cast_ids = _cast_ids_for_beat(
                text_blob,
                char_stats,
                scene_ids=list(seq["character_ids"]),
                speaker=speaker or None,
            )
            if not _cast_ids_for_text(text_blob, char_stats, []) and is_unpopulated_establishing(
                {"coverage": assign.get("coverage"), "action": action, "dialogue": dialogue, "speaker": speaker}
            ):
                cast_ids = []
            if plan and plan.get("on_screen") is not None:
                cast_ids = _plan_cast_ids(plan, char_stats, aliases)
            # Dialogue beat = the spoken turn (coverage single/OTS). Action stays visual-only.
            if dialogue and parenthetical and not action:
                action = f"({parenthetical})"
            shot = {
                "id": shot_id,
                "sequence_id": seq["id"],
                "location_id": seq["location_id"],
                "source_block_index": block_index,
                "source_action_part": int(el.get("source_action_part") or 0),
                "source_action_parts": int(el.get("source_action_parts") or 1),
                "beat_kind": "dialogue" if dialogue else "action",
                "beat_order": len(shots) + 1,
                "shot_size": size,
                "angle": assign.get("angle") or "eye-level",
                "movement": assign.get("movement") or "static",
                "coverage": assign.get("coverage") or "master",
                "lens_mm": lens,
                "blocking": blocking,
                "action": action,
                "dialogue": dialogue,
                "speaker": speaker,
                "dialogue_turns": parse_dialogue_turns(speaker, dialogue),
                "parenthetical": parenthetical,
                "character_ids": cast_ids,
                "continuity_lock_ids": [lk["id"] for lk in locks],
                "duration_s": 4.0 if dialogue else 3.5,
                "status": "pending",
            }
            if plan:
                shot["beat_plan"] = plan
                for field in ("composition", "reason"):
                    if assign.get(field):
                        shot["shot_reason" if field == "reason" else field] = assign[field]
                if plan.get("addressee"):
                    shot["addressee"] = plan["addressee"]
            if dialogue and not speaker:
                shot["speaker_unresolved"] = True
            if dialogue and beat.get("speaker_extension"):
                shot["speaker_extension"] = beat["speaker_extension"]
            aes_clauses = _aesthetic_clauses(space_tags, seq["tod"], aesthetic, beat_scene)
            cast = [char_stats[n] for n in char_stats if char_stats[n]["id"] in cast_ids]
            off_camera = _beat_off_camera(text_blob, char_stats, cast_ids, plan)
            # style filled later by aesthetic selection
            prompt = build_prompt(
                shot=shot,
                location=loc,
                characters=cast,
                style=None,
                aesthetic_clauses=aes_clauses,
                locks=locks,
                prompt_pb=prompt_pb,
                seq=seq,
                off_camera_names=off_camera,
            )
            checklist = build_verify_checklist(shot, loc, cast, locks, seq)
            ph = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
            shot["prompt_hash"] = ph
            prompts_by_shot[shot_id] = {"prompt": prompt, "prompt_hash": ph, "checklist": checklist}
            shots.append(shot)

    # Story-time / time-grade progression per sequence (never overwrites explicit values).
    from storyboard.scene_continuity import build_scene_continuity_ledger

    ledger_bundle = {"sequences": {"sequences": sequences}, "shot_plan": {"shots": shots}}
    for seq in sequences:
        beats = build_scene_continuity_ledger(ledger_bundle, seq["id"]).get("beats") or {}
        for shot in shots:
            if shot.get("sequence_id") != seq["id"]:
                continue
            entry = beats.get(shot["id"]) or {}
            if not str(shot.get("story_time") or "").strip() and entry.get("story_time"):
                shot["story_time"] = entry["story_time"]
            if not str(shot.get("time_grade") or "").strip() and entry.get("time_grade"):
                shot["time_grade"] = entry["time_grade"]

    # Production board
    tod_order = cluster_pb.get("within_location_order_tod") or []
    tod_rank = {t: i for i, t in enumerate(tod_order)}
    by_location = []
    for loc in locations_map.values():
        by_location.append(
            {
                "location_id": loc["id"],
                "canonical_name": loc["canonical_name"],
                "sequence_ids": list(loc["sequence_ids"]),
                "scene_count": loc["scene_count"],
                "note": "Club sequences at this location — shoot out together"
                if loc["scene_count"] > 1
                else "",
            }
        )
    by_actor = []
    for c in char_stats.values():
        by_actor.append(
            {
                "character_id": c["id"],
                "name": c["name"],
                "sequence_ids": list(c["sequence_ids"]),
                "scene_count": c["scene_count"],
                "note": cluster_pb.get("actor_block_note") or "",
            }
        )
    suggested = []
    for loc in sorted(locations_map.values(), key=lambda x: -x["scene_count"]):
        seqs = [s for s in sequences if s["location_id"] == loc["id"]]
        seqs.sort(key=lambda s: tod_rank.get(s["tod"], 99))
        suggested.append(
            {
                "id": f"block_{loc['id']}",
                "label": f"Location block · {loc['canonical_name']}",
                "sequence_ids": [s["id"] for s in seqs],
                "reason": "Same canonical location",
            }
        )

    styles = list_style_templates()
    world = rules.get("world") if isinstance(rules.get("world"), dict) else {}
    suggested_style = next((s for s in styles if s.get("id") == world.get("style_template_id")), None)
    default_style = suggested_style or next(
        (s for s in styles if s.get("id") == "96"), styles[0] if styles else None
    )

    # Re-apply prompts with style
    if default_style:
        for shot in shots:
            loc = locations_map.get(shot["location_id"])
            cast = [
                char_stats[n]
                for n in char_stats
                if char_stats[n]["id"] in (shot.get("character_ids") or [])
            ]
            locks_by_id = {lk["id"]: lk for lk in all_locks}
            locks = [locks_by_id[lid] for lid in shot.get("continuity_lock_ids") or [] if lid in locks_by_id]
            shot_seq = next((s for s in sequences if s["id"] == shot["sequence_id"]), {})
            aes_clauses = _aesthetic_clauses(
                scene_space_tags(loc, shot_seq),
                shot_seq.get("tod") or "DAY",
                aesthetic,
                scenes_by_seq.get(shot["sequence_id"]),
            )
            text_blob = f"{shot.get('action')} {shot.get('dialogue')}"
            off_camera = _beat_off_camera(
                text_blob, char_stats, list(shot.get("character_ids") or []), shot.get("beat_plan")
            )
            prompt = build_prompt(
                shot=shot,
                location=loc,
                characters=cast,
                style=default_style,
                aesthetic_clauses=aes_clauses,
                locks=locks,
                prompt_pb=prompt_pb,
                seq=shot_seq,
                off_camera_names=off_camera,
            )
            ph = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
            shot["prompt_hash"] = ph
            prompts_by_shot[shot["id"]] = {
                "prompt": prompt,
                "prompt_hash": ph,
                "checklist": build_verify_checklist(shot, loc, cast, locks, shot_seq),
            }

    return {
        "bible": {
            "characters": sorted(char_stats.values(), key=lambda c: c["name"]),
            "locations": list(locations_map.values()),
        },
        "sequences": {"sequences": sequences},
        "shot_plan": {"shots": shots},
        "continuity": {"locks": all_locks},
        "aesthetic": {
            "style_template_id": (default_style or {}).get("id") or "96",
            "custom": None,
            "selected_image_model": os.environ.get(
                "PREPRO_DEFAULT_IMAGE_PROVIDER", "auto"
            ),
            "storyboard_granularity": "beat" if granular_beats else "compact",
            **(
                {
                    "suggested_style_template_id": suggested_style.get("id"),
                    "style_suggestion_reason": str(world.get("style_reason") or ""),
                }
                if suggested_style
                else {}
            ),
        },
        "production_board": {
            "totals": {
                "sequences": len(sequences),
                "locations": len(locations_map),
                "actors": len(char_stats),
                "shots": len(shots),
            },
            "by_location": by_location,
            "by_actor": by_actor,
            "suggested_blocks": suggested,
        },
        "prompts": {"by_shot": prompts_by_shot},
        "verify": {"by_shot": {}},
        "assemble": {"layout": "horizontal", "items": []},
        "style_templates": styles,
        "image_models": [
            {
                "id": "auto",
                "label": "Auto (OpenAI → Grok → Pollinations → Cursor)",
                "enabled": True,
            },
            {"id": "openai", "label": "OpenAI", "enabled": True},
            {"id": "grok", "label": "Grok (xAI Imagine)", "enabled": True},
            {"id": "pollinations", "label": "Pollinations (free fallback)", "enabled": True},
            {"id": "gemini", "label": "Gemini", "enabled": True},
        ],
        "project_title": draft.get("title") or "Untitled",
        "fixture": False,
    }
