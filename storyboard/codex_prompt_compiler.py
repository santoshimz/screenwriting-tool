"""Compile a beat into the production brief used by the live Codex workflow.

The screenplay prompt is useful source material, but the live storyboard agent does
not pass it through unchanged.  It resolves the active cast from nearby beats,
assigns an explicit job to every reference image, and rewrites the beat as a
sectioned production brief.  This module makes that previously agent-side planning
step deterministic, testable, and recordable in generation receipts.
"""
from __future__ import annotations

import json
import re
from typing import Any

from storyboard.character_locks import resolve_face_visibility_lock
from storyboard.generation_policy import dialogue_delivery_invariant, policy_block
from storyboard.prepro_store import load_playbook, load_playbook_shared
from storyboard.scene_continuity import (
    build_scene_continuity_ledger,
    get_sequence_master_plate,
    resolve_safe_camera_framing,
)

COMPILER_ID = "codex-live-production-brief-v2"


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _indexes(bundle: dict[str, Any]) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    from writing.screenplay_import import looks_like_character

    characters = {
        str(row.get("id")): row
        for row in ((bundle.get("bible") or {}).get("characters") or [])
        if row.get("id")
        and (
            not _clean(row.get("name"))
            or looks_like_character(_clean(row.get("name")).upper())
        )
    }
    locations = {
        str(row.get("id")): row
        for row in ((bundle.get("bible") or {}).get("locations") or [])
        if row.get("id")
    }
    sequences = {
        str(row.get("id")): row
        for row in ((bundle.get("sequences") or {}).get("sequences") or [])
        if row.get("id")
    }
    return characters, locations, sequences


def _character_tokens(character: dict[str, Any]) -> list[str]:
    values = [character.get("name"), *(character.get("aliases") or [])]
    return sorted({_clean(value).upper() for value in values if _clean(value)}, key=len, reverse=True)


def _mention_spans(upper: str, characters: dict[str, dict]) -> list[tuple[int, int, str]]:
    """Every name occurrence in upper-cased text, longest name winning at nested positions."""
    hits: list[tuple[int, int, str]] = []
    for cid, character in characters.items():
        for token in _character_tokens(character):
            for match in re.finditer(rf"(?<![A-Z0-9]){re.escape(token)}(?![A-Z0-9])", upper):
                hits.append((match.start(), match.end(), cid))
    # Prefer the longest name at the same position. This prevents a nested name
    # such as MAYA from stealing the identity slot for MAYA MOTHER IN LAW.
    accepted: list[tuple[int, int, str]] = []
    for start, end, cid in sorted(hits, key=lambda row: (row[0], -(row[1] - row[0]))):
        if any(start >= a_start and end <= a_end for a_start, a_end, _ in accepted):
            continue
        accepted.append((start, end, cid))
    typos = _typo_canonical(characters)
    return [(start, end, typos.get(cid, cid)) for start, end, cid in accepted]


def _one_edit_apart(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = sorted((a, b), key=len)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


_TYPO_CACHE: dict[str, dict[str, str]] = {}


def _typo_canonical(characters: dict[str, dict]) -> dict[str, str]:
    """A one-scene name one letter off a lead's name ("MARGERET" for "MARGARET") is a script typo."""
    key = json.dumps(sorted((cid, c.get("name"), c.get("scene_count"), c.get("dialogue_count")) for cid, c in characters.items()), default=str)
    if key in _TYPO_CACHE:
        return _TYPO_CACHE[key]
    mapping: dict[str, str] = {}
    for rare_id, rare in characters.items():
        name = _clean(rare.get("name")).upper()
        if len(name) < 6 or int(rare.get("scene_count") or 0) > 1 or int(rare.get("dialogue_count") or 0) > 2:
            continue
        for lead_id, lead in characters.items():
            lead_name = _clean(lead.get("name")).upper()
            if (
                lead_id != rare_id and int(lead.get("scene_count") or 0) >= 5
                and re.sub(r"\d", "", lead_name) != re.sub(r"\d", "", name)
                and _one_edit_apart(name, lead_name)
            ):
                mapping[rare_id] = lead_id
                break
    if len(_TYPO_CACHE) > 64:
        _TYPO_CACHE.clear()
    _TYPO_CACHE[key] = mapping
    return mapping


def _mentioned_character_ids(text: str, characters: dict[str, dict]) -> list[str]:
    return list(dict.fromkeys(cid for _, _, cid in _mention_spans(_clean(text).upper(), characters)))


def _gender_hint(character: dict[str, Any]) -> str:
    blob = " ".join(
        _clean(character.get(key)).lower()
        for key in ("name", "notes", "visual_desc")
    )
    hints = load_playbook_shared("story_rules.json").get("name_gender_hints") or {}
    female = (
        "woman", "female", "girl", "mother", "wife", "daughter", "sister",
        *(str(n).lower() for n in hints.get("female") or []),
    )
    male = (
        "man", "male", "boy", "father", "husband", "son", "brother",
        *(str(n).lower() for n in hints.get("male") or []),
    )
    if any(word in blob for word in female):
        return "female"
    if any(word in blob for word in male):
        return "male"
    return "unknown"


_PEOPLE_CUES = (
    "he", "she", "they", "him", "her", "his", "hers", "them", "their", "we", "us", "i", "you",
    "man", "men", "woman", "women", "person", "people", "someone", "somebody", "everyone",
    "everybody", "crowd", "staff", "employee", "employees", "colleague", "colleagues",
    "worker", "workers", "guest", "guests", "boy", "girl", "child", "children", "kid", "kids",
    "family", "couple", "friend", "friends", "stranger", "strangers", "waiter", "driver",
)


def is_unpopulated_establishing(shot: dict[str, Any]) -> bool:
    """Establishing beat with no speaker, dialogue, or person cue: draw the place, not the cast."""
    if _clean(shot.get("coverage")).lower() != "establishing":
        return False
    if _clean(shot.get("speaker")) or _clean(shot.get("dialogue")):
        return False
    cues = load_playbook("codex_prompt_compiler.json").get("people_cues") or _PEOPLE_CUES
    words = set(re.findall(r"[a-z]+", _clean(shot.get("action")).lower()))
    return not any(str(cue).lower() in words for cue in cues)


_PRESENCE_DEFAULTS: dict[str, list[str]] = {
    # "MAYA's car", "MAYA friends", "the team of MAYA": the named person owns something that
    # can be seen without them. Body parts ("MAYA's eyes") still put MAYA in frame.
    "possessive_nouns": [
        "friend", "friends", "gang", "team", "family", "parents", "mother", "father", "mom", "dad",
        "wife", "husband", "son", "daughter", "sister", "brother", "assistant", "house", "home",
        "room", "door", "car", "bike", "phone", "office", "desk", "voice", "shadow", "silhouette", "photo", "picture",
        "portrait", "name", "face appears", "face on the", "image", "poster", "posters", "cutout", "photograph",
        "painting",
    ],
    # "calls MAYA", "a call from MAYA", "on the phone, MAYA": the named person is on the other end of a line.
    "remote_verbs": [
        "calls", "call", "calling", "dials", "dialing", "texts", "texting", "messages", "rings", "phones",
        "reach", "call with", "call from", "calls from", "message from", "text from", "on the phone with", "on the phone",
        "over the phone", "on call with",
    ],
    # "MAYA calls from the hospital", "MAYA on the phone": MAYA is heard, not seen.
    "remote_after": ["calls from", "on the phone", "over the phone", "on the line", "on video call"],
    # "MAYA's phone rings": the owner is right there to hear it.
    "owner_present": ["phone rings", "phone buzzes", "phone vibrates", "phone lights up", "phone pings"],
    # "worried about MAYA", "something is happening with MAYA": MAYA is on someone's mind, not on location.
    "absent_before": [
        "happening with", "thinks about", "thinking about", "thinks of", "thinking of", "worried about",
        "worries about", "worrying about", "remembers", "misses", "dreams of", "dreaming of", "dreams about",
        "news about", "news of", "memories of", "memory of", "waiting for", "waits for",
        "posters with", "posters of", "poster of", "banners with", "banners of", "banner of", "photos of",
        "photo of", "picture of", "pictures of", "portrait of", "give a break to", "gives a break to",
    ],
    # "MAYA keeps her door closed": MAYA is shut away, out of sight.
    "absent_after": [
        "keeps his door closed", "keeps her door closed", "keeps their door closed", "behind the door",
        "behind closed doors", "locked in his room", "locked in her room", "stays in his room", "stays in her room",
    ],
    # "MAYA enters", "MAYA comes to the house": MAYA arrives later, she does not open the scene.
    "entrance_after": [
        "enters", "arrives", "comes in", "comes to", "walks in", "walks into", "steps in", "runs in", "rushes in",
        "joins", "barges in", "appears at",
    ],
    # A call in progress: a voice heard right after this may come from the other end.
    "phone_cues": [
        "phone rings", "phone buzzes", "ringtone", "answers the phone", "answers the call", "picks up the phone",
        "picks up the call", "on the phone", "on the call", "on a call", "calls", "calling", "dials", "video call",
        "on the line", "call connects", "the call", "receives a call", "gets a call", "call from", "call with",
    ],
    "call_end_cues": ["cuts the call", "hangs up", "call drops", "call ends", "ends the call", "disconnects"],
    "voice_markers": ["v.o", "o.s", "o.c", "voice over", "voiceover", "voice-over", "on phone", "on the phone", "over the phone", "phone"],
    # A group moving somewhere else together: only the movers are in the new place.
    "arrival_cues": [
        "arrive at", "arrives at", "reach the", "reaches the", "get down near", "gets down near",
        "into the car", "into the cab", "into the taxi", "into the auto", "into the ambulance", "into the jeep",
    ],
    "exit_cues": [
        "leaves the room", "leaves the house", "leaves the office", "exits", "to exit",
        "walks out", "walks away", "walks off", "storms out", "drives off", "drives away", "goes out", "steps out",
    ],
    "relocate_cues": [
        "to his room", "to her room", "to their room", "goes upstairs", "heads upstairs", "runs upstairs",
        "drives home", "goes home", "walks home", "rides home",
        "drives the bike", "rides the bike", "drives his bike", "rides his bike", "drives her bike", "rides her bike",
        "rides off", "rides away", "speeds off", "speeds away", "waiting outside", "waits outside",
    ],
    # "On the drive to the fort": the travelling party moves on; one-scene locals stay behind.
    "travel_cues": ["on the drive to", "on the way to", "on the ride to", "during the drive", "on the road to"],
    # "they watch MAYA eating": the next pronoun-only beat is MAYA's own close shot.
    "watch_verbs": ["watch", "watches", "watching", "look at", "looks at", "stare at", "stares at", "gaze at", "gazes at"],
    # "comes to the waiting area": the mover is now in another part of the location.
    "relocate_areas": [
        "waiting area", "lobby", "corridor", "hallway", "reception", "waiting room", "cabin", "parking lot",
        "backyard", "rooftop",
    ],
    # "At the front desk, ...": the beat cuts to a corner of the scene; only the people it names are in frame.
    "sublocation_prefixes": [
        "at the", "by the", "near the", "inside the", "outside the", "across the", "outside of the", "inside of the",
    ],
    # "MAYA and LEO watch from the sidelines": they look on from apart and leave the main frame.
    "observer_cues": [
        "from the sidelines", "from a distance", "from afar", "from the corner", "from the doorway",
        "from the window", "from across the",
    ],
    # "Over the night...", "The next morning...": time has jumped; only the beat's subjects carry on.
    "time_skip_cues": [
        "over the night", "later that night", "that night", "next morning", "the next day", "hours later",
        "days later", "weeks later", "a week later",
    ],
    # "breakfast with the family": everyone who opens the scene is at the table.
    "whole_group_cues": ["the family", "the whole family", "everyone", "all of them", "the whole group"],
}


def _presence_rules() -> dict[str, list[str]]:
    configured = load_playbook("codex_prompt_compiler.json").get("scene_presence") or {}
    return {key: [str(v).lower() for v in configured.get(key) or default] for key, default in _PRESENCE_DEFAULTS.items()}


def _cue_pattern(cues: list[str]) -> str:
    return "|".join(re.escape(cue) for cue in sorted(cues, key=len, reverse=True) if cue)


def _classify_mentions(
    action: str, characters: dict[str, dict], rules: dict[str, list[str]]
) -> tuple[list[str], list[str]]:
    """(placed on location, on the other end of a call) for the names in one action line."""
    upper = _clean(action).upper()
    nouns = _cue_pattern(rules["possessive_nouns"]).upper()
    verbs = _cue_pattern(rules["remote_verbs"]).upper()
    after_remote = _cue_pattern(rules["remote_after"]).upper()
    absent = _cue_pattern(rules["absent_before"]).upper()
    absent_after = _cue_pattern(rules["absent_after"]).upper()
    owner = _cue_pattern(rules["owner_present"]).upper()
    physical: list[str] = []
    remote: list[str] = []
    previous: tuple[int, str] = (-1, "")
    for start, end, cid in _mention_spans(upper, characters):
        after, before = upper[end:], upper[:start].rstrip()
        # "calls MAYA and LEO", "posters of MAYA, LEO": later names in a list share the first one's fate.
        listed = previous[0] >= 0 and re.fullmatch(r"\s*(?:,|AND|&|,\s*AND)\s*", upper[previous[0]:start])
        kind = previous[1] if listed and previous[1] in ("absent", "remote") else ""
        if not kind:
            if owner and re.match(rf"(?:'S|’S|S'|')\s+(?:{owner})(?![A-Z])", after):
                kind = "physical"
            elif (nouns and re.match(rf"(?:'S|’S|S'|')?\s+(?:{nouns})(?![A-Z])", after)) or (
                nouns and re.search(rf"(?<![A-Z])(?:{nouns})\s+OF$", before)
            ):
                kind = "owner"
            elif (absent and re.search(rf"(?<![A-Z])(?:{absent})[\s,:]*$", before)) or (
                absent_after and re.match(rf"\s+(?:{absent_after})(?![A-Z])", after)
            ):
                kind = "absent"
            elif (verbs and re.search(rf"(?<![A-Z])(?:{verbs})(?:\s+(?:TO|UP|UPON))?[\s,:]*$", before)) or (
                after_remote and re.match(rf"\s*,?\s*(?:{after_remote})(?![A-Z])", after)
            ):
                kind = "remote"
            else:
                kind = "physical"
        previous = (end, kind)
        if kind == "owner":
            # "MAYA's friend" is the character MAYA FRIEND when the cast has one.
            relative = re.match(r"(?:'S|’S|S'|')?\s+([A-Z][A-Z\-]*)", after)
            kin = _character_named(f"{_character_tokens(characters[cid])[0]} {relative.group(1)}", characters) if relative else ""
            if kin and kin not in physical:
                physical.append(kin)
        elif kind == "remote" and cid not in remote:
            remote.append(cid)
        elif kind == "physical" and cid not in physical:
            physical.append(cid)
    return physical, [cid for cid in remote if cid not in physical]


def _echoed_mentions(action: str, dialogue: str, characters: dict[str, dict]) -> set[str]:
    """Names that only appear inside words the action line repeats from the last line of dialogue."""
    spoken = _clean(dialogue).upper()
    if not spoken:
        return set()
    upper = _clean(action).upper()
    echoed: set[str] = set()
    kept: set[str] = set()
    for start, end, cid in _mention_spans(upper, characters):
        following = re.match(r"\s+([A-Z][A-Z']*)", upper[end:])
        phrase = f"{upper[start:end]} {following.group(1)}" if following else ""
        (echoed if phrase and re.search(rf"(?<![A-Z]){re.escape(phrase)}(?![A-Z])", spoken) else kept).add(cid)
    return echoed - kept


def _character_named(name: str, characters: dict[str, dict]) -> str:
    wanted = _clean(name).upper()
    return next((cid for cid, c in characters.items() if wanted in _character_tokens(c)), "")


def _physical_mentions(action: str, characters: dict[str, dict], rules: dict[str, list[str]]) -> list[str]:
    """Characters an action line places in the scene (not owners of a thing, not call targets)."""
    return _classify_mentions(action, characters, rules)[0]


def _group_noun_evidence(action: str, characters: dict[str, dict]) -> set[str]:
    """Numbered extras placed by a plural or bare noun: "Colleagues gather" places COLLEAGUE 1."""
    lower = _clean(action).lower()
    found: set[str] = set()
    for cid, character in characters.items():
        base = re.match(r"^([a-z][a-z \-]*?)\s*\d+$", _clean(character.get("name")).lower())
        if base and re.search(rf"\b{re.escape(base.group(1))}s?\b", lower):
            found.add(cid)
    return found


def _article_roles(action: str, characters: dict[str, dict]) -> set[str]:
    """Characters named only as a role with an article in this line ("the watchman", "a doctor")."""
    upper = _clean(action).upper()
    spans = _mention_spans(upper, characters)
    with_article = {cid for start, _, cid in spans if re.search(r"(?<![A-Z])(?:THE|A|AN)\s+$", upper[:start])}
    bare = {cid for start, _, cid in spans if not re.search(r"(?<![A-Z])(?:THE|A|AN)\s+$", upper[:start])}
    return with_article - bare


def _scene_alias(cid: str, present: list[str], characters: dict[str, dict]) -> str:
    """A short name standing in for someone already in the scene ("the clerk" for NIGHT CLERK)."""
    if cid in present:
        return cid
    short = _character_tokens(characters.get(cid) or {})
    for pid in present:
        if any(token.endswith(" " + name) for token in _character_tokens(characters.get(pid) or {}) for name in short):
            return pid
    return cid


def _pronoun_subject(text: str, groups: list[list[str]], present: list[str], characters: dict[str, dict]) -> list[str]:
    lower = text.lower()
    if present:
        groups = [kept for kept in ([cid for cid in group if cid in present] for group in groups) if kept]
    if re.search(r"\b(they|them|their)\b", lower):
        for group in groups:
            if len(group) > 1:
                return list(group)
        if len(present) > 1:
            return list(present)
    wanted = [
        gender for gender, pattern in (("male", r"\b(he|him|his)\b"), ("female", r"\b(she|her|hers)\b"))
        if re.search(pattern, lower)
    ]
    resolved: list[str] = []
    for gender in wanted:
        match = next(
            (
                cid for group in groups for cid in group
                if cid not in resolved and (
                    _gender_hint(characters.get(cid) or {}) == gender
                    or (gender == "male" and _gender_hint(characters.get(cid) or {}) == "unknown")
                )
            ),
            None,
        )
        if match:
            resolved.append(match)
    return resolved


_PRESENCE_CACHE: dict[str, dict[str, list[str]]] = {}


def _scene_frame_cast(bundle: dict[str, Any], sequence_id: str, characters: dict[str, dict]) -> dict[str, list[str]]:
    """Who is in frame on each beat of one scene: the beat's subjects, then everyone still present.

    A character becomes present when an action line names them or they speak on camera.
    Names inside dialogue, owners ("MAYA's car"), call targets ("calls MAYA"), and
    voices heard over a phone or as voice-over never put anyone in frame. Presence ends
    when a character leaves; a move to another room ("goes to his room") or an "alone"
    beat keeps only the mover. A story-analysis ``on_screen`` plan overrides all of this.
    """
    shots = [row for row in (bundle.get("shot_plan") or {}).get("shots") or [] if row.get("sequence_id") == sequence_id]
    rules = _presence_rules()
    key_rows = [
        [row.get("id"), row.get("speaker"), row.get("action"), row.get("dialogue"), row.get("parenthetical"),
         row.get("coverage"), row.get("character_ids"), bool((row.get("beat_plan") or {}).get("on_screen") is not None)]
        for row in shots
    ]
    key_chars = sorted((cid, _character_tokens(c), _gender_hint(c)) for cid, c in characters.items())
    key = json.dumps([sequence_id, key_rows, key_chars, rules], sort_keys=True, default=str)
    if key in _PRESENCE_CACHE:
        return _PRESENCE_CACHE[key]

    addressee_cues = load_playbook("codex_prompt_compiler.json").get("dialogue_addressee_cues") or {}
    phone_re = re.compile(rf"\b(?:{_cue_pattern(rules['phone_cues'])})\b")
    call_end_re = re.compile(rf"\b(?:{_cue_pattern(rules['call_end_cues'])})\b")
    exit_re = re.compile(
        rf"\b(?:{_cue_pattern(rules['exit_cues'])})\b"
        r"|\bleaves\b(?!\s+(?:a|an|the|his|her|their|him|them|it|some|no)\b)"
    )
    arrival_re = re.compile(rf"\b(?:{_cue_pattern(rules['arrival_cues'])})\b")
    relocate_re = re.compile(
        rf"\b(?:{_cue_pattern(rules['relocate_cues'])})\b"
        r"|\b(?:comes|goes|walks|heads|moves|steps|returns|runs|rushes)\s+(?:back\s+)?(?:in)?to\s+(?:the\s+)?"
        rf"(?:{_cue_pattern(rules['relocate_areas'])})\b"
    )
    entrance = _cue_pattern(rules["entrance_after"]).upper()
    sublocation_re = re.compile(
        rf"^(?:{_cue_pattern(rules['sublocation_prefixes'])})\b[^,.;]{{1,40}}?(?:,|\s+there\s+(?:is|are)\b)"
    )
    observer_re = re.compile(rf"\b(?:{_cue_pattern(rules['observer_cues'])})\b")
    time_skip_re = re.compile(rf"\b(?:{_cue_pattern(rules['time_skip_cues'])})\b")
    whole_group_re = re.compile(rf"\b(?:{_cue_pattern(rules['whole_group_cues'])})\b")
    travel_re = re.compile(rf"\b(?:{_cue_pattern(rules['travel_cues'])})\b")
    watch_before = _cue_pattern(rules["watch_verbs"]).upper()
    # "once they reach the house" describes an arrival still to come.
    pending_arrival_re = re.compile(r"\b(?:once|when|until|before|as soon as)\s+(?:they|he|she|we)\s+[^,.;]*")
    # Anyone an action line places on location; a phone voice from outside this set is remote.
    mentions = [_physical_mentions(_clean(row.get("action")), characters, rules) for row in shots]
    evidence = {cid for ids in mentions for cid in ids}
    scene_named = evidence | {
        cid for row in shots if _clean(row.get("dialogue"))
        for cid in _mentioned_character_ids(_clean(row.get("speaker")), characters)
    }
    # "Colleagues gather" only vouches for COLLEAGUE 1 from that beat on.
    group_evidence: list[set[str]] = []
    for row in shots:
        group_evidence.append((group_evidence[-1] if group_evidence else set()) | _group_noun_evidence(_clean(row.get("action")), characters))
    # Who can open the scene: placed by action or heard on camera before anyone moves away
    # and before any call starts. A scene that opens on the move ("They arrive at...") keeps looking.
    # Roles brought in with an article ("The watchman signs...") are incidental, not the opening cast.
    # People whose first appearance is an entrance ("IRIS comes to the house") join later.
    opening_evidence: set[str] = set()
    late: set[str] = set()
    caller_skipped: bool | None = None
    for row, ids in zip(shots, mentions):
        action = _clean(row.get("action"))
        lower = action.lower()
        upper = action.upper()
        late |= {
            cid for _, end, cid in _mention_spans(upper, characters)
            if cid not in opening_evidence and re.match(rf"\s+(?:{entrance})(?![A-Z])", upper[end:])
        }
        opening_evidence.update(cid for cid in ids if cid not in _article_roles(action, characters) and cid not in late)
        moving = pending_arrival_re.sub("", lower)
        if (exit_re.search(moving) or relocate_re.search(moving) or arrival_re.search(moving)) and opening_evidence:
            break
        if phone_re.search(lower) and caller_skipped is None:
            caller_skipped = False
        if _clean(row.get("dialogue")):
            voice = f"{row.get('speaker') or ''} {row.get('parenthetical') or ''}".lower()
            if any(marker in voice for marker in rules["voice_markers"]):
                caller_skipped = True if caller_skipped is False else caller_skipped
                continue
            if caller_skipped is False:
                caller_skipped = True
                continue
            opening_evidence.update(
                cid for cid in _mentioned_character_ids(_clean(row.get("speaker")), characters) if cid not in late
            )
    scene_cast = list(dict.fromkeys(
        str(cid) for row in shots for cid in row.get("character_ids") or [] if str(cid) in characters
    ))
    present: list[str] = []
    observers: list[str] = []
    groups: list[list[str]] = []
    recent_dialogue = ""
    watched: list[str] = []
    phone_active = False
    # The other end of the current call: never in frame while the call lasts.
    call_party: list[str] = []
    frames: dict[str, list[str]] = {}
    for index, row in enumerate(shots):
        action = _clean(row.get("action"))
        dialogue = _clean(row.get("dialogue"))
        speaker = _clean(row.get("speaker"))
        lower_action = action.lower()
        configured = [str(cid) for cid in row.get("character_ids") or [] if str(cid) in characters]
        if (row.get("beat_plan") or {}).get("on_screen") is not None:
            frames[str(row.get("id"))] = configured
            present = list(dict.fromkeys([*configured, *present]))
            if configured:
                groups.insert(0, configured)
            continue

        physical, targets = _classify_mentions(action, characters, rules)
        # "At 'you scared the waiter off', she folds her arms": an action line quoting the last line of dialogue.
        echoed = _echoed_mentions(action, recent_dialogue, characters)
        physical = [cid for cid in physical if cid not in echoed]
        physical = list(dict.fromkeys(_scene_alias(cid, present, characters) for cid in physical))
        if dialogue:
            recent_dialogue = dialogue
        if call_end_re.search(lower_action):
            phone_active, call_party = False, []
        elif targets or phone_re.search(lower_action):
            phone_active = True
        for cid in targets:
            if cid not in call_party:
                call_party.append(cid)
        present = [cid for cid in present if cid not in targets]
        if phone_active:
            physical = [cid for cid in physical if cid not in call_party]
        else:
            call_party = [cid for cid in call_party if cid not in physical]
        speaker_ids = _mentioned_character_ids(speaker, characters) if speaker else []
        speaker_ids = list(dict.fromkeys(_scene_alias(cid, present, characters) for cid in speaker_ids))
        voice = f"{speaker} {_clean(row.get('parenthetical'))}".lower()
        next_action = _clean(shots[index + 1].get("action")).lower() if index + 1 < len(shots) else ""
        in_call = phone_active or bool(dialogue and phone_re.search(next_action))
        sid = speaker_ids[0] if speaker_ids else ""
        # One unknown voice is the other end of a call; the next new voice is in the room.
        remote = bool(sid) and (
            any(marker in voice for marker in rules["voice_markers"])
            or (in_call and sid in call_party)
            or (
                in_call and sid not in present and sid not in evidence and sid not in group_evidence[index]
                and not [cid for cid in call_party if cid != sid]
            )
        )
        if remote and in_call and sid not in call_party:
            call_party.append(sid)
        opening = [cid for cid in configured if cid in opening_evidence] or configured
        focus = [*([] if remote else speaker_ids), *[cid for cid in physical if cid not in speaker_ids]]
        lower_dialogue = f"{action} {dialogue}".lower()
        for cue, names in addressee_cues.items():
            if str(cue).lower() in lower_dialogue:
                for name in names or []:
                    focus.extend(cid for cid in _mentioned_character_ids(str(name), characters) if cid not in focus)
        if not physical and not (speaker_ids and not remote):
            for cid in _pronoun_subject(action, ([watched] if watched else []) + groups, present, characters):
                if cid not in focus:
                    focus.append(cid)
        elif len(focus) < 2 and not present and re.search(r"\b(they|them|their)\b", lower_action):
            focus.extend(cid for cid in opening if cid not in focus)
        plural = re.search(r"\b(they|them|their)\b", lower_action) and not re.search(
            r"\b(?:his|her|their)\s+(?:gang|friends|team|family|group|crew|boys|girls)\b", lower_action
        )
        if not present and (whole_group_re.search(lower_action) or (plural and len(focus) < 2)):
            # "breakfast with the family", "they" with one named subject: the people who open the scene.
            focus.extend(cid for cid in scene_cast if cid in opening_evidence and cid not in focus)
        # "MAYA arrives with her friend": the cast's MAYA FRIEND, when that person is part of this scene.
        for pronoun, relative in re.findall(r"\b(her|his)\s+([a-z][a-z\-]*)", lower_action):
            gender = "female" if pronoun == "her" else "male"
            for cid in list(focus):
                if _gender_hint(characters[cid]) not in (gender, "unknown"):
                    continue
                kin = _character_named(f"{_character_tokens(characters[cid])[0]} {relative}", characters)
                if kin and kin not in focus and kin in scene_named:
                    focus.append(kin)
                    physical.append(kin)

        if focus and (re.search(r"\balone\b(?!\s+with)", lower_action) or time_skip_re.search(lower_action)):
            present = []
        if travel_re.search(lower_action):
            present = [
                cid for cid in present
                if cid in focus or int((characters.get(cid) or {}).get("scene_count") or 2) > 1
            ]
        solo = not physical and not speaker_ids and len(focus) == 1 and focus[0] in watched
        if phone_active:
            focus = [cid for cid in focus if cid not in call_party]
        watching = bool(physical and observer_re.search(lower_action))
        if physical and not watching:
            observers = [cid for cid in observers if cid not in physical]
        frame = focus + [cid for cid in present if cid not in focus and cid not in observers]
        if not focus and is_unpopulated_establishing(row):
            # Draw the place, not the carried-over cast, even right after a populated beat.
            frame = []
        if not frame and not remote and not is_unpopulated_establishing(row):
            # Nobody established yet ("They enter..."): compute's cast opens the scene.
            frame = list(opening)
        if phone_active:
            frame = [cid for cid in frame if cid not in call_party]
        sublocation = sublocation_re.search(lower_action)
        extras = [cid for cid in _group_noun_evidence(action, characters) if cid in scene_cast] if sublocation else []
        if sublocation and (physical or extras):
            # "At the clerk's desk" also places CLERK at that desk; "Outside the boardroom there are
            # employees" places the numbered EMPLOYEE extras.
            frame = list(dict.fromkeys([
                *physical, *_mentioned_character_ids(action[:sublocation.end()], characters), *sorted(extras),
            ]))
        if watching:
            frame = list(focus)
            observers = list(dict.fromkeys([*observers, *physical]))
        if solo:
            frame = list(focus)
        upper_action = action.upper()
        watched = [
            cid for start, _, cid in _mention_spans(upper_action, characters)
            if watch_before and cid in physical
            and re.search(rf"(?<![A-Z])(?:{watch_before})\s*$", upper_action[:start].rstrip() + " ")
        ] if action else watched
        frames[str(row.get("id"))] = frame

        for cid in [*focus, *(frame if not present else [])]:
            if cid not in present:
                present.append(cid)
        subjects = [*([] if remote else speaker_ids), *physical] or focus
        if subjects:
            groups.insert(0, list(dict.fromkeys(subjects)))
        mover = (physical or focus or [None])[0]
        lower_action = pending_arrival_re.sub("", lower_action)
        if focus and arrival_re.search(lower_action):
            present = list(dict.fromkeys(focus))
        elif mover and (relocate_re.search(lower_action) or exit_re.search(lower_action)):
            # A lone exit drops the mover; a move to another room, or a group leaving together,
            # takes the camera along -- unless the next beat carries on with someone who stayed.
            movers = [mover] if relocate_re.search(lower_action) or len(physical) < 2 else list(physical)
            following = shots[index + 1] if index + 1 < len(shots) else {}
            stayed = [cid for cid in present if cid not in movers]
            carries_on = set(stayed) & {
                *(mentions[index + 1] if index + 1 < len(shots) else []),
                *_mentioned_character_ids(_clean(following.get("speaker")), characters),
            }
            follow = not carries_on and (relocate_re.search(lower_action) or len(movers) > 1)
            present = movers if follow else stayed
    if len(_PRESENCE_CACHE) > 512:
        _PRESENCE_CACHE.clear()
    _PRESENCE_CACHE[key] = frames
    return frames


def resolve_active_character_ids(bundle: dict[str, Any], shot: dict[str, Any]) -> list[str]:
    """Characters in frame for this beat, subjects first.

    Imported manifests sometimes stamp the whole scene cast onto every beat, and a
    beat's own text often names only one person. Accepted boards show everyone who is
    physically present in the scene at that moment (the partner over the shoulder in a
    two-hander, the whole table in a group scene), so this tracks presence through the
    scene: named subjects and on-camera speakers first, pronouns inherit the most recent
    compatible subject, then the rest of the people still present.
    """
    characters, _, _ = _indexes(bundle)
    frames = _scene_frame_cast(bundle, str(shot.get("sequence_id") or ""), characters)
    sid = str(shot.get("id") or "")
    if sid in frames:
        return list(frames[sid])
    if is_unpopulated_establishing(shot):
        return []
    return [str(cid) for cid in shot.get("character_ids") or [] if str(cid) in characters]


_TIME_CUES = (
    ("NIGHT", r"\b(?:late night|late at night|at night|midnight|night falls)\b"),
    ("EVENING", r"\b(?:at dusk|at sunset|sunset|in the evening|evening falls)\b"),
    ("DAY", r"\b(?:next morning|in the morning|at dawn|sunrise|at noon|midday)\b"),
)


def beat_time_of_day(bundle: dict[str, Any], shot: dict[str, Any]) -> str:
    """Time of day the scene's action lines have moved to by this beat ("she works late night"), if any."""
    found = ""
    for row in (bundle.get("shot_plan") or {}).get("shots") or []:
        if row.get("sequence_id") != shot.get("sequence_id"):
            continue
        lower = _clean(row.get("action")).lower()
        for tod, pattern in _TIME_CUES:
            if re.search(pattern, lower):
                found = tod
        if row.get("id") == shot.get("id"):
            break
    return found


def offscreen_speaker(bundle: dict[str, Any], shot: dict[str, Any], active_ids: list[str]) -> str:
    """Speaker name when the line is heard but the speaker is not in frame (phone, voice-over)."""
    speaker = _clean(shot.get("speaker"))
    if not speaker or not _clean(shot.get("dialogue")) or not active_ids:
        return ""
    characters, _, _ = _indexes(bundle)
    speaker_ids = _mentioned_character_ids(speaker, characters)
    return speaker if speaker_ids and not set(speaker_ids) & set(active_ids) else ""


def _binding_source_locks(
    base_prompt: str,
    active_character_ids: list[str],
    characters: dict[str, dict],
) -> list[str]:
    prefixes = (
        "WARDROBE LOCK", "EXPRESSION LOCK", "CAST LOCK", "OFF-CAMERA ONLY",
        "STAGE LOCK", "Lock:", "Continuity:", "Anatomy/physics:",
    )
    rows: list[str] = []
    lines = [line.strip() for line in str(base_prompt or "").splitlines()]
    for index, clean in enumerate(lines):
        if not clean.startswith(prefixes):
            continue
        if clean.endswith(":"):
            # Block header ("WARDROBE LOCK (...):") — its content is on the next line.
            body = lines[index + 1] if index + 1 < len(lines) else ""
            if not body or body.startswith(prefixes):
                continue
            clean = f"{clean} {body}"
        mentioned = set(_mentioned_character_ids(clean, characters))
        # A lock naming off-camera people is usually a stale scene-wide lock from
        # the imported manifest.  The live agent silently rejects those conflicts.
        if mentioned and not mentioned.issubset(set(active_character_ids)):
            continue
        if clean not in rows:
            rows.append(clean)
    return rows


def _physics_detail(action: str, dialogue: str, rules: dict[str, Any]) -> list[str]:
    blob = f"{action} {dialogue}".lower()
    details: list[str] = []
    for row in rules.get("physical_triggers") or []:
        if any(str(keyword).lower() in blob for keyword in row.get("keywords") or []):
            detail = _clean(row.get("constraint"))
            if detail and detail not in details:
                details.append(detail)
    return details


def _avoid_detail(action: str, dialogue: str, rules: dict[str, Any]) -> list[str]:
    blob = f"{action} {dialogue}".lower()
    values = [_clean(value) for value in rules.get("always_avoid") or []]
    for row in rules.get("avoid_triggers") or []:
        if any(str(keyword).lower() in blob for keyword in row.get("keywords") or []):
            values.extend(_clean(value) for value in row.get("avoid") or [])
    return list(dict.fromkeys(value for value in values if value))


_FLAT_DEPICTION_CUES = (
    "portrait",
    "photograph",
    "photo",
    "picture",
    "poster",
    "painting",
    "image",
    "screen image",
    "television image",
)


def _required_named_depictions(
    text: str, characters: dict[str, dict[str, Any]]
) -> list[str]:
    """Find explicitly scripted flat depictions without treating them as live cast.

    A required portrait or screen image may show a principal's face while the physical
    cast count remains unchanged. Keep matching narrow so merely sharing a sentence
    with a portrait does not turn a live character into a depicted one.
    """
    upper = _clean(text).upper()
    if not upper:
        return []
    cue = _cue_pattern([value.upper() for value in _FLAT_DEPICTION_CUES])
    found: list[str] = []
    for start, end, cid in _mention_spans(upper, characters):
        before = upper[max(0, start - 80):start]
        after = upper[end:end + 80]
        cue_before = re.search(rf"(?:{cue})(?:\s+OF)?\s*$", before)
        cue_after = re.match(
            rf"(?:'S|’S|S'|')?\s+(?:(?:FLAT|FRAMED|PRINTED|PHOTOGRAPHIC)\s+)?(?:{cue})(?![A-Z])",
            after,
        )
        if (cue_before or cue_after) and cid not in found:
            found.append(cid)
    return [
        _clean(characters[cid].get("name") or characters[cid].get("id"))
        for cid in found
        if cid in characters
    ]


def _scene_continuity_lock(bundle: dict[str, Any], shot: dict[str, Any], sequence: dict[str, Any]) -> str:
    """Deterministic per-beat ledger locks; empty when the beat has nothing to enforce."""
    sequence_id = str(shot.get("sequence_id") or "")
    if not sequence_id:
        return ""
    try:
        ledger = build_scene_continuity_ledger(bundle, sequence_id)
    except Exception:
        return ""
    beat = (ledger.get("beats") or {}).get(str(shot.get("id") or "")) or {}
    parts: list[str] = []
    must_show = [_clean(v) for v in beat.get("must_show") or [] if _clean(v)]
    must_not = [_clean(v) for v in beat.get("must_not_show") or [] if _clean(v)]
    present = [_clean(v) for v in beat.get("present_silent_entities") or [] if _clean(v)]
    absent = [_clean(v) for v in beat.get("absent_silent_entities") or [] if _clean(v)]
    if must_show:
        parts.append("MUST SHOW: " + "; ".join(must_show))
    if must_not:
        parts.append("MUST NOT SHOW: " + "; ".join(must_not))
    if present:
        parts.append(
            "Silent background cast present (anonymous, no dialogue, keep their established look): "
            + "; ".join(present)
        )
    if absent:
        parts.append("Silent background cast NOT yet present or already gone: " + "; ".join(absent))
    axis = _clean(ledger.get("camera_axis"))
    if axis:
        parts.append(f"Camera axis: {axis}; do not cross the line")
    if _clean(shot.get("story_time")) or _clean(shot.get("time_grade")):
        parts.append(
            f"Story time {_clean(beat.get('story_time'))}: {_clean(beat.get('time_grade'))}; "
            "lighting only moves forward from earlier beats of this scene"
        )
    return " | ".join(parts)


def compile_codex_production_brief(
    bundle: dict[str, Any],
    shot: dict[str, Any],
    base_prompt: str,
    reference_records: list[dict[str, Any]],
    semantic_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the exact sectioned prompt plan supplied to the image provider."""
    rules = load_playbook("codex_prompt_compiler.json")
    characters, locations, sequences = _indexes(bundle)
    semantic_plan = semantic_plan or {}
    valid_character_ids = set(characters)
    planned_active_ids = [
        str(cid)
        for cid in semantic_plan.get("active_character_ids") or []
        if str(cid) in valid_character_ids
    ]
    active_ids = planned_active_ids or resolve_active_character_ids(bundle, shot)
    active = [characters[cid] for cid in active_ids if cid in characters]
    active_names = [
        _clean(character.get("name") or character.get("id"))
        for character in active
        if _clean(character.get("name") or character.get("id"))
    ]
    action = _clean(shot.get("action"))
    dialogue = _clean(shot.get("dialogue"))
    depiction_context = "\n".join(
        value
        for value in (
            action,
            base_prompt,
            _clean(semantic_plan.get("resolved_action")),
            " | ".join(_clean(value) for value in semantic_plan.get("must_show") or []),
            " | ".join(
                _clean(value) for value in (shot.get("beat_plan") or {}).get("must_show") or []
            ),
        )
        if value
    )
    required_named_depictions = _required_named_depictions(
        depiction_context, characters
    )
    depiction_clause = ""
    if required_named_depictions:
        depiction_clause = (
            " Explicitly required flat depictions: "
            + ", ".join(required_named_depictions)
            + ". These are non-living photographs/posters/screens, do not count toward the "
            "physical-person total, and must not become a live duplicate. When the screenplay "
            "explicitly requires repeated copies of the same flat depiction, preserve that "
            "exact count and layout as intentional display art; do not reject the required "
            "repetition as an accidental duplicate, and never multiply it unless the beat "
            "requires repetition."
        )
    if active_names:
        cast_scope = (
            f"Exactly {len(active_names)} physical named principal{'s' if len(active_names) != 1 else ''} "
            f"on camera: {', '.join(active_names)}.{depiction_clause} No other named principal appears in the "
            "foreground, background, reflections or mirrors, unscripted photographs or posters, screens, "
            "or inset/montage imagery. Anonymous background people are allowed only when this "
            "beat or its validated semantic plan explicitly requires them, and must not read as "
            "another principal. When anonymous people are not explicitly required, the named "
            "principals are also the complete physical-person total: show no extra face, head, "
            "body, limb, silhouette, reflection, or cropped bystander."
        )
    else:
        cast_scope = (
            f"No physical named principal is on camera.{depiction_clause} Do not introduce a named principal in the "
            "foreground, background, reflections or mirrors, unscripted photographs or posters, screens, "
            "or inset/montage imagery. Anonymous background people are allowed only when this "
            "beat or its validated semantic plan explicitly requires them. When anonymous people "
            "are not explicitly required, show no face, head, body, limb, silhouette, reflection, "
            "or cropped bystander."
        )
    location = locations.get(str(shot.get("location_id") or "")) or {}
    sequence = sequences.get(str(shot.get("sequence_id") or "")) or {}
    master_plate_rel = get_sequence_master_plate(bundle, str(shot.get("sequence_id") or ""))
    speaker = _clean(shot.get("speaker"))
    beat_id = _clean(shot.get("id"))
    beat_order = shot.get("beat_order") or shot.get("order") or ""
    has_dialogue = bool(dialogue)
    coverage = _clean(shot.get("coverage")).lower()
    reaction_words = ("watch", "realize", "know", "react", "freeze", "notice", "look")
    frame_kind = "dialogue" if has_dialogue else "reaction" if any(w in action.lower() for w in reaction_words) else "establishing" if coverage == "establishing" else ""
    asset_kind = f"cinematic storyboard {frame_kind + ' ' if frame_kind else ''}frame"

    resolved_action = _clean(semantic_plan.get("resolved_action"))
    narrative_intent = _clean(semantic_plan.get("narrative_intent"))
    offscreen = offscreen_speaker(bundle, shot, active_ids)
    listeners = ", ".join(_clean(row.get("name")) for row in active if _clean(row.get("name"))) or "the listener"
    if has_dialogue and offscreen:
        primary = (
            f"Beat {beat_order} only — {offscreen} is heard off-screen (phone or voice) and is not in frame; "
            f"show {listeners} listening and reacting to the line (performance context only, never written in the frame): “{dialogue}”"
        )
        if resolved_action or action:
            primary += f". Concurrent visible action: {resolved_action or action}"
    elif has_dialogue:
        primary = (
            f"Beat {beat_order} only — portray the exact current authorized delivery instant for "
            f"{speaker or 'the scripted speaker'}, who remains the clear dialogue focus "
            f"(performance context only, never written in the frame): “{dialogue}”"
        )
        if resolved_action or action:
            primary += f". Concurrent visible action: {resolved_action or action}"
    else:
        primary = f"Beat {beat_order} only — {resolved_action or action or 'depict the single scripted visual beat'}"
    primary = primary.rstrip(" .") + ". Do not combine earlier or later story actions."
    if has_dialogue:
        primary += (
            " Treat dialogue as acting and narrative context, not an automatic visible-prop or "
            "location instruction: do not literalize a reported, remembered, planned, off-screen, "
            "or past person, phone call, object, journey, place, or event unless the current action "
            "or validated semantic plan explicitly requires it in this frame."
        )

    refs = []
    for index, record in enumerate(reference_records, start=1):
        refs.append(f"Image {index}: {_clean(record.get('role'))}")

    planned_continuity = semantic_plan.get("continuity") if isinstance(semantic_plan.get("continuity"), dict) else {}
    planned_location = _clean(planned_continuity.get("location"))
    if planned_location:
        # A beat can explicitly move into a memory, insert, or sub-location even
        # when its coarse imported location tag still names the surrounding scene.
        # The validated beat plan is therefore the backdrop authority for this
        # instant; do not concatenate a contradictory generic catalog label.
        scene_bits = [planned_location]
    else:
        scene_bits = [
            _clean(location.get("canonical_name")),
            _clean(location.get("visual_desc")),
            _clean(sequence.get("source_scene_heading") or sequence.get("scene_heading")),
        ]
    scene_text = " — ".join(dict.fromkeys(bit for bit in scene_bits if bit)) or "the locked screenplay location"

    aesthetic = bundle.get("aesthetic") or {}
    custom_look = aesthetic.get("custom")
    style_id = _clean(aesthetic.get("style_template_id"))
    if isinstance(custom_look, dict) and (not style_id or style_id == _clean(custom_look.get("id"))):
        style_name = _clean(custom_look.get("movie_name") or custom_look.get("name")) or "cinematic"
    else:
        style_name = style_id or _clean(aesthetic.get("movie_name")) or "96"
    style_text = _clean(rules.get("style_template")).format(style=style_name)
    if isinstance(custom_look, dict):
        custom_look = "; ".join(
            _clean(clause) for clause in custom_look.get("prompt_clauses") or [] if _clean(clause)
        )
    look = _clean(sequence.get("look_feel") or custom_look)
    if look:
        style_text += f" Scene-specific look: {look}"

    coverage_text = _clean(shot.get("coverage")) or "single"
    framing = resolve_safe_camera_framing(
        shot,
        has_straight_on_master=bool(master_plate_rel)
        or any(str(r.get("kind") or "") == "blocking" for r in reference_records),
        has_reverse_plate=bool(
            _clean(sequence.get("reverse_plate_path") or sequence.get("location_reverse_plate_path"))
        ),
    )
    if framing["adjusted"]:
        coverage_text = framing["safe_coverage"]
    composition = (
        f"{_clean(shot.get('shot_size')) or 'MS'} / {_clean(shot.get('angle')) or 'eye-level'} / "
        f"{_clean(shot.get('movement')) or 'static'} / {coverage_text} / "
        f"{shot.get('lens_mm') or 50}mm. {_clean(shot.get('blocking')) or 'Preserve motivated blocking and established screen direction.'}"
    )
    if framing["adjusted"]:
        composition += " " + framing["guidance"]
    planned_blocking = [
        _clean(value) for value in semantic_plan.get("blocking") or [] if _clean(value)
    ]
    if planned_blocking:
        composition += " Spatial plan: " + "; ".join(planned_blocking)
    planned_screen_direction = _clean(planned_continuity.get("screen_direction"))
    if planned_screen_direction:
        composition += f" Screen direction: {planned_screen_direction}"

    tod = _clean(sequence.get("tod") or "DAY").upper()
    lighting = _clean(sequence.get("lighting") or sequence.get("look_feel"))
    if not lighting:
        lighting = _clean((rules.get("lighting_by_tod") or {}).get(tod) or rules.get("lighting_default"))
    beat_tod = beat_time_of_day(bundle, shot)
    if beat_tod and beat_tod != tod and (rules.get("lighting_by_tod") or {}).get(beat_tod):
        lighting = f"{_clean(rules['lighting_by_tod'][beat_tod])} (the action has moved to {beat_tod.lower()})"
    if _clean(planned_continuity.get("lighting")):
        lighting = _clean(planned_continuity.get("lighting"))

    from storyboard.scene_wardrobe import effective_costume_map

    costume_map = effective_costume_map(sequence, active, location)
    wardrobe_rows = []
    for character in active:
        cid = str(character.get("id") or "")
        costume = _clean((costume_map.get(cid) or {}).get("effective"))
        if costume:
            wardrobe_id = _clean((costume_map.get(cid) or {}).get("wardrobe_id"))[:160]
            id_text = f" [catalog {wardrobe_id}]" if wardrobe_id else ""
            wardrobe_rows.append(f"{_clean(character.get('name') or cid)}{id_text}: {costume}")
    planned_wardrobe = [
        _clean(value) for value in planned_continuity.get("wardrobe") or [] if _clean(value)
    ]
    wardrobe = " | ".join(planned_wardrobe or wardrobe_rows) or _clean(rules.get("wardrobe_fallback"))
    if len(active) > 1:
        wardrobe += " | " + _clean(rules.get("wardrobe_distinction_lock"))
    wardrobe += " | " + _clean(rules.get("background_wardrobe_lock"))

    face_visibility_rows = []
    for character in active:
        requirement, scope = resolve_face_visibility_lock(character, shot, sequence)
        if not requirement:
            continue
        name = _clean(character.get("name") or character.get("id"))
        face_visibility_rows.append(
            f"{name} ({scope}): {requirement}. This explicit visibility lock outranks "
            "generic identity-safe occlusion and inferred rear/profile staging; do not use "
            "turning away, rear-only framing, cropping, darkness, a phone, foreground objects, "
            "or other occlusion as an identity shortcut."
        )

    silence_cues = (
        "nobody talks",
        "no one talks",
        "without speaking",
        "wordless",
        "in silence",
        "silent aftermath",
        "silent beat",
    )
    explicitly_silent = not has_dialogue and any(
        cue in action.lower() for cue in silence_cues
    )
    if has_dialogue and offscreen:
        performance = f"{listeners} listen to {offscreen}'s voice with closed mouths; no one in frame is speaking."
    elif has_dialogue:
        performance = dialogue_delivery_invariant(speaker)
    elif explicitly_silent:
        performance = (
            f"This is an explicitly silent beat: every visible person's lips are fully closed "
            f"with no teeth or speech-shaped mouth. Performance remains restrained and specific: "
            f"{action or 'the scripted silent action'}."
        )
    else:
        performance = f"Performance is restrained and specific to this instant: {action or 'the scripted action'}; no generic promotional posing."
    physics = [_clean(value) for value in rules.get("base_physics") or []]
    physics.extend(_physics_detail(action, dialogue, rules))
    physics.extend(_clean(value) for value in semantic_plan.get("physics") or [] if _clean(value))
    constraints = "; ".join(dict.fromkeys(value for value in physics if value))
    avoid_rows = _avoid_detail(action, dialogue, rules)
    avoid_rows.extend(
        _clean(value) for value in semantic_plan.get("story_exclusions") or [] if _clean(value)
    )
    if has_dialogue:
        avoid_rows.extend(
            [
                "wrong speaker",
                "any written dialogue, speaker label, caption, subtitle, or lower-third",
                "speech bubbles",
            ]
        )
    avoid = "; ".join(dict.fromkeys(avoid_rows))
    source_locks = _binding_source_locks(base_prompt, active_ids, characters)

    sections: list[tuple[str, str]] = [
        ("Use case", "identity-preserve" if reference_records else "photorealistic-natural"),
        ("Asset type", f"{asset_kind}, {beat_id or 'current beat'} of the screenplay"),
        ("Primary request", primary),
    ]
    if narrative_intent:
        sections.append(("Narrative intent", narrative_intent))
    if refs:
        sections.append(("Input images", "\n".join(refs)))
    sections.extend(
        [
            ("Scene/backdrop", scene_text),
            ("Style/medium", style_text),
            ("Composition/framing", composition),
            ("Cast scope", cast_scope),
            ("Lighting/mood", lighting),
            ("Wardrobe lock", wardrobe),
        ]
    )
    if face_visibility_rows:
        sections.append(("Face visibility locks", " | ".join(face_visibility_rows)))
    ledger_lock = _scene_continuity_lock(bundle, shot, sequence)
    if ledger_lock:
        sections.append(("Scene continuity ledger", ledger_lock))
    sections.append(("Performance", performance))
    set_dressing = []
    for row in semantic_plan.get("set_dressing") or []:
        if not isinstance(row, dict) or not _clean(row.get("detail")):
            continue
        set_dressing.append(
            f"{_clean(row.get('detail'))} [{_clean(row.get('authority')) or 'visualization_choice'}: {_clean(row.get('reason'))}]"
        )
    if set_dressing:
        sections.append(("Set dressing", "; ".join(set_dressing)))
    sections.append(("Text", _clean(rules.get("text_rule")) or "none — no lettering of any kind in the frame"))
    sections.append(("Constraints", constraints))
    if source_locks:
        sections.append(("Binding source locks", "\n".join(source_locks)))
    sections.append(("Avoid", avoid))

    brief = "\n".join(f"{label}: {value}" for label, value in sections if value)
    prompt = brief + policy_block()
    return {
        "compiler_id": COMPILER_ID,
        "active_character_ids": active_ids,
        "required_named_depictions": required_named_depictions,
        "sections": [{"label": label, "value": value} for label, value in sections if value],
        "reference_strategy": [
            {"order": index, "role": _clean(record.get("role")), "path": record.get("relative_path") or record.get("path")}
            for index, record in enumerate(reference_records, start=1)
        ],
        "source_prompt": base_prompt,
        "semantic_plan": semantic_plan,
        "prompt": prompt,
    }
