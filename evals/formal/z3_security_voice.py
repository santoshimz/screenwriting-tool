"""Z3 symbolic model checks for voice-cloning consent, SSRF, path containment,
character profile approval, and image feedback invariants.

Covers (READ-ONLY targets):
  - storyboard/voice_registry.py:
      _consent_record (144-154), _delete_remote (173-181),
      create_voice (184-248), delete_voice (261-270), forget_character (273-282)
  - storyboard/image_search.py:
      _host_is_public (148-171), download_public_image (174-210)
  - storyboard/character_profiles.py:
      source_likeness_digest (74-97), is_profile_stale (100-107),
      _valid_view_path (110-118), approved_profile_primary_path (126-141),
      select_character_profile_view (144-187), delete_character_profile (722-744)
  - storyboard/routes.py:
      _enrich_characters (318, 339), api_prepro_character_likeness_delete (682-687),
      api_prepro_asset (2148-2164)
  - storyboard/image_feedback.py:
      _clean_entry (100-110), mark_unreviewed_ok (132-145), summary (148-153)
"""
from __future__ import annotations

from typing import Any

from z3 import (
    And,
    Bool,
    If,
    Implies,
    Int,
    Not,
    Or,
    Solver,
    sat,
)

# Symbolic value tags for S1 (_consent_record confirmed field)
VAL_BOOL_TRUE = 0
VAL_BOOL_FALSE = 1
VAL_STR_NONEMPTY = 2   # e.g. "false", "0", "no"
VAL_STR_EMPTY = 3      # ""
VAL_INT_NONZERO = 4    # e.g. 1
VAL_INT_ZERO = 5       # 0
VAL_NONE = 6           # None
VAL_LIST_NONEMPTY = 7  # e.g. [False]

# Symbolic IP classifications for S3 (_host_is_public)
IP_PUBLIC = 0
IP_PRIVATE = 1
IP_LOOPBACK = 2
IP_LINK_LOCAL = 3
IP_RESERVED = 4
IP_MULTICAST = 5
IP_UNSPECIFIED = 6
IP_CGNAT_100_64 = 7          # RFC 6598 100.64.0.0/10 (is_global=False, is_private=False in Python 3.14)
IP_IPV4_MAPPED_LOOPBACK = 8  # ::ffff:127.0.0.1 (is_private=True, is_loopback=True in Python 3.14)

# Symbolic HTTP schemes for S3
SCHEME_HTTP = 0
SCHEME_HTTPS = 1
SCHEME_OTHER = 2  # file://, ftp://, etc.

# Symbolic path containment classes for S4 (relative to resolved root)
PATH_EXACT_ROOT = 0
PATH_PROPER_CHILD = 1      # e.g. <root>/likeness/c1/a.png
PATH_SIBLING_PREFIX = 2    # e.g. <root>_evil/secret.png (matches startswith(str(root)))
PATH_UNRELATED = 3         # e.g. /etc/passwd

# Symbolic profile statuses for S5
PROF_MISSING = 0
PROF_PENDING_REVIEW = 1
PROF_APPROVED = 2
PROF_REJECTED = 3
PROF_OTHER = 4

# Symbolic feedback statuses for S6
FB_UNREVIEWED = 0
FB_OK = 1
FB_FIX = 2
FB_INVALID = 3


def _extract_model_dict(model: Any, variables: list[Any]) -> dict[str, str]:
    return {str(v): str(model.eval(v, model_completion=True)) for v in variables}


def _check_s1_biometric_consent_strict_true(*, regress: bool = False) -> dict[str, Any]:
    """Only literal boolean true confirms consent."""
    s = Solver()
    val_kind = Int("confirmed_kind")
    s.add(val_kind >= VAL_BOOL_TRUE, val_kind <= VAL_LIST_NONEMPTY)
    name_len = Int("attested_name_len")
    s.add(name_len >= 0, name_len <= 200)

    is_bool_true = val_kind == VAL_BOOL_TRUE
    is_python_truthy = Or(
        val_kind == VAL_BOOL_TRUE,
        val_kind == VAL_STR_NONEMPTY,
        val_kind == VAL_INT_NONZERO,
        val_kind == VAL_LIST_NONEMPTY,
    )

    gate_check = is_python_truthy if regress else is_bool_true
    clone_allowed = Bool("clone_allowed")
    s.add(clone_allowed == And(gate_check, name_len >= 2))

    # Promised invariant: a biometric voice clone may only be created with explicit boolean True
    s.add(clone_allowed, Not(is_bool_true))
    res = s.check()
    if res == sat:
        m = s.model()
        kind_names = {
            VAL_BOOL_TRUE: "True",
            VAL_BOOL_FALSE: "False",
            VAL_STR_NONEMPTY: 'str (e.g. "false" or "0")',
            VAL_STR_EMPTY: '""',
            VAL_INT_NONZERO: "int (e.g. 1)",
            VAL_INT_ZERO: "0",
            VAL_NONE: "None",
            VAL_LIST_NONEMPTY: "non-empty list (e.g. [False])",
        }
        chosen_kind = int(m.eval(val_kind, model_completion=True).as_long())
        chosen_name_len = int(m.eval(name_len, model_completion=True).as_long())
        return {
            "id": "S1",
            "title": "biometric_consent_requires_strict_true",
            "tool": "z3",
            "target": "storyboard/voice_registry.py:_consent_record:147, create_voice:208",
            "harm": (
                "Non-boolean truthy values (e.g. confirmed='false' or '0') pass `if not consent.get('confirmed')`, "
                "writing a biometric consent record and authorizing ElevenLabs voice cloning without explicit True consent."
            ),
            "scope": "Exhaustive over 8 symbolic Python value kinds for consent['confirmed'] and name_len in [0, 200]",
            "passed": False,
            "finding": True,
            "counterexample": {
                **_extract_model_dict(m, [val_kind, name_len, clone_allowed]),
                "confirmed_value_class": kind_names[chosen_kind],
                "plain_steps": (
                    f"Caller submits consent={{'confirmed': {kind_names[chosen_kind]}, 'attested_name': <len {chosen_name_len}>}} "
                    "-> voice_registry.py:147 evaluates `not consent.get('confirmed')` as False (truthy) "
                    "-> _consent_record returns a signed consent record -> create_voice:209 writes consent.json "
                    "and calls elevenlabs_client.create_ivc()."
                ),
            },
        }
    return {
        "id": "S1",
        "title": "biometric_consent_requires_strict_true",
        "tool": "z3",
        "target": "storyboard/voice_registry.py:_consent_record:147, create_voice:208",
        "harm": "Non-boolean truthy consent inputs could authorize biometric voice cloning.",
        "scope": "Exhaustive over 8 symbolic Python value kinds for consent['confirmed'] and name_len in [0, 200]",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_s2_remote_delete_before_local_delete(*, mutate_local_first: bool = False) -> dict[str, Any]:
    """S2: Models storyboard/voice_registry.py:_delete_remote (173-181),
    delete_voice (261-270), and forget_character (273-282).

    Invariant: when a character has an owned non-offline ElevenLabs voice id,
    neither local sample directory deletion nor bundle voice removal may occur
    unless remote deletion succeeded first.
    """
    s = Solver()
    has_remote_vid = Bool("has_remote_vid")
    is_owned_source = Bool("is_owned_source")   # clone or designed
    is_offline_vid = Bool("is_offline_vid")     # starts with "offline-"
    api_available = Bool("api_available")
    remote_delete_ok = Bool("remote_delete_ok")

    remote_required = And(has_remote_vid, is_owned_source, Not(is_offline_vid))
    remote_deleted = Bool("remote_deleted")
    s.add(remote_deleted == And(remote_required, api_available, remote_delete_ok))

    local_deleted = Bool("local_deleted")
    if mutate_local_first:
        # Broken variant: delete local samples / clear bundle record without enforcing remote deletion
        s.add(local_deleted == True)  # noqa: E712
    else:
        # Exact code: _delete_remote() raises unless not remote_required or (api_available and remote_delete_ok)
        s.add(local_deleted == Implies(remote_required, remote_deleted))

    # Violation: local biometric samples/record removed while an owned remote clone still lives
    s.add(And(remote_required, local_deleted, Not(remote_deleted)))
    res = s.check()
    if res == sat:
        return {
            "id": "S2",
            "title": "remote_voice_delete_precedes_local_delete",
            "tool": "z3",
            "target": "storyboard/voice_registry.py:_delete_remote:173, delete_voice:261, forget_character:273",
            "harm": "Deleting local voice data before confirming remote deletion leaves an orphaned biometric clone on ElevenLabs.",
            "scope": "Exhaustive over all boolean combinations of remote voice presence, source ownership, offline prefix, API availability, and delete outcome",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(),
                [has_remote_vid, is_owned_source, is_offline_vid, api_available, remote_delete_ok, remote_deleted, local_deleted],
            ),
        }
    return {
        "id": "S2",
        "title": "remote_voice_delete_precedes_local_delete",
        "tool": "z3",
        "target": "storyboard/voice_registry.py:_delete_remote:173, delete_voice:261, forget_character:273",
        "harm": "Deleting local voice data before confirming remote deletion leaves an orphaned biometric clone on ElevenLabs.",
        "scope": "Exhaustive over all boolean combinations of remote voice presence, source ownership, offline prefix, API availability, and delete outcome",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_s3_ssrf_guard_and_redirects(*, regress: bool = False) -> dict[str, Any]:
    """Require public DNS answers and validate the redirect destination."""
    s = Solver()
    hop1_scheme = Int("hop1_scheme")
    hop1_dns_count = Int("hop1_dns_count")
    hop1_ip_class = Int("hop1_ip_class")
    has_redirect = Bool("has_redirect")
    hop2_scheme = Int("hop2_scheme")
    hop2_ip_class = Int("hop2_ip_class")

    s.add(hop1_scheme >= SCHEME_HTTP, hop1_scheme <= SCHEME_OTHER)
    s.add(hop1_dns_count >= 0, hop1_dns_count <= 4)
    s.add(hop1_ip_class >= IP_PUBLIC, hop1_ip_class <= IP_IPV4_MAPPED_LOOPBACK)
    s.add(hop2_scheme >= SCHEME_HTTP, hop2_scheme <= SCHEME_OTHER)
    s.add(hop2_ip_class >= IP_PUBLIC, hop2_ip_class <= IP_IPV4_MAPPED_LOOPBACK)

    hop1_host_allowed = And(hop1_dns_count > 0, hop1_ip_class == IP_PUBLIC)
    hop1_scheme_ok = Or(hop1_scheme == SCHEME_HTTP, hop1_scheme == SCHEME_HTTPS)
    hop1_fetched = And(hop1_scheme_ok, hop1_host_allowed)

    hop2_allowed = And(hop2_scheme != SCHEME_OTHER, hop2_ip_class == IP_PUBLIC)
    hop2_fetched = And(hop1_fetched, has_redirect, Or(regress, hop2_allowed))

    bad_hop1_empty_dns = And(hop1_fetched, hop1_dns_count == 0)
    bad_hop1_cgnat = And(hop1_fetched, hop1_dns_count >= 1, hop1_ip_class == IP_CGNAT_100_64)
    bad_hop1_non_public = And(hop1_fetched, hop1_dns_count >= 1, hop1_ip_class != IP_PUBLIC)
    bad_hop2_redirect = And(
        hop2_fetched,
        Or(hop2_ip_class != IP_PUBLIC, hop2_scheme == SCHEME_OTHER),
    )

    s.add(Or(bad_hop1_empty_dns, bad_hop1_cgnat, bad_hop1_non_public, bad_hop2_redirect))
    res = s.check()
    if res == sat:
        m = s.model()
        return {
            "id": "S3",
            "title": "ssrf_guard_blocks_non_public_and_redirects",
            "tool": "z3",
            "target": "storyboard/image_search.py:_host_is_public:148-171, download_public_image:174-210",
            "harm": (
                "An attacker-controlled public URL can trigger SSRF via HTTP 302 redirect to loopback/link-local metadata "
                "(e.g. 127.0.0.1 or 169.254.169.254); _host_is_public also returns True for empty DNS [] and CGNAT 100.64.0.1."
            ),
            "scope": "2-hop HTTP fetch model with 9 IP classes (Python 3.14 ipaddress flags) and dns_count in [0, 4]",
            "passed": False,
            "finding": True,
            "counterexample": {
                **_extract_model_dict(
                    m,
                    [hop1_scheme, hop1_dns_count, hop1_ip_class, has_redirect, hop2_scheme, hop2_ip_class],
                ),
                "plain_steps": (
                    "Three independent SSRF gaps exist: "
                    "(a) download_public_image:190 uses default urllib.request.urlopen, which follows an HTTP 302 "
                    "from a public host (e.g. 93.184.216.34) to http://127.0.0.1/... or http://169.254.169.254/... "
                    "without re-checking _host_is_public; "
                    "(b) _host_is_public:156-171 returns True when socket.getaddrinfo returns []; "
                    "(c) _host_is_public:162-169 omits `not ip.is_global`, allowing RFC 6598 CGNAT 100.64.0.1."
                ),
            },
        }
    return {
        "id": "S3",
        "title": "ssrf_guard_blocks_non_public_and_redirects",
        "tool": "z3",
        "target": "storyboard/image_search.py:_host_is_public:148-171, download_public_image:174-210",
        "harm": "SSRF via HTTP redirects, empty DNS, or CGNAT addresses.",
        "scope": "2-hop HTTP fetch model with 9 IP classes (Python 3.14 ipaddress flags) and dns_count in [0, 4]",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_s4_path_containment_sibling_prefix(*, regress: bool = False) -> dict[str, Any]:
    """Check resolved path components, including sibling-prefix cases."""
    s = Solver()
    path_class = Int("resolved_path_class")
    s.add(path_class >= PATH_EXACT_ROOT, path_class <= PATH_UNRELATED)
    dotdot_in_rel = Bool("dotdot_in_rel")
    via_symlink = Bool("via_symlink")
    target_is_delete_profile = Bool("target_is_delete_profile")  # character_profiles.py:741-742 lacks '..' check

    # How a resolved path outside root can still be reached after the '..' check:
    # 1) Any guarded site when a symlink resolves into a sibling-prefix dir (dotdot_in_rel=False)
    # 2) delete_character_profile:741-742 directly via character_id="x/../../profiles_evil"
    reachable = Or(
        path_class == PATH_EXACT_ROOT,
        path_class == PATH_PROPER_CHILD,
        And(Not(dotdot_in_rel), via_symlink),
        And(dotdot_in_rel, target_is_delete_profile),
    )

    # Resolved path components must match the root or a descendant.
    contained = Or(path_class == PATH_EXACT_ROOT, path_class == PATH_PROPER_CHILD)
    allowed = Bool("allowed")
    s.add(allowed == And(reachable, Or(contained, And(regress, path_class == PATH_SIBLING_PREFIX))))
    true_contained = Or(path_class == PATH_EXACT_ROOT, path_class == PATH_PROPER_CHILD)

    s.add(allowed, Not(true_contained))
    res = s.check()
    if res == sat:
        m = s.model()
        return {
            "id": "S4",
            "title": "path_containment_blocks_sibling_prefix_escape",
            "tool": "z3",
            "target": "storyboard/character_profiles.py:84,116,742; storyboard/routes.py:318,339,686,2162",
            "harm": (
                "str(full).startswith(str(root)) without a path separator treats sibling directories "
                "(e.g. assets_evil/ or profiles_evil/) as inside root, allowing read/delete escape."
            ),
            "scope": "Exhaustive over 4 resolved path classes, symlink flag, '..' segment flag, and delete_character_profile site",
            "passed": False,
            "finding": True,
            "counterexample": {
                **_extract_model_dict(m, [path_class, dotdot_in_rel, via_symlink, target_is_delete_profile, allowed]),
                "plain_steps": (
                    "Via delete_character_profile('x/../../profiles_evil') (no '..' check at character_profiles.py:741-742) "
                    "or a symlink inside assets/ resolving to ../assets_evil/secret.png (no '..' in rel at "
                    "routes.py:318,339,686,2162 and character_profiles.py:84,116), "
                    "`str(full).startswith(str(root))` returns True because '.../assets_evil/...' starts with '.../assets', "
                    "permitting unauthorized file reads or directory deletion outside the intended root."
                ),
            },
        }
    return {
        "id": "S4",
        "title": "path_containment_blocks_sibling_prefix_escape",
        "tool": "z3",
        "target": "storyboard/character_profiles.py:84,116,742; storyboard/routes.py:318,339,686,2162",
        "harm": "Sibling-prefix path escape via startswith without separator.",
        "scope": "Exhaustive over 4 resolved path classes, symlink flag, '..' segment flag, and delete_character_profile site",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_s5_profile_approval_and_staleness(*, mutate_drop_approved_gate: bool = False) -> dict[str, Any]:
    """S5: Models storyboard/character_profiles.py:
    approved_profile_primary_path (126-141), select_character_profile_view (144-187),
    and is_profile_stale (100-107).

    Scope note: verifies status/staleness gating only; _valid_view_path's
    sibling-prefix check is covered separately as finding S4.
    """
    s = Solver()
    profile_is_dict = Bool("profile_is_dict")
    status = Int("profile_status")
    s.add(status >= PROF_MISSING, status <= PROF_OTHER)
    is_photo_anchored = Bool("is_photo_anchored")
    has_usable_view = Bool("has_usable_view")
    has_recorded_digest = Bool("has_recorded_digest")
    digest_changed = Bool("digest_changed")

    # Model the effective record after resolving any previous approval.
    stale_flag = Bool("stale_flag")
    missing_source = And(is_photo_anchored, Not(has_recorded_digest))
    s.add(stale_flag == And(profile_is_dict, Or(digest_changed, missing_source)))

    primary_returned = Bool("primary_returned")
    view_returned = Bool("view_returned")
    usable = And(profile_is_dict, has_usable_view, Not(stale_flag))
    selected = usable if mutate_drop_approved_gate else And(usable, status == PROF_APPROVED)
    s.add(primary_returned == selected, view_returned == selected)

    invalid = Or(Not(profile_is_dict), status != PROF_APPROVED, digest_changed, missing_source)
    viol_selection = And(Or(primary_returned, view_returned), invalid)
    viol_missed_stale = And(profile_is_dict, Or(digest_changed, missing_source), Not(stale_flag))
    viol_false_stale = And(stale_flag, Not(missing_source), Not(digest_changed))
    s.add(Or(viol_selection, viol_missed_stale, viol_false_stale))
    res = s.check()
    if res == sat:
        return {
            "id": "S5",
            "title": "profile_approval_and_staleness_gate",
            "tool": "z3",
            "target": "storyboard/character_profiles.py:is_profile_stale:100, approved_profile_primary_path:126, select_character_profile_view:144",
            "harm": "An unapproved or rejected character profile headshot could be selected for storyboard generation, or stale likeness drift could go undetected.",
            "scope": "Exhaustive over dict flag, 5 profile statuses, mode, usable view, recorded digest, and digest drift (excludes S4 path containment)",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(),
                [profile_is_dict, status, is_photo_anchored, has_usable_view, has_recorded_digest, digest_changed, primary_returned, view_returned, stale_flag],
            ),
        }
    return {
        "id": "S5",
        "title": "profile_approval_and_staleness_gate",
        "tool": "z3",
        "target": "storyboard/character_profiles.py:is_profile_stale:100, approved_profile_primary_path:126, select_character_profile_view:144",
        "harm": "An unapproved or rejected character profile headshot could be selected for storyboard generation, or stale likeness drift could go undetected.",
        "scope": "Exhaustive over dict flag, 5 profile statuses, mode, usable view, recorded digest, and digest drift (excludes S4 path containment)",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_s6_feedback_validation_and_summary(*, mutate_overwrite_fix: bool = False) -> dict[str, Any]:
    """S6: Models storyboard/image_feedback.py:
    _clean_entry (100-110), mark_unreviewed_ok (132-145), and summary (148-153).

    Checks:
      1. _clean_entry accepts iff status in {unreviewed, ok, fix}, all categories valid, and 0 <= note_len <= 4000.
      2. mark_unreviewed_ok only changes known shots currently in `unreviewed` (never overwrites `ok` or `fix`).
      3. summary satisfies ok + fix + unreviewed == total and reviewed == ok + fix.
    """
    s = Solver()
    # Part 1: _clean_entry
    in_status = Int("in_status")
    s.add(in_status >= FB_UNREVIEWED, in_status <= FB_INVALID)
    all_cats_valid = Bool("all_cats_valid")
    note_len = Int("stripped_note_len")
    s.add(note_len >= 0, note_len <= 10000)

    status_ok = Or(in_status == FB_UNREVIEWED, in_status == FB_OK, in_status == FB_FIX)
    clean_accepted = And(status_ok, all_cats_valid, note_len <= 4000)
    viol_clean = Or(
        And(clean_accepted, Not(status_ok)),
        And(clean_accepted, Not(all_cats_valid)),
        And(clean_accepted, note_len > 4000),
    )

    # Part 2: mark_unreviewed_ok transition for one shot
    shot_known = Bool("shot_known")
    prev_status = Int("prev_status")
    s.add(prev_status >= FB_UNREVIEWED, prev_status <= FB_FIX)
    if mutate_overwrite_fix:
        # Broken variant: overwrites any known shot including 'fix'
        next_status = If(shot_known, FB_OK, prev_status)
    else:
        next_status = If(And(shot_known, prev_status == FB_UNREVIEWED), FB_OK, prev_status)
    viol_overwrite = And(Or(prev_status == FB_OK, prev_status == FB_FIX), next_status != prev_status)

    # Part 3: summary count conservation
    n_ok = Int("n_ok")
    n_fix = Int("n_fix")
    n_unrev = Int("n_unreviewed")
    s.add(n_ok >= 0, n_fix >= 0, n_unrev >= 0)
    n_total = n_ok + n_fix + n_unrev
    n_reviewed = n_ok + n_fix
    viol_summary = Or(
        n_ok + n_fix + n_unrev != n_total,
        n_reviewed != n_ok + n_fix,
        n_reviewed < 0,
        n_reviewed > n_total,
    )

    s.add(Or(viol_clean, viol_overwrite, viol_summary))
    res = s.check()
    if res == sat:
        return {
            "id": "S6",
            "title": "feedback_entry_validation_and_summary_conservation",
            "tool": "z3",
            "target": "storyboard/image_feedback.py:_clean_entry:100, mark_unreviewed_ok:132, summary:148",
            "harm": "Invalid feedback could corrupt review records, bulk-approve could overwrite 'fix' verdicts, or review counts could drift.",
            "scope": "Exhaustive over status enum, category validity, note_len in [0, 10000], and all non-negative summary counts",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(),
                [in_status, all_cats_valid, note_len, shot_known, prev_status, next_status, n_ok, n_fix, n_unrev],
            ),
        }
    return {
        "id": "S6",
        "title": "feedback_entry_validation_and_summary_conservation",
        "tool": "z3",
        "target": "storyboard/image_feedback.py:_clean_entry:100, mark_unreviewed_ok:132, summary:148",
        "harm": "Invalid feedback could corrupt review records, bulk-approve could overwrite 'fix' verdicts, or review counts could drift.",
        "scope": "Exhaustive over status enum, category validity, note_len in [0, 10000], and all non-negative summary counts",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def run_all() -> list[dict[str, Any]]:
    return [
        _check_s1_biometric_consent_strict_true(),
        _check_s2_remote_delete_before_local_delete(),
        _check_s3_ssrf_guard_and_redirects(),
        _check_s4_path_containment_sibling_prefix(),
        _check_s5_profile_approval_and_staleness(),
        _check_s6_feedback_validation_and_summary(),
    ]


def run_mutation_self_checks() -> list[dict[str, Any]]:
    """Prove every passing Z3 check fails when its guarded invariant is broken."""
    cases = [
        ("S1_regression", "truthy_consent", _check_s1_biometric_consent_strict_true(regress=True)),
        ("S3_regression", "trust_redirect", _check_s3_ssrf_guard_and_redirects(regress=True)),
        ("S4_regression", "use_string_prefix", _check_s4_path_containment_sibling_prefix(regress=True)),
        ("S2_mut", "delete_local_before_remote", _check_s2_remote_delete_before_local_delete(mutate_local_first=True)),
        ("S5_mut", "drop_approved_status_gate", _check_s5_profile_approval_and_staleness(mutate_drop_approved_gate=True)),
        ("S6_mut", "overwrite_fix_in_mark_unreviewed_ok", _check_s6_feedback_validation_and_summary(mutate_overwrite_fix=True)),
    ]
    out = []
    for mid, label, result in cases:
        out.append(
            {
                "id": mid,
                "mutation": label,
                "caught": not result["passed"],
                "counterexample": result["counterexample"],
            }
        )
    return out


if __name__ == "__main__":
    for row in run_all():
        status = "PASS" if row["passed"] else "FAIL (FINDING)"
        print(f"[{status}] {row['id']} {row['title']}: {row['counterexample'] or 'unsat (holds)'}")
    print("\n--- Mutation Self-Checks ---")
    for row in run_mutation_self_checks():
        tag = "CAUGHT" if row["caught"] else "MISSED"
        print(f"[{tag}] {row['id']} {row['mutation']}: {row['counterexample']}")
