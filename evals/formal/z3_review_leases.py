"""Z3 symbolic model checks for pilot review leases, permit pools, archives, and isolation.

Covers:
  - storyboard/review_checkpoint.py:
      acquire_pilot_reconciler_lease (lines 900-929),
      release_pilot_reconciler_lease (lines 932-944),
      _reap_generation_permits (lines 791-799),
      acquire_pilot_generation_permit (lines 802-854),
      release_pilot_generation_permit (lines 857-885),
      record_pilot_generation_observation (lines 947-1011),
      record_pilot_generation_outcome (lines 1014-1041),
      initialize_pilot_review (lines 1044-1133),
      reopen_review (lines 641-702),
      reconcile_review_requirements (lines 705-751)
  - storyboard/best_available.py:
      BestAvailableCollection.__init__ (lines 54-67),
      BestAvailableCollection._assert_lease (lines 69-81),
      BestAvailableCollection._copy (lines 90-126),
      BestAvailableCollection.initialize (lines 137-175)
  - storyboard/replacement_campaign.py:
      FrozenReplacementCampaign._check_storage (lines 45-52),
      FrozenReplacementCampaign.initialize (lines 78-165)
"""
from __future__ import annotations

from typing import Any

from z3 import (
    And,
    Bool,
    If,
    Int,
    Not,
    Or,
    Solver,
    sat,
)

DEFAULT_GENERATION_PERMIT_CAP = 3
MAX_GENERATION_PERMITS = 12
GENERATION_PERMIT_TTL_SECONDS = 20 * 60
PERMIT_PROMOTION_STREAK = 24
RECONCILER_LEASE_TTL_SECONDS = 30 * 60

ADAPT_STEPS = 28

# Symbolic action kinds for R3 (adaptive permit pool)
ACT_COMPLETED = 0
ACT_FAILED = 1
ACT_UNCERTAIN = 2
ACT_PROVENANCE_CONFLICT = 3
ACT_IDEMPOTENT_REPLAY = 4


def _extract_model_dict(model: Any, variables: list[Any]) -> dict[str, str]:
    return {str(v): str(model.eval(v, model_completion=True)) for v in variables}


def _check_r1_reconciler_lease_exclusivity(*, regress: bool = False) -> dict[str, Any]:
    """A second caller cannot shorten an active reconciler lease."""
    s = Solver()
    ttl_a = Int("ttl_a")
    ttl_b = Int("ttl_b")
    elapsed = Int("elapsed")
    same_owner = Bool("same_owner")

    s.add(ttl_a == RECONCILER_LEASE_TTL_SECONDS)
    s.add(ttl_b >= 1, ttl_b <= 3600)
    s.add(elapsed >= 0, elapsed < ttl_a)
    s.add(same_owner == False)  # noqa: E712

    # True exclusivity invariant: Run A's lease is active whenever elapsed < stored ttl_a.
    run_a_still_valid = elapsed < ttl_a

    caller_active_check = 0 >= elapsed - (ttl_b if regress else ttl_a)
    run_b_acquired = Or(Not(caller_active_check), same_owner)

    # Property violation: Run B acquires while Run A's stored TTL has not expired
    s.add(And(run_a_still_valid, Not(same_owner), run_b_acquired))
    res = s.check()
    if res == sat:
        m = s.model()
        ta = m.eval(ttl_a, model_completion=True)
        tb = m.eval(ttl_b, model_completion=True)
        el = m.eval(elapsed, model_completion=True)
        return {
            "id": "R1",
            "title": "reconciler_lease_exclusivity",
            "tool": "z3",
            "target": "storyboard/review_checkpoint.py:acquire_pilot_reconciler_lease:920-929",
            "harm": "A second run calling acquire_pilot_reconciler_lease with a shorter ttl_seconds steals an active reconciler lease from its owner, breaking mutual exclusion across central coordinators.",
            "scope": "Symbolic elapsed seconds in [0, ttl_a) with stored ttl_a=1800 and caller ttl_b in [1, 3600] (single-lock step; excludes Windows _pilot_lock no-op)",
            "passed": False,
            "finding": True,
            "counterexample": {
                **_extract_model_dict(m, [ttl_a, ttl_b, elapsed, same_owner, run_a_still_valid, caller_active_check, run_b_acquired]),
                "plain_steps": (
                    f"Run A calls acquire_pilot_reconciler_lease(run_id='run_a', ttl_seconds={ta}) at t=0 -> "
                    f"lease stored with ttl_seconds={ta} (valid until t={ta}). "
                    f"At t={el}s (still active under Run A's TTL), Run B calls acquire_pilot_reconciler_lease(run_id='run_b', ttl_seconds={tb}) -> "
                    f"review_checkpoint.py:920-924 computes active = (0 >= {el} - {tb}) = False using caller's ttl_seconds={tb} instead of stored lease['ttl_seconds']={ta} -> "
                    "Run B overwrites reconciler_lease.json and returns {'acquired': True}."
                ),
            },
        }
    return {
        "id": "R1",
        "title": "reconciler_lease_exclusivity",
        "tool": "z3",
        "target": "storyboard/review_checkpoint.py:acquire_pilot_reconciler_lease:920-929",
        "harm": "A second run could steal an active reconciler lease from its owner.",
        "scope": "Symbolic elapsed seconds in [0, ttl_a) with stored ttl_a=1800 and caller ttl_b in [1, 3600]",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_r2_generation_permit_reap_ttl_isolation(*, regress: bool = False) -> dict[str, Any]:
    """Each generation holder retains its own expiry."""
    s = Solver()
    pool_cap = Int("pool_cap")
    ttl_a = Int("ttl_a")
    ttl_b = Int("ttl_b")
    elapsed = Int("elapsed")

    s.add(pool_cap >= 1, pool_cap <= MAX_GENERATION_PERMITS)
    s.add(ttl_a == GENERATION_PERMIT_TTL_SECONDS)
    s.add(ttl_b >= 1, ttl_b <= 3600)
    s.add(elapsed >= 0, elapsed < ttl_a)

    # Start with pool full at pool_cap == 1 (1 active holder A acquired at t=0)
    s.add(pool_cap == 1)
    holder_a_still_valid = elapsed < ttl_a

    holder_a_survives_reap = 0 >= elapsed - (ttl_b if regress else ttl_a)
    holders_after_reap = If(holder_a_survives_reap, 1, 0)
    holder_b_acquired = holders_after_reap < pool_cap
    # Actual live (unexpired under their own TTL) permits concurrently issued
    true_live_holders_after = If(holder_a_still_valid, 1, 0) + If(holder_b_acquired, 1, 0)

    s.add(And(holder_a_still_valid, true_live_holders_after > pool_cap))
    res = s.check()
    if res == sat:
        m = s.model()
        ta = m.eval(ttl_a, model_completion=True)
        tb = m.eval(ttl_b, model_completion=True)
        el = m.eval(elapsed, model_completion=True)
        cap_v = m.eval(pool_cap, model_completion=True)
        return {
            "id": "R2",
            "title": "generation_permit_reap_ttl_isolation",
            "tool": "z3",
            "target": "storyboard/review_checkpoint.py:_reap_generation_permits:791-799, acquire_pilot_generation_permit:828-847, release_pilot_generation_permit:869",
            "harm": "A caller supplying a shorter positive ttl_seconds (or ttl_seconds <= 0 to release_pilot_generation_permit) prematurely reaps another worker's active permit, allowing more live ImageGen permits than the configured cap.",
            "scope": "pool_cap=1, stored holder acquired under ttl_a=1200s (holders omit ttl_seconds), caller ttl_b in [1, 3600], elapsed in [0, 1200); release_pilot_generation_permit also omits ttl_seconds > 0 validation",
            "passed": False,
            "finding": True,
            "counterexample": {
                **_extract_model_dict(m, [pool_cap, ttl_a, ttl_b, elapsed, holder_a_still_valid, holder_a_survives_reap, holder_b_acquired, true_live_holders_after]),
                "plain_steps": (
                    f"With cap={cap_v}, Worker A acquires a generation permit with ttl_seconds={ta} at t=0 (holders list omits ttl_seconds). "
                    f"At t={el}s (Worker A still active), Worker B calls acquire_pilot_generation_permit(..., ttl_seconds={tb}) -> "
                    f"_reap_generation_permits:794-798 sets cutoff = {el} - {tb} and drops Worker A because 0 < {el} - {tb} -> "
                    f"Worker B acquires a second live permit, giving 2 concurrent active workers under cap={cap_v}."
                ),
            },
        }
    return {
        "id": "R2",
        "title": "generation_permit_reap_ttl_isolation",
        "tool": "z3",
        "target": "storyboard/review_checkpoint.py:_reap_generation_permits:791-799, acquire_pilot_generation_permit:828-847, release_pilot_generation_permit:869",
        "harm": "A caller could prematurely reap another worker's active permit and exceed cap.",
        "scope": "pool_cap=1, stored holder ttl_a=1200s, caller ttl_b in [1, 3600]",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_r3_permit_pool_cap_and_adaptive_bounds(
    *, mutate_drop_max_cap: bool = False, mutate_drop_backoff: bool = False
) -> dict[str, Any]:
    """R3: Under uniform TTL (no premature reap), acquire_pilot_generation_permit clamps/rejects
    cap to 1..12 and never exceeds cap when starting active <= cap; record_pilot_generation_observation
    and record_pilot_generation_outcome keep cap in [1, 12], promote by +1 only when
    certain_completion_streak >= PERMIT_PROMOTION_STREAK (24), and reset to
    DEFAULT_GENERATION_PERMIT_CAP (3) and streak=0 on failed/uncertain/provenance_conflict."""
    s = Solver()

    # Part A: acquire_pilot_generation_permit cap gating (review_checkpoint.py:825-847)
    req_cap = Int("req_cap")
    active_before = Int("active_before")
    cap_valid = And(req_cap >= 1, req_cap <= MAX_GENERATION_PERMITS)
    s.add(active_before >= 0)
    already_holder = Bool("already_holder")
    # Assume valid starting state (active_before <= req_cap when cap_valid)
    grants = And(cap_valid, Or(already_holder, active_before < req_cap))
    active_after = If(And(grants, Not(already_holder)), active_before + 1, active_before)
    viol_acquire = And(cap_valid, active_before <= req_cap, Or(active_after > req_cap, active_after > MAX_GENERATION_PERMITS))

    # Part B: adaptive promotion/backoff FSM over ADAPT_STEPS steps (lines 992-1005, 1026-1037)
    cap = Int("cap_0")
    streak = Int("streak_0")
    s.add(cap == DEFAULT_GENERATION_PERMIT_CAP)
    s.add(streak == 0)

    # Also prove inductive step from any reachable cap in [1, 12], streak >= 0
    ind_cap = Int("ind_cap")
    ind_streak = Int("ind_streak")
    ind_act = Int("ind_act")
    s.add(ind_cap >= 1, ind_cap <= MAX_GENERATION_PERMITS, ind_streak >= 0)
    s.add(ind_act >= ACT_COMPLETED, ind_act <= ACT_IDEMPOTENT_REPLAY)

    def step_transition(c: Any, st: Any, a: Any) -> tuple[Any, Any]:
        is_completed = a == ACT_COMPLETED
        is_backoff = Or(a == ACT_FAILED, a == ACT_UNCERTAIN, a == ACT_PROVENANCE_CONFLICT)
        new_streak_c = st + 1
        can_promote = And(new_streak_c >= PERMIT_PROMOTION_STREAK, c < MAX_GENERATION_PERMITS)
        if mutate_drop_max_cap:
            can_promote = new_streak_c >= PERMIT_PROMOTION_STREAK
        next_c_completed = If(can_promote, c + 1, c)
        next_st_completed = If(can_promote, 0, new_streak_c)
        if mutate_drop_backoff:
            next_c_backoff = c
            next_st_backoff = st
        else:
            next_c_backoff = DEFAULT_GENERATION_PERMIT_CAP
            next_st_backoff = 0
        next_c = If(is_completed, next_c_completed, If(is_backoff, next_c_backoff, c))
        next_st = If(is_completed, next_st_completed, If(is_backoff, next_st_backoff, st))
        return next_c, next_st

    ind_next_cap, ind_next_streak = step_transition(ind_cap, ind_streak, ind_act)
    viol_ind = Or(
        ind_next_cap < 1,
        ind_next_cap > MAX_GENERATION_PERMITS,
        And(
            ind_act == ACT_COMPLETED,
            ind_next_cap > ind_cap,
            Or(ind_streak + 1 < PERMIT_PROMOTION_STREAK, ind_next_cap != ind_cap + 1, ind_next_streak != 0),
        ),
        And(
            Or(ind_act == ACT_FAILED, ind_act == ACT_UNCERTAIN, ind_act == ACT_PROVENANCE_CONFLICT),
            Or(ind_next_cap != DEFAULT_GENERATION_PERMIT_CAP, ind_next_streak != 0),
        ),
    )

    witness_vars: list[Any] = [req_cap, active_before, active_after, ind_cap, ind_streak, ind_act, ind_next_cap, ind_next_streak, cap, streak]
    viols = [viol_acquire, viol_ind]

    for i in range(1, ADAPT_STEPS + 1):
        act = Int(f"act_{i}")
        s.add(act >= ACT_COMPLETED, act <= ACT_IDEMPOTENT_REPLAY)
        nc_expr, nst_expr = step_transition(cap, streak, act)
        nc = Int(f"cap_{i}")
        nst = Int(f"streak_{i}")
        s.add(nc == nc_expr, nst == nst_expr)
        viols.append(Or(nc < 1, nc > MAX_GENERATION_PERMITS))
        viols.append(And(act == ACT_COMPLETED, nc > cap, Or(streak + 1 < PERMIT_PROMOTION_STREAK, nc != cap + 1, nst != 0)))
        viols.append(And(Or(act == ACT_FAILED, act == ACT_UNCERTAIN, act == ACT_PROVENANCE_CONFLICT), Or(nc != DEFAULT_GENERATION_PERMIT_CAP, nst != 0)))
        witness_vars.extend([act, nc, nst])
        cap, streak = nc, nst

    s.add(Or(*viols))
    res = s.check()
    if res == sat:
        return {
            "id": "R3",
            "title": "permit_pool_cap_and_adaptive_bounds",
            "tool": "z3",
            "target": "storyboard/review_checkpoint.py:acquire_pilot_generation_permit:825-847, record_pilot_generation_observation:992-1005, record_pilot_generation_outcome:1026-1037",
            "harm": "Adaptive permit scaling could exceed MAX_GENERATION_PERMITS (12), promote before 24 certain completions, or fail to back off to DEFAULT_GENERATION_PERMIT_CAP (3) on errors/uncertainty.",
            "scope": f"Inductive single-step check over cap in [1, 12], streak >= 0 plus {ADAPT_STEPS}-step unrolling from cap=3, streak=0 (assumes uniform TTL; see R2 for cross-caller reap bug)",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(s.model(), witness_vars),
        }
    return {
        "id": "R3",
        "title": "permit_pool_cap_and_adaptive_bounds",
        "tool": "z3",
        "target": "storyboard/review_checkpoint.py:acquire_pilot_generation_permit:825-847, record_pilot_generation_observation:992-1005, record_pilot_generation_outcome:1026-1037",
        "harm": "Adaptive permit scaling could exceed MAX_GENERATION_PERMITS (12), promote before 24 certain completions, or fail to back off to DEFAULT_GENERATION_PERMIT_CAP (3) on errors/uncertainty.",
        "scope": f"Inductive single-step check over cap in [1, 12], streak >= 0 plus {ADAPT_STEPS}-step unrolling from cap=3, streak=0 (assumes uniform TTL; see R2 for cross-caller reap bug)",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_r4_pilot_init_non_resettable_and_owner_release(
    *, mutate_allow_reset: bool = False, mutate_allow_non_owner_release: bool = False
) -> dict[str, Any]:
    """R4: initialize_pilot_review never overwrites an existing manifest.json, and
    release_pilot_reconciler_lease never unlinks a lease owned by another run."""
    s = Solver()

    # Part A: initialize_pilot_review (review_checkpoint.py:1061-1133)
    manifest_exists = Bool("manifest_exists")
    valid_beats = Bool("valid_beats")
    valid_pilot_subset = Bool("valid_pilot_subset")
    valid_gates = Bool("valid_gates")

    if mutate_allow_reset:
        init_writes = And(valid_beats, valid_pilot_subset, valid_gates)
        init_raises = Not(init_writes)
    else:
        init_raises = Or(manifest_exists, Not(valid_beats), Not(valid_pilot_subset), Not(valid_gates))
        init_writes = Not(init_raises)

    viol_reset = And(manifest_exists, Or(init_writes, Not(init_raises)))

    # Part B: release_pilot_reconciler_lease (review_checkpoint.py:932-944)
    lease_exists = Bool("lease_exists")
    owner_id = Int("owner_id")
    caller_id = Int("caller_id")
    s.add(owner_id >= 0, owner_id <= 10, caller_id >= 0, caller_id <= 10)

    if mutate_allow_non_owner_release:
        unlinks = lease_exists
        rel_raises = Bool("rel_raises_disabled")
        s.add(rel_raises == False)  # noqa: E712
    else:
        rel_raises = And(lease_exists, owner_id != caller_id)
        unlinks = And(lease_exists, owner_id == caller_id)

    viol_release = Or(
        And(lease_exists, owner_id != caller_id, Or(unlinks, Not(rel_raises))),
        And(Not(lease_exists), unlinks),
    )

    s.add(Or(viol_reset, viol_release))
    res = s.check()
    if res == sat:
        return {
            "id": "R4",
            "title": "pilot_init_non_resettable_and_owner_release",
            "tool": "z3",
            "target": "storyboard/review_checkpoint.py:initialize_pilot_review:1061-1133, release_pilot_reconciler_lease:932-944",
            "harm": "Re-initializing an existing pilot review would wipe audit history, or a non-owner could release another run's reconciler lease.",
            "scope": "Exhaustive over manifest/lease existence and validation booleans; owner/caller Int IDs in [0, 10]",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(),
                [manifest_exists, init_writes, init_raises, lease_exists, owner_id, caller_id, unlinks, rel_raises],
            ),
        }
    return {
        "id": "R4",
        "title": "pilot_init_non_resettable_and_owner_release",
        "tool": "z3",
        "target": "storyboard/review_checkpoint.py:initialize_pilot_review:1061-1133, release_pilot_reconciler_lease:932-944",
        "harm": "Re-initializing an existing pilot review would wipe audit history, or a non-owner could release another run's reconciler lease.",
        "scope": "Exhaustive over manifest/lease existence and validation booleans; owner/caller Int IDs in [0, 10]",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_r5_reopen_review_and_policy_reconcile_archive(
    *, mutate_skip_archive_verify: bool = False
) -> dict[str, Any]:
    """R5: reopen_review and reconcile_review_requirements never transition a complete beat
    back to pending without verifying a matching rejected-version archive on disk, and
    reconcile_review_requirements leaves completed beats with unchanged policy_id intact."""
    s = Solver()

    init_complete = Bool("init_complete")
    image_valid = Bool("image_valid")
    archive_exists = Bool("archive_exists")
    archive_hash_matches = Bool("archive_hash_matches")
    policy_changed = Bool("policy_changed")
    mode_changed = Bool("mode_changed")

    # reopen_review (review_checkpoint.py:656-685)
    can_attempt_archive = And(init_complete, image_valid)
    archive_written = And(can_attempt_archive, Not(archive_exists))
    archive_verified = And(
        can_attempt_archive,
        Or(archive_written, And(archive_exists, archive_hash_matches)),
    )
    if mutate_skip_archive_verify:
        reopen_sets_pending = can_attempt_archive
    else:
        reopen_sets_pending = archive_verified

    final_status_reopen = If(reopen_sets_pending, Int("STATUS_PENDING"), Int("STATUS_UNCHANGED"))
    # Avoid free vars: represent pending as boolean
    reopen_viol = Or(
        And(Not(init_complete), reopen_sets_pending),
        And(reopen_sets_pending, Not(archive_verified)),
        And(can_attempt_archive, archive_exists, Not(archive_hash_matches), reopen_sets_pending),
    )

    # reconcile_review_requirements (review_checkpoint.py:723-751)
    reconcile_calls_reopen = And(init_complete, policy_changed)
    reconcile_sets_pending = And(reconcile_calls_reopen, reopen_sets_pending)
    reconcile_resets_failures = And(Not(init_complete), Or(policy_changed, mode_changed))
    reconcile_viol = Or(
        And(init_complete, Not(policy_changed), reconcile_calls_reopen),
        And(reconcile_sets_pending, Not(archive_verified)),
        And(init_complete, reconcile_resets_failures),
    )
    del final_status_reopen

    s.add(Or(reopen_viol, reconcile_viol))
    res = s.check()
    if res == sat:
        return {
            "id": "R5",
            "title": "reopen_review_and_policy_reconcile_archive",
            "tool": "z3",
            "target": "storyboard/review_checkpoint.py:reopen_review:656-685, reconcile_review_requirements:723-751",
            "harm": "Reopening a completed beat without a hash-verified rejected archive would silently lose prior approved imagery or disturb unchanged policy beats.",
            "scope": "Exhaustive over completion, image validity, archive existence/hash match, and policy/mode change booleans (assumes policy_id versions the standard)",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(),
                [
                    init_complete,
                    image_valid,
                    archive_exists,
                    archive_hash_matches,
                    policy_changed,
                    mode_changed,
                    archive_verified,
                    reopen_sets_pending,
                    reconcile_calls_reopen,
                ],
            ),
        }
    return {
        "id": "R5",
        "title": "reopen_review_and_policy_reconcile_archive",
        "tool": "z3",
        "target": "storyboard/review_checkpoint.py:reopen_review:656-685, reconcile_review_requirements:723-751",
        "harm": "Reopening a completed beat without a hash-verified rejected archive would silently lose prior approved imagery or disturb unchanged policy beats.",
        "scope": "Exhaustive over completion, image validity, archive existence/hash match, and policy/mode change booleans (assumes policy_id versions the standard)",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_r6_best_available_and_campaign_isolation(
    *, mutate_drop_symlink_guard: bool = False, mutate_weak_lease_expiry: bool = False
) -> dict[str, Any]:
    """R6: BestAvailableCollection._assert_lease uses stored ttl_seconds with strict expiry
    (now < acquired + ttl); _copy and FrozenReplacementCampaign._check_storage reject symlinks
    and non-canonical paths; BestAvailableCollection.__init__ rejects export == pilot_root or
    export inside pilot_root; FrozenReplacementCampaign.initialize never overwrites an existing
    frozen cohort/authorization with mismatched scope or authority."""
    s = Solver()

    # Path separation (best_available.py:66-67)
    export_eq_pilot = Bool("export_eq_pilot")
    export_inside_pilot = Bool("export_inside_pilot")
    init_path_ok = And(Not(export_eq_pilot), Not(export_inside_pilot))

    # _assert_lease (best_available.py:69-81) — uses STORED ttl
    run_id_nonempty = Bool("run_id_nonempty")
    lease_exists = Bool("lease_exists")
    owner_matches = Bool("owner_matches")
    stored_ttl = Int("stored_ttl")
    elapsed = Int("elapsed")
    s.add(stored_ttl >= -10, stored_ttl <= 3600)
    s.add(elapsed >= -10, elapsed <= 3700)

    if mutate_weak_lease_expiry:
        not_expired = elapsed <= stored_ttl
    else:
        not_expired = elapsed < stored_ttl

    lease_ok = And(run_id_nonempty, lease_exists, owner_matches, stored_ttl > 0, not_expired)

    # _copy symlink/hash guards (best_available.py:90-126)
    src_is_symlink = Bool("src_is_symlink")
    src_is_file = Bool("src_is_file")
    src_hash_ok = Bool("src_hash_ok")
    dst_is_symlink = Bool("dst_is_symlink")
    dst_exists = Bool("dst_exists")
    dst_hash_matches = Bool("dst_hash_matches")
    replace = Bool("replace")
    copied_hash_ok = Bool("copied_hash_ok")
    copied_dims_ok = Bool("copied_dims_ok")

    if mutate_drop_symlink_guard:
        copy_writes = And(
            src_is_file,
            src_hash_ok,
            Or(Not(dst_exists), And(Not(dst_hash_matches), replace)),
            copied_hash_ok,
            copied_dims_ok,
        )
    else:
        copy_writes = And(
            Not(src_is_symlink),
            src_is_file,
            src_hash_ok,
            Not(dst_is_symlink),
            Or(Not(dst_exists), And(Not(dst_hash_matches), replace)),
            copied_hash_ok,
            copied_dims_ok,
        )

    # FrozenReplacementCampaign._check_storage + initialize (replacement_campaign.py:45-52, 78-165)
    any_storage_symlink = Bool("any_storage_symlink")
    any_storage_noncanonical = Bool("any_storage_noncanonical")
    auth_exists = Bool("auth_exists")
    cohort_exists = Bool("cohort_exists")
    scope_and_auth_match = Bool("scope_and_auth_match")
    pending_tx = Bool("pending_tx")

    if mutate_drop_symlink_guard:
        storage_ok = Bool("storage_ok_mut")
        s.add(storage_ok == True)  # noqa: E712
    else:
        storage_ok = And(Not(any_storage_symlink), Not(any_storage_noncanonical))

    campaign_init_writes = And(
        lease_ok,
        storage_ok,
        Not(auth_exists),
        Not(cohort_exists),
        Not(pending_tx),
    )
    campaign_init_accepts_existing = And(
        lease_ok,
        storage_ok,
        Or(auth_exists, cohort_exists),
        scope_and_auth_match,
    )

    viol_path = And(Or(export_eq_pilot, export_inside_pilot), init_path_ok)
    viol_lease = And(
        lease_ok,
        Or(Not(run_id_nonempty), Not(lease_exists), Not(owner_matches), stored_ttl <= 0, elapsed >= stored_ttl),
    )
    viol_copy = And(
        copy_writes,
        Or(src_is_symlink, dst_is_symlink, Not(src_hash_ok), Not(copied_hash_ok), Not(copied_dims_ok)),
    )
    viol_campaign = Or(
        And(Or(campaign_init_writes, campaign_init_accepts_existing), Or(Not(lease_ok), any_storage_symlink, any_storage_noncanonical)),
        And(Or(auth_exists, cohort_exists), campaign_init_writes),
        And(Or(auth_exists, cohort_exists), Not(scope_and_auth_match), campaign_init_accepts_existing),
        And(pending_tx, campaign_init_writes),
    )

    s.add(Or(viol_path, viol_lease, viol_copy, viol_campaign))
    res = s.check()
    if res == sat:
        return {
            "id": "R6",
            "title": "best_available_and_campaign_isolation",
            "tool": "z3",
            "target": "storyboard/best_available.py:BestAvailableCollection.{__init__,_assert_lease,_copy,initialize}; storyboard/replacement_campaign.py:FrozenReplacementCampaign.{_check_storage,initialize}",
            "harm": "An expired/foreign lease or symlinked export/campaign storage path could corrupt strict review evidence, overwrite a frozen cohort, or redirect writes outside the campaign root.",
            "scope": "Symbolic stored_ttl in [-10, 3600], elapsed in [-10, 3700], exhaustive over path/symlink/hash/scope booleans (note: BestAvailableCollection.__init__ checks export inside pilot_root, not export as parent of pilot_root)",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(),
                [
                    export_eq_pilot,
                    export_inside_pilot,
                    run_id_nonempty,
                    lease_exists,
                    owner_matches,
                    stored_ttl,
                    elapsed,
                    lease_ok,
                    src_is_symlink,
                    dst_is_symlink,
                    copy_writes,
                    any_storage_symlink,
                    any_storage_noncanonical,
                    auth_exists,
                    cohort_exists,
                    scope_and_auth_match,
                    campaign_init_writes,
                ],
            ),
        }
    return {
        "id": "R6",
        "title": "best_available_and_campaign_isolation",
        "tool": "z3",
        "target": "storyboard/best_available.py:BestAvailableCollection.{__init__,_assert_lease,_copy,initialize}; storyboard/replacement_campaign.py:FrozenReplacementCampaign.{_check_storage,initialize}",
        "harm": "An expired/foreign lease or symlinked export/campaign storage path could corrupt strict review evidence, overwrite a frozen cohort, or redirect writes outside the campaign root.",
        "scope": "Symbolic stored_ttl in [-10, 3600], elapsed in [-10, 3700], exhaustive over path/symlink/hash/scope booleans (note: BestAvailableCollection.__init__ checks export inside pilot_root, not export as parent of pilot_root)",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def run_all() -> list[dict[str, Any]]:
    return [
        _check_r1_reconciler_lease_exclusivity(),
        _check_r2_generation_permit_reap_ttl_isolation(),
        _check_r3_permit_pool_cap_and_adaptive_bounds(),
        _check_r4_pilot_init_non_resettable_and_owner_release(),
        _check_r5_reopen_review_and_policy_reconcile_archive(),
        _check_r6_best_available_and_campaign_isolation(),
    ]


def run_mutation_self_checks() -> list[dict[str, Any]]:
    """Prove every passing Z3 check fails when its guarded invariant is broken."""
    cases = [
        ("R1_regression", "caller_lease_ttl", _check_r1_reconciler_lease_exclusivity(regress=True)),
        ("R2_regression", "caller_permit_ttl", _check_r2_generation_permit_reap_ttl_isolation(regress=True)),
        ("R3_mut", "drop_max_permits_cap", _check_r3_permit_pool_cap_and_adaptive_bounds(mutate_drop_max_cap=True)),
        ("R3b_mut", "drop_permit_backoff", _check_r3_permit_pool_cap_and_adaptive_bounds(mutate_drop_backoff=True)),
        ("R4_mut", "allow_non_owner_lease_release", _check_r4_pilot_init_non_resettable_and_owner_release(mutate_allow_non_owner_release=True)),
        ("R4b_mut", "allow_pilot_manifest_reset", _check_r4_pilot_init_non_resettable_and_owner_release(mutate_allow_reset=True)),
        ("R5_mut", "reopen_without_archive_verify", _check_r5_reopen_review_and_policy_reconcile_archive(mutate_skip_archive_verify=True)),
        ("R6_mut", "drop_symlink_guard", _check_r6_best_available_and_campaign_isolation(mutate_drop_symlink_guard=True)),
        ("R6b_mut", "weaken_lease_expiry_to_lte", _check_r6_best_available_and_campaign_isolation(mutate_weak_lease_expiry=True)),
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
        status = "PASS" if row["passed"] else "FAIL"
        print(f"[{status}] {row['id']} {row['title']}: {row['counterexample'] or 'unsat (holds)'}")
    print("\n--- Mutation Self-Checks ---")
    for m in run_mutation_self_checks():
        tag = "CAUGHT" if m["caught"] else "MISSED"
        print(f"[{tag}] {m['id']} {m['mutation']}")
