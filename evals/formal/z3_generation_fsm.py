"""Z3 symbolic model checks for the storyboard generation, verification, repair & recovery FSM.

Covers:
  - storyboard/generation_pipeline.py:
      _automatic_attempt_limit, _verification_non_retry_reason,
      _retryable_required_failures, _concurrent_acceptance,
      _bounded_reference_records, generate_one_shot
  - storyboard/generation_repair.py:
      reconcile_generation_assets
  - storyboard/image_providers.py:
      generate_with_fallback (moderation short-circuit)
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
    unsat,
)

# Symbolic reference kinds for P6 (_bounded_reference_records)
REF_NONE = 0
REF_PRIMARY = 1
REF_CONTINUITY_ANCHOR = 2
REF_IDENTITY = 3
REF_WARDROBE = 4
REF_GROOMING = 5
REF_OTHER = 6

# Symbolic beat statuses for P5 (reconcile_generation_assets)
STATUS_MISSING = 0
STATUS_VERIFYING = 1
STATUS_PENDING_REVIEW = 2
STATUS_PENDING_RECOVERED = 3
STATUS_ACCEPTED = 4

# Symbolic verification decisions for P3
DEC_ACCEPTED = 0
DEC_RETRY_ONCE = 1
DEC_STOP_FOR_REVIEW = 2

MAX_STEPS = 6


def _extract_model_dict(model: Any, variables: list[Any]) -> dict[str, str]:
    return {str(v): str(model.eval(v, model_completion=True)) for v in variables}


def _check_p1_no_unverified_auto_accept(*, mutate_drop_gate: bool = False) -> dict[str, Any]:
    """P1: Across a bounded generate_one_shot loop (<= MAX_STEPS), selected.png is never written
    unless required_ok, auto_approve, non-stub, dimensions ok, non-duplicate, and not superseded."""
    s = Solver()
    auto_approve = Bool("auto_approve")
    cap_in = Int("cap_in")
    env_cap = Int("env_cap")

    # _automatic_attempt_limit(requested)
    eff_env = If(env_cap < 1, 1, If(env_cap > 5, 5, env_cap))
    cap = If(cap_in < 1, 1, If(cap_in > eff_env, eff_env, If(cap_in > 5, 5, cap_in)))

    loop_active = Bool("loop_active_0")
    s.add(loop_active == True)  # noqa: E712

    selected_written_any = []
    violation_terms = []
    witness_vars: list[Any] = [auto_approve, cap_in, env_cap, cap]

    for step in range(1, MAX_STEPS + 1):
        in_range = step <= cap
        is_stub = Bool(f"is_stub_{step}")
        provider_err = Bool(f"provider_err_{step}")
        verifier_ok = Bool(f"verifier_ok_{step}")
        dims_ok = Bool(f"dims_ok_{step}")
        not_dup = Bool(f"not_dup_{step}")
        non_retry = Bool(f"non_retry_{step}")
        superseded = Bool(f"superseded_{step}")

        ran = And(loop_active, in_range)
        produced = And(ran, Not(provider_err), Not(is_stub))
        # generation_pipeline.py:1326-1328
        required_ok = And(produced, verifier_ok, dims_ok, not_dup)

        if mutate_drop_gate:
            # Broken variant: promote any produced candidate without checking required_ok
            writes_selected = And(produced, auto_approve, Not(superseded))
        else:
            writes_selected = And(required_ok, auto_approve, Not(superseded))

        selected_written_any.append(writes_selected)
        bad_write = And(
            writes_selected,
            Not(And(required_ok, auto_approve, Not(is_stub), dims_ok, not_dup, Not(superseded))),
        )
        violation_terms.append(bad_write)
        witness_vars.extend([is_stub, provider_err, verifier_ok, dims_ok, not_dup, superseded, writes_selected])

        # Stop loop on error, required_ok, or non_retry (generation_pipeline.py:1174-1460)
        next_active = And(ran, Not(provider_err), Not(is_stub), Not(required_ok), Not(non_retry))
        loop_active = Bool(f"loop_active_{step}")
        s.add(loop_active == next_active)

    s.add(Or(*violation_terms))
    res = s.check()
    if res == sat:
        return {
            "id": "P1",
            "title": "no_unverified_or_stub_auto_accept",
            "tool": "z3",
            "target": "storyboard/generation_pipeline.py:generate_one_shot",
            "harm": "An unverified, stub, wrong-dimension, duplicate, or superseded image could overwrite selected.png.",
            "scope": f"Bounded unrolling up to {MAX_STEPS} loop iterations",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(s.model(), witness_vars),
        }
    return {
        "id": "P1",
        "title": "no_unverified_or_stub_auto_accept",
        "tool": "z3",
        "target": "storyboard/generation_pipeline.py:generate_one_shot",
        "harm": "An unverified, stub, wrong-dimension, duplicate, or superseded image could overwrite selected.png.",
        "scope": f"Bounded unrolling up to {MAX_STEPS} loop iterations",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_p2_moderation_is_terminal(*, mutate_continue_on_moderation: bool = False) -> dict[str, Any]:
    """P2: In generate_with_fallback (4 providers: openai, grok, pollinations, cursor),
    when any HTTP provider raises moderation=True, zero downstream providers are invoked
    and selected.png is never modified."""
    s = Solver()
    providers = ["openai", "grok", "pollinations", "cursor"]
    # Outcome per HTTP provider (0=ok, 1=transient_error, 2=moderation_block, 3=stub)
    outcomes = [Int(f"outcome_{p}") for p in providers[:3]]
    for o in outcomes:
        s.add(o >= 0, o <= 3)

    called = [Bool(f"called_{p}") for p in providers]
    terminated_by_mod = [Bool(f"mod_stop_{p}") for p in providers[:3]]
    selected_modified = Bool("selected_modified")

    # Provider 0 (openai) is always attempted first
    s.add(called[0] == True)  # noqa: E712
    for i in range(3):
        is_mod = outcomes[i] == 2
        is_retryable_err = Or(outcomes[i] == 1, outcomes[i] == 3)
        if mutate_continue_on_moderation:
            # Broken variant: treat moderation like a transient error and fall back
            s.add(terminated_by_mod[i] == False)  # noqa: E712
            s.add(called[i + 1] == And(called[i], Or(is_retryable_err, is_mod)))
        else:
            s.add(terminated_by_mod[i] == And(called[i], is_mod))
            s.add(called[i + 1] == And(called[i], is_retryable_err))

    # generation_pipeline.py:1224-1260: ImageProviderError(moderation=True) preserves selected.png
    any_mod_hit = Or(*[And(called[i], outcomes[i] == 2) for i in range(3)])
    s.add(selected_modified == And(Not(any_mod_hit), Bool("accepted_on_ok")))

    downstream_after_mod = []
    for i in range(3):
        for j in range(i + 1, 4):
            downstream_after_mod.append(And(called[i], outcomes[i] == 2, called[j]))

    s.add(Or(*downstream_after_mod, And(any_mod_hit, selected_modified)))
    res = s.check()
    if res == sat:
        return {
            "id": "P2",
            "title": "moderation_is_terminal",
            "tool": "z3",
            "target": "storyboard/image_providers.py:generate_with_fallback + generation_pipeline.py",
            "harm": "A safety-moderated request could be routed around to another provider or alter selected.png.",
            "scope": "4-provider chain (openai -> grok -> pollinations -> cursor)",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(s.model(), outcomes + called + [selected_modified]),
        }
    return {
        "id": "P2",
        "title": "moderation_is_terminal",
        "tool": "z3",
        "target": "storyboard/image_providers.py:generate_with_fallback + generation_pipeline.py",
        "harm": "A safety-moderated request could be routed around to another provider or alter selected.png.",
        "scope": "4-provider chain (openai -> grok -> pollinations -> cursor)",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_p3_bounded_attempts_and_non_retry_stop(*, mutate_drop_cap: bool = False) -> dict[str, Any]:
    """P3: _automatic_attempt_limit always yields 1 <= cap <= 5, and non-retryable failures
    (verifier not completed, likeness failure without identity ref, or no critical retryable
    failure) always yield decision == stop_for_review."""
    s = Solver()
    requested = Int("requested")
    env_cap = Int("env_cap")
    attempt = Int("attempt")
    verifier_completed = Bool("verifier_completed")
    likeness_failed = Bool("likeness_failed")
    has_identity_ref = Bool("has_identity_ref")
    has_retryable_failure = Bool("has_retryable_failure")
    required_ok = Bool("required_ok")

    # storyboard/generation_pipeline.py:563-565
    eff_env = If(env_cap < 1, 1, If(env_cap > 5, 5, env_cap))
    if mutate_drop_cap:
        max_attempts = If(requested < 1, 1, requested)
    else:
        max_attempts = If(requested < 1, 1, If(requested > eff_env, eff_env, If(requested > 5, 5, requested)))

    s.add(attempt >= 1, attempt <= max_attempts)

    # storyboard/generation_pipeline.py:840-858 & 1329-1334
    non_retry_reason_present = And(
        Not(required_ok),
        Or(
            Not(verifier_completed),
            And(likeness_failed, Not(has_identity_ref)),
            Not(has_retryable_failure),
        ),
    )
    decision = If(
        required_ok,
        DEC_ACCEPTED,
        If(Or(non_retry_reason_present, attempt >= max_attempts), DEC_STOP_FOR_REVIEW, DEC_RETRY_ONCE),
    )

    bad = Or(
        max_attempts < 1,
        max_attempts > 5,
        And(non_retry_reason_present, decision != DEC_STOP_FOR_REVIEW),
        And(attempt >= max_attempts, Not(required_ok), decision != DEC_STOP_FOR_REVIEW),
    )
    s.add(bad)
    res = s.check()
    if res == sat:
        return {
            "id": "P3",
            "title": "bounded_attempts_and_non_retry_stop",
            "tool": "z3",
            "target": "storyboard/generation_pipeline.py:_automatic_attempt_limit, _verification_non_retry_reason",
            "harm": "Generation could burn unbounded paid retries or retry unfixable verification states.",
            "scope": "All integer requested/env_cap values and all boolean verifier outcomes",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(),
                [requested, env_cap, max_attempts, attempt, verifier_completed, likeness_failed, has_identity_ref, has_retryable_failure, required_ok, decision],
            ),
        }
    return {
        "id": "P3",
        "title": "bounded_attempts_and_non_retry_stop",
        "tool": "z3",
        "target": "storyboard/generation_pipeline.py:_automatic_attempt_limit, _verification_non_retry_reason",
        "harm": "Generation could burn unbounded paid retries or retry unfixable verification states.",
        "scope": "All integer requested/env_cap values and all boolean verifier outcomes",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_p4_concurrent_acceptance_guard(*, mutate_drop_guard: bool = False) -> dict[str, Any]:
    """P4: Under _acceptance_lock + _concurrent_acceptance, if selected.png's fingerprint
    changed since the run started, the late run writes neither selected.png nor pending.png."""
    s = Solver()
    starting_fp = Int("starting_fp")  # 0 means absent
    current_fp = Int("current_fp")
    s.add(starting_fp >= 0, current_fp >= 0)

    required_ok = Bool("required_ok")
    auto_approve = Bool("auto_approve")
    has_last_bytes = Bool("has_last_bytes")

    # storyboard/generation_pipeline.py:253-264
    if mutate_drop_guard:
        superseded = Bool("superseded")
        s.add(superseded == False)  # noqa: E712
    else:
        superseded = current_fp != starting_fp

    # Lines 1411-1455 (required_ok branch)
    wrote_pending_pass = And(required_ok, Not(superseded))
    wrote_selected_pass = And(required_ok, Not(superseded), auto_approve)
    # Lines 1474-1491 (fallback pending branch)
    already_settled = Or(wrote_selected_pass, And(required_ok, Not(superseded), Not(auto_approve)))
    wrote_pending_fallback = And(Not(superseded), has_last_bytes, Not(already_settled))

    wrote_selected = wrote_selected_pass
    wrote_pending = Or(wrote_pending_pass, wrote_pending_fallback)

    # Property: stale fingerprint => neither selected nor pending is written
    s.add(And(current_fp != starting_fp, Or(wrote_selected, wrote_pending)))
    res = s.check()
    if res == sat:
        return {
            "id": "P4",
            "title": "concurrent_acceptance_guard",
            "tool": "z3",
            "target": "storyboard/generation_pipeline.py:_concurrent_acceptance, generate_one_shot:1411-1491",
            "harm": "A stale overlapping run could overwrite a newer accepted still or publish stale pending.png.",
            "scope": "Symbolic integer fingerprints (0 = absent) under serialized _acceptance_lock",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(), [starting_fp, current_fp, required_ok, auto_approve, has_last_bytes, wrote_selected, wrote_pending]
            ),
        }
    return {
        "id": "P4",
        "title": "concurrent_acceptance_guard",
        "tool": "z3",
        "target": "storyboard/generation_pipeline.py:_concurrent_acceptance, generate_one_shot:1411-1491",
        "harm": "A stale overlapping run could overwrite a newer accepted still or publish stale pending.png.",
        "scope": "Symbolic integer fingerprints (0 = absent) under serialized _acceptance_lock",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_p5_crash_recovery_never_auto_promotes(*, mutate_promote_candidate: bool = False) -> dict[str, Any]:
    """P5: reconcile_generation_assets never creates selected.png or marks status='accepted'
    when no usable selected.png exists on disk."""
    s = Solver()
    has_selected = Bool("has_selected")
    has_pending = Bool("has_pending")
    has_candidate = Bool("has_candidate")
    init_status = Int("init_status")
    s.add(init_status >= STATUS_MISSING, init_status <= STATUS_ACCEPTED)

    # storyboard/generation_repair.py:84-102
    final_has_selected = Bool("final_has_selected")
    final_status = Int("final_status")

    if mutate_promote_candidate:
        # Broken variant: promotes orphan candidate directly to accepted
        s.add(final_has_selected == Or(has_selected, And(Not(has_pending), has_candidate)))
        s.add(
            final_status
            == If(
                has_selected,
                STATUS_ACCEPTED,
                If(
                    has_pending,
                    STATUS_PENDING_REVIEW,
                    If(has_candidate, STATUS_ACCEPTED, STATUS_MISSING),
                ),
            )
        )
    else:
        s.add(final_has_selected == has_selected)
        s.add(
            final_status
            == If(
                has_selected,
                STATUS_ACCEPTED,
                If(
                    has_pending,
                    STATUS_PENDING_REVIEW,
                    If(
                        has_candidate,
                        STATUS_PENDING_RECOVERED,
                        If(
                            Or(
                                init_status == STATUS_ACCEPTED,
                                init_status == STATUS_PENDING_REVIEW,
                                init_status == STATUS_PENDING_RECOVERED,
                                init_status == STATUS_VERIFYING,
                            ),
                            STATUS_MISSING,
                            init_status,
                        ),
                    ),
                ),
            )
        )

    s.add(And(Not(has_selected), Or(final_has_selected, final_status == STATUS_ACCEPTED)))
    res = s.check()
    if res == sat:
        return {
            "id": "P5",
            "title": "crash_recovery_never_auto_promotes",
            "tool": "z3",
            "target": "storyboard/generation_repair.py:reconcile_generation_assets",
            "harm": "An unverified orphan candidate from a crashed run could silently become an accepted still.",
            "scope": "Exhaustive over all usable-file booleans and initial status states",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(), [has_selected, has_pending, has_candidate, init_status, final_has_selected, final_status]
            ),
        }
    return {
        "id": "P5",
        "title": "crash_recovery_never_auto_promotes",
        "tool": "z3",
        "target": "storyboard/generation_repair.py:reconcile_generation_assets",
        "harm": "An unverified orphan candidate from a crashed run could silently become an accepted still.",
        "scope": "Exhaustive over all usable-file booleans and initial status states",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_p6_reference_slot_budget_and_priority(*, mutate_drop_anchor: bool = False) -> dict[str, Any]:
    """P6: _bounded_reference_records respects 0 <= out_len <= clamp(max_refs, 1, 10),
    puts primary in slot 0, retains 1 continuity anchor in slot 1 for crowded repairs
    (n_id >= 4 and n_cont >= 1 and limit >= 2), and prioritizes identities over wardrobe/grooming."""
    s = Solver()
    max_refs = Int("max_refs")
    has_primary = Bool("has_primary")
    n_id = Int("n_id")
    n_ward = Int("n_ward")
    n_groom = Int("n_groom")
    n_cont = Int("n_cont")
    n_other = Int("n_other")

    s.add(max_refs >= -10, max_refs <= 25)
    s.add(n_id >= 0, n_id <= 12)
    s.add(n_ward >= 0, n_ward <= 12)
    s.add(n_groom >= 0, n_groom <= 12)
    s.add(n_cont >= 0, n_cont <= 12)
    s.add(n_other >= 0, n_other <= 12)

    # storyboard/generation_pipeline.py:747
    limit = If(max_refs < 1, 1, If(max_refs > 10, 10, max_refs))
    total_base = n_id + n_ward + n_groom + n_cont + n_other

    def zmin(a: Any, b: Any) -> Any:
        return If(a <= b, a, b)

    def zmax0(a: Any) -> Any:
        return If(a > 0, a, 0)

    # Exact slice accounting matching lines 748-786
    crowded = And(has_primary, n_id >= 4, n_cont >= 1)
    if mutate_drop_anchor:
        crowded = Bool("crowded_disabled")
        s.add(crowded == False)  # noqa: E712

    out_len = If(
        Not(has_primary),
        zmin(total_base, limit),
        zmin(1 + total_base, limit),
    )

    slot0 = If(has_primary, REF_PRIMARY, If(total_base > 0, REF_OTHER, REF_NONE))
    slot1 = If(
        limit < 2,
        REF_NONE,
        If(
            crowded,
            REF_CONTINUITY_ANCHOR,
            If(
                Not(has_primary),
                If(total_base >= 2, REF_OTHER, REF_NONE),
                If(
                    n_id >= 1,
                    REF_IDENTITY,
                    If(
                        n_ward >= 1,
                        REF_WARDROBE,
                        If(n_groom >= 1, REF_GROOMING, If(n_cont + n_other >= 1, REF_OTHER, REF_NONE)),
                    ),
                ),
            ),
        ),
    )

    # Count of slots used by identities vs wardrobes when has_primary and not crowded
    rem_after_primary = zmax0(limit - 1)
    id_used_uncrowded = zmin(n_id, rem_after_primary)
    ward_used_uncrowded = zmin(n_ward, zmax0(rem_after_primary - id_used_uncrowded))

    viol_bounds = Or(out_len < 0, out_len > limit)
    viol_slot0 = And(has_primary, slot0 != REF_PRIMARY)
    viol_anchor = And(has_primary, n_id >= 4, n_cont >= 1, limit >= 2, slot1 != REF_CONTINUITY_ANCHOR)
    viol_id_priority = And(
        has_primary,
        n_id < 4,
        n_id + n_ward + n_groom > rem_after_primary,
        ward_used_uncrowded > 0,
        id_used_uncrowded < n_id,
    )

    s.add(Or(viol_bounds, viol_slot0, viol_anchor, viol_id_priority))
    res = s.check()
    if res == sat:
        return {
            "id": "P6",
            "title": "reference_slot_budget_and_priority",
            "tool": "z3",
            "target": "storyboard/generation_pipeline.py:_bounded_reference_records",
            "harm": "Reference lists could exceed provider caps, drop the repair target, lose the crowded anchor, or starve face identities.",
            "scope": "max_refs in [-10, 25]; each reference category count in [0, 12]",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(), [max_refs, limit, has_primary, n_id, n_ward, n_groom, n_cont, n_other, out_len, slot0, slot1]
            ),
        }
    return {
        "id": "P6",
        "title": "reference_slot_budget_and_priority",
        "tool": "z3",
        "target": "storyboard/generation_pipeline.py:_bounded_reference_records",
        "harm": "Reference lists could exceed provider caps, drop the repair target, lose the crowded anchor, or starve face identities.",
        "scope": "max_refs in [-10, 25]; each reference category count in [0, 12]",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def run_all() -> list[dict[str, Any]]:
    return [
        _check_p1_no_unverified_auto_accept(),
        _check_p2_moderation_is_terminal(),
        _check_p3_bounded_attempts_and_non_retry_stop(),
        _check_p4_concurrent_acceptance_guard(),
        _check_p5_crash_recovery_never_auto_promotes(),
        _check_p6_reference_slot_budget_and_priority(),
    ]


def run_mutation_self_checks() -> list[dict[str, Any]]:
    """Prove every Z3 check fails when its guarded invariant is broken."""
    cases = [
        ("P1_mut", "drop_required_ok_gate", _check_p1_no_unverified_auto_accept(mutate_drop_gate=True)),
        ("P2_mut", "continue_on_moderation", _check_p2_moderation_is_terminal(mutate_continue_on_moderation=True)),
        ("P3_mut", "drop_attempt_cap", _check_p3_bounded_attempts_and_non_retry_stop(mutate_drop_cap=True)),
        ("P4_mut", "drop_concurrent_guard", _check_p4_concurrent_acceptance_guard(mutate_drop_guard=True)),
        ("P5_mut", "promote_orphan_candidate", _check_p5_crash_recovery_never_auto_promotes(mutate_promote_candidate=True)),
        ("P6_mut", "drop_crowded_anchor", _check_p6_reference_slot_budget_and_priority(mutate_drop_anchor=True)),
    ]
    out = []
    for mid, label, result in cases:
        caught = not result["passed"]
        out.append(
            {
                "id": mid,
                "mutation": label,
                "caught": caught,
                "counterexample": result["counterexample"],
            }
        )
    return out


if __name__ == "__main__":
    for row in run_all():
        status = "PASS" if row["passed"] else "FAIL"
        print(f"[{status}] {row['id']} {row['title']}: {row['counterexample'] or 'unsat (holds)'}")
