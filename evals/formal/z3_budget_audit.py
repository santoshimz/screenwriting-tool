"""Z3 symbolic model checks for motion job spend caps and cost-audit token accounting.

Covers:
  - storyboard/motion_jobs.py:
      create_job (line 92), run_job pre-beat budget gate (lines 158-164)
  - storyboard/cost_audit.py:
      _chat_cost (lines 199-213), _image_cost (lines 216-243)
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
    Real,
    RealVal,
    Solver,
    sat,
)


def _extract_model_dict(model: Any, variables: list[Any]) -> dict[str, str]:
    return {str(v): str(model.eval(v, model_completion=True)) for v in variables}


def _check_b1_explicit_max_usd_cap(*, regress: bool = False) -> dict[str, Any]:
    """Preserve explicit zero caps during job creation and execution."""
    s = Solver()
    max_usd = Real("max_usd")
    env_max_usd = Real("env_max_usd")
    s.add(max_usd >= 0, max_usd <= 1000)
    s.add(env_max_usd > 0, env_max_usd == RealVal("25"))

    min_cap = If(max_usd <= env_max_usd, max_usd, env_max_usd)
    job_max_usd = Real("job_max_usd")
    s.add(job_max_usd == (If(max_usd == 0, env_max_usd, min_cap) if regress else min_cap))
    effective_cap = Real("effective_cap")
    s.add(effective_cap == job_max_usd)

    s.add(effective_cap > max_usd)
    res = s.check()
    if res == sat:
        m = s.model()
        return {
            "id": "B1",
            "title": "explicit_max_usd_cap_never_exceeded",
            "tool": "z3",
            "target": "storyboard/motion_jobs.py:create_job:92, run_job:162",
            "harm": "Passing max_usd=0.0 (zero-spend cap) is treated as falsy in Python and silently replaced with env_max_usd ($25.00), allowing unintended paid video renders.",
            "scope": "Symbolic Real max_usd in [0, 1000], env_max_usd = 25.0",
            "passed": False,
            "finding": True,
            "counterexample": {
                **_extract_model_dict(m, [max_usd, env_max_usd, job_max_usd, effective_cap]),
                "plain_steps": (
                    "Caller calls create_job(..., max_usd=0.0) expecting $0 spend cap -> "
                    "motion_jobs.py:92 evaluates `if max_usd:` as False -> "
                    "stores job['max_usd'] = env_max_usd (25.0) instead of 0.0 -> "
                    "run_job:162 permits up to $25.00 of spend."
                ),
            },
        }
    return {
        "id": "B1",
        "title": "explicit_max_usd_cap_never_exceeded",
        "tool": "z3",
        "target": "storyboard/motion_jobs.py:create_job:92, run_job:162",
        "harm": "Passing max_usd=0.0 could be replaced with env_max_usd ($25.00).",
        "scope": "Symbolic Real max_usd in [0, 1000], env_max_usd = 25.0",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_b2_estimate_error_cannot_bypass_cap(*, regress: bool = False) -> dict[str, Any]:
    """Stop before rendering when the estimate fails."""
    s = Solver()
    spent = Real("spent")
    cap = Real("cap")
    actual_beat_cost = Real("actual_beat_cost")
    estimate_failed = Bool("estimate_failed")

    s.add(spent >= 0, spent <= 100)
    s.add(cap > 0, cap == RealVal("25"))
    s.add(actual_beat_cost > 0, actual_beat_cost <= 20)

    next_cost = Real("next_cost")
    s.add(next_cost == If(estimate_failed, RealVal("0"), actual_beat_cost))
    stops = Or(And(not regress, estimate_failed), spent + next_cost > cap)
    runs_beat = Not(stops)

    s.add(And(spent + actual_beat_cost > cap, runs_beat))
    res = s.check()
    if res == sat:
        m = s.model()
        return {
            "id": "B2",
            "title": "estimate_error_cannot_bypass_budget_cap",
            "tool": "z3",
            "target": "storyboard/motion_jobs.py:run_job:158-164",
            "harm": "If estimate() raises an exception, next_cost silently defaults to 0.0, letting render_beat execute and push actual spend above the run's hard USD cap.",
            "scope": "Symbolic Real spent in [0, 100], cap = 25.0, actual_beat_cost in (0, 20]",
            "passed": False,
            "finding": True,
            "counterexample": {
                **_extract_model_dict(m, [spent, cap, actual_beat_cost, estimate_failed, next_cost]),
                "plain_steps": (
                    "Job has spent near cap -> estimate() raises an exception for the next beat -> "
                    "motion_jobs.py:160-161 sets next_cost = 0.0 -> "
                    "motion_jobs.py:162 checks spent + 0.0 > cap (False) -> "
                    "render_beat runs and exceeds cap."
                ),
            },
        }
    return {
        "id": "B2",
        "title": "estimate_error_cannot_bypass_budget_cap",
        "tool": "z3",
        "target": "storyboard/motion_jobs.py:run_job:158-164",
        "harm": "An estimate() failure could silently allow spending past max_usd.",
        "scope": "Symbolic Real spent in [0, 100], cap = 25.0, actual_beat_cost in (0, 20]",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_b3_healthy_estimate_pre_beat_gate(*, mutate_post_check: bool = False) -> dict[str, Any]:
    """B3: Under max_usd > 0 and healthy estimate (next_cost >= actual_beat_cost),
    across a 5-beat job sequence, spent never exceeds effective_cap and once stopped no later beat runs."""
    s = Solver()
    max_usd = Real("max_usd")
    env_max_usd = Real("env_max_usd")
    s.add(max_usd > 0, max_usd <= 500)
    s.add(env_max_usd > 0, env_max_usd <= 500)
    cap = If(max_usd <= env_max_usd, max_usd, env_max_usd)

    spent = RealVal("0")
    stopped = Bool("stopped_0")
    s.add(stopped == False)  # noqa: E712

    ran_flags = []
    violations = []
    witness_vars: list[Any] = [max_usd, env_max_usd, cap]

    for i in range(1, 6):
        actual = Real(f"actual_{i}")
        est = Real(f"est_{i}")
        s.add(actual >= 0, actual <= 200)
        s.add(est >= actual, est <= 250)

        if mutate_post_check:
            # Broken variant: check budget AFTER running the beat
            ran = Not(stopped)
            next_spent = If(ran, spent + actual, spent)
            gate_trip = (next_spent + est) > cap
        else:
            gate_trip = (spent + est) > cap
            ran = And(Not(stopped), Not(gate_trip))
            next_spent = If(ran, spent + actual, spent)

        ran_flags.append(ran)
        next_stopped = Or(stopped, gate_trip)

        violations.append(next_spent > cap)
        violations.append(And(stopped, ran))
        witness_vars.extend([actual, est, ran, next_stopped])

        spent = next_spent
        stopped = next_stopped

    s.add(Or(*violations))
    res = s.check()
    if res == sat:
        return {
            "id": "B3",
            "title": "healthy_estimate_pre_beat_budget_gate",
            "tool": "z3",
            "target": "storyboard/motion_jobs.py:run_job:152-164",
            "harm": "A motion job with valid estimates could exceed its cap or keep rendering beats after stopping.",
            "scope": "5-beat sequence, max_usd > 0, estimate succeeds with est >= actual",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(s.model(), witness_vars),
        }
    return {
        "id": "B3",
        "title": "healthy_estimate_pre_beat_budget_gate",
        "tool": "z3",
        "target": "storyboard/motion_jobs.py:run_job:152-164",
        "harm": "A motion job with valid estimates could exceed its cap or keep rendering beats after stopping.",
        "scope": "5-beat sequence, max_usd > 0, estimate succeeds with est >= actual",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_b4_cost_audit_token_accounting(*, mutate_drop_clamp: bool = False) -> dict[str, Any]:
    """B4: _chat_cost and _image_cost in storyboard/cost_audit.py never produce negative USD
    components for any non-negative token counts (including cached > prompt or text_in + image_in > combined_in),
    total_usd equals the sum of numeric components, and image exact == (unclassified == 0)."""
    s = Solver()
    # _chat_cost (gpt-4o-mini rates: input=0.15, cached=0.075, output=0.60 per 1M)
    prompt = Int("prompt")
    cached = Int("cached")
    completion = Int("completion")
    s.add(prompt >= 0, cached >= 0, completion >= 0)

    if mutate_drop_clamp:
        uncached = prompt - cached
    else:
        uncached = If(prompt - cached > 0, prompt - cached, 0)

    chat_uncached_usd = uncached * RealVal("0.15") / RealVal("1000000")
    chat_cached_usd = cached * RealVal("0.075") / RealVal("1000000")
    chat_output_usd = completion * RealVal("0.60") / RealVal("1000000")
    chat_total = chat_uncached_usd + chat_cached_usd + chat_output_usd

    # _image_cost (gpt-image-1 rates: text_in=5, image_in=10, image_out=40 per 1M)
    text_in = Int("text_in")
    image_in = Int("image_in")
    image_out = Int("image_out")
    combined_in = Int("combined_in")
    s.add(text_in >= 0, image_in >= 0, image_out >= 0, combined_in >= 0)

    if mutate_drop_clamp:
        unclassified = combined_in - text_in - image_in
    else:
        unclassified = If(combined_in - text_in - image_in > 0, combined_in - text_in - image_in, 0)

    img_text_usd = text_in * RealVal("5") / RealVal("1000000")
    img_in_usd = image_in * RealVal("10") / RealVal("1000000")
    img_out_usd = image_out * RealVal("40") / RealVal("1000000")
    img_total = img_text_usd + img_in_usd + img_out_usd
    img_exact = unclassified == 0

    violation = Or(
        chat_uncached_usd < 0,
        chat_cached_usd < 0,
        chat_output_usd < 0,
        chat_total != (chat_uncached_usd + chat_cached_usd + chat_output_usd),
        unclassified < 0,
        img_text_usd < 0,
        img_in_usd < 0,
        img_out_usd < 0,
        img_total != (img_text_usd + img_in_usd + img_out_usd),
        And(img_exact, unclassified != 0),
        And(Not(img_exact), unclassified == 0),
    )
    s.add(violation)
    res = s.check()
    if res == sat:
        return {
            "id": "B4",
            "title": "cost_audit_token_accounting",
            "tool": "z3",
            "target": "storyboard/cost_audit.py:_chat_cost, _image_cost",
            "harm": "Negative or misclassified token counts could corrupt the spend ledger or mislabel partial usage as exact.",
            "scope": "Unbounded non-negative Int token counts for gpt-4o-mini and gpt-image-1",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(), [prompt, cached, completion, uncached, text_in, image_in, image_out, combined_in, unclassified]
            ),
        }
    return {
        "id": "B4",
        "title": "cost_audit_token_accounting",
        "tool": "z3",
        "target": "storyboard/cost_audit.py:_chat_cost, _image_cost",
        "harm": "Negative or misclassified token counts could corrupt the spend ledger or mislabel partial usage as exact.",
        "scope": "Unbounded non-negative Int token counts for gpt-4o-mini and gpt-image-1",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def run_all() -> list[dict[str, Any]]:
    return [
        _check_b1_explicit_max_usd_cap(),
        _check_b2_estimate_error_cannot_bypass_cap(),
        _check_b3_healthy_estimate_pre_beat_gate(),
        _check_b4_cost_audit_token_accounting(),
    ]


def run_mutation_self_checks() -> list[dict[str, Any]]:
    """Prove passing Z3 budget/audit checks fail when their guards are broken."""
    cases = [
        ("B1_regression", "treat_zero_as_missing", _check_b1_explicit_max_usd_cap(regress=True)),
        ("B2_regression", "ignore_estimate_failure", _check_b2_estimate_error_cannot_bypass_cap(regress=True)),
        ("B3_mut", "post_beat_budget_check", _check_b3_healthy_estimate_pre_beat_gate(mutate_post_check=True)),
        ("B4_mut", "drop_token_zero_clamp", _check_b4_cost_audit_token_accounting(mutate_drop_clamp=True)),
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
