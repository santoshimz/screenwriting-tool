"""Single-command runner for ScriptBox formal verification & property-based evals.

Usage:
    .venv\\Scripts\\python.exe evals/formal/run_evals.py
    .venv\\Scripts\\python.exe evals/formal/run_evals.py --z3-only
    .venv\\Scripts\\python.exe evals/formal/run_evals.py --hypothesis-only
    .venv\\Scripts\\python.exe evals/formal/run_evals.py --check-mutations
"""
from __future__ import annotations

import argparse
import io
import sys
import time
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _print_z3_section(title: str, results: list[dict[str, Any]]) -> tuple[int, int]:
    print(f"\n=== {title} ===")
    passed = 0
    failed = 0
    for row in results:
        tag = "PASS" if row["passed"] else "FAIL (FINDING)"
        if row["passed"]:
            passed += 1
        else:
            failed += 1
        print(f"  [{tag:14}] {row['id']:3}  {row['title']}  ({row['tool']})")
        print(f"                   target: {row['target']}")
        print(f"                   scope:  {row['scope']}")
        if not row["passed"]:
            print(f"                   harm:   {row['harm']}")
            print(f"                   witness: {row['counterexample']}")
    return passed, failed


def _print_mutation_section(results: list[dict[str, Any]]) -> tuple[int, int]:
    print("\n=== Z3 Mutation Self-Checks (ability to fail) ===")
    caught_n = 0
    missed_n = 0
    for row in results:
        tag = "CAUGHT" if row["caught"] else "MISSED"
        if row["caught"]:
            caught_n += 1
        else:
            missed_n += 1
        print(f"  [{tag:6}] {row['id']:7}  {row['mutation']}")
    return caught_n, missed_n


def _run_hypothesis() -> tuple[int, int, str]:
    print("\n=== Hypothesis Property & Stateful Evals (real storyboard code) ===")
    eval_dir = Path(__file__).resolve().parent
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for test_file in sorted(eval_dir.glob("test_hypothesis_*.py")):
        suite.addTests(loader.discover(start_dir=str(eval_dir), pattern=test_file.name))
    buf = io.StringIO()
    runner = unittest.TextTestRunner(stream=buf, verbosity=2)
    result = runner.run(suite)
    output = buf.getvalue()
    print(output)
    passed = result.testsRun - len(result.failures) - len(result.errors)
    failed = len(result.failures) + len(result.errors)
    return passed, failed, output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ScriptBox formal verification & property evals.")
    parser.add_argument("--z3-only", action="store_true", help="Run only Z3 symbolic checks.")
    parser.add_argument("--hypothesis-only", action="store_true", help="Run only Hypothesis evals.")
    parser.add_argument(
        "--check-mutations",
        action="store_true",
        help="Also run Z3 mutation self-checks to prove passing checks can fail.",
    )
    args = parser.parse_args(argv)

    if args.z3_only and args.hypothesis_only:
        parser.error("Choose at most one of --z3-only and --hypothesis-only")

    t0 = time.perf_counter()
    z3_passed = 0
    z3_failed = 0
    mut_caught = 0
    mut_missed = 0
    hyp_passed = 0
    hyp_failed = 0

    if not args.hypothesis_only:
        from evals.formal import (
            z3_budget_audit,
            z3_generation_fsm,
            z3_motion_routing,
            z3_review_leases,
            z3_security_voice,
            z3_wardrobe_cast,
        )

        z3_modules = [
            ("Z3 Generation FSM & Recovery Checks", z3_generation_fsm),
            ("Z3 Budget Cap & Cost Audit Checks", z3_budget_audit),
            ("Z3 Pilot Review Leases, Permits & Isolation Checks", z3_review_leases),
            ("Z3 Voice Consent, SSRF, Path Containment & Feedback Checks", z3_security_voice),
            ("Z3 Wardrobe Continuity, Catalog, Face Locks & Active Cast Checks", z3_wardrobe_cast),
            ("Z3 Motion Audio Routing, Duration, Subtitles & Clean Plate Checks", z3_motion_routing),
        ]
        for section_title, module in z3_modules:
            p, f = _print_z3_section(section_title, module.run_all())
            z3_passed += p
            z3_failed += f

        if args.check_mutations:
            muts = [
                row
                for _, module in z3_modules
                for row in module.run_mutation_self_checks()
            ]
            mut_caught, mut_missed = _print_mutation_section(muts)

    if not args.z3_only:
        hyp_passed, hyp_failed, _ = _run_hypothesis()

    total_passed = z3_passed + mut_caught + hyp_passed
    total_failed = z3_failed + mut_missed + hyp_failed
    elapsed = time.perf_counter() - t0
    print(
        f"\n=== Breakdown: Z3 {z3_passed} pass / {z3_failed} findings"
        f" | Mutations {mut_caught} caught / {mut_missed} missed"
        f" | Hypothesis {hyp_passed} pass / {hyp_failed} failed"
        f" | {elapsed:.2f}s ==="
    )
    print(f"=== Summary: {total_passed} passed, {total_failed} failed/findings ===")
    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
