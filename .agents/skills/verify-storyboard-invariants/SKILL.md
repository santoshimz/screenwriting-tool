---
name: verify-storyboard-invariants
description: >-
  Formally verify and property-test ScriptBox storyboard invariants (generation acceptance,
  moderation termination, retry caps, concurrent acceptance guards, crash recovery,
  reference-slot budgets, planner grounding, manual-edit preservation, cost-audit math,
  motion spend caps, pilot review leases/permits/archives/isolation, biometric voice consent,
  SSRF/path containment, character profile approval, image feedback, wardrobe continuity/catalog,
  face-visibility locks, active-cast resolution, motion audio routing, clip/subtitle bounds,
  and clean-plate verification) using Z3 and Hypothesis. Use after changing any covered
  storyboard/*.py module.
---

# Verify storyboard invariants

ScriptBox splits screenplay parsing, planning, rendering, verification, recovery, spend accounting, pilot review orchestration, voice/security guards, wardrobe/cast resolution, and motion routing across separate Python modules. Unit tests check example inputs; this skill runs **6 Z3 symbolic modules (32 checks, 25 mutation self-checks)** and **5 Hypothesis/unittest eval suites (85 tests)** offline in ~13.5 seconds against zero-spend temp directories.

## Coverage record

- **sync_commit**: `f443d7dae43122dffc140472c65a724e2dd30e2a`
- **dirty_tree_note**: Verified against working tree containing pre-existing uncommitted edits in `storyboard/generation_pipeline.py`, `storyboard/generation_policy.py`, `storyboard/image_providers.py`, `storyboard/prepro_compute.py`, `storyboard/prepro_store.py`, `storyboard/routes.py`, `storyboard/static/prepro.html`, `storyboard/wardrobe.py`, `tests/test_beat_storyboarding.py`, plus untracked `storyboard/character_profiles.py` and `tests/test_character_profiles.py`.
- **Tool versions**: Python `3.14.3`, `z3-solver` `5.5.0.0` (`z3.get_version_string()` = `5.5.0`), `hypothesis` `6.177.1`.

### Covered files and functions

| File | Functions / sections covered | Checks |
| --- | --- | --- |
| `storyboard/generation_pipeline.py` | `_automatic_attempt_limit`, `_verification_non_retry_reason`, `_retryable_required_failures`, `_concurrent_acceptance`, `_bounded_reference_records`, `generate_one_shot` | `P1`, `P3`, `P4`, `P6`, `test_hypothesis_evals.py` |
| `storyboard/generation_repair.py` | `reconcile_generation_assets`, `build_generation_checkpoint` | `P5`, `test_hypothesis_evals.py` |
| `storyboard/image_providers.py` | `generate_with_fallback` (moderation stop & stub rejection), `is_stub_image_bytes` | `P2`, `test_hypothesis_evals.py` |
| `storyboard/motion_jobs.py` | `create_job` (line 92), `run_job` pre-beat budget gate (lines 152–164) | `B1`, `B2`, `B3`, `test_create_job_max_usd_zero_finding` |
| `storyboard/cost_audit.py` | `_chat_cost`, `_image_cost`, `record_call`, `build_report` | `B4`, `test_hypothesis_evals.py` |
| `storyboard/llm_storyboard_planner.py` | `normalize_plan` | `test_planner_normalize_grounding` |
| `storyboard/prepro_store.py` | `merge_preserve_manual` (lines 377–533) | `M1`, `test_merge_preserve_manual_invariants` |
| `storyboard/review_checkpoint.py` | `_reap_generation_permits`, `acquire_pilot_generation_permit`, `release_pilot_generation_permit`, `acquire_pilot_reconciler_lease`, `release_pilot_reconciler_lease`, `record_pilot_generation_observation`, `record_pilot_generation_outcome`, `initialize_pilot_review`, `reopen_review`, `reconcile_review_requirements` | `R1`, `R2`, `R3`, `R4`, `R5`, `test_hypothesis_review_leases.py` |
| `storyboard/best_available.py` | `BestAvailableCollection.{__init__,_assert_lease,_copy,initialize}` | `R6`, `test_hypothesis_review_leases.py` |
| `storyboard/replacement_campaign.py` | `FrozenReplacementCampaign.{_check_storage,initialize}` | `R6`, `test_hypothesis_review_leases.py` |
| `storyboard/voice_registry.py` | `_consent_record`, `_delete_remote`, `create_voice`, `delete_voice`, `forget_character`, `usable_voice_id`, `stream_upload_to_temp`, `delete_sample` | `S1`, `S2`, `test_hypothesis_security_voice.py` |
| `storyboard/image_search.py` | `_host_is_public`, `download_public_image`, `resolve_search_result_url`, `_prune_sessions` | `S3`, `test_hypothesis_security_voice.py` |
| `storyboard/character_profiles.py` | `source_likeness_digest`, `is_profile_stale`, `_valid_view_path`, `approved_profile_primary_path`, `select_character_profile_view`, `delete_character_profile` | `S4`, `S5`, `test_hypothesis_security_voice.py` |
| `storyboard/routes.py` | `_enrich_characters` (lines 318, 339), `api_prepro_character_likeness_delete` (lines 682–687), `api_prepro_asset` (lines 2148–2164) | `S4`, `test_hypothesis_security_voice.py` |
| `storyboard/image_feedback.py` | `_clean_entry`, `save_feedback`, `mark_unreviewed_ok`, `summary`, `thumbnail` | `S6`, `test_hypothesis_security_voice.py` |
| `storyboard/scene_wardrobe.py` | `is_continued_scene`, `synchronize_continued_wardrobe_sequences`, `clear_day_arc_if_misfit`, `compact_costume_for_character` | `W1`, `W2`, `test_hypothesis_wardrobe_cast.py` |
| `storyboard/wardrobe.py` | `ensure_wardrobe_catalog`, `apply_assignments_to_costume_locks`, `reconcile_generated_assets`, `_item_id`, `_tryon_key` | `W3`, `test_hypothesis_wardrobe_cast.py` |
| `storyboard/character_locks.py` | `resolve_face_visibility_lock` | `W4`, `test_hypothesis_wardrobe_cast.py` |
| `storyboard/codex_prompt_compiler.py` | `_mention_spans`, `_typo_canonical`, `is_unpopulated_establishing`, `_classify_mentions`, `_scene_frame_cast`, `resolve_active_character_ids` | `W5`, `test_hypothesis_wardrobe_cast.py` |
| `storyboard/video_prompt_compiler.py` | `select_audio_mode`, `clip_duration`, `is_off_screen_line`, `swap_supported`, `estimate_speech_seconds`, `compile_video_prompt` | `V1`, `V2`, `V3`, `test_hypothesis_motion_routing.py` |
| `storyboard/motion_edit.py` | `clean_edit`, `effective_edit`, `subtitle_window`, `take_attempt`, `timeline` | `V3`, `V4`, `test_hypothesis_motion_routing.py` |
| `storyboard/clean_plate.py` | `band_fraction`, `crop_above_band`, `make_clean_plate` | `V5`, `test_hypothesis_motion_routing.py` |

### Properties verified (plain English)

**Generation FSM & Recovery (`z3_generation_fsm.py` — 6/6 PASS, 6/6 mutations caught)**
- **P1 (`no_unverified_or_stub_auto_accept`)**: `selected.png` is never written unless `required_ok`, `auto_approve`, non-stub bytes, matching dimensions, non-duplicate check, and non-superseded guard all hold.
- **P2 (`moderation_is_terminal`)**: If an HTTP provider raises `ImageProviderError(moderation=True)`, no downstream provider in `openai -> grok -> pollinations -> cursor` runs and `selected.png` is untouched.
- **P3 (`bounded_attempts_and_non_retry_stop`)**: `_automatic_attempt_limit` stays in `[1, 5]` (clamped by `PREPRO_MAX_AUTOMATIC_ATTEMPTS`) and non-retryable verifier states always stop with `stop_for_review`.
- **P4 (`concurrent_acceptance_guard`)**: If `selected.png`'s fingerprint changed since the run started, the late run writes neither `selected.png` nor `pending.png`.
- **P5 (`crash_recovery_never_auto_promotes`)**: `reconcile_generation_assets` recovers orphan candidates as `pending_review_recovered`, never `accepted`, when no usable `selected.png` exists.
- **P6 (`reference_slot_budget_and_priority`)**: `_bounded_reference_records` returns at most `clamp(max_refs, 1, 10)` images, puts the repair target in slot 0, retains 1 continuity anchor in slot 1 for crowded repairs, and never starves identities behind wardrobe/grooming.

**Budget Cap & Cost Audit (`z3_budget_audit.py` — 2/4 PASS, 2 findings, 2/2 mutations caught)**
- **B1 (`explicit_max_usd_cap_never_exceeded`)**: **FAIL (finding)** — see below.
- **B2 (`estimate_error_cannot_bypass_budget_cap`)**: **FAIL (finding)** — see below.
- **B3 (`healthy_estimate_pre_beat_budget_gate`)**: When `max_usd > 0` and `estimate()` succeeds with `est >= actual`, a 5-beat job never exceeds `cap` and stops permanently once gated.
- **B4 (`cost_audit_token_accounting`)**: `_chat_cost` and `_image_cost` never emit negative USD components for non-negative integer token counts, sum matches total, and `exact == (unclassified == 0)`.

**Pilot Review Leases, Permits & Isolation (`z3_review_leases.py` — 4/6 PASS, 2 findings, 7/7 mutations caught)**
- **R1 (`reconciler_lease_exclusivity`)**: **FAIL (finding)** — see below.
- **R2 (`generation_permit_reap_ttl_isolation`)**: **FAIL (finding)** — see below.
- **R3 (`permit_pool_cap_and_adaptive_bounds`)**: Under uniform TTL, `acquire_pilot_generation_permit` enforces cap in `[1, 12]`; adaptive promotion adds +1 only after `PERMIT_PROMOTION_STREAK = 24` certain completions; errors/uncertainty/provenance conflicts reset cap to `DEFAULT_GENERATION_PERMIT_CAP = 3` and streak to `0`.
- **R4 (`pilot_init_non_resettable_and_owner_release`)**: `initialize_pilot_review` never overwrites an existing `manifest.json`; `release_pilot_reconciler_lease` never unlinks another run's lease.
- **R5 (`reopen_review_and_policy_reconcile_archive`)**: `reopen_review` and `reconcile_review_requirements` never move a completed beat back to `pending` without a hash-verified rejected archive, and leave unchanged-policy completed beats intact.
- **R6 (`best_available_and_campaign_isolation`)**: `BestAvailableCollection._assert_lease` enforces stored TTL with strict expiry (`elapsed < stored_ttl`); `BestAvailableCollection.__init__` rejects `export == pilot_root` or inside `pilot_root`; `_copy` and `FrozenReplacementCampaign._check_storage` reject symlinks and non-canonical paths; `FrozenReplacementCampaign.initialize` never overwrites a frozen cohort with mismatched scope/authority.

**Voice Consent, SSRF, Path Containment & Feedback (`z3_security_voice.py` — 3/6 PASS, 3 findings, 3/3 mutations caught)**
- **S1 (`biometric_consent_requires_strict_true`)**: **FAIL (finding)** — see below.
- **S2 (`remote_voice_delete_precedes_local_delete`)**: For owned non-offline ElevenLabs voices, neither `delete_voice` nor `forget_character` removes local sample data unless remote deletion succeeds first.
- **S3 (`ssrf_guard_blocks_non_public_and_redirects`)**: **FAIL (finding)** — see below.
- **S4 (`path_containment_blocks_sibling_prefix_escape`)**: **FAIL (finding)** — see below.
- **S5 (`profile_approval_and_staleness_gate`)**: `approved_profile_primary_path` and `select_character_profile_view` return `None` whenever `status != "approved"`, and `is_profile_stale` detects likeness digest drift on `photo_anchored` profiles (status/staleness only; path containment is finding `S4`).
- **S6 (`feedback_entry_validation_and_summary_conservation`)**: `_clean_entry` rejects invalid statuses/categories/overlong notes, `mark_unreviewed_ok` never overwrites `ok`/`fix`, and `summary` conserves `ok + fix + unreviewed == total` and `reviewed == ok + fix`.

**Wardrobe Continuity, Catalog, Face Locks & Active Cast (`z3_wardrobe_cast.py` — 2/5 PASS, 3 findings, 4/4 mutations caught)**
- **W1 (`continued_scene_heading_recognition`)**: **FAIL (finding)** — see below.
- **W2 (`continued_sync_acyclic_and_idempotent`)**: **FAIL (finding)** — see below.
- **W3 (`wardrobe_catalog_manual_preservation_and_dedupe`)**: `reconcile_generated_assets` preserves all `manual`/`upload` items, collapses matching non-manual assignments onto the manual ID, and prunes unassigned LLM duplicates (item retention only; stale `tryon_path` edge case confirmed in Hypothesis below).
- **W4 (`face_visibility_lock_precedence`)**: `resolve_face_visibility_lock` strictly obeys `beat > scene > character`, and `False`/missing/empty values never create a lock.
- **W5 (`active_cast_establishing_and_span_dominance`)**: **FAIL (finding)** — nested-span dominance and typo-canonical gates pass (`W5a_mut`, `W5b_mut` caught), but unpopulated establishing beats after a populated beat leak prior cast.

**Motion Audio Routing, Duration, Subtitles & Clean Plate (`z3_motion_routing.py` — 2/5 PASS, 3 findings, 3/3 mutations caught)**
- **V1 (`audio_mode_language_and_ambient_gates`)**: Empty dialogue always returns `ambient`; returned mode is in `AUDIO_MODES`; `swap` requires `swap_supported(lang)`; `lipsync` requires explicit opt-in, voice, `seedance_speaks(lang)`, and speaker on screen.
- **V2 (`audio_mode_swap_onscreen_guard`)**: **FAIL (finding)** — see below.
- **V3 (`clip_duration_and_timeline_clip_bounds`)**: For finite inputs, `clip_duration` returns an integer in `[4, 30]`, and `motion_edit.timeline` produces non-negative clip lengths and monotonically non-decreasing `start_s`.
- **V4 (`subtitle_window_bounds_and_trim_agreement`)**: **FAIL (finding)** — see below.
- **V5 (`clean_plate_band_and_verification_gate`)**: **FAIL (finding)** — `band_fraction` always clamps to `[0.1, 0.45]`, but `make_clean_plate` fails open on missing/malformed `faces_intact`.

## How to tell if a change touches verified code

Check `git diff <sync_commit>..HEAD --stat` (and `git diff --stat` for uncommitted changes). If any file in the table above changed—or a covered function moved/split or another function began writing `selected.png`, `pending.png`, `max_usd`, `events.jsonl`, `reconciler_lease.json`, `generation_permits.json`, `consent.json`, or `clean.png`—run this skill.

## Run command

From the repository root (works fully offline, zero API spend, uses temp `DRAFT_DIR`):

```powershell
.venv\Scripts\python.exe evals/formal/run_evals.py --check-mutations
```

Focused modes:

```powershell
.venv\Scripts\python.exe evals/formal/run_evals.py --z3-only --check-mutations
.venv\Scripts\python.exe evals/formal/run_evals.py --hypothesis-only
```

Latest verified run: `Z3 19 pass / 13 findings | Mutations 25 caught / 0 missed | Hypothesis 60 pass / 25 failed | 13.48s` (exit code `1` due to confirmed findings; note that `test_hypothesis_motion_routing.py` encodes its `test_finding_*` tests as passing assertions of the buggy output, whereas the other 4 Hypothesis suites fail their `test_finding_*` assertions until fixed).

## Known confirmed findings (do not weaken checks)

### Budget & Persistence
1. **B1 — `storyboard/motion_jobs.py:92` & `162`**: Python treats `max_usd=0.0` as falsy (`if max_usd:` / `job.get("max_usd") or env_max_usd()`), silently replacing an explicit `$0.00` cap with `env_max_usd()` (`$25.00`). Confirmed by Z3 (`z3_budget_audit.py`) and Hypothesis (`test_create_job_max_usd_zero_finding`).
2. **B2 — `storyboard/motion_jobs.py:158-164`**: If `estimate()` raises an exception, `next_cost` falls back to `0.0`, allowing `render_beat` to execute and push spend above `max_usd`. Found by Z3 (`z3_budget_audit.py`).
3. **M1 — `storyboard/prepro_store.py:494-505`**: On a legacy sequence lacking `source_scene_heading`, `prev_source` falls back to `prev.get("scene_heading")` (the custom label itself), so `custom.upper() != prev_source.upper()` evaluates `False` and recompute silently reverts the custom heading to `default_scene_heading`. Found by Hypothesis (`test_merge_preserve_manual_legacy_missing_source_heading_finding`).

### Pilot Review Leases & Permits
4. **R1 — `storyboard/review_checkpoint.py:920-929`**: `acquire_pilot_reconciler_lease` compares stored `acquired_at` against caller's `ttl_seconds` instead of stored `lease["ttl_seconds"]`. Run A holds active lease (`ttl_seconds=1800`) at `t=0`; at `t=2s` Run B calls with `ttl_seconds=1` and steals the lease. Confirmed by Z3 and Hypothesis.
5. **R2 — `storyboard/review_checkpoint.py:791-799, 828-847, 869`**: `_reap_generation_permits` uses caller's `ttl_seconds` and holders omit their own `ttl_seconds`; under `cap=1`, Worker B calling with `ttl_seconds=1` at `t=2s` reaps Worker A's active permit (`ttl=1200`) and acquires a second live permit. Additionally, `release_pilot_generation_permit:869` lacks `ttl_seconds > 0` validation, so `ttl_seconds=0` reaps another holder's live permit. Confirmed by Z3 and Hypothesis.

### Security, Biometric Consent & Path Containment
6. **S1 — `storyboard/voice_registry.py:147, 208`**: `_consent_record` checks Python truthiness (`if not consent.get("confirmed")`) instead of `is True`. Inputs like `"false"`, `"0"`, `"no"`, `1`, or `[False]` with `len(attested_name) >= 2` write `consent.json` and authorize ElevenLabs voice cloning. Confirmed by Z3 and Hypothesis (5 subtests + end-to-end `create_voice`).
7. **S3 — `storyboard/image_search.py:156-171, 190`**: Three SSRF gaps: (a) `download_public_image:190` uses default `urllib.request.urlopen`, following HTTP 302 redirects from a public host to `http://127.0.0.1:8000/secret` and `http://169.254.169.254/latest/meta-data/` without re-checking `_host_is_public`; (b) `_host_is_public:156-171` returns `True` when `socket.getaddrinfo` returns `[]`; (c) `_host_is_public:162-169` omits `not ip.is_global`, allowing RFC 6598 CGNAT `100.64.0.1`. (IPv4-mapped loopback `::ffff:127.0.0.1` is blocked in Python `3.14.3`.) Confirmed by Z3 and Hypothesis.
8. **S4 — `storyboard/character_profiles.py:84, 116, 742`; `storyboard/routes.py:318, 339, 686, 2162`**: `str(full).startswith(str(root))` lacks a path separator (should use `Path.is_relative_to`). Confirmed: (a) `delete_character_profile(pid, bundle, "x/../../profiles_evil")` deletes sibling `profiles_evil/` with no symlink (no `..` check at lines 741–742); (b) `_valid_view_path:116` accepts sibling `assets_evil/secret.png` past `startswith` and crashes in `relative_to()`; (c) `routes.api_prepro_asset:2162` serves sibling `assets_evil/secret.png`. Confirmed by Z3 and Hypothesis.

### Wardrobe Continuity, Catalog & Active Cast
9. **W1 — `storyboard/scene_wardrobe.py:33-36`**: `is_continued_scene` inspects `source_scene_heading`, `scene_heading_base`, `default_scene_heading`, `tod`/`heading_tod`, and `continued_from_sequence_id`, but omits `scene_heading`. A sequence with only `scene_heading="INT. DINER - CONTINUOUS"` returns `False`, dropping wardrobe continuity. Confirmed by Z3 and Hypothesis.
10. **W2 — `storyboard/scene_wardrobe.py:55, 59-98`**: `synchronize_continued_wardrobe_sequences`: (a) allows self-parent `s1->s1` locking its own suggested costume; (b) on forward-parent chain `s1->s2->s3` (`s3` root), pass 1 yields `['s2','s3','s3']` (split group) and pass 2 yields `['s3','s3','s3']` (non-idempotent); (c) on 3-cycle `s1->s2->s3->s1`, group IDs oscillate `['s2','s3','s2'] <-> ['s3','s2','s3']` every pass; (d) shallow-aliases `wardrobe_kit` between parent, child, and caller input. Confirmed by Z3 and Hypothesis.
11. **W3 (edge case) — `storyboard/wardrobe.py:224-229`**: When `reconcile_generated_assets` collapses an assigned `screenplay_llm` item onto a `manual` item with matching normalized `garment_description` and no manual try-on PNG exists on disk, it retains the old LLM item's stale `tryon_path` with `tryon_status="ready"`. Confirmed by Hypothesis (`test_finding_w3_reconcile_clears_stale_tryon_on_collapse`).
12. **W5 — `storyboard/codex_prompt_compiler.py:586-589`**: After beat 1 places a character in `present`, an unpopulated establishing beat 2 (`is_unpopulated_establishing(b2) == True`) populates `frame` from `present` at line 586, so line 587 skips its unpopulated-establishing guard and returns `['m']` instead of `[]`. Confirmed by Z3 and Hypothesis.

### Motion Audio Routing, Edit Bounds & Clean Plate
13. **V2 — `storyboard/video_prompt_compiler.py:142-145`**: `override="swap"` or scene-wide `default_audio_mode="swap"` only checks `swap_supported(language)` and bypasses the off-screen (`is_off_screen_line`) and not-in-frame (`resolve_active_character_ids`) guards at lines 146–149 (contrasting with `override="lipsync"` which returns `overlay`). Confirmed by Z3 and Hypothesis.
14. **V4 — `storyboard/motion_edit.py:182` vs `timeline:220-221`**: `subtitle_window` computes `end_cap = max(0.5, duration_s - trim_out_s)` using unclamped trims. Short clips (`duration_s=0.3`) yield `(0.0, 0.5)` exceeding `duration_s`; heavily trimmed clips (`duration_s=4.0, trim_out_s=3.8`) yield `(0.0, 0.5)` exceeding `duration_s - trim_out_s = 0.2`; `trim_in_s=3.9` clamps to `3.5` in `timeline` (`0.5s` kept) while `subtitle_window` uses unclamped `3.9` and returns `None`. Confirmed by Z3 and Hypothesis.
15. **V5 — `storyboard/clean_plate.py:124`**: `check.get("text_present") is False and check.get("faces_intact", True) is not False` fails open when `faces_intact` is missing, `None`, or malformed (e.g., `"false"`), accepting `method="masked_edit"` instead of falling back to `"crop"`. Confirmed by Z3 and Hypothesis.

### Additional Hypothesis Edge-Case Findings
16. **`storyboard/video_prompt_compiler.py:51-60`**: `clip_duration` crashes on `NaN` (`ValueError`) and `inf` (`OverflowError`) in `tts_seconds` or `shot["duration_s"]`.
17. **`storyboard/motion_edit.py:72-80`**: `clean_edit` accepts Python `bool` (`True`/`False`) and coerces to `1.0`/`0.0` instead of raising `EditError`.
18. **`storyboard/clean_plate.py:38-41`**: `crop_above_band` on `w=1` (e.g., `1x10`, `1x1`) truncates `keep_w`/`keep_h` to `0`, and Pillow emits a solid black `(0, 0, 0)` PNG.

## Interpreting a failure: real bug vs. modeling error

1. Read the counterexample / shrunk Hypothesis test case and replay each step against the real Python file and line cited in the target field.
2. If **every step can happen in the real code**, it is a **real bug/finding**. Report it with plain-English steps and the user harm; do not weaken the property or edit product code unless the user asked for a fix.
3. If a step **cannot happen in the real code** (e.g., code shape changed and the Z3 model is stale), it is **verification drift**. Update the model/harness from the code (not from what makes it pass), re-run `--check-mutations`, and verify a broken variant still fails.
4. For intended promise changes, cite the commit message, test, or doc comment justifying the new behavior, record old vs. new wording, and update the property.

## Updating `sync_commit`

Advance `sync_commit` in this file **only** after confirming every Z3 model and Hypothesis harness accurately describes the code at the new commit and re-running `evals/formal/run_evals.py --check-mutations`. For periodic drift checks after commits that skipped this skill, use `maintain-formal-verification-skill`.

## Bounds, assumptions, and what is NOT covered

- **Bounded symbolic checks**: `P1` unrolls up to `6` loop iterations; `P6` checks `max_refs ∈ [-10, 25]` and category counts in `[0, 12]`; `B3` checks a `5`-beat job sequence; `B1`/`B2` fix `env_max_usd = 25.0`; `R1` checks `elapsed ∈ [0, 1800)`, `ttl_b ∈ [1, 3600]`; `R2` checks `pool_cap = 1`, `ttl_a = 1200`, `ttl_b ∈ [1, 3600]`; `R3` checks inductive step + `28`-step adaptive unrolling; `W2` checks `3`-sequence explicit-parent graphs over `2` passes; `W3` models `2` items; `W5` models spans in `[0, 40]`, typo counts in `[0, 10]`, `edit_dist ∈ [0, 5]`; `V3`/`V4` check bounded finite reals (`clip_dur ∈ [0, 60]`, trims `∈ [0, 30]`).
- **Single-process model for file locks**: On Windows, `fcntl` is absent in `_acceptance_lock` and `_pilot_lock`; multi-process concurrency guarantees are modeled assuming lock serialization.
- **Not covered**: Live HTTP/SDK transports (OpenAI, xAI, Pollinations, ElevenLabs, BytePlus ModelArk/Seedance), actual vision-verifier semantic accuracy, pixel quality/likeness, `ffmpeg` audio-mix execution (`audio_mix.py`), DNS rebinding between `_host_is_public` and `urlopen` connect time, and frontend UI (`prepro.html` / `feedback.html`).
