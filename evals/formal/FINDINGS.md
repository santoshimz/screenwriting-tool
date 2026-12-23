# ScriptBox Formal Verification Findings

> Historical baseline. Run `python evals/formal/run_evals.py --check-mutations` against the current checkout to verify the fixes and exercise the original failure cases.

- **Date:** 2026-12-20
- **Baseline commit:** `f443d7dae43122dffc140472c65a724e2dd30e2a` (plus pre-existing uncommitted edits noted in `.agents/skills/verify-storyboard-invariants/SKILL.md`)
- **Tool versions:** Python `3.14.3` · `z3-solver` `5.5.0.0` (`z3.get_version_string()` = `5.5.0`) · `hypothesis` `6.177.1`
- **Re-run command:** `.venv\Scripts\python.exe evals/formal/run_evals.py --check-mutations`
- **Latest scorecard (updated after swarm fixes, 2026-12-20):**
  - **All 20 findings fixed in product code** (S4, S3, S1, B1, B2, R1, R2, W1, W2, W3, W5, M1, V2, V4, V5, E1, E2, E3, G1, G2).
  - Hypothesis / unittest formal evals (all 5 suites): **85 pass / 0 failed** (`test_hypothesis_security_voice.py`, `test_hypothesis_review_leases.py`, `test_hypothesis_wardrobe_cast.py`, `test_hypothesis_motion_routing.py`, `test_hypothesis_evals.py`).
  - Live E2E local suite (`evals/e2e/test_e2e_local.py`): **8 pass / 0 failed** (3.11s).
  - Core unit tests (`test_scene_continuity`, `test_character_profiles`, `test_image_search`, `test_voice_registry`, `test_gemini_provider`, `test_motion`): **83 pass / 0 failed** (1.89s, 9 skipped).
  - *(Note: the Z3 model scripts under `evals/formal/z3_*.py` intentionally model the pre-fix snapshot until updated to match the fixed code.)*

---

## High Priority — Security, Biometric Consent & Path Isolation

- [x] **S4 — Sibling-prefix path escape (read & delete)**
  - **Location:** `storyboard/character_profiles.py:84, 116, 742`; `storyboard/routes.py:318, 339, 686, 2162`
  - **Harm:** Path containment checks use `str(full).startswith(str(root))` without a trailing path separator (should use `Path.is_relative_to()`), allowing access to sibling folders sharing the root prefix (e.g., `assets_evil/` or `profiles_evil/`).
  - **Counterexample:**
    1. `delete_character_profile(pid, bundle, "x/../../profiles_evil")` deletes sibling `profiles_evil/` with no symlink (no `..` check at `character_profiles.py:741-742`).
    2. `_valid_view_path` (`character_profiles.py:116`) accepts `assets_evil/secret.png` past `startswith` and crashes in `relative_to()`.
    3. `routes.api_prepro_asset` (`routes.py:2162`) serves sibling `assets_evil/secret.png`.
  - **Reproduced by:** `evals/formal/z3_security_voice.py` (`S4`) · `evals/formal/test_hypothesis_security_voice.py`

- [x] **S3 — SSRF bypasses in image search/download**
  - **Location:** `storyboard/image_search.py:156-171, 190`
  - **Harm:** Attackers can reach internal loopback, link-local cloud metadata, or CGNAT addresses during cast-image downloads.
  - **Counterexample:**
    1. `download_public_image` (`image_search.py:190`) uses default `urllib.request.urlopen`, following HTTP 302 redirects from `http://public.example.test/photo.jpg` to `http://127.0.0.1:8000/secret` and `http://169.254.169.254/latest/meta-data/` without re-checking `_host_is_public` (returned `b'INTERNAL-SECRET'`).
    2. `_host_is_public` (`image_search.py:156-171`) returns `True` when `socket.getaddrinfo` returns `[]`.
    3. `_host_is_public` (`image_search.py:162-169`) omits `not ip.is_global`, allowing RFC 6598 CGNAT `100.64.0.1`. *(Note: `::ffff:127.0.0.1`, `::ffff:169.254.169.254`, and `::ffff:10.0.0.1` are blocked in Python `3.14.3`.)*
  - **Reproduced by:** `evals/formal/z3_security_voice.py` (`S3`) · `evals/formal/test_hypothesis_security_voice.py`

- [x] **S1 — Biometric voice-cloning consent accepts non-boolean truthy values**
  - **Location:** `storyboard/voice_registry.py:147, 208`
  - **Harm:** Checking Python truthiness (`if not consent.get("confirmed")`) instead of `is True` lets non-boolean or negative string inputs authorize biometric voice cloning.
  - **Counterexample:** `consent={"confirmed": "false", "attested_name": "Jane Doe"}` (also `"0"`, `"no"`, `1`, `[False]`) passes `_consent_record`, writes `consent.json`, and calls `create_ivc()` when `create_voice(..., source="clone")` runs.
  - **Reproduced by:** `evals/formal/z3_security_voice.py` (`S1`) · `evals/formal/test_hypothesis_security_voice.py` (5 subtests + end-to-end `create_voice`)

---

## High Priority — Spend Caps & Concurrency Leases

- [x] **B1 — `$0.00` motion budget cap silently becomes `$25.00`**
  - **Location:** `storyboard/motion_jobs.py:92, 162`
  - **Harm:** Python treats `0.0` as falsy (`if max_usd:` / `job.get("max_usd") or env_max_usd()`), so explicitly passing `max_usd=0.0` to forbid spending silently switches the run cap to `env_max_usd()` (`$25.00`).
  - **Counterexample:** Caller calls `create_job(..., max_usd=0.0)` with `PREPRO_MOTION_MAX_USD_PER_RUN=25.0` → stores `job["max_usd"] = 25.0` → `run_job:162` allows up to `$25.00` of spend.
  - **Reproduced by:** `evals/formal/z3_budget_audit.py` (`B1`) · `evals/formal/test_hypothesis_evals.py` (`test_create_job_max_usd_zero_finding`)

- [x] **B2 — Cost-estimator exception bypasses the motion budget cap**
  - **Location:** `storyboard/motion_jobs.py:158-164`
  - **Harm:** When `estimate()` raises an exception before rendering a beat, `next_cost` silently defaults to `0.0`, allowing `render_beat` to execute and exceed `max_usd`.
  - **Counterexample:** `spent=6`, `cap=25`, `actual_beat_cost=20`, `estimate()` raises → `next_cost=0.0` → `6 + 0 <= 25` passes → `render_beat` runs → `spent=26 > 25`.
  - **Reproduced by:** `evals/formal/z3_budget_audit.py` (`B2`)

- [x] **R1 — Active pilot reconciler lease can be stolen**
  - **Location:** `storyboard/review_checkpoint.py:920-929`
  - **Harm:** `acquire_pilot_reconciler_lease` compares stored `acquired_at` against the **caller's** `ttl_seconds` instead of the stored `lease["ttl_seconds"]`, breaking mutual exclusion.
  - **Counterexample:** Run A acquires lease with `ttl_seconds=1800` at `t=0`; at `t=2s` Run B calls `acquire_pilot_reconciler_lease(..., ttl_seconds=1)` → line 923 evaluates `0 >= 2 - 1` (`False`) → Run B steals the active lease.
  - **Reproduced by:** `evals/formal/z3_review_leases.py` (`R1`) · `evals/formal/test_hypothesis_review_leases.py` (`test_reconciler_lease_exclusivity_finding`)

- [x] **R2 — Active pilot generation permits can be prematurely reaped**
  - **Location:** `storyboard/review_checkpoint.py:791-799, 828-847, 869`
  - **Harm:** `_reap_generation_permits` uses the caller's `ttl_seconds` (holders do not store their own TTL), letting another worker evict live permits and exceed `cap`. Additionally, `release_pilot_generation_permit:869` omits `ttl_seconds > 0` validation.
  - **Counterexample:**
    1. Under `cap=1`, Worker A acquires permit (`ttl=1200s`) at `t=0`; at `t=2s` Worker B calls `acquire_pilot_generation_permit(..., ttl_seconds=1)` → Worker A is dropped and Worker B acquires a second live permit.
    2. Calling `release_pilot_generation_permit(..., ttl_seconds=0)` reaps another holder's live permit.
  - **Reproduced by:** `evals/formal/z3_review_leases.py` (`R2`) · `evals/formal/test_hypothesis_review_leases.py` (`test_generation_permit_reap_ttl_isolation_finding`, `test_release_permit_zero_ttl_reaps_active_holder_finding`)

---

## Medium Priority — Continuity, Cast & Motion Logic

- [x] **W1 — `is_continued_scene` ignores `scene_heading`**
  - **Location:** `storyboard/scene_wardrobe.py:33-36`
  - **Harm:** Wardrobe continuity is silently dropped (resetting costume) when only `scene_heading` carries `CONTINUED` or `CONTINUOUS`.
  - **Counterexample:** `is_continued_scene({"id": "seq_02", "scene_heading": "INT. DINER - CONTINUOUS", "tod": "NIGHT"})` returns `False` because `scene_heading` is omitted from the inspected keys (`source_scene_heading`, `scene_heading_base`, `default_scene_heading`).
  - **Reproduced by:** `evals/formal/z3_wardrobe_cast.py` (`W1`) · `evals/formal/test_hypothesis_wardrobe_cast.py` (`test_finding_w1_is_continued_scene_ignores_scene_heading`)

- [x] **W2 — Wardrobe continuity graph edge cases & shallow aliasing**
  - **Location:** `storyboard/scene_wardrobe.py:55, 59-98`
  - **Harm:** Explicit `continued_from_sequence_id` graphs can produce self-locked, split/non-idempotent, or oscillating continuity groups, and mutate shared `wardrobe_kit` dicts via shallow aliasing.
  - **Counterexample:**
    1. Self-parent `s1 -> s1` sets `wardrobe_continued_from='s1'` and locks its own suggested costume.
    2. Forward-parent chain `s1 -> s2 -> s3` (`s3` root) gives `['s2','s3','s3']` on pass 1 and `['s3','s3','s3']` on pass 2 (non-idempotent).
    3. 3-cycle `s1 -> s2 -> s3 -> s1` oscillates `['s2','s3','s2'] <-> ['s3','s2','s3']` on every pass.
    4. `wardrobe_kit` is shallow-aliased between parent, child, and caller input.
  - **Reproduced by:** `evals/formal/z3_wardrobe_cast.py` (`W2`) · `evals/formal/test_hypothesis_wardrobe_cast.py` (`test_finding_w2a_*` .. `test_finding_w2d_*`)

- [x] **W3 (edge case) — Stale try-on plate retained after LLM→manual collapse**
  - **Location:** `storyboard/wardrobe.py:224-229`
  - **Harm:** Reassigning a scene from a `screenplay_llm` item to a matching `manual` item leaves the old LLM try-on image attached and marked `ready` when no manual try-on PNG exists on disk.
  - **Counterexample:** `reconcile_generated_assets` collapses an assigned `screenplay_llm` item onto a `manual` item with the same normalized `garment_description`; `tryon_path='wardrobe/tryons/old_llm.png'` remains with `tryon_status='ready'`.
  - **Reproduced by:** `evals/formal/test_hypothesis_wardrobe_cast.py` (`test_finding_w3_reconcile_clears_stale_tryon_on_collapse`)

- [x] **W5 — Prior scene cast leaks into empty establishing shots**
  - **Location:** `storyboard/codex_prompt_compiler.py:586-589`
  - **Harm:** Establishing beats meant to show only an empty location inherit actors from the previous beat, causing unwanted characters to appear on screen.
  - **Counterexample:** Beat 1 puts `MAYA` (`m`) in `present`; beat 2 is unpopulated establishing (`coverage='establishing'`, `action='Rain falls on the empty neon street.'`, `is_unpopulated_establishing(b2) == True`). Line 586 populates `frame=['m']` from `present`, so line 587 skips its unpopulated-establishing guard and returns `['m']` instead of `[]`.
  - **Reproduced by:** `evals/formal/z3_wardrobe_cast.py` (`W5`) · `evals/formal/test_hypothesis_wardrobe_cast.py` (`test_finding_w5_unpopulated_establishing_after_populated_beat`)

- [x] **M1 — Custom scene headings wiped on legacy sequences**
  - **Location:** `storyboard/prepro_store.py:494-505`
  - **Harm:** Recomputing a project whose sequence record lacks `source_scene_heading` silently reverts the user's custom `scene_heading` back to `default_scene_heading`.
  - **Counterexample:** Legacy sequence has `default_scene_heading="INT. DINER - NIGHT"` and `scene_heading="CUSTOM DINER OPENING"` (no `source_scene_heading`) → `prev_source` falls back to `prev["scene_heading"]` → `custom.upper() != prev_source.upper()` is `False` → overwritten with `"INT. DINER - NIGHT"`.
  - **Reproduced by:** `evals/formal/test_hypothesis_evals.py` (`test_merge_preserve_manual_legacy_missing_source_heading_finding`)

- [x] **V2 — `swap` override lip-syncs off-screen / out-of-frame speakers**
  - **Location:** `storyboard/video_prompt_compiler.py:142-145`
  - **Harm:** Explicit `override="swap"` or scene-wide `default_audio_mode="swap"` instructs the video model to lip-sync lines for speakers who are off-screen (`O.S.`) or absent from the frame (unlike `override="lipsync"`, which safely falls back to `overlay`).
  - **Counterexample:** `MAYA` (language `en`, usable voice) with `speaker_extension="O.S."` (or absent from `character_ids`): `select_audio_mode(..., override="swap")` returns `("swap", "requested")`, bypassing lines 146–149.
  - **Reproduced by:** `evals/formal/z3_motion_routing.py` (`V2`) · `evals/formal/test_hypothesis_motion_routing.py`

- [x] **V4 — `subtitle_window` uses unclamped trims & can exceed clip end**
  - **Location:** `storyboard/motion_edit.py:182` (vs `timeline:220-221`)
  - **Harm:** Subtitles can be scheduled past the end of short or heavily trimmed clips, and disagree with the clamped `trim_in_s` / `trim_out_s` shown in `timeline`.
  - **Counterexample:**
    1. `duration_s=0.3, trim_in_s=0, trim_out_s=0, custom [0, 0.5]` → returns `(0.0, 0.5)`, exceeding `duration_s=0.3`.
    2. `duration_s=4.0, trim_in_s=0, trim_out_s=3.8, custom [0, 4.0]` → returns `(0.0, 0.5)`, exceeding `duration_s - trim_out_s = 0.2`.
    3. `duration_s=4.0, trim_in_s=3.9, trim_out_s=0, auto` → `timeline` clamps `trim_in_s=3.5` (0.5s kept) while `subtitle_window` uses unclamped `3.9` and returns `None`.
  - **Reproduced by:** `evals/formal/z3_motion_routing.py` (`V4`) · `evals/formal/test_hypothesis_motion_routing.py`

- [x] **V5 — Clean plate verification fails open on missing/malformed `faces_intact`**
  - **Location:** `storyboard/clean_plate.py:124`
  - **Harm:** If the vision check omits `faces_intact`, sets it to `None`, or returns a malformed value like `"false"`, `make_clean_plate` accepts `method="masked_edit"` instead of falling back to safe `"crop"`.
  - **Counterexample:** Online mode with `check={"text_present": False}` (or `faces_intact=None` / `"false"`) passes `check.get("faces_intact", True) is not False` and accepts the unverified clean plate.
  - **Reproduced by:** `evals/formal/z3_motion_routing.py` (`V5`) · `evals/formal/test_hypothesis_motion_routing.py`

---

## Low Priority — Input Validation & Edge Cases

- [x] **E1 — `clip_duration` crashes on `NaN` / `inf`**
  - **Location:** `storyboard/video_prompt_compiler.py:51-60`
  - **Harm:** Non-finite `tts_seconds` or `shot["duration_s"]` raises `ValueError` (`NaN`) or `OverflowError` (`inf`) instead of clamping or validating.
  - **Reproduced by:** `evals/formal/test_hypothesis_motion_routing.py`

- [x] **E2 — `clean_edit` accepts Python `bool` as numeric float**
  - **Location:** `storyboard/motion_edit.py:72-80`
  - **Harm:** Passing `True`/`False` for numeric edit fields coerces silently to `1.0`/`0.0` instead of raising `EditError`.
  - **Reproduced by:** `evals/formal/test_hypothesis_motion_routing.py`

- [x] **E3 — `crop_above_band` on `w=1` emits a solid black PNG**
  - **Location:** `storyboard/clean_plate.py:38-41`
  - **Harm:** On `1x10` or `1x1` images, `keep_w`/`keep_h` truncates to `0`, and Pillow silently outputs a black `(0, 0, 0)` image.
  - **Reproduced by:** `evals/formal/test_hypothesis_motion_routing.py`

---

## E2E Discovery — Found by Local Live-Server Test

- [x] **G1 — Non-retryable verification exit skips writing `pending.png`** *(High/Medium — UX & recovery)*
  - **Location:** `storyboard/generation_pipeline.py:1456-1491`
  - **Harm:** When generation produces a valid candidate image and verification exits early with a `non_retry_reason` (e.g., `verifier_offline`, `verifier_unavailable`, or `likeness_reference_missing`), the UI/report claims `pending_review=True` and sets `shot["status"] = "pending_review"`, but `pending.png` is never written to disk—leaving `pending_url` missing and `generation_checkpoint.json` reporting `state="missing"`.
  - **Counterexample:**
    1. Run `POST /api/prepro/generate` with `SCRIPTBOX_OFFLINE=1` (produces `shots/beat_001/candidates/attempt_1.png`, verifier returns `status="offline"`).
    2. Line 1459 sets `s["status"] = "pending_review"` and executes `break`.
    3. Line 1478 checks `not any(s.get("id") == shot_id and s.get("status") in ("accepted", "pending_review") for s in shots)`, which is now `False`, so `atomic_bytes(pending, last_bytes)` at line 1488 never executes.
    4. Response has `accepted=False`, `pending_review=True`, no `pending_url`, and checkpoint shows `state="missing"`.
  - **Reproduced by:** `evals/e2e/test_e2e_local.py` (`test_06_generate_stills_and_cost_audit`)

- [x] **G2 — Missing `ffmpeg` triggers unhandled HTTP 500 on animatic assemble** *(Low — error handling)*
  - **Location:** `storyboard/routes.py:2120`
  - **Harm:** Unlike `mode="motion"` (which catches `MediaError`/`MotionError` and returns HTTP 400), animatic `stitch_frames(...)` does not catch a missing `ffmpeg` error, returning a plain-text HTTP `500 Internal Server Error` with no actionable message telling the user to install `ffmpeg`.
  - **Reproduced by:** `evals/e2e/test_e2e_local.py` (`test_08_voice_motion_estimate_timeline_and_assemble_probe`)
