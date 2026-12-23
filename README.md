# ScriptBox

[![License: MIT](https://img.shields.io/badge/License-MIT-0b5f63.svg)](./LICENSE)

**Turn a screenplay into a verified storyboard.**

ScriptBox is a local web app that takes a script you write or import and boards it beat by beat: scenes, cast likenesses, wardrobe continuity, stills, pixel checks, and video cuts. Language models help with staging details the script leaves open, without rewriting your script, swapping actor faces, or approving frames on their own.

- **Homepage & overview:** [Homepage](static/landing.html) (served at `/landing`)
- **Deep dives:** [Architecture](docs/ARCHITECTURE.html) · [System & API](docs/CODE_MAP.html) · [Run & deploy](docs/DEPLOYMENT.html) · [Contributing](CONTRIBUTING.md)

![ScriptBox screenplay editor beside live formatted PDF preview](docs/readme-assets/editor-with-preview.png)

---

## Start here

| Who you are | Jump to |
|-------------|---------|
| **Filmmaker, writer, director, producer** | [For filmmakers](#for-filmmakers) |
| **Engineer building agentic systems** | [For engineers](#for-engineers) |
| **Setting up the app locally** | [Quick start](#quick-start) · [Model & API keys](#model--api-keys) |

---

## For filmmakers

No coding required. Start the studio once (or ask someone to start it for you) and work in the browser. Your scripts, cast photos, and generated frames stay on your machine.

1. **Write or import** — write in standard format with live PDF preview, or import a screenplay PDF you own. The text is not rewritten.
2. **Review scenes & beats** — one visual moment per frame: an action beat or a spoken line. Parentheticals guide expression and delivery instead of creating extra stills.
3. **Cast the faces** — attach one portrait per character. Later frames are checked against that photo so characters stay recognizable across scenes.
4. **Set the movie look** — describe the mood or pick reference frames. ScriptBox turns lighting and color into text notes so reference actors do not replace your cast.
5. **Lock the wardrobe** — plan costumes once for the film, carry them across `CONTINUED` scenes, and create virtual try-ons on demand. Opening this step never spends credits.
6. **Generate frames** — each missing beat is planned, rendered, and checked against cast, wardrobe, action, and props.
7. **Review & note** — approve stills or flag specific defects in the review board (`/feedback` or Step 7). Critical defects get one targeted repair; unresolved frames wait for your review while the rest of the scene continues.
8. **Assemble a cut** — export a timed animatic from accepted stills, or add consented character voices and motion clips.

> **Privacy:** Everything lives locally under `drafts/` (gitignored). Import only scripts and likeness photos you have the right to use.

---

## For engineers

Rather than sending a whole script to one model and hoping for usable images, ScriptBox keeps script parsing, beat planning, reference selection, and image verification in separate steps:

```text
screenplay PDF/draft ──▶ story analysis ──▶ deterministic breakdown
        ──▶ per-beat plan ──▶ structured prompt brief
        ──▶ image provider ──▶ vision check ──▶ targeted repair or human review
```

### Agentic engineering patterns

| Pattern | How ScriptBox implements it |
|---------|-----------------------------|
| **Bounded generator–verifier–repair loop** | Each beat runs a capped inner loop (`generate → vision critic → targeted edit or fresh retry`, default 2 attempts, max 5) inside an outer human-in-the-loop review loop (`/feedback`). |
| **Context engineering & structured retrieval** | Instead of fuzzy vector-DB RAG, each beat pulls a deterministic context window: current beat, adjacent beats, exact cast/wardrobe/physics locks, and scored, allow-listed accepted frames (`PREPRO_MAX_IMAGE_REFS`). |
| **Strict structured outputs & local grounding** | Story analysis, per-beat planning, and vision verification enforce strict JSON Schema (`response_format: json_schema`). Local Python validation drops hallucinated character IDs, invalid cues, or unknown references. |
| **Prompt compilation & rules-as-data** | Versioned JSON playbooks + local project overlays + the validated beat plan compile into a sectioned brief with explicit multimodal reference slots (`Image 1..N`) and look-still-to-text distillation. |
| **Content-hash & provider prompt caching** | Beat plans cache locally by `SHA-256(model, system prompt, context)` and story packs by script hash ($0 on unchanged recomputes). Stable prefixes support API prompt caching, and the cost ledger prices `cached_tokens` separately. |
| **Model routing, guardrails & spend caps** | Multi-provider fallback (`OpenAI → Grok → Pollinations → Cursor`), hard stop on moderation (never routes around safety blocks), fail-closed cost ledger, and per-run USD caps on video jobs. |
| **Observability & offline evals** | Append-only fsynced cost ledger, per-attempt SHA-256 receipts, opt-in stage dumps (`SCRIPTBOX_EXECUTION_DUMPS=1`), and 379 offline unit tests on a fictional demo fixture. |

See [Architecture](docs/ARCHITECTURE.html) for system diagrams and [System & API](docs/CODE_MAP.html) for the full HTTP API and technology stack.

---

## Quick start

**Prerequisites:** Python **3.10+**. Install [ffmpeg](https://ffmpeg.org/) if you want video assembly or YouTube look-frame extraction (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Debian/Ubuntu).

```bash
git clone git@github.com:santoshimz/screenwriting-tool.git
cd screenwriting-tool

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

cp .env.example .env               # optional: add keys (gitignored, never committed)
python server.py
```

> If `python` or `pip` in your shell still points outside the virtualenv, run `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python server.py` from the repo root.

Open **http://127.0.0.1:8765/**.

| URL | Purpose |
|-----|---------|
| `/` | Project library & new-project setup |
| `/edit?p=<project-id>` | Screenplay editor, versions & live PDF preview |
| `/prepro?p=<project-id>` | 8-step storyboard & video studio |
| `/feedback?p=<project-id>` | Scene-by-scene still review & repair brief export |
| `/landing` | Overview homepage (filmmakers & agent builders) |
| `/guides/ARCHITECTURE.html` | Architecture, code map (`CODE_MAP.html`), deploy (`DEPLOYMENT.html`) |
| `/healthz` | Liveness probe |

**Try everything free (offline dry run):** Screenwriting and PDF export work with an empty `.env`. To walk the entire storyboard and video pipeline with zero API calls or spend, set `SCRIPTBOX_OFFLINE=1` in `.env` and restart.

---

## Model & API keys

Copy `.env.example` to `.env` and add only the keys you need. ScriptBox reads `.env` from this project root only and never records credentials in logs, receipts, or audits.

| Capability | Env variable(s) | Without it |
|------------|-----------------|------------|
| Stills, vision verification, story analysis, beat planning, wardrobe analysis, look descriptions | `OPENAI_API_KEY` | Deterministic breakdown still runs; use `SCRIPTBOX_OFFLINE=1` for local placeholder stills. |
| Secondary image provider (Grok Imagine) | `XAI_API_KEY` | Auto chain skips Grok and falls back to Pollinations. |
| Cast → Find images (Google Programmable Search) | `GOOGLE_CSE_API_KEY`, `GOOGLE_CSE_CX` | Upload character portraits directly. |
| Character voices (clone, design, TTS, voice changer) | `ELEVENLABS_API_KEY` | Stills and animatics are unaffected; motion clips stay ambient or native. |
| Image-to-video motion clips (Seedance 2.5) | `ARK_API_KEY` | Assemble timed animatics from stills with ffmpeg. |
| Public hosting login gate (12+ chars) | `SCRIPTBOX_AUTH_PASSWORD` | Leave blank locally; **required** when hosted on Railway or with `SCRIPTBOX_REQUIRE_AUTH=1`. |

### How "Auto" image generation works

By default, Step 6 (**Generate**) uses **Auto** (`PREPRO_IMAGE_FALLBACK_CHAIN=openai,grok,pollinations,cursor`):

1. **OpenAI (`OPENAI_API_KEY`)** — tried first; supports reference images (cast faces, wardrobe try-ons, continuity frames).
2. **Grok / xAI (`XAI_API_KEY`)** — used only if OpenAI is not configured, out of credits, or errors (text-to-image only).
3. **Pollinations (free, no key)** — public text-to-image fallback so you can still get rough frames without paid image keys (no face/wardrobe reference inputs).
4. **Cursor handoff (local only)** — queues a job for a local Cursor agent if every HTTP provider fails (disable on servers by setting `PREPRO_IMAGE_FALLBACK_CHAIN=openai,grok,pollinations`).

Safety-moderated requests stop immediately and are never routed around to another provider.

### Tuning models & pipeline flags

Defaults live in [`.env.example`](.env.example). Common overrides:

```dotenv
OPENAI_IMAGE_MODEL=gpt-image-2.5-sunburst
OPENAI_STORYBOARD_PLANNER_MODEL=gpt-5.6-terra
OPENAI_VERIFY_MODEL=gpt-4o-mini

# Optional toggles
PREPRO_LLM_STORYBOARD_PLANNER=0    # rule-only beat planning
PREPRO_STORY_ANALYSIS_LLM=0        # heuristic-only story pack
PREPRO_IMAGE_FALLBACK_CHAIN=openai,grok,pollinations  # recommended for hosted deploys
SCRIPTBOX_OFFLINE=1                # zero-credit dry run
SCRIPTBOX_EXECUTION_DUMPS=1        # dump per-stage inputs/outputs locally (never on a shared host)
```

Full configuration, Docker, and Railway instructions are in [docs/DEPLOYMENT.html](docs/DEPLOYMENT.html).

---

## Gemini and storyboard continuity

Set `GEMINI_API_KEY` in your local environment. Keep credentials out of git.
Select Gemini in the Generate panel or set `PREPRO_DEFAULT_IMAGE_PROVIDER=gemini`.
Use `PREPRO_LLM_PROVIDER=gemini` for planning and verification. In auto mode
the text client prefers OpenAI when both keys are available. See `.env.example`
for the image fallback order and model defaults. Fallback calls can incur charges.

- `GEMINI_IMAGE_MODEL` and `GEMINI_IMAGE_ASPECT_RATIO` control still generation.
- `GEMINI_VERIFY_MODEL` controls still and sequence verification. Sequence reviews
  with a vision request create a separate cost audit run and return `audit_run_id`.
- `GEMINI_PLANNER_MODEL` overrides the planner model. Estimated costs depend
  on the configured pricing table and available provider usage data.

Select **Generate anchors first** to render establishing shots and continuity
milestones before the other missing shots in the selected scene. Leave it off
for script order. Python callers can use `generate_batch(..., two_wave=True)`.
An empty list selects nothing. Omitting the list selects the whole project.

For local checks, install `hypothesis`, `z3-solver` and `httpx` alongside the
requirements. Run `python -m unittest evals.e2e.test_e2e_local` for the offline
workflow and `python evals/formal/run_evals.py --check-mutations` for the
formal evaluations. Mutation checks deliberately reintroduce faults in the
models and fail if the checks cannot detect them. The original findings in
`evals/formal/FINDINGS.md` describe the baseline commit.

## Top-level layout

Plain Python, JSON playbooks, and vanilla HTML/CSS/JS — no database and no frontend build step.

| Directory | Owns |
|-----------|------|
| `writing/` | Screenplay PDF import, element-type review, draft versions, PDF export, editor UI |
| `storyboard/` | Story analysis, breakdown, wardrobe, look capture, beat planning, generation, verification, review board, voices, motion, playbooks, studio UI |
| `static/` | Shared studio stylesheet and overview homepage |
| `docs/` | Architecture, system & API reference, deployment guide, fictional demo screenshot |
| `tests/` | Offline `unittest` suite using a fictional demo fixture |

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

All 379 tests run offline with patched providers and a fictional demo fixture (*The Midnight Run*).

## Contributing & privacy hygiene

Contributions from both **filmmakers** (UX feedback, shot-vocabulary notes, edge-case bug reports) and **engineers** (importers, playbooks, providers, tests) are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

Never commit `.env`, API keys, private project data, real screenplays, voice samples, or generated media. All docs and tests use the fictional short *The Midnight Run*.

## Deploy & license

Ships with Docker and Railway configuration (single worker, persistent `/data` volume, mandatory `SCRIPTBOX_AUTH_PASSWORD`). See [Run & deploy](docs/DEPLOYMENT.html).

Released under the [MIT License](LICENSE). Dependencies: [THIRD_PARTY.md](THIRD_PARTY.md) · Security: [SECURITY.md](SECURITY.md) · Conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
