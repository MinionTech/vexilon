# Agreement Navigator

AI chatbot built to empower BCGEU union stewards with instant, cited answers from a broad library
of labour law and contract documents.

> [!IMPORTANT]
> **Agreement Navigator is NOT a replacement for your Staff Representative.** It is a research tool
> designed to help you find contract language and legal context quickly. Always verify
> important findings with your steward team or union leadership.

---

## Knowledge Base

Agreement Navigator dynamically ingests collective agreements and statutory/procedural resource documents. By default, the retrieval pipeline is optimized to prioritize primary collective agreements, using statutes, statutory codes, and organizational manuals to provide secondary legal and operational context.

For the active list of source texts and regulatory documents loaded into this instance, refer to the files organized under the `app/data/` directories.

### Adding or Updating Documents

Agreement Navigator indexes **Markdown files** (`.md`), not PDFs. PDFs are kept only for the "Download Original" links in the UI.

Add or replace Markdown files in `app/data/` using the naming convention:

| Category | Path | Use case |
|---|---|---|
| `primary` | `01_primary/` | The Main Agreement and specific Component agreements |
| `statutory` | `02_statutory/` | Provincial or Federal laws (ESA, Labour Code) |
| `resources` | `03_resources/` | Steward manuals, ethics guides, "How-to" docs |
| `jurisprudence` | `04_jurisprudence/` | Arbitration awards and case precedents |

---

## Deployment Status

Agreement Navigator is deployed as a container. We maintain two environments for
deployments.

- **TEST**: https://bcgeu-navigator-test.hf.space

- **PROD**: https://bcgeu-navigator.hf.space

## Quick Start

### Prerequisites
- **Podman** (or Docker)
- **Podman Compose** (or Docker Compose)
- **Python 3.12+** (for local script execution)

### Container Orchestration

Agreement Navigator is fully configured for container execution. You can spin up development, testing, and staging environments directly from the repository root using native Compose commands.

Exposed services (run from the repository root):
- **Boot Local Development**: `podman compose up dev`
- **Graceful Tear Down**: `podman compose down`
- **Run Full Containerized Test Suite**: `podman compose up --exit-code-from test-everything test-everything`
- **Build Container Images**: `podman compose build`

---

### Running the Application Natively

**1. Local Development (Zero-Config)**
This is the default mode. It starts a local **Ollama** instance, pulls the required model weights, and launches the app with hot-reload. No API keys or tokens are required.

```bash
podman compose up --build dev
```

> [!NOTE]
> **Performance:** Local LLM execution speed depends on your CPU/GPU. The first run will be slower as it pulls the model weights defined in `app/main.py`.

**2. Production / Cloud Simulation**
Uses the **Hugging Face Inference API** for high-speed "Flash" responses. Requires an internet connection and a valid token. This simulates the exact environment of the Hugging Face Space.

```bash
# Add your HF_TOKEN to .env or export it
export HF_TOKEN=your_token_here
podman compose up --build staging
```

> [!TIP]
> Using `--no-deps` prevents the local Ollama services from starting, allowing for an instant cloud-connected session.

The container uses a multi-stage build and pre-indexes the agreement at build time for zero-downtime startup.

---

## Using the Assistant

The app is ready immediately on page load — no dropdown, no Load button.

1. Type a question in the input field and press **Enter** or tap **Send**
2. Or click one of the suggested question chips on the welcome screen
3. Responses include a plain-language explanation followed by verbatim quotes with citations
4. Agreement Navigator uses a single **Lookup** mode, with **Grievance Builder** as an in-chat workflow:
   - **Lookup**: Standard research mode for finding specific clauses, including doctrinal logic checks (Millhaven, OHS, WCA).
   - **Grievance Builder:** In-chat workflow started from the welcome-screen starter or by asking to start it. Wizard intake with downloadable, editable partially filled BCGEU PDF forms (A/B/C) plus analysis. After a failed draft, facts are kept—use **retry draft**, **restart**, or **exit wizard**.

> **Note:** Informational purposes only. Consult your BCGEU representative or a legal advisor as appropriate.

---

## Multi-Perspective Retrieval

To ensure follow-up questions work reliably (e.g., "What about for part-time?"), Agreement Navigator uses a **Multi-Perspective Context** pattern:

1. **Query Condensing**: A fast LLM pass reconstructs the user's intent into a standalone search query based on conversation history.
2. **Perspective Generation**: For complex queries, the system generates 3 different search angles (legal, procedural, factual) to ensure maximum retrieval coverage.
3. **Multi-Perspective Search**: The FAISS index is searched using all generated queries, and the results are ranked and deduplicated.

## Forensic Integrity Pipeline

To ensure the AI never "hallucinates" contract language, we use a forensic conversion pipeline:

1. **Precision Extraction**: PDFs are converted to Markdown using `app/scripts/pdf_to_md.py` via **PyMuPDF**.
2. **Dual-Pass Verification**: The converter uses two different LLM passes to verify structural integrity.
3. **Word Fingerprinting**: We verify that every substantive word in the Markdown exists in the original PDF.

```bash
# Convert a new PDF to high-integrity Markdown
python app/scripts/pdf_to_md.py path/to/document.pdf
```

---

## Security & Reliability

### Rate Limiting & Abuse Prevention

To prevent API abuse and ensure high service availability, the application implements active IP-based rate limiting. Tiered request limits are applied per minute and per hour. When limits are exceeded, the API returns user-friendly rate-limit warning cards with retry-duration indicators.

### Input Sanitization & Jailbreak Protection

Input sanitization safeguards the LLM context from prompt injection attacks and malicious overrides. The security engine dynamically checks and filters user inputs for maximum length constraints and known system instruction override patterns to prevent jailbreaking, adversarial roleplaying, or instruction leakage.

### Privacy & Data Retention

Agreement Navigator is a "content-blind" application designed for maximum privacy and to support compliance with the British Columbia **Personal Information Protection Act (PIPA)**.

- **Ephemeral Conversations**: Chats are tied only to your current browser session and are permanently deleted upon refresh or closure.
- **Surgical Query Masking**: We log the occurrence of queries (including technical metadata like word/character counts) to monitor system health, but the **actual content** of user messages and bot responses is never logged.
- **Anonymized Metrics**: We only track non-sensitive technical metadata to monitor system performance and rate-limiting compliance.

For full technical disclosure and mapping to the 10 PIPA Fair Information Principles, see [PRIVACY.md](./PRIVACY.md). Aggregate cookieless visitor counts are publicly viewable on the [GoatCounter analytics dashboard](https://vexilon.goatcounter.com).

For a plain-language overview of who uses Agreement Navigator, where its information comes from, and how surrounding organizations interact with it, see the [Ecosystem Map](./docs/ECOSYSTEM_MAP.md).

---

## Hugging Face Spaces Deployment

The Space runs as **`sdk: docker`** in production — the deploy script pushes a stub
`Dockerfile` pointing to the pre-built container image on `ghcr.io/miniontech/vexilon/agnav`.
The FAISS index is already baked into that image (built via the `Containerfile` `RUN` step),
so the Space starts instantly.

### Automated deploy (GitHub Actions)

The deployment process ([`.github/workflows/merge.yml`](.github/workflows/merge.yml)) pushes a stub `Dockerfile` to
the HF Space.

- **TEST:** Every push to `main` deploys to the `bcgeu/navigator-test` Space and verifies `/api/health`.
- **PROD:** Upon successful verification on TEST, the exact verified image is automatically promoted to the `bcgeu/navigator` Space.

**Required GitHub Environment secrets and variables:**

| Name | Type | Where | Purpose |
|---|---|---|---|
| `HF_TOKEN` | Environment secret | `test` and `prod` | Deploy image and apply Space settings via the Hugging Face API |
| `GOATCOUNTER_CODE` | Environment variable (not a Secret) | `prod` (required), `test` (optional) | GoatCounter subdomain code (for example `vexilon`). Omit on `test` to keep analytics off on `navigator-test`. |

Common Space defaults live in [`.github/space.toml`](.github/space.toml), with per-environment overrides passed on the command line in [`.github/workflows/merge.yml`](.github/workflows/merge.yml). On each deploy, [`.github/scripts/apply_space_settings.py`](.github/scripts/apply_space_settings.py) syncs those settings and GitHub Environment variables (`toJSON(vars)`) onto `bcgeu/navigator-test` or `bcgeu/navigator`. It does not delete undeclared Space variables or secrets. A missing required variable (`GOATCOUNTER_CODE` on `prod`) or a Hugging Face API failure fails the deploy.

### One-time setup

Do this before the first deploy:

1. **Hugging Face Spaces & runtime LLM secret.** Create the `bcgeu/navigator-test` and `bcgeu/navigator` Docker Spaces on huggingface.co, and add each Space's runtime `HF_TOKEN` secret in Space Settings (used by the running app for `router.huggingface.co`; `apply_space_settings.py` leaves undeclared Space secrets untouched).
2. **GitHub Environments & deploy `HF_TOKEN`.** Create the [test](https://github.com/MinionTech/vexilon/settings/environments/test) and [prod](https://github.com/MinionTech/vexilon/settings/environments/prod) GitHub Environments and set `HF_TOKEN` as an Environment **secret** on both. The token must belong to a `bcgeu` org member with **Read and Write** access to those Spaces (a fine-grained token for those Spaces or a classic `write` token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)).
3. **Analytics (`GOATCOUNTER_CODE`).** On the [prod](https://github.com/MinionTech/vexilon/settings/environments/prod) Environment, add a **variable** (not a Secret) named `GOATCOUNTER_CODE` set to your GoatCounter subdomain code only (for example `vexilon`):
   ```bash
   gh variable set GOATCOUNTER_CODE --env prod --body "vexilon"
   ```
   Leave `GOATCOUNTER_CODE` unset on `test` so test traffic is not counted. Locally, `compose.yml` passes `GOATCOUNTER_CODE` through with an empty default.
4. **Org membership and billing** stay on huggingface.co and are not managed by this repo.

Space settings and GitHub Environment variables changed by hand on the Space will be overwritten on the next deploy.

---

## White-Label Customization

Fork users can customize the application branding by setting environment variables in a `.env` file:

```bash
# .env
AGNAV_APP_NAME=My Custom Assistant
AGNAV_APP_DESCRIPTION=Custom Description Here
AGNAV_WELCOME_TITLE=My Custom Title
```

| Variable | Default | Description |
|---|---|---|
| `AGNAV_APP_NAME` | `BCGEU Navigator` | Application name (UI header, system prompt header) |
| `AGNAV_APP_DESCRIPTION` | `BCGEU Agreement Navigator` | Application description (UI subtitle) |
| `AGNAV_WELCOME_TITLE` | `BCGEU Navigator` | Welcome screen title (primary visual branding) |

---

## Running Tests

Agreement Navigator features a strict **Quality Gate** deployment pattern—all automated unit and integration tests must pass to verify the application's integrity before local or staging environments boot.

### Commands

```bash
# Run unit tests only — fast, safe locally
uv run pytest app/tests/ --ignore=app/tests/integration --ignore=app/tests/e2e --ignore=app/scripts/smoke_multi.py

# Run containerized unit tests (Mocked, zero-AI)
podman compose up --build --exit-code-from test-unit test-unit

# Run model integration tests (FAISS + Embedding Model)
podman compose up --build --exit-code-from test-integration-model test-integration-model

# Run app integration tests (Functional RAG flow)
podman compose up --build --exit-code-from test-integration-app test-integration-app

# Run UI end-to-end tests (Playwright + Chromium against app-ci)
podman compose up --build --abort-on-container-exit --exit-code-from test-ui-e2e test-ui-e2e

# Verify everything at once (The "Grand Slam") and launch the dev app if successful
podman compose up --build --exit-code-from test-everything test-everything && podman compose up dev
```

### Compare answers with PROD

```bash
podman compose --profile twin up twin-eval
```

This pulls the image PROD runs, builds your working copy, asks both the full suitability suite (72 questions, three passes) and prints their pass rates side by side. Press Ctrl-C when it finishes. Set `HF_TOKEN` in your shell first: a run costs about $0.86 in Hugging Face credits.

- `TWIN_DRY_RUN=1` tries the setup for free, with synthetic answers.
- `TWIN_RUNS=1` asks one pass, about $0.29. One pass can't tell a small difference from luck.
- To test a setting, change its default in your working copy.
- The table and every answer are saved in `.tmp/twin/`.

# Compare a retrieval setting with the default
AGNAV_TOP_K=10 podman compose --profile twin run --rm --build twin-eval

# Compare your working copy (arm a) with main (arm b)
git worktree add .tmp/main origin/main
podman build --target runner -t vexilon:main .tmp/main/app
TWIN_B_IMAGE=vexilon:main podman compose --profile twin run --rm --build twin-eval

# Try the setup for free, with synthetic answers
TWIN_DRY_RUN=1 AGNAV_TOP_K=10 podman compose --profile twin run --rm --build twin-eval

# Stop the two copies afterwards
podman compose --profile twin rm -sf twin-a twin-b
```

- To compare with a newer `main` later, first run `git worktree remove .tmp/main`.
- `TWIN_RUNS` sets the number of passes, 1 to 9. One pass can't tell a small difference from luck.
- Arm b can change `AGNAV_TOP_K` and `AGNAV_RRF_K`, or use another image with `TWIN_B_IMAGE`.
- The table and every answer are saved in `.tmp/twin/`.

See [app/docs/E2E_TESTING.md](./app/docs/E2E_TESTING.md) for Playwright suite details,
CI job ownership (`test-ui-e2e` in `.github/workflows/pr.yml`), and local troubleshooting.

---

## Contributing

We encourage contributions to Agreement Navigator via **pull requests**. 

- **Workflow**: Create a branch from `main`, commit your changes, and submit a PR.
- **Merge**: PRs are evaluated by the maintainers and are typically squash-merged to `main`.
- **Licensing**: By contributing, you grant all users the right to use, modify, and distribute your contributions under the terms of the [GNU GPLv3 License](./LICENSE).

---

*Agreement Navigator — Empowering Stewards through Forensic RAG.*
