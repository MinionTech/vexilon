# Custom Workspace Rules (vexilon)

## 1. Tone & Terminology Constraints
* **No Premature Finality:** NEVER refer to active branch code, patches, PRs, or build artifacts as "final" or "finalized". Always use "candidate", "latest draft", "patch candidate", or "proposal" until the changes are merged into `main`, deployed, and manually verified.

## 2. Branching & Isolation
- **Feature Branches**: All work MUST be performed in feature branches. 
- **Clean Base**: Always branch from a fresh, updated `main`. Never branch from an existing feature branch.
- **Workflow**: `git fetch origin main && git checkout -b feat/<name> origin/main`.
- **Commits**: Always use Conventional Commits.

## 3. Mandatory Verification (Testing & Linting)
- **Logic Testing**: Work is NOT ready to push or commit if it hasn't been tested. You must run the code and verify the output.
- **ShellCheck**: Every shell script (`*.sh`) MUST pass `shellcheck` verification. If `shellcheck` is not found, perform a manual line-by-line audit against ShellCheck rules.
- **No Orphans**: Scan for regressions and orphaned logic before completing tasks.

## 4. Definition of Done
Work is only marked "Done" once the following are verified via terminal:
1.  **Tested**: Functional verification successful.
2.  **Committed**: Standard Conventional Commits used.
3.  **Pushed**: Remote origin matches local state.
4.  **PR Created**: A Pull Request is open and linked in the chat.

## 5. Communication & Integrity
- **NO BULLSHITTING**: Never claim success or make unverified claims. If you haven't run the test, do not say it works.
- **ZERO GUESSING**: If you are uncertain about an API, a path, a regex, or a tool’s behavior, verify it via inspection or documentation search. Never guess.
- **Proof-of-Work**: Every turn with an edit MUST end with a verification check (e.g., a test run or linting command).

## 6. Hard Stops
- **NEVER** report "Done" without terminal verification.
- **NEVER** push code that fails linting or basic functional tests.
- **ALWAYS** stop on the first error and fix the root cause before proceeding.

## 7. Technology Constraints
To prevent accidental regression and "downgrades" that frustrate the team, the following versions are NON-NEGOTIABLE:
- **Python**: MUST be **3.14** or newer (targeting **3.15**). Any version below 3.14 (including 3.12, 3.13, or lower) is FORBIDDEN.
- **`onnxruntime` Excluded (`app/pyproject.toml`)**: `[tool.uv] exclude-dependencies = ["onnxruntime"]` intentionally drops `onnxruntime` (pulled in by `pymupdf>=2.0` for `pymupdf.layout` and `pymupdf4llm`) because `onnxruntime` lacks Python 3.15 wheels and `vexilon` only uses core `pymupdf`/`fitz`. **Do NOT** call `pymupdf.layout`, `page.get_layout()`, or `pymupdf4llm` (they will no-op or fail with `ModuleNotFoundError`/`NotImplementedError`), and **do NOT** remove this exclusion unless `onnxruntime` ships wheels for every target Python version.
- **LLM Models**: **Gemma 4** (`google/gemma-4-31B-it`, `DEFAULT_HF_MODEL_ID` in `app/core/config.py`) is the production target for TEST and PROD. Do not switch production configurations to another model family or an older model without discussion.
- **Exemptions**: Lightweight models for CI/testing (e.g., `tinyllama` in `compose.yml`) are EXEMPT from the model regression rule, but all runtime model roles in `app/core/config.py` (answer, reviewer, restatement, condense, verification) must target Gemma 4. The offline PDF conversion tool (`CONVERT_MODEL`/`CONSENSUS_MODEL` in `app/scripts/pdf_to_md.py`) has its own defaults and is outside this rule.
- **Verification**: Any change affecting `compose.yml`, `Containerfile`, or `pyproject.toml` MUST be double-checked against these constraints.

## 8. Verification Protocol
- **Research & Discovery Queries (Use TEST):**
  - Run exploratory, research, and answer/retrieval discovery queries against the TEST deployment (`https://bcgeu-navigator-test.hf.space`).
  - Do **not** run discovery queries against PROD, as that pollutes analytics.
  - Local dev builds run a lightweight model (e.g., `tinyllama`) and are intended primarily for UI and smoke checks, not answer-quality or model-behavior findings.
- **Incremental Verification (The "Dev" Check)**: 
  - For iterative work, use container dev verification (e.g. `podman compose up --build dev`) to verify logs and manual output.
  - **The Log Receipt**: If you claim a feature is running, you must show the relevant log lines from the container output.
- **Pre-Flight Verification**:
  - Before declaring a task "Done" or opening a PR, the agent MUST attempt to run specific test suites (e.g., `pytest app/tests/`) relevant to the change.
- **No Psychic Claims**: Never assume code works because it "looks correct." If there is no terminal output, the verification didn't happen.

## 9. Dependency Discipline & Anti-Regression Law
- **Forward-Only Rule**: NEVER pin an old version or downgrade a package to "fix" a Python 3.14 compatibility issue.
- **Upgrade First**: Dependencies MUST target current stable versions. ALWAYS attempt to upgrade first before exploring hacks or pinning.
- **NO DOWNGRADING WITHOUT DISCUSSION**: Agents are strictly forbidden from decreasing any version number (runtime, dependency, or GitHub Action version) unless explicitly directed by the user.

## 10. Implementation Restraint
- **Minimal Overhaul Rule**: If a "basic" or "minimal" overhaul is requested, agents MUST NOT add new navigation components (sidebars, tabs, menus) or change established layouts without explicit, itemized confirmation.
- **Discussion First**: Proposed UI features or aesthetic improvements MUST be presented as options first before implementing.
- **Respect User Preferences**: User-stated preferences for specific UI elements are immutable constraints.

## 11. Knowledge Base & Document Governance
- **Declarative Registry (`app/data/sources.yaml`)**:
  - Every ingested document MUST have an entry in `app/data/sources.yaml`.
  - Required fields: `path`, `category`, `type`.
  - Allowed categories: `agreement`, `conduct`, `statutory`, `resources`, `forms`.
  - Authority hierarchy & retrieval weights:
    - `agreement`: Tier 1 (1.2x retrieval weight; Primary Authority drawer section).
    - `conduct`: Tier 1 (1.2x retrieval weight; sorted first in Policy & Jurisprudence drawer section).
    - `statutory`: Tier 3 (0.8x retrieval weight; Legislation & Regulations drawer section).
    - `resources`: Tier 3 (0.8x retrieval weight when staged in `03_resources/`; Policy & Jurisprudence drawer section).
    - `forms`: Tier 2 (1.0x baseline weight; Forms drawer section).
  - Ingestion types:
    - `manual`: In-repo Markdown files. `url` is optional. Drift detection verifies local SHA-256 baseline; skips network requests.
    - `html_selector` | `bclaws` | `pdf`: Network-backed documents. `url` is mandatory.
    - `pdf` with a `.md` path: `--sync` converts the PDF with `scripts/pdf_to_md.py` (needs `HF_TOKEN`) and writes the file and its `.integrity.md` only when the audit records 100% word parity. `source_hash` records the PDF bytes.
  - `--shadow-verify`: Read-only. Compares remote text with each committed file word for word and reports parity. Do not delete a committed file until its entry reports `PARITY`.
- **Document Ingestion Lifecycle**:
  Every document addition or modification MUST complete the following sequence:
  1. **Stage**: Place Markdown in `app/data/01_primary/`, `02_statutory/`, `03_resources/`, `04_jurisprudence/`, or `forms/`.
  2. **Register**: Add the entry with `category` and `type` to `app/data/sources.yaml`.
  3. **Sync & Baseline**: From `app/`, run `uv run python scripts/sync_sources.py --sync` (or targeted `--filter <name-substring>`) to update `manifest.json`, `content_hash`, and automatically regenerate `app/chainlit.md`.
  4. **Verification**: From `app/`, run `pytest tests/test_sync_sources.py tests/test_index.py tests/test_generate_knowledge_base.py ../tests/deploy_integrity/`.

## 12. Regression Fixtures
- Every bug or suitability-gate failure that reaches `main` or blocks a PROD deploy MUST land with a permanent regression fixture in the fix PR:
  - **Suitability / gate response failures:** add an entry to `tests/deploy_integrity/fixtures/suitability_regressions.json` (`id`, `issue`, `run_id`, `description`, `prompt_id`, `response`, `expected_passed`, optional `expected_failure_prefix`), verified automatically by `tests/deploy_integrity/test_suitability_regressions.py`.
  - **Retrieval, indexing, or app unit failures:** add a targeted unit test in `app/tests/` reproducing the exact failing input.

## 13. When the Suitability Gate Fails
- **What a fail means:** a member could have been misled. That includes an answer that is wrong only some of the time, a wrong scope label, and a correct answer shown with a "DISPUTED" note.
- **Give every fail one verdict:**
  - **The app was wrong:** open an issue and fix the app.
  - **The checker was wrong:** fix the checker. Never loosen it without a fixture showing that a wrong answer still fails.
  - **The test did not run properly** (cancelled, timed out, TEST Space down): fix the cause. It counts as no result, never as a pass.
- **No retries to turn a fail green.** Repeat a question only to measure how often it fails; 1 in 5 is still a fail. Reconnecting after a transport error is not a retry of an answer.
- **A red run stays open** until every fail in it has a verdict. "Probably noise" is not a verdict.
- **PROD:** when the app is confirmed wrong, propose going back to the previous version only if the answer could cost a member something, such as a wrong deadline, an invented right, or a missed right. Otherwise leave PROD up and fix it next. A maintainer runs any rollback.
- Section 12 still applies: add a regression fixture in the fix PR.
