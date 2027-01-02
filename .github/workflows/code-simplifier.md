---
name: Code Simplifier
description: Analyzes recently modified Python code under app/ and opens a pull request with behavior-preserving simplifications
engine: claude
runs-on: ubuntu-26.04

on:
  workflow_dispatch:

permissions:
  contents: read
  issues: read
  pull-requests: read

network:
  allowed:
    - defaults
    - python

safe-outputs:
  runs-on: ubuntu-26.04
  threat-detection:
    runs-on: ubuntu-26.04
  create-pull-request:
    title-prefix: "refactor(simplify): "
    labels: [enhancement]
    protected-files: fallback-to-issue
    allowed-files:
      - "app/*.py"
      - "app/**/*.py"
    excluded-files:
      - "app/tests/**"

timeout-minutes: 30
---

# Code Simplifier

Analyze recently modified production Python code and open a pull request with targeted, behavior-preserving simplifications if clear improvements exist.

## Context

- **Repository**: ${{ github.repository }}
- **Run ID**: ${{ github.run_id }}
- **Triggered by**: ${{ github.actor }}

## Phase 1: Read Repository Constraints & Recent Changes

1. Read `AGENTS.md` first and obey every constraint in it (especially Python 3.14+/3.15, `onnxruntime` exclusion — never call `pymupdf.layout`, `page.get_layout()`, or `pymupdf4llm` — and no version/dependency/lockfile edits).
2. Identify recently changed production Python files:
   ```bash
   git log -n 20 --no-merges --pretty=format:"%H %s" -- app/
   git log -n 20 --no-merges --name-only --pretty=format: -- app/ | sort -u
   ```
3. Exclude:
   - `app/tests/`, `tests/`
   - `app/data/`, `.pdf_cache/`
   - `app/pyproject.toml`, `app/uv.lock`, `compose.yml`, `Containerfile`
   - `.github/`
   - Generated files and vendored code
4. If there is already an open PR with title starting with `refactor(simplify):`, exit cleanly without creating another PR.
5. If no eligible Python files remain, exit cleanly without creating a PR.

## Phase 2: Simplify Conservatively

- **Preserve behavior exactly**: do not change public APIs, outputs, error semantics, or edge-case handling.
- **Keep the diff small and surgical**: focus only on clear wins in recently changed code (reducing deep nesting, removing dead branches or redundant wrappers, consolidating repeated local logic, tightening names).
- **Prefer clarity over cleverness**: avoid terse one-liners or speculative abstractions that hurt readability.
- **Never hide failures**: do not silence warnings/errors, weaken assertions, or delete tests.
- **No dependency or config changes**: do not touch `pyproject.toml`, `uv.lock`, `compose.yml`, `Containerfile`, or workflow files.

## Phase 3: Verify Before Opening a PR

Run the unit tests if Python/uv is available in the environment:
```bash
cd app && uv run python -m pytest tests/test_*.py -v
```
- If tests run and fail, revert the offending change or exit cleanly without opening a PR.
- If the environment cannot run the test suite (for example, missing Python 3.14+/dependencies), state that plainly in the PR body under "How it was verified" — never claim tests passed when they were not run.
- Do not open a PR if no meaningful simplification remains.

## Phase 4: Create Pull Request

Use the safe-outputs `create_pull_request` tool with:
- A Conventional Commit title matching the `refactor(simplify): ` prefix.
- A concise body with:
  - First sentence stating what code smell or complexity is reduced.
  - **What changes**: bulleted files and behavior-preserving edits.
  - **What could go wrong**: honest risk note.
  - **How it was verified**: exact commands run and results (or clearly note what could not run in this environment).
  - **Based on**: commit SHAs inspected (from `git rev-parse HEAD` history).

## Guardrails

- Do not name any individual person in commits or PR text.
- Do not include AI tool attribution or `Co-authored-by` footers in commits or PR text.
- Exit cleanly if no clear, safe simplification is found.
