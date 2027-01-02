---
name: Duplicate Code Detector
description: Identifies significant duplicate code patterns across app/ and opens focused refactoring issues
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

safe-outputs:
  runs-on: ubuntu-26.04
  threat-detection:
    runs-on: ubuntu-26.04
  create-issue:
    title-prefix: "[duplicate-code] "
    labels: [enhancement]
    group: true
    max: 3

timeout-minutes: 15
---

# Duplicate Code Detector

Analyze Python source code in this repository to identify meaningful code duplication and report focused refactoring opportunities as issues.

## Context

- **Repository**: ${{ github.repository }}
- **Run ID**: ${{ github.run_id }}
- **Triggered by**: ${{ github.actor }}

## Scope

### Include
- Production Python files under `app/` (prioritize files modified in the last 20 non-merge commits, then cross-reference against the rest of `app/`).

### Exclude
- All test files (`tests/`, `app/tests/`, `test_*.py`, `*_test.py`).
- All knowledge-base data and generated files (`app/data/`, `.pdf_cache/`).
- All workflow and CI config files (`.github/workflows/`).
- Standard boilerplate (imports, dataclasses/type definitions, short guards under 5 lines).
- Do not recommend using `pymupdf.layout`, `page.get_layout()`, or `pymupdf4llm` (`onnxruntime` is intentionally excluded in `app/pyproject.toml`).

## Workflow

1. **Inspect recent changes**: Run `git log -n 20 --no-merges --name-only --pretty=format: -- app/ | sort -u` and filter out `app/tests/` and `app/data/`.
2. **Search for duplicates**: Compare recently changed functions and modules against `app/` for:
   - Exact or near-identical code blocks
   - Structural duplication (same logic with renamed variables)
   - Functional duplication (separate implementations of the same helper or check)
3. **Check existing open issues**: Avoid filing duplicates of issues already open with the `[duplicate-code]` prefix.
4. **Report findings**: Only create an issue when duplication is significant (>10 duplicated lines or 3+ repeated instances of the same pattern). Create **one issue per distinct pattern** (maximum 3 issues per run). If nothing significant is found, exit cleanly with a brief summary and create no issues.

## Issue Format

Each issue must include:
- **Summary**: concise description of the single duplication pattern.
- **Locations**: exact file paths and line ranges for each occurrence.
- **Code Sample**: brief excerpt illustrating the overlap.
- **Impact**: maintenance cost or bug-drift risk.
- **Recommendation**: concrete extraction/reuse suggestion consistent with `AGENTS.md` (Python 3.14+/3.15, no new dependencies unless clearly justified).
- **Metadata**: analyzed commit (`git rev-parse HEAD`) and count of files inspected.

## Guardrails

- Read-only analysis: do not edit files or execute untrusted scripts.
- Do not name any individual person in issue titles or bodies.
- Do not include AI tool attribution footers in issue bodies.
- Do not assign issues to bots or specific users.
