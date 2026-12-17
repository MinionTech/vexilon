#!/usr/bin/env python3
"""Classify PR changes for change-class auto-merge eligibility.

Deterministic gate for the change-class auto-merge pilot:
- Eligible classes: docs, tests, patch-deps, small-fix
- Human-gated classes: workflow, data, auth-or-policy, container-config,
  major-or-manual-deps, size-or-scope
- Diff-shape tripwires (always block auto-merge): file deletions, net-negative
  diffs, test deletions, and binary file changes.
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

DOC_FILES = {"LICENSE", "PRIVACY.md", ".gitattributes", ".gitignore"}
DEP_FILES = {"app/pyproject.toml", "app/uv.lock"}
CONTAINER_FILES = {"compose.yml", "Containerfile", "Dockerfile"}
SENSITIVE_APP_FILES = {"app/main.py", "app/indexing.py"}
SENSITIVE_TEST_PREFIXES = ("tests/deploy_integrity/fixtures/",)
SENSITIVE_TEST_FILES = {
    "app/tests/integration/suitability_prompts.json",
    "app/tests/integration/prod_smoke_prompts.json",
}
TRUSTED_DEP_BOTS = {"renovate[bot]", "dependabot[bot]", "app/renovate", "app/dependabot"}
MAJOR_DEP_RE = re.compile(r"\bmajor\b|breaking", re.IGNORECASE)


@dataclass
class DiffStats:
    total_additions: int = 0
    total_deletions: int = 0
    test_additions: int = 0
    test_deletions: int = 0
    binary_files: list[str] = field(default_factory=list)

    @property
    def total_changed(self) -> int:
        return self.total_additions + self.total_deletions


@dataclass
class ClassificationResult:
    change_class: str
    auto_merge_eligible: bool
    reasons: list[str]
    changed_files: list[str]
    deleted_files: list[str]
    total_additions: int
    total_deletions: int


def is_test_path(path: str) -> bool:
    return path.startswith("tests/") or path.startswith("app/tests/")


def is_doc_path(path: str) -> bool:
    return (
        path in DOC_FILES
        or path.startswith("docs/")
        or path.endswith(".md")
    )


def parse_git_diff_numstat(numstat_output: str) -> DiffStats:
    stats = DiffStats()
    for line in numstat_output.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        add_raw, del_raw, path = parts
        if add_raw == "-" or del_raw == "-":
            stats.binary_files.append(path)
            continue
        adds = int(add_raw) if add_raw.isdigit() else 0
        dels = int(del_raw) if del_raw.isdigit() else 0
        stats.total_additions += adds
        stats.total_deletions += dels
        if is_test_path(path):
            stats.test_additions += adds
            stats.test_deletions += dels
    return stats


def parse_git_diff_name_status(name_status_output: str) -> tuple[list[str], list[str]]:
    changed: list[str] = []
    deleted: list[str] = []
    for line in name_status_output.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status = parts[0]
        if status.startswith("D") and len(parts) >= 2:
            deleted.append(parts[1])
            changed.append(parts[1])
        elif len(parts) >= 2:
            changed.append(parts[-1])
    return list(dict.fromkeys(changed)), list(dict.fromkeys(deleted))


def _human_gated_reasons(
    changed_files: list[str],
    deleted_files: list[str],
    numstat: DiffStats,
    pr_title: str,
    head_ref: str,
    pr_author: str,
) -> list[str]:
    reasons: list[str] = []

    # Deterministic diff-shape tripwires
    if deleted_files:
        reasons.append(f"tripwire:file-deletion ({len(deleted_files)} deleted)")
    if numstat.binary_files:
        reasons.append(f"tripwire:binary-file ({', '.join(numstat.binary_files)})")
    if numstat.total_deletions > numstat.total_additions:
        reasons.append(
            f"tripwire:net-negative-diff (+{numstat.total_additions}/-{numstat.total_deletions})"
        )
    if numstat.test_deletions > numstat.test_additions:
        reasons.append(
            f"tripwire:test-deletion (+{numstat.test_additions}/-{numstat.test_deletions})"
        )

    # Human-gated path classes
    for path in changed_files:
        if path.startswith(".github/"):
            reasons.append(f"human-gated:workflow-or-github ({path})")
        elif path.startswith("app/data/") or path in SENSITIVE_APP_FILES:
            reasons.append(f"human-gated:data-or-auth ({path})")
        elif (
            path in SENSITIVE_TEST_FILES
            or path.startswith(SENSITIVE_TEST_PREFIXES)
        ):
            reasons.append(f"human-gated:eval-fixture ({path})")
        elif (
            path.startswith((".agents/", ".cursor/"))
            or posixpath.basename(path) == "CODEOWNERS"
            or "auth" in path.lower()
            or "security" in path.lower()
        ):
            reasons.append(f"human-gated:auth-or-policy ({path})")
        elif path in CONTAINER_FILES or path.endswith(("Containerfile", "Dockerfile")):
            reasons.append(f"human-gated:container-config ({path})")

    if any(p in DEP_FILES for p in changed_files):
        is_trusted_bot = pr_author in TRUSTED_DEP_BOTS
        if not is_trusted_bot or MAJOR_DEP_RE.search(pr_title) or MAJOR_DEP_RE.search(head_ref):
            reasons.append("human-gated:major-or-manual-deps")

    return list(dict.fromkeys(reasons))


def classify_pr(
    changed_files: list[str],
    deleted_files: list[str],
    numstat: DiffStats,
    pr_title: str = "",
    head_ref: str = "",
    pr_author: str = "",
    small_fix_max_lines: int = 150,
    small_fix_max_files: int = 5,
) -> ClassificationResult:
    if not changed_files:
        return ClassificationResult(
            change_class="human-gated",
            auto_merge_eligible=False,
            reasons=["human-gated:empty-diff"],
            changed_files=[],
            deleted_files=[],
            total_additions=0,
            total_deletions=0,
        )

    reasons = _human_gated_reasons(
        changed_files, deleted_files, numstat, pr_title, head_ref, pr_author
    )
    if reasons:
        return ClassificationResult(
            change_class="human-gated",
            auto_merge_eligible=False,
            reasons=reasons,
            changed_files=changed_files,
            deleted_files=deleted_files,
            total_additions=numstat.total_additions,
            total_deletions=numstat.total_deletions,
        )

    if all(is_doc_path(p) for p in changed_files):
        return ClassificationResult(
            change_class="docs",
            auto_merge_eligible=True,
            reasons=[],
            changed_files=changed_files,
            deleted_files=deleted_files,
            total_additions=numstat.total_additions,
            total_deletions=numstat.total_deletions,
        )

    if all(is_test_path(p) for p in changed_files):
        return ClassificationResult(
            change_class="tests",
            auto_merge_eligible=True,
            reasons=[],
            changed_files=changed_files,
            deleted_files=deleted_files,
            total_additions=numstat.total_additions,
            total_deletions=numstat.total_deletions,
        )

    if all(p in DEP_FILES for p in changed_files):
        return ClassificationResult(
            change_class="patch-deps",
            auto_merge_eligible=True,
            reasons=[],
            changed_files=changed_files,
            deleted_files=deleted_files,
            total_additions=numstat.total_additions,
            total_deletions=numstat.total_deletions,
        )

    if (
        len(changed_files) <= small_fix_max_files
        and numstat.total_changed <= small_fix_max_lines
    ):
        return ClassificationResult(
            change_class="small-fix",
            auto_merge_eligible=True,
            reasons=[],
            changed_files=changed_files,
            deleted_files=deleted_files,
            total_additions=numstat.total_additions,
            total_deletions=numstat.total_deletions,
        )

    return ClassificationResult(
        change_class="human-gated",
        auto_merge_eligible=False,
        reasons=[
            f"human-gated:size-or-scope ({len(changed_files)} files, {numstat.total_changed} lines)"
        ],
        changed_files=changed_files,
        deleted_files=deleted_files,
        total_additions=numstat.total_additions,
        total_deletions=numstat.total_deletions,
    )


def _run_git(args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.quotePath=false", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify PR change class.")
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--head-sha", default="HEAD")
    parser.add_argument("--pr-title", default="")
    parser.add_argument("--head-ref", default="")
    parser.add_argument("--pr-author", default="")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--summary-file", type=Path)
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args(argv)

    diff_range = f"{args.base_sha}...{args.head_sha}"
    name_status = _run_git(["diff", "--name-status", "--no-renames", diff_range])
    numstat_raw = _run_git(["diff", "--numstat", "--no-renames", diff_range])

    changed_files, deleted_files = parse_git_diff_name_status(name_status)
    numstat = parse_git_diff_numstat(numstat_raw)
    result = classify_pr(
        changed_files=changed_files,
        deleted_files=deleted_files,
        numstat=numstat,
        pr_title=args.pr_title,
        head_ref=args.head_ref,
        pr_author=args.pr_author,
    )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")

    if args.github_output:
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write(f"change_class={result.change_class}\n")
            fh.write(
                f"auto_merge_eligible={'true' if result.auto_merge_eligible else 'false'}\n"
            )
            fh.write(f"reasons={'; '.join(result.reasons) or 'none'}\n")

    if args.summary_file:
        lines = [
            "### Change-Class Auto-Merge Gate",
            f"- **Class**: `{result.change_class}`",
            f"- **Auto-merge eligible**: `{result.auto_merge_eligible}`",
            f"- **Diff**: `+{result.total_additions}/-{result.total_deletions}` across {len(result.changed_files)} file(s)",
        ]
        if result.reasons:
            lines.append(f"- **Blocking reasons**: {', '.join(result.reasons)}")
        with args.summary_file.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    print(json.dumps(asdict(result), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(os.sys.argv[1:]))
