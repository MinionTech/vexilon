#!/usr/bin/env python3
"""Check touched-line test coverage against a Cobertura XML report.

Deterministic tripwire for auto-merge eligibility: measures whether Python lines
added or modified in the PR diff are covered by unit tests.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
IGNORED_PARTS = ("/tests/", "/scripts/")


@dataclass
class FileCoverageResult:
    file: str
    touched_lines: int
    covered_lines: int
    uncovered_line_numbers: list[int]
    coverage_pct: float


@dataclass
class TouchedCoverageReport:
    touched_lines: int
    covered_lines: int
    coverage_pct: float
    threshold: float
    auto_merge_eligible: bool
    files: list[FileCoverageResult]


def parse_cobertura_xml(
    xml_path: Path, source_prefix: str = "app"
) -> dict[str, dict[int, int]]:
    """Return {repo_relative_path: {line_number: hits}} from Cobertura XML."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    prefix = source_prefix.strip("/")
    coverage_by_file: dict[str, dict[int, int]] = {}

    for cls in root.findall(".//class"):
        filename = cls.attrib.get("filename", "").removeprefix("./")
        if not filename:
            continue
        repo_path = (
            posixpath.normpath(posixpath.join(prefix, filename))
            if prefix
            else posixpath.normpath(filename)
        )
        line_map = coverage_by_file.setdefault(repo_path, {})
        for line_elem in cls.findall("./lines/line"):
            num = int(line_elem.attrib["number"])
            hits = int(line_elem.attrib.get("hits", "0"))
            line_map[num] = max(line_map.get(num, 0), hits)

    return coverage_by_file


def _unquote_git_path(quoted: str) -> str:
    """Decode a Git C-quoted path (surrounded by double quotes)."""
    inner = quoted[1:-1]
    raw = inner.encode("utf-8").decode("unicode_escape").encode("latin-1")
    return raw.decode("utf-8", errors="surrogateescape")


def parse_git_diff_added_lines(diff_text: str) -> dict[str, set[int]]:
    """Return {repo_relative_path: set_of_added_or_modified_line_numbers}."""
    touched: dict[str, set[int]] = {}
    current_file: str | None = None
    in_header = False

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("diff --git "):
            current_file = None
            in_header = True
            continue
        if in_header and raw_line.startswith("+++ b/"):
            current_file = posixpath.normpath(raw_line[6:].strip())
            continue
        if in_header and raw_line.startswith("+++ /dev/null"):
            current_file = None
            continue
        if in_header and raw_line.startswith('+++ "'):
            decoded = _unquote_git_path(raw_line[4:].strip())
            current_file = posixpath.normpath(decoded.removeprefix("b/"))
            continue
        if current_file is None:
            continue
        match = HUNK_RE.match(raw_line)
        if not match:
            continue
        in_header = False
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        if count <= 0:
            continue
        touched.setdefault(current_file, set()).update(range(start, start + count))

    return touched


def is_tracked_app_python_file(repo_path: str, source_prefix: str = "app") -> bool:
    """Return True for non-test Python files under source_prefix."""
    prefix = source_prefix.strip("/")
    if not repo_path.endswith(".py"):
        return False
    if prefix and not (repo_path == prefix or repo_path.startswith(f"{prefix}/")):
        return False
    padded = f"/{repo_path}/"
    if any(part in padded for part in IGNORED_PARTS):
        return False
    if posixpath.basename(repo_path) == "conftest.py":
        return False
    return True


def evaluate_touched_coverage(
    touched_by_file: dict[str, set[int]],
    coverage_by_file: dict[str, dict[int, int]],
    threshold: float = 80.0,
    source_prefix: str = "app",
) -> TouchedCoverageReport:
    """Compute touched-line coverage across all changed app Python files."""
    file_results: list[FileCoverageResult] = []
    total_touched = 0
    total_covered = 0
    has_missing_file = False

    for repo_path in sorted(touched_by_file):
        if not is_tracked_app_python_file(repo_path, source_prefix=source_prefix):
            continue
        file_cov = coverage_by_file.get(repo_path)
        if file_cov is None:
            has_missing_file = True
            touched_missing = sorted(touched_by_file[repo_path])
            total_touched += len(touched_missing)
            file_results.append(
                FileCoverageResult(
                    file=repo_path,
                    touched_lines=len(touched_missing),
                    covered_lines=0,
                    uncovered_line_numbers=touched_missing,
                    coverage_pct=0.0,
                )
            )
            continue
        touched_exec = sorted(touched_by_file[repo_path] & set(file_cov.keys()))
        if not touched_exec:
            continue
        covered = [ln for ln in touched_exec if file_cov[ln] > 0]
        uncovered = [ln for ln in touched_exec if file_cov[ln] == 0]
        pct = ((10000 * len(covered)) // len(touched_exec)) / 100
        total_touched += len(touched_exec)
        total_covered += len(covered)
        file_results.append(
            FileCoverageResult(
                file=repo_path,
                touched_lines=len(touched_exec),
                covered_lines=len(covered),
                uncovered_line_numbers=uncovered,
                coverage_pct=pct,
            )
        )

    if total_touched == 0:
        overall_pct = 100.0
        eligible = not has_missing_file
    else:
        raw_pct = 100.0 * total_covered / total_touched
        overall_pct = ((10000 * total_covered) // total_touched) / 100
        eligible = (not has_missing_file) and (raw_pct >= threshold)

    return TouchedCoverageReport(
        touched_lines=total_touched,
        covered_lines=total_covered,
        coverage_pct=overall_pct,
        threshold=threshold,
        auto_merge_eligible=eligible,
        files=file_results,
    )


def format_markdown_summary(report: TouchedCoverageReport) -> str:
    """Render a concise Markdown summary for PR / step summary output."""
    status = "ELIGIBLE" if report.auto_merge_eligible else "INELIGIBLE (routes to human review)"
    lines = [
        "### Touched-Line Coverage",
        "",
        f"- **Covered:** {report.covered_lines} / {report.touched_lines} executable lines ({report.coverage_pct:.2f}%)",
        f"- **Threshold:** {report.threshold:.1f}%",
        f"- **Auto-merge eligibility:** `{status}`",
    ]
    if report.files:
        lines.extend(
            [
                "",
                "| File | Touched | Covered | Coverage | Uncovered lines |",
                "| :--- | ---: | ---: | ---: | :--- |",
            ]
        )
        for item in report.files:
            uncov = (
                ", ".join(str(n) for n in item.uncovered_line_numbers[:10])
                if item.uncovered_line_numbers
                else "—"
            )
            if len(item.uncovered_line_numbers) > 10:
                uncov += f" (+{len(item.uncovered_line_numbers) - 10} more)"
            lines.append(
                f"| `{item.file}` | {item.touched_lines} | {item.covered_lines} | {item.coverage_pct:.1f}% | {uncov} |"
            )
    else:
        lines.append("- No executable app Python lines changed.")
    return "\n".join(lines) + "\n"


def get_git_diff(base_sha: str, head_sha: str, source_prefix: str) -> str:
    """Run git diff -U0 between base_sha and head_sha for source_prefix."""
    cmd = [
        "git",
        "-c",
        "core.quotePath=false",
        "diff",
        "--no-color",
        "-U0",
        "--diff-filter=AMR",
        f"{base_sha}...{head_sha}",
        "--",
        source_prefix,
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return proc.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check touched-line coverage.")
    parser.add_argument("--coverage-xml", type=Path, required=True)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--head-sha", default="HEAD")
    parser.add_argument("--source-prefix", default="app")
    parser.add_argument("--threshold", type=float, default=80.0)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--summary-file", type=Path)
    parser.add_argument("--github-output", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when touched-line coverage is below threshold.",
    )
    args = parser.parse_args(argv)
    if not (0.0 <= args.threshold <= 100.0):
        parser.error("--threshold must be between 0 and 100")

    coverage_by_file = parse_cobertura_xml(
        args.coverage_xml, source_prefix=args.source_prefix
    )
    diff_text = get_git_diff(
        args.base_sha, args.head_sha, source_prefix=args.source_prefix
    )
    touched_by_file = parse_git_diff_added_lines(diff_text)
    report = evaluate_touched_coverage(
        touched_by_file=touched_by_file,
        coverage_by_file=coverage_by_file,
        threshold=args.threshold,
        source_prefix=args.source_prefix,
    )

    summary_md = format_markdown_summary(report)
    print(summary_md)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(asdict(report), indent=2) + "\n")

    if args.summary_file:
        args.summary_file.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_file.open("a", encoding="utf-8") as fh:
            fh.write(summary_md)

    if args.github_output:
        args.github_output.parent.mkdir(parents=True, exist_ok=True)
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write(
                f"auto_merge_eligible={'true' if report.auto_merge_eligible else 'false'}\n"
            )
            fh.write(f"touched_coverage={report.coverage_pct:.2f}\n")
            fh.write(f"touched_lines={report.touched_lines}\n")
            fh.write(f"covered_lines={report.covered_lines}\n")

    if args.strict and not report.auto_merge_eligible:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
