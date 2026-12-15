"""Unit tests for .github/scripts/check_touched_coverage.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / ".github" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_touched_coverage as ctc  # noqa: E402


SAMPLE_COBERTURA_XML = """\
<?xml version="1.0" ?>
<coverage version="7.1.0">
  <packages>
    <package name=".">
      <classes>
        <class name="main.py" filename="main.py">
          <lines>
            <line number="10" hits="1"/>
            <line number="11" hits="1"/>
            <line number="12" hits="0"/>
            <line number="15" hits="0"/>
          </lines>
        </class>
        <class name="core/helper.py" filename="core/helper.py">
          <lines>
            <line number="1" hits="1"/>
            <line number="2" hits="1"/>
          </lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>
"""


SAMPLE_DIFF = """\
diff --git a/app/main.py b/app/main.py
--- a/app/main.py
+++ b/app/main.py
@@ -10,0 +10,3 @@
+x = 1
+y = 2
+z = 3
@@ -20,2 +23,0 @@
diff --git a/app/tests/test_main.py b/app/tests/test_main.py
--- a/app/tests/test_main.py
+++ b/app/tests/test_main.py
@@ -1,0 +1,5 @@
+def test_something():
+    assert True
"""


def test_parse_cobertura_xml(tmp_path: Path) -> None:
    xml_file = tmp_path / "coverage.xml"
    xml_file.write_text(SAMPLE_COBERTURA_XML, encoding="utf-8")

    parsed = ctc.parse_cobertura_xml(xml_file, source_prefix="app")
    assert parsed["app/main.py"] == {10: 1, 11: 1, 12: 0, 15: 0}
    assert parsed["app/core/helper.py"] == {1: 1, 2: 1}


def test_parse_git_diff_added_lines_ignores_pure_deletions() -> None:
    touched = ctc.parse_git_diff_added_lines(SAMPLE_DIFF)
    assert touched["app/main.py"] == {10, 11, 12}
    assert touched["app/tests/test_main.py"] == {1, 2, 3, 4, 5}


def test_parse_git_diff_decodes_quoted_paths() -> None:
    quoted_diff = (
        'diff --git "a/app/caf\\303\\251.py" "b/app/caf\\303\\251.py"\n'
        '--- "a/app/caf\\303\\251.py"\n'
        '+++ "b/app/caf\\303\\251.py"\n'
        '@@ -0,0 +1,2 @@\n'
        '+x = 1\n'
        '+y = 2\n'
        'diff --git "a/app/odd\\"name.py" "b/app/odd\\"name.py"\n'
        '--- "a/app/odd\\"name.py"\n'
        '+++ "b/app/odd\\"name.py"\n'
        '@@ -0,0 +5,1 @@\n'
        '+z = 3\n'
        'diff --git a/app/plain.py b/app/plain.py\n'
        '--- a/app/plain.py\n'
        '+++ b/app/plain.py\n'
        '@@ -1,0 +2,1 @@\n'
        '+ok = True\n'
    )
    touched = ctc.parse_git_diff_added_lines(quoted_diff)
    assert touched["app/café.py"] == {1, 2}
    assert touched['app/odd"name.py'] == {5}
    assert touched["app/plain.py"] == {2}


def test_evaluate_touched_coverage_below_threshold_marks_ineligible(
    tmp_path: Path,
) -> None:
    xml_file = tmp_path / "coverage.xml"
    xml_file.write_text(SAMPLE_COBERTURA_XML, encoding="utf-8")
    cov = ctc.parse_cobertura_xml(xml_file, source_prefix="app")
    touched = ctc.parse_git_diff_added_lines(SAMPLE_DIFF)

    report = ctc.evaluate_touched_coverage(touched, cov, threshold=80.0)
    assert report.touched_lines == 3
    assert report.covered_lines == 2
    assert report.coverage_pct == 66.66
    assert report.auto_merge_eligible is False
    assert len(report.files) == 1
    assert report.files[0].uncovered_line_numbers == [12]


def test_evaluate_touched_coverage_no_app_lines_is_eligible() -> None:
    report = ctc.evaluate_touched_coverage(
        touched_by_file={"app/tests/test_foo.py": {1, 2, 3}},
        coverage_by_file={"app/main.py": {10: 0}},
        threshold=80.0,
    )
    assert report.touched_lines == 0
    assert report.coverage_pct == 100.0
    assert report.auto_merge_eligible is True


def test_evaluate_touched_coverage_missing_file_fails_closed() -> None:
    report = ctc.evaluate_touched_coverage(
        touched_by_file={"app/services/unmeasured.py": {1, 2}},
        coverage_by_file={},
        threshold=80.0,
    )
    assert report.touched_lines == 2
    assert report.covered_lines == 0
    assert report.coverage_pct == 0.0
    assert report.auto_merge_eligible is False
    assert report.files[0].uncovered_line_numbers == [1, 2]


def test_evaluate_touched_coverage_compares_unrounded_ratio() -> None:
    cov = {"app/main.py": {i: (1 if i <= 3999 else 0) for i in range(1, 5000)}}
    touched = {"app/main.py": set(range(1, 5000))}
    report = ctc.evaluate_touched_coverage(touched, cov, threshold=80.0)
    assert report.coverage_pct == 79.99
    assert report.auto_merge_eligible is False


@pytest.mark.parametrize("bad_threshold", ["-1", "101", "nan"])
def test_main_rejects_out_of_range_threshold(
    tmp_path: Path, bad_threshold: str
) -> None:
    xml_file = tmp_path / "coverage.xml"
    xml_file.write_text(SAMPLE_COBERTURA_XML, encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        ctc.main(
            [
                "--coverage-xml",
                str(xml_file),
                "--base-sha",
                "abc123",
                "--threshold",
                bad_threshold,
            ]
        )
    assert exc_info.value.code == 2


def test_main_writes_outputs_and_respects_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xml_file = tmp_path / "coverage.xml"
    xml_file.write_text(SAMPLE_COBERTURA_XML, encoding="utf-8")
    json_out = tmp_path / "touched-coverage.json"
    summary_out = tmp_path / "summary.md"
    gh_out = tmp_path / "gh_output.txt"

    monkeypatch.setattr(ctc, "get_git_diff", lambda *_args, **_kwargs: SAMPLE_DIFF)

    rc = ctc.main(
        [
            "--coverage-xml",
            str(xml_file),
            "--base-sha",
            "abc123",
            "--threshold",
            "80",
            "--json-out",
            str(json_out),
            "--summary-file",
            str(summary_out),
            "--github-output",
            str(gh_out),
        ]
    )
    assert rc == 0
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["auto_merge_eligible"] is False
    assert data["coverage_pct"] == 66.66
    assert "INELIGIBLE" in summary_out.read_text(encoding="utf-8")
    gh_text = gh_out.read_text(encoding="utf-8")
    assert "auto_merge_eligible=false" in gh_text
    assert "touched_coverage=66.66" in gh_text

    rc_strict = ctc.main(
        [
            "--coverage-xml",
            str(xml_file),
            "--base-sha",
            "abc123",
            "--threshold",
            "80",
            "--strict",
        ]
    )
    assert rc_strict == 1
