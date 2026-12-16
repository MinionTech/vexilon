#!/usr/bin/env python3
"""Sampled AST-based mutation testing runner for Python modules.

Generates deterministic mutations (flipped comparisons, boolean/arithmetic ops,
negated conditions, flipped boolean returns), samples a bounded subset, runs
the test suite with fail-fast (-x), and reports mutation score and weak spots.

Note: ``ast.unparse`` preserves Python semantics but not byte-for-byte
formatting or comments, so source-inspecting tests could treat any mutation as
killed. Designed for CI-ephemeral or clean git checkouts; target files are
restored atomically after each mutant.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import posixpath
import random
import stat
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

IGNORED_DIRS = {"tests", "scripts", ".venv", "__pycache__", ".pytest_cache"}

COMPARE_SWAPS: dict[type[ast.cmpop], tuple[type[ast.cmpop], str]] = {
    ast.Eq: (ast.NotEq, "== -> !="),
    ast.NotEq: (ast.Eq, "!= -> =="),
    ast.Lt: (ast.GtE, "< -> >="),
    ast.LtE: (ast.Gt, "<= -> >"),
    ast.Gt: (ast.LtE, "> -> <="),
    ast.GtE: (ast.Lt, ">= -> <"),
    ast.Is: (ast.IsNot, "is -> is not"),
    ast.IsNot: (ast.Is, "is not -> is"),
    ast.In: (ast.NotIn, "in -> not in"),
    ast.NotIn: (ast.In, "not in -> in"),
}

BINOP_SWAPS: dict[type[ast.operator], tuple[type[ast.operator], str]] = {
    ast.Add: (ast.Sub, "+ -> -"),
    ast.Sub: (ast.Add, "- -> +"),
    ast.Mult: (ast.FloorDiv, "* -> //"),
}

BOOLOP_SWAPS: dict[type[ast.boolop], tuple[type[ast.boolop], str]] = {
    ast.And: (ast.Or, "and -> or"),
    ast.Or: (ast.And, "or -> and"),
}


@dataclass(frozen=True)
class MutantCandidate:
    file: str
    line: int
    kind: str
    description: str
    node_index: int
    op_index: int = 0


@dataclass(frozen=True)
class MutantOutcome:
    file: str
    line: int
    kind: str
    description: str
    status: str  # KILLED | SURVIVED | TIMEOUT | ERROR


@dataclass
class MutationReport:
    total_candidates: int
    sampled: int
    killed: int
    survived: int
    timed_out: int
    errors: int
    mutation_score: float | None
    baseline_score: float | None
    score_delta: float | None
    auto_merge_eligible: bool
    scope: str
    weak_spots: list[MutantOutcome]


def is_eligible_python_file(path: Path, app_root: Path) -> bool:
    """Return True if path is a non-symlink, non-test Python file under app_root."""
    if path.is_symlink() or path.suffix != ".py" or path.name == "conftest.py":
        return False
    try:
        rel = path.resolve().relative_to(app_root.resolve())
    except ValueError:
        return False
    return not any(part in IGNORED_DIRS for part in rel.parts)


def discover_default_files(app_root: Path) -> list[Path]:
    """Return sorted eligible Python files under app_root."""
    return sorted(
        p for p in app_root.rglob("*.py") if is_eligible_python_file(p, app_root)
    )


def discover_changed_files(
    repo_root: Path, app_root: Path, base_sha: str, head_sha: str = "HEAD"
) -> list[Path]:
    """Return sorted eligible Python files changed between base_sha and head_sha."""
    rel_app = posixpath.normpath(os.path.relpath(app_root, repo_root))
    cmd = [
        "git",
        "-c",
        "core.quotePath=false",
        "diff",
        "--name-only",
        "--diff-filter=AMR",
        f"{base_sha}...{head_sha}",
        "--",
        rel_app,
    ]
    proc = subprocess.run(
        cmd, cwd=repo_root, check=True, capture_output=True, text=True
    )
    results: list[Path] = []
    for line in proc.stdout.splitlines():
        rel_path = line.strip()
        if not rel_path:
            continue
        candidate = (repo_root / rel_path).resolve()
        if candidate.is_file() and is_eligible_python_file(candidate, app_root):
            results.append(candidate)
    return sorted(set(results))


def collect_candidates_for_file(file_path: Path, rel_label: str) -> list[MutantCandidate]:
    """Collect AST mutation candidates for a single Python file."""
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))
    candidates: list[MutantCandidate] = []

    for node_index, node in enumerate(ast.walk(tree)):
        line = getattr(node, "lineno", 0)
        if line <= 0:
            continue
        if isinstance(node, ast.Compare):
            for op_index, op in enumerate(node.ops):
                swap = COMPARE_SWAPS.get(type(op))
                if swap:
                    candidates.append(
                        MutantCandidate(
                            file=rel_label,
                            line=line,
                            kind="compare",
                            description=swap[1],
                            node_index=node_index,
                            op_index=op_index,
                        )
                    )
        elif isinstance(node, ast.BoolOp):
            swap = BOOLOP_SWAPS.get(type(node.op))
            if swap:
                candidates.append(
                    MutantCandidate(
                        file=rel_label,
                        line=line,
                        kind="boolop",
                        description=swap[1],
                        node_index=node_index,
                    )
                )
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            candidates.append(
                MutantCandidate(
                    file=rel_label,
                    line=line,
                    kind="unary_not",
                    description="not x -> x",
                    node_index=node_index,
                )
            )
        elif isinstance(node, ast.BinOp):
            swap = BINOP_SWAPS.get(type(node.op))
            if swap:
                candidates.append(
                    MutantCandidate(
                        file=rel_label,
                        line=line,
                        kind="binop",
                        description=swap[1],
                        node_index=node_index,
                    )
                )
        elif (
            isinstance(node, ast.Return)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, bool)
        ):
            target = not node.value.value
            candidates.append(
                MutantCandidate(
                    file=rel_label,
                    line=line,
                    kind="return_bool",
                    description=f"return {node.value.value} -> return {target}",
                    node_index=node_index,
                )
            )

    return candidates


def apply_mutant(source: str, candidate: MutantCandidate) -> str:
    """Return mutated Python source for candidate."""
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    target_node = nodes[candidate.node_index]

    if candidate.kind == "compare" and isinstance(target_node, ast.Compare):
        op_cls = type(target_node.ops[candidate.op_index])
        new_op_cls = COMPARE_SWAPS[op_cls][0]
        target_node.ops[candidate.op_index] = new_op_cls()
    elif candidate.kind == "boolop" and isinstance(target_node, ast.BoolOp):
        new_op_cls = BOOLOP_SWAPS[type(target_node.op)][0]
        target_node.op = new_op_cls()
    elif candidate.kind == "binop" and isinstance(target_node, ast.BinOp):
        new_op_cls = BINOP_SWAPS[type(target_node.op)][0]
        target_node.op = new_op_cls()
    elif candidate.kind == "return_bool" and isinstance(target_node, ast.Return):
        if isinstance(target_node.value, ast.Constant) and isinstance(
            target_node.value.value, bool
        ):
            target_node.value = ast.Constant(value=not target_node.value.value)
    elif candidate.kind == "unary_not" and isinstance(target_node, ast.UnaryOp):
        replacement = copy.deepcopy(target_node.operand)
        _replace_child_node(tree, target_node, replacement)
    else:
        raise ValueError(f"Unsupported mutant candidate: {candidate}")

    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def _replace_child_node(root: ast.AST, target: ast.AST, replacement: ast.AST) -> None:
    for parent in ast.walk(root):
        for field, value in ast.iter_fields(parent):
            if value is target:
                setattr(parent, field, replacement)
                return
            if isinstance(value, list):
                for idx, item in enumerate(value):
                    if item is target:
                        value[idx] = replacement
                        return
    raise ValueError("Target AST node not found in tree")


def run_pytest(pytest_cmd: list[str], cwd: Path, timeout_s: int) -> str:
    """Run pytest command and return KILLED | SURVIVED | TIMEOUT | ERROR."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("VERIFY_ENABLED", "true")
    try:
        proc = subprocess.run(
            pytest_cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    if proc.returncode == 0:
        return "SURVIVED"
    if proc.returncode == 1:
        return "KILLED"
    print(
        f"pytest exited with non-test-failure code {proc.returncode}: "
        f"{(proc.stderr or proc.stdout).strip()[:300]}",
        file=sys.stderr,
    )
    return "ERROR"


def _restore_bytes_atomic(path: Path, original_bytes: bytes, mode: int) -> None:
    """Atomically restore original_bytes and mode to path and verify byte equality."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, delete=False
        ) as tmp:
            tmp.write(original_bytes)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = Path(tmp.name)
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    if path.read_bytes() != original_bytes:
        raise RuntimeError(f"Failed to verify restored bytes for {path}")


def evaluate_mutation_sample(
    repo_root: Path,
    app_root: Path,
    target_files: list[Path],
    sample_size: int = 20,
    seed: int = 42,
    timeout_s: int = 60,
    baseline_timeout_s: int | None = None,
    pytest_cmd: list[str] | None = None,
    baseline_score: float | None = None,
    max_drop: float = 0.0,
    max_timeouts: int = 1,
    scope: str = "all",
) -> MutationReport:
    """Run sampled mutations over target_files and return a MutationReport."""
    if pytest_cmd is None:
        pytest_cmd = [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "--ignore=tests/e2e",
            "--ignore=tests/integration",
            "-x",
            "-q",
            "--tb=no",
        ]

    all_candidates: list[tuple[Path, MutantCandidate]] = []
    for path in target_files:
        rel_label = os.path.relpath(path, repo_root)
        try:
            file_candidates = collect_candidates_for_file(path, rel_label=rel_label)
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            print(
                f"Warning: skipping unparseable file {rel_label}: {exc}",
                file=sys.stderr,
            )
            continue
        for cand in file_candidates:
            all_candidates.append((path, cand))

    if not all_candidates:
        print(
            "Warning: no mutation candidates found; marking run unmeasured.",
            file=sys.stderr,
        )
        return MutationReport(
            total_candidates=0,
            sampled=0,
            killed=0,
            survived=0,
            timed_out=0,
            errors=0,
            mutation_score=None,
            baseline_score=baseline_score,
            score_delta=None,
            auto_merge_eligible=False,
            scope=scope,
            weak_spots=[],
        )

    baseline_status = run_pytest(
        pytest_cmd,
        cwd=app_root,
        timeout_s=baseline_timeout_s if baseline_timeout_s is not None else timeout_s,
    )
    if baseline_status != "SURVIVED":
        raise RuntimeError(
            f"Baseline test suite must pass before mutating (got {baseline_status})"
        )

    rng = random.Random(seed)
    chosen = (
        all_candidates
        if len(all_candidates) <= sample_size
        else rng.sample(all_candidates, sample_size)
    )

    outcomes: list[MutantOutcome] = []
    for path, cand in chosen:
        original_bytes = path.read_bytes()
        original_mode = stat.S_IMODE(path.stat().st_mode)
        try:
            mutated_src = apply_mutant(original_bytes.decode("utf-8"), cand)
            path.write_text(mutated_src, encoding="utf-8")
            status = run_pytest(pytest_cmd, cwd=app_root, timeout_s=timeout_s)
        except Exception as exc:
            print(
                f"Error evaluating mutant {cand.file}:{cand.line} ({cand.description}): {exc}",
                file=sys.stderr,
            )
            status = "ERROR"
        finally:
            _restore_bytes_atomic(path, original_bytes, original_mode)

        outcomes.append(
            MutantOutcome(
                file=cand.file,
                line=cand.line,
                kind=cand.kind,
                description=cand.description,
                status=status,
            )
        )

    killed = sum(1 for o in outcomes if o.status == "KILLED")
    survived = sum(1 for o in outcomes if o.status == "SURVIVED")
    timed_out = sum(1 for o in outcomes if o.status == "TIMEOUT")
    errors = sum(1 for o in outcomes if o.status == "ERROR")
    measured = killed + survived
    score = round(100.0 * killed / measured, 2) if measured > 0 else None
    delta = (
        None
        if (score is None or baseline_score is None)
        else round(score - baseline_score, 2)
    )
    eligible = (
        score is not None
        and errors == 0
        and timed_out <= max_timeouts
        and (delta is None or delta >= -max_drop)
    )
    weak_spots = [o for o in outcomes if o.status == "SURVIVED"]

    return MutationReport(
        total_candidates=len(all_candidates),
        sampled=len(outcomes),
        killed=killed,
        survived=survived,
        timed_out=timed_out,
        errors=errors,
        mutation_score=score,
        baseline_score=baseline_score,
        score_delta=delta,
        auto_merge_eligible=eligible,
        scope=scope,
        weak_spots=weak_spots,
    )


def format_markdown_summary(report: MutationReport) -> str:
    """Render Markdown summary for $GITHUB_STEP_SUMMARY and logs."""
    score_str = (
        f"{report.mutation_score:.2f}%"
        if report.mutation_score is not None
        else "N/A (unmeasured)"
    )
    lines = [
        "### Sampled Mutation Testing",
        "",
        f"- **Mutation score:** {score_str} "
        f"({report.killed} killed, {report.timed_out} timeout, "
        f"{report.survived} survived, {report.errors} errors; "
        f"{report.sampled}/{report.total_candidates} candidates sampled)",
    ]
    if (
        report.baseline_score is not None
        and report.score_delta is not None
        and report.mutation_score is not None
    ):
        lines.append(
            f"- **Baseline trend:** {report.baseline_score:.2f}% -> "
            f"{report.mutation_score:.2f}% ({report.score_delta:+.2f}%) "
            f"| `auto_merge_eligible={str(report.auto_merge_eligible).lower()}`"
        )
    if report.weak_spots:
        lines.extend(
            [
                "",
                "#### Weak Spots (Survived Mutants)",
                "",
                "| File | Line | Kind | Mutation |",
                "| :--- | ---: | :--- | :--- |",
            ]
        )
        for spot in report.weak_spots:
            lines.append(
                f"| `{spot.file}` | {spot.line} | `{spot.kind}` | `{spot.description}` |"
            )
    else:
        lines.append("- No survived mutants in sample.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run sampled AST mutation testing.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--app-root", type=Path)
    parser.add_argument("--files", nargs="*", type=Path, default=None)
    parser.add_argument("--base-sha", default="")
    parser.add_argument("--head-sha", default="HEAD")
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--baseline-timeout", type=int, default=None)
    parser.add_argument("--baseline-json", type=Path)
    parser.add_argument("--max-drop", type=float, default=0.0)
    parser.add_argument("--max-timeouts", type=int, default=1)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--summary-file", type=Path)
    parser.add_argument("--github-output", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if mutation score drops below baseline.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    app_root = (args.app_root or (repo_root / "app")).resolve()

    if args.files is not None:
        if not args.files:
            parser.error("--files requires at least one path")
        scope = "files"
        target_files = []
        for p in args.files:
            resolved = p.resolve()
            if (
                p.is_symlink()
                or not resolved.is_file()
                or not is_eligible_python_file(resolved, app_root)
            ):
                parser.error(f"Invalid or ineligible --files path: {p}")
            target_files.append(resolved)
    elif args.base_sha:
        scope = "changed"
        target_files = discover_changed_files(
            repo_root=repo_root,
            app_root=app_root,
            base_sha=args.base_sha,
            head_sha=args.head_sha,
        )
    else:
        scope = "all"
        target_files = discover_default_files(app_root)

    baseline_score: float | None = None
    if args.baseline_json is not None:
        if not args.baseline_json.is_file():
            parser.error(f"--baseline-json file not found: {args.baseline_json}")
        try:
            baseline_data = json.loads(args.baseline_json.read_text(encoding="utf-8"))
            if not isinstance(baseline_data, dict):
                raise TypeError("baseline JSON must be an object")
            baseline_scope = baseline_data.get("scope")
            if baseline_scope is not None and baseline_scope != scope:
                print(
                    f"Warning: baseline scope ({baseline_scope}) differs from "
                    f"current scope ({scope}); ignoring baseline score.",
                    file=sys.stderr,
                )
            else:
                raw_score = baseline_data["mutation_score"]
                if raw_score is None:
                    print(
                        "Warning: baseline mutation_score is null (unmeasured); "
                        "continuing without baseline.",
                        file=sys.stderr,
                    )
                else:
                    baseline_score = float(raw_score)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            print(
                f"Warning: ignoring invalid baseline JSON {args.baseline_json}: {exc}",
                file=sys.stderr,
            )

    report = evaluate_mutation_sample(
        repo_root=repo_root,
        app_root=app_root,
        target_files=target_files,
        sample_size=args.sample_size,
        seed=args.seed,
        timeout_s=args.timeout,
        baseline_timeout_s=args.baseline_timeout,
        baseline_score=baseline_score,
        max_drop=args.max_drop,
        max_timeouts=args.max_timeouts,
        scope=scope,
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
        score_out = (
            f"{report.mutation_score:.2f}"
            if report.mutation_score is not None
            else "null"
        )
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write(f"mutation_score={score_out}\n")
            fh.write(
                f"auto_merge_eligible={'true' if report.auto_merge_eligible else 'false'}\n"
            )
            fh.write(f"survived={report.survived}\n")

    if args.strict and not report.auto_merge_eligible:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
