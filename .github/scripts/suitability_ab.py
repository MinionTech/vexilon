#!/usr/bin/env python3
"""Aggregate suitability reports from two arms (A/B) into a comparison table.

Each arm is the same image run with different settings. eval_test_space.py writes
one JSON report per run (--json-report); this script reads N reports per arm and
prints pass rates per arm, per tier, per prompt class and per variant family,
error answers per arm, plus the prompts whose pass counts differ between arms. It never
gates on pass rates; it exits 3 when the run broke (see Exit codes).

Usage:
  suitability_ab.py --prompts app/tests/integration/suitability_prompts.json \
      --arm "a=main defaults" --arm "b=AGNAV_TOP_K=15 AGNAV_RRF_K=20" \
      --report a=.tmp/a-1.json --report b=.tmp/b-1.json ... \
      --markdown .tmp/ab.md --json .tmp/ab.json

  suitability_ab.py check-settings settings-a.json settings-b.json arm-b.env
  suitability_ab.py settings-json probe-last-line.txt settings.json

Exit codes: 0 on success; 2 on bad input (missing, unreadable or mismatched reports);
3 when more than 20% of an arm's answers are errors (bad token, provider outage), so a
broken run cannot pass as a measurement. check-settings exits 1 when arm B did not
resolve the overrides asked of it, or both arms resolved the same settings. settings-json
exits 1 unless the probe's line is a JSON object of exactly the allowlisted numeric
settings.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

CLASSES = ("positive", "negative", "off_topic")
# eval_test_space.py: paraphrase variants are '<id>~v<n>' and always run in tier 2.
VARIANT_ID_SEPARATOR = "~v"
# Failure prefixes that mean the app or browser broke, not that the answer was wrong
# (eval_test_space.py; tests/deploy_integrity pins them to it).
ERROR_PREFIXES = ("runtime_error_banner", "transport_error", "empty_response")
DEFAULT_MAX_ERROR_RATE = 0.2


class InputError(Exception):
    """Raised for missing or inconsistent inputs; the caller exits 2."""


def _rate(passed: int, total: int) -> str:
    if total == 0:
        return "n/a"
    return f"{passed}/{total} ({100 * passed / total:.1f}%)"


def _split_pair(raw: str, flag: str) -> tuple[str, str]:
    key, sep, value = raw.partition("=")
    key = key.strip()
    if not sep or not key or not value.strip():
        raise InputError(f"{flag} must be <arm>=<value>, got {raw!r}")
    return key, value.strip()


def load_tiers(prompts_path: Path) -> dict[str, str]:
    """Map prompt id to its tier ('1' or '2') from the suitability suite."""
    try:
        suite = json.loads(prompts_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InputError(f"cannot read prompts {prompts_path}: {exc}") from exc
    prompts = suite.get("prompts") if isinstance(suite, dict) else None
    if not isinstance(prompts, list) or not prompts:
        raise InputError(f"prompts {prompts_path} has no prompts list")
    tiers = {}
    for i, p in enumerate(prompts):
        if not isinstance(p, dict) or "id" not in p:
            raise InputError(f"prompts {prompts_path}: entry {i} is not a prompt with an id")
        tiers[str(p["id"])] = str(p.get("tier", ""))
    return tiers


def tier_of(prompt_id: str, tiers: dict[str, str]) -> str:
    """Paraphrase variants always run in tier 2, whatever their base prompt's tier."""
    if VARIANT_ID_SEPARATOR in prompt_id:
        return "2"
    return tiers.get(prompt_id, "?")


def family_of(prompt_id: str) -> str:
    """The base prompt a paraphrase variant belongs to; a base prompt is its own family."""
    return prompt_id.split(VARIANT_ID_SEPARATOR, 1)[0]


def is_error(result: dict[str, Any]) -> bool:
    return any(str(f).startswith(ERROR_PREFIXES) for f in result.get("failures") or [])


def load_report(path: Path) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InputError(f"cannot read report {path}: {exc}") from exc
    if not isinstance(report, dict) or not isinstance(report.get("results"), list) or not report["results"]:
        raise InputError(f"report {path} has no results")
    for i, res in enumerate(report["results"]):
        if not isinstance(res, dict) or "prompt_id" not in res or "passed" not in res:
            raise InputError(f"report {path}: result {i} lacks prompt_id or passed")
        # Missing or null means none; anything else must be a list, even when falsy.
        if res.get("failures") is not None and not isinstance(res["failures"], list):
            raise InputError(f"report {path}: result {i} failures is not a list")
    classes = report.get("class_summary")
    if classes is None:
        classes = {}
    if not isinstance(classes, dict) or not all(
        isinstance(c, dict)
        and all(isinstance(n, int) and not isinstance(n, bool) for n in (c.get("passed", 0), c.get("total", 0)))
        for c in classes.values()
    ):
        raise InputError(f"report {path}: class_summary is not class -> passed/total counts")
    return report


def aggregate(
    arms: dict[str, str],
    reports: dict[str, list[dict[str, Any]]],
    tiers: dict[str, str],
) -> dict[str, Any]:
    """Sum pass counts per arm; per-prompt counts drive the difference list."""
    missing = [arm for arm in arms if not reports.get(arm)]
    if missing:
        raise InputError(f"no reports for arm(s): {', '.join(missing)}")
    unknown = [arm for arm in reports if arm not in arms]
    if unknown:
        raise InputError(f"reports for undeclared arm(s): {', '.join(unknown)}")
    run_counts = {arm: len(reports[arm]) for arm in arms}
    if len(set(run_counts.values())) != 1:
        raise InputError(f"arms have different run counts: {run_counts}")

    modes = sorted({str(r.get("mode")) for runs in reports.values() for r in runs})
    summary: dict[str, Any] = {"modes": modes, "runs": next(iter(run_counts.values())), "arms": {}}
    prompt_ids: set[str] = set()
    for arm, label in arms.items():
        overall = {"passed": 0, "total": 0}
        by_tier: dict[str, dict[str, int]] = {}
        by_class = {cls: {"passed": 0, "total": 0} for cls in CLASSES}
        per_prompt: dict[str, dict[str, int]] = {}
        failed_runs = 0
        errors = 0
        for report in reports[arm]:
            ids_this_run = set()
            for res in report["results"]:
                pid = str(res["prompt_id"])
                ids_this_run.add(pid)
                ok = bool(res["passed"])
                overall["total"] += 1
                overall["passed"] += ok
                tier = tier_of(pid, tiers)
                bucket = by_tier.setdefault(tier, {"passed": 0, "total": 0})
                bucket["total"] += 1
                bucket["passed"] += ok
                pp = per_prompt.setdefault(pid, {"passed": 0, "total": 0})
                pp["total"] += 1
                pp["passed"] += ok
                errors += is_error(res)
            for cls in CLASSES:
                counts = (report.get("class_summary") or {}).get(cls) or {}
                by_class[cls]["passed"] += int(counts.get("passed", 0))
                by_class[cls]["total"] += int(counts.get("total", 0))
            if not all(bool(r["passed"]) for r in report["results"]):
                failed_runs += 1
            prompt_ids |= ids_this_run
        by_family: dict[str, dict[str, int]] = {}
        families = {family_of(pid) for pid in per_prompt if VARIANT_ID_SEPARATOR in pid}
        for pid, counts in per_prompt.items():
            fam = family_of(pid)
            if fam in families:
                bucket = by_family.setdefault(fam, {"passed": 0, "total": 0})
                bucket["passed"] += counts["passed"]
                bucket["total"] += counts["total"]
        summary["arms"][arm] = {
            "label": label,
            "overall": overall,
            "by_tier": dict(sorted(by_tier.items())),
            "by_class": by_class,
            "per_prompt": dict(sorted(per_prompt.items())),
            "by_family": dict(sorted(by_family.items())),
            "runs_with_failures": failed_runs,
            "errors": errors,
        }

    arm_names = list(arms)
    differences = []
    for pid in sorted(prompt_ids):
        counts = {arm: summary["arms"][arm]["per_prompt"].get(pid, {"passed": 0, "total": 0}) for arm in arm_names}
        if len({c["passed"] for c in counts.values()}) > 1 or len({c["total"] for c in counts.values()}) > 1:
            differences.append({"prompt_id": pid, "tier": tier_of(pid, tiers), **{arm: counts[arm] for arm in arm_names}})
    summary["differences"] = differences
    return summary


def render_markdown(summary: dict[str, Any], notes: list[str] | None = None) -> str:
    arms = summary["arms"]
    names = list(arms)
    live = summary["modes"] == ["live"]
    title = "## Suitability A/B" if live else "## Suitability A/B rehearsal (dry-run, no inference: not a measurement)"
    lines = [title, ""]
    for note in notes or []:
        lines.append(f"- {note}")
    if notes:
        lines.append("")
    if not live:
        lines += [f"Report modes: {', '.join(summary['modes'])}. Pass rates below score synthetic answers.", ""]
    lines += [f"{summary['runs']} run(s) per arm, same prompts in each run.", ""]
    tiers = sorted({t for arm in arms.values() for t in arm["by_tier"]})
    header = ["Arm", "Settings", "All prompts", *[f"Tier {t}" for t in tiers], *CLASSES, "Runs with a failure", "Error answers"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for name in names:
        arm = arms[name]
        row = [
            name,
            f"`{arm['label']}`",
            _rate(arm["overall"]["passed"], arm["overall"]["total"]),
            *[_rate(arm["by_tier"].get(t, {}).get("passed", 0), arm["by_tier"].get(t, {}).get("total", 0)) for t in tiers],
            *[_rate(arm["by_class"][c]["passed"], arm["by_class"][c]["total"]) for c in CLASSES],
            f"{arm['runs_with_failures']}/{summary['runs']}",
            f"{arm['errors']}/{arm['overall']['total']}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    families = sorted({f for arm in arms.values() for f in arm["by_family"]})
    if families:
        lines += ["### Variant families (original + paraphrases)", ""]
        lines.append("| Family | " + " | ".join(names) + " |")
        lines.append("|---|" + "---|" * len(names))
        for fam in families:
            cells = [
                _rate(arms[n]["by_family"].get(fam, {}).get("passed", 0), arms[n]["by_family"].get(fam, {}).get("total", 0))
                for n in names
            ]
            lines.append(f"| `{fam}` | " + " | ".join(cells) + " |")
        lines.append("")
    diffs = summary["differences"]
    if diffs:
        lines += ["### Prompts whose pass count differs", ""]
        lines.append("| Prompt | Tier | " + " | ".join(names) + " |")
        lines.append("|---|---|" + "---|" * len(names))
        for d in diffs:
            cells = [f"{d[n]['passed']}/{d[n]['total']}" for n in names]
            lines.append(f"| `{d['prompt_id']}` | {d['tier']} | " + " | ".join(cells) + " |")
    else:
        lines.append("No prompt's pass count differs between arms.")
    lines.append("")
    return "\n".join(lines)


def _number(raw: Any) -> float | None:
    """raw as a finite number, or None."""
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


SETTINGS_KEYS = frozenset({"AGNAV_TOP_K", "AGNAV_RRF_K", "AGNAV_HEADING_REF_BOOST"})


def settings_json(line: str) -> dict[str, float] | None:
    """The probe's settings, or None unless it is exactly the allowlisted numbers.

    The probe runs the PR's own code with the token, and its result is uploaded publicly,
    so nothing but these numbers may pass.
    """
    try:
        data = json.loads(line)
    except ValueError:
        return None
    if not isinstance(data, dict) or set(data) != SETTINGS_KEYS:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and _number(v) is not None for v in data.values()):
        return None
    return data


def check_settings(settings_a: Path, settings_b: Path, arm_b_env: Path) -> list[str]:
    """Problems with the arms' resolved settings; empty when arm B got what it asked for and the arms differ."""
    try:
        a = json.loads(settings_a.read_text(encoding="utf-8"))
        b = json.loads(settings_b.read_text(encoding="utf-8"))
        lines = [ln for ln in arm_b_env.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except (OSError, ValueError) as exc:
        return [f"cannot read settings: {exc}"]
    if not isinstance(a, dict) or not isinstance(b, dict):
        return ["settings files must each hold a JSON object"]
    problems = []
    for line in lines:
        key, sep, value = line.partition("=")
        if not sep or _number(value) is None:
            problems.append(f"arm B setting line {line!r} is not KEY=number")
        elif key not in b:
            problems.append(f"arm B asked for {key}, which the app does not report")
        elif _number(b[key]) is None or _number(b[key]) != _number(value):
            problems.append(f"arm B asked for {key}={value} but the app resolved {b[key]}")
    if a == b:
        problems.append(f"arms A and B resolved identical settings: {a}")
    return problems


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["settings-json"]:
        if len(argv) != 3:
            print("[suitability-ab] usage: settings-json probe-last-line.txt settings.json", file=sys.stderr)
            return 2
        data = settings_json(Path(argv[1]).read_text(encoding="utf-8"))
        if data is None:
            print("::error::the settings probe did not print a JSON object of the allowlisted settings", file=sys.stderr)
            return 1
        Path(argv[2]).write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")
        return 0
    if argv[:1] == ["check-settings"]:
        if len(argv) != 4:
            print("[suitability-ab] usage: check-settings settings-a.json settings-b.json arm-b.env", file=sys.stderr)
            return 2
        problems = check_settings(Path(argv[1]), Path(argv[2]), Path(argv[3]))
        for problem in problems:
            print(f"::error::{problem}", file=sys.stderr)
        if not problems:
            print("[suitability-ab] arm B resolved every override; the arms differ")
        return 1 if problems else 0

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--arm", action="append", default=[], help="<arm>=<settings label>, in table order")
    parser.add_argument("--report", action="append", default=[], help="<arm>=<report.json>, one per run")
    parser.add_argument("--note", action="append", default=[], help="line shown above the table")
    parser.add_argument("--max-error-rate", type=float, default=DEFAULT_MAX_ERROR_RATE)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args(argv)
    if not (math.isfinite(args.max_error_rate) and 0 <= args.max_error_rate <= 1):
        parser.error(f"--max-error-rate must be from 0 to 1, got {args.max_error_rate}")
    try:
        if len(args.arm) < 2:
            raise InputError("declare at least two --arm values")
        arms: dict[str, str] = {}
        for raw in args.arm:
            name, label = _split_pair(raw, "--arm")
            if name in arms:
                raise InputError(f"arm {name!r} declared twice")
            if name in ("prompt_id", "tier"):
                raise InputError(f"arm name {name!r} is reserved")
            arms[name] = label
        reports: dict[str, list[dict[str, Any]]] = {}
        for raw in args.report:
            name, path = _split_pair(raw, "--report")
            reports.setdefault(name, []).append(load_report(Path(path)))
        summary = aggregate(arms, reports, load_tiers(args.prompts))
    except InputError as exc:
        print(f"[suitability-ab] error: {exc}", file=sys.stderr)
        return 2
    markdown = render_markdown(summary, args.note)
    print(markdown)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown, encoding="utf-8")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    broken = {
        name: arm["errors"] / arm["overall"]["total"]
        for name, arm in summary["arms"].items()
        if arm["overall"]["total"] and arm["errors"] / arm["overall"]["total"] > args.max_error_rate
    }
    if broken:
        rates = ", ".join(f"arm {n}: {100 * r:.0f}%" for n, r in broken.items())
        print(
            f"[suitability-ab] error: error answers above {100 * args.max_error_rate:.0f}% ({rates}); "
            "the run broke (token, provider or app), so the table is not a measurement",
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
