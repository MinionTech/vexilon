"""TEMPORARY (#1070, never merged): ask the 21 rewordings, then the 52 base questions, stopping before a budget.

Usage: eval_capped.py CONTAINER URL OUT_DIR LIMIT_USD READ_USD INPUT CACHED OUTPUT
READ_USD is the most one model call can cost. Prices are USD per million tokens.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

LIMIT_USD, READ_USD, INPUT, CACHED, OUTPUT = map(float, sys.argv[4:9])
PROMPTS = Path("app/tests/integration/suitability_prompts.json")
SUITE = ".github/scripts/eval_test_space.py"
CALL = re.compile(r"\[llm-call\] (?:Creating completion|Opening stream) ")
USAGE = re.compile(r"\[llm-usage\] \S+ prompt=(\d+) cached=(\d+|None) completion=(\d+)")


def spent(log):
    total, uses = 0.0, USAGE.findall(log)
    for prompt, cached, completion in uses:
        hit = 0 if cached == "None" else int(cached)
        total += ((int(prompt) - hit) * INPUT + hit * CACHED + int(completion) * OUTPUT) / 1e6
    # A call with no usage line (an error or a retry) is counted as one full read.
    return total + max(0, len(CALL.findall(log)) - len(uses)) * READ_USD


def main(container, url, out):
    out = Path(out)
    prompts = json.loads(PROMPTS.read_text())["prompts"]
    ids = [(1, f"{p['id']}~v{n}") for p in prompts for n in range(1, len(p.get("paraphrase_variants") or []) + 1)]
    ids += [(1, p["id"]) for p in prompts]
    results, cost = [], 0.0
    for number, (run_no, pid) in enumerate(ids, start=1):
        if cost + 2 * READ_USD > LIMIT_USD:
            print(f"EVAL stopped before {pid} ({number} of {len(ids)}): spent ${cost:.3f}", flush=True)
            break
        report = out / f"{pid}-{run_no}.json"
        run = subprocess.run(
            [sys.executable, SUITE, "--prompts", str(PROMPTS), "--data-dir", "app/data", "--url", url,
             "--only", pid, "--retries", "0", "--json-report", str(report)], capture_output=True, text=True)
        if not report.is_file():
            print(run.stdout[-2000:], run.stderr[-2000:], sep="\n", flush=True)
            raise SystemExit(f"{pid} wrote no report")
        result = json.loads(report.read_text())["results"][0]
        results.append({**result, "pass_no": run_no})
        logs = subprocess.run(["docker", "logs", container], capture_output=True, text=True, check=True)
        cost = spent(logs.stdout + logs.stderr)
        print(f"EVAL {run_no} {pid} passed={result['passed']} spent=${cost:.3f} {result.get('failures') or ''}", flush=True)
    (out / "all.json").write_text(json.dumps({"spent_usd": cost, "results": results}, indent=2))
    print(f"EVAL done {sum(r['passed'] for r in results)}/{len(results)} passed of {len(ids)}, ${cost:.3f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
