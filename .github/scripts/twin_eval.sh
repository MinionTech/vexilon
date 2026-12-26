#!/bin/bash
# Run the suitability suite against compose.yml's twin-a and twin-b, and compare them (#1002).
# Started by the twin-eval service; see "Compare answers with PROD" in README.md.
#
# Inputs (environment): HF_TOKEN, TWIN_RUNS (1-9), TWIN_DRY_RUN (synthetic answers, no cost).
set -euo pipefail

OUT="${TWIN_OUT:-/reports}"
RUNS="${TWIN_RUNS:-3}"
PROMPTS="${TWIN_PROMPTS:-app/tests/integration/suitability_prompts.json}"
SCRIPTS=.github/scripts

# compose up keeps the two copies running after this script ends.
trap 'echo "twin-eval: the two copies are still running. Stop them with: podman compose stop twin-a twin-b"' EXIT

die() {
    echo "twin-eval: $*" >&2
    exit 1
}

# Clear old results first, so a run that never starts can't leave a table behind.
mkdir -p "$OUT"
rm -f "$OUT"/{a,b}-[1-9].{json,log} "$OUT"/ab.{md,json}

[[ "$RUNS" =~ ^[1-9]$ ]] || die "TWIN_RUNS must be 1-9, got '$RUNS'"
[[ "${TWIN_DRY_RUN:-}" =~ ^1?$ ]] || die "TWIN_DRY_RUN must be 1 or unset, got '$TWIN_DRY_RUN'"

if [ -z "${TWIN_DRY_RUN:-}" ]; then
    [ -n "${HF_TOKEN:-}" ] || die "HF_TOKEN is not set; export it, or set TWIN_DRY_RUN=1"
    python -m playwright install chromium --with-deps > /dev/null
fi

run_arm() {
    local arm="$1" run="$2" report="$OUT/$1-$2.json"
    local args=(--prompts "$PROMPTS" --data-dir app/data --json-report "$report")
    if [ -n "${TWIN_DRY_RUN:-}" ]; then
        args+=(--dry-run)
    else
        args+=(--url "http://twin-$arm:7860")
    fi
    # A failing prompt exits 1 and still writes the report: that is the measurement.
    python "$SCRIPTS/eval_test_space.py" "${args[@]}" > "$OUT/$arm-$run.log" 2>&1 || true
    [ -s "$report" ] || { tail -n 40 "$OUT/$arm-$run.log" >&2; die "arm $arm pass $run wrote no report"; }
}

reports=()
for run in $(seq 1 "$RUNS"); do
    echo "Pass $run of $RUNS"
    run_arm a "$run" & pid_a=$!
    run_arm b "$run" & pid_b=$!
    status=0
    wait "$pid_a" || status=1
    wait "$pid_b" || status=1
    [ "$status" -eq 0 ] || exit 1
    reports+=(--report "a=$OUT/a-$run.json" --report "b=$OUT/b-$run.json")
done

# 10% of answers being errors fails the run, so losing one whole pass always does.
python "$SCRIPTS/suitability_ab.py" --prompts "$PROMPTS" --max-error-rate 0.1 \
    --arm "a=PROD image" --arm "b=working copy" \
    "${reports[@]}" --markdown "$OUT/ab.md" --json "$OUT/ab.json"
