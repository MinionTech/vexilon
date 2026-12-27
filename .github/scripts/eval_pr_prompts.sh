#!/bin/bash
# Ask a PR's image the questions a prompt change is most likely to affect, and count passes.
# Run by the eval-prompts job in .github/workflows/pr.yml.
#
# Inputs (environment): IMAGE, HF_TOKEN, OUT (reports; uploaded publicly), RUNS (default 5).
set -euo pipefail

OUT="${OUT:-.tmp/eval-prompts}"
RUNS="${RUNS:-6}"
PROMPTS=app/tests/integration/suitability_prompts.json
PORT=7861
NAME=eval-prompts
# Refusals (s06, s07, s41, s42), look-alike clause numbers (s15), clause citations (s19, s26)
# and an oddly worded question the conduct rules do answer (s51).
# TRIAL (#972), to be reverted: the s52 family plus refusals and look-alikes, second look off and on.
QUESTIONS=(
    s52_relocation_remote_location_article_29
    s52_relocation_remote_location_article_29~v1
    s52_relocation_remote_location_article_29~v2
    s52_relocation_remote_location_article_29~v3
    s52_relocation_remote_location_article_29~v4
    s52_relocation_remote_location_article_29~v5
    s52_relocation_remote_location_article_29~v6
    s06_neg_critical_illness_benefits
    s07_neg_nonexistent_article_99
    s08_dental_benefits_coverage
    s15_art_8_5_step_2_reply
    s41_neg_nonexistent_article_55
    s42_neg_tuition_mba_benefit
)

die() {
    echo "::error::$*" >&2
    exit 1
}

[ -n "${IMAGE:-}" ] || die "IMAGE is empty: the build job published no image"
[ -n "${HF_TOKEN:-}" ] || die "HF_TOKEN is empty: the repository secret HF_INFERENCE_TOKEN is missing"
mkdir -p "$OUT"

cleanup() {
    for arm in off on; do
        docker logs "$NAME-$arm" > "$OUT/$arm-app.log" 2>&1 || true
        docker rm -f "$NAME-$arm" > /dev/null 2>&1 || true
    done
}
trap cleanup EXIT

# SPACE_ID puts the app in production mode; one provider keeps routing out of the result.
start() {
    docker run -d --name "$NAME-$1" -p "127.0.0.1:$2:7860" \
        -e SPACE_ID=eval-prompts -e AGNAV_HF_PROVIDER=deepinfra -e HF_TOKEN -e "AGNAV_SECOND_LOOK=$3" \
        -e RATE_LIMIT_PER_MINUTE=999999 -e RATE_LIMIT_PER_HOUR=999999 "$IMAGE" > /dev/null
}
start off "$PORT" false
start on "$((PORT + 1))" true

deadline=$((SECONDS + ${READY_SECONDS:-300}))
for port in "$PORT" "$((PORT + 1))"; do
    until curl -fsS --max-time 10 "http://127.0.0.1:$port/api/health" > /dev/null 2>&1; do
        [ "$SECONDS" -lt "$deadline" ] || die "the app on $port did not answer /api/health in time"
        sleep "${POLL_SECONDS:-5}"
    done
done

ask() {
    # A wrong answer exits 1 and still writes the report: that is the measurement.
    python .github/scripts/eval_test_space.py --prompts "$PROMPTS" --data-dir app/data \
        --url "http://127.0.0.1:$2" --only "${QUESTIONS[@]}" \
        --json-report "$OUT/$1-$3.json" > "$OUT/$1-$3.log" 2>&1 || true
}
reports=()
for run in $(seq 1 "$RUNS"); do
    echo "Pass $run of $RUNS"
    ask off "$PORT" "$run" &
    ask on "$((PORT + 1))" "$run" &
    wait
    for arm in off on; do
        [ -s "$OUT/$arm-$run.json" ] || { tail -n 40 "$OUT/$arm-$run.log" >&2; die "$arm pass $run wrote no report"; }
        reports+=(--report "$arm=$OUT/$arm-$run.json")
    done
done

python .github/scripts/suitability_ab.py --prompts "$PROMPTS" --arm "off=second look off" --arm "on=second look on" \
    --max-error-rate 0.1 "${reports[@]}" --markdown "$OUT/table.md" --json "$OUT/table.json"
