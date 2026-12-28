#!/bin/bash
# TEMPORARY: ask member-style questions in both modes. Removed before review.
set -euo pipefail

OUT="${OUT:-.tmp/eval-prompts}"
RUNS="${RUNS:-2}"
PROMPTS=.github/scripts/tmp_member_questions.json

die() {
    echo "::error::$*" >&2
    exit 1
}

[ -n "${IMAGE:-}" ] || die "IMAGE is empty: the build job published no image"
[ -n "${HF_TOKEN:-}" ] || die "HF_TOKEN is empty: the repository secret HF_INFERENCE_TOKEN is missing"
mkdir -p "$OUT"
# TEMPORARY: compare PROD's settings (search) with TEST's (whole agreement).
trap 'for a in search whole; do docker logs "$a" > "$OUT/$a-app.log" 2>&1 || true; docker rm -f "$a" > /dev/null 2>&1 || true; done' EXIT

ask() {
    local arm="$1" port="$2" full="$3" provider="$4" run
    shift 4
    docker run -d --name "$arm" -p "127.0.0.1:$port:7860" \
        -e SPACE_ID=eval-prompts -e AGNAV_FULL_AGREEMENT="$full" -e AGNAV_HF_PROVIDER="$provider" -e HF_TOKEN \
        -e RATE_LIMIT_PER_MINUTE=999999 -e RATE_LIMIT_PER_HOUR=999999 "$IMAGE" > /dev/null
    for _ in $(seq 60); do
        curl -fsS --max-time 10 "http://127.0.0.1:$port/api/health" > /dev/null 2>&1 && break
        sleep 5
    done
    for run in $(seq 1 "$RUNS"); do
        python .github/scripts/eval_test_space.py --prompts "$PROMPTS" --data-dir app/data \
            --url "http://127.0.0.1:$port" --retries 0 "$@" \
            --json-report "$OUT/$arm-$run.json" > "$OUT/$arm-$run.log" 2>&1 || true
        [ -s "$OUT/$arm-$run.json" ] || { tail -n 40 "$OUT/$arm-$run.log" >&2; die "$arm pass $run wrote no report"; }
    done
}

ask search 7861 false fastest --only c1_side_business c2_hockey_tickets c3_campaign c4_sister_hiring c5_misuse_of_money c6_facebook & a=$!
ask whole 7862 true primeintellect & b=$!
wait "$a"; wait "$b"

reports=()
for arm in search whole; do
    for run in $(seq 1 "$RUNS"); do reports+=(--report "$arm=$OUT/$arm-$run.json"); done
done
python .github/scripts/suitability_ab.py --prompts "$PROMPTS" --max-error-rate 0.1 \
    --arm "search=PROD settings" --arm "whole=this PR" \
    "${reports[@]}" --markdown "$OUT/table.md" --json "$OUT/table.json"
