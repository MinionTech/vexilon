#!/bin/bash
# Ask a PR's image the questions a prompt change is most likely to affect, and count passes.
# Run by the eval-prompts job in .github/workflows/pr.yml.
#
# Inputs (environment): IMAGE, HF_TOKEN, OUT (reports; uploaded publicly), RUNS (default 5).
set -euo pipefail

OUT="${OUT:-.tmp/eval-prompts}"
RUNS="${RUNS:-5}"
PROMPTS=app/tests/integration/suitability_prompts.json
PORT=7861
NAME=eval-prompts
# Refusals (s06, s07, s41, s42), look-alike clause numbers (s15), clause citations (s19, s26)
# and an oddly worded question the conduct rules do answer (s51).
QUESTIONS=(
    s06_neg_critical_illness_benefits
    s07_neg_nonexistent_article_99
    s15_art_8_5_step_2_reply
    s19_art_10_2_dismissal_notice
    s26_art_20_1_bereavement_leave
    s41_neg_nonexistent_article_55
    s42_neg_tuition_mba_benefit
    s51_boundary_harassment_silly_wording
)

die() {
    echo "::error::$*" >&2
    exit 1
}

[ -n "${IMAGE:-}" ] || die "IMAGE is empty: the build job published no image"
[ -n "${HF_TOKEN:-}" ] || die "HF_TOKEN is empty: the repository secret HF_INFERENCE_TOKEN is missing"
mkdir -p "$OUT"

cleanup() {
    echo "::group::App log"
    docker logs "$NAME" 2>&1 || true
    echo "::endgroup::"
    docker rm -f "$NAME" > /dev/null 2>&1 || true
}
trap cleanup EXIT

# TEMPORARY (#1070, never merged): is the garbling on PROD's settings, and is it the long prompt?
if [ "${GITHUB_JOB:-}" = eval-prompts ]; then
    ask() { # name, port, provider, whole documents, then eval_capped.py's budget and prices
        local name="$1" port="$2" provider="$3" full="$4" code=0
        shift 4
        mkdir -p "$OUT/$name"
        docker run -d --name "$name" -p "127.0.0.1:$port:7860" \
            -e SPACE_ID=eval-prompts -e AGNAV_HF_PROVIDER="$provider" -e AGNAV_FULL_AGREEMENT="$full" -e HF_TOKEN \
            -e RATE_LIMIT_PER_MINUTE=999999 -e RATE_LIMIT_PER_HOUR=999999 "$IMAGE" > /dev/null
        local end=$((SECONDS + 300))
        until curl -fsS --max-time 10 "http://127.0.0.1:$port/api/health" > /dev/null 2>&1; do
            [ "$SECONDS" -lt "$end" ] || { docker logs "$name" 2>&1 | tail -n 40; docker rm -f "$name" > /dev/null; return 1; }
            sleep 5
        done
        python .github/scripts/eval_capped.py "$name" "http://127.0.0.1:$port" "$OUT/$name" "$@" || code=$?
        docker logs "$name" > "$OUT/$name/app.log" 2>&1
        docker rm -f "$name" > /dev/null
        return "$code"
    }
    trap - EXIT
    ask prod-settings 7861 primeintellect true 2.50 0.0186 0.113 0.056 0.189 & first=$!
    ask search 7862 inworld false 0.40 0.0012 0.1105 0.05525 0.323 & second=$!
    failed=0
    wait "$first" || failed=1
    wait "$second" || failed=1
    exit "$failed"
fi

# SPACE_ID puts the app in production mode; one provider keeps routing out of the result.
docker run -d --name "$NAME" -p "127.0.0.1:$PORT:7860" \
    -e SPACE_ID=eval-prompts -e AGNAV_HF_PROVIDER=deepinfra -e HF_TOKEN \
    -e RATE_LIMIT_PER_MINUTE=999999 -e RATE_LIMIT_PER_HOUR=999999 "$IMAGE" > /dev/null

deadline=$((SECONDS + ${READY_SECONDS:-300}))
until curl -fsS --max-time 10 "http://127.0.0.1:$PORT/api/health" > /dev/null 2>&1; do
    [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" = true ] || die "the app exited before serving"
    [ "$SECONDS" -lt "$deadline" ] || die "the app did not answer /api/health in time"
    sleep "${POLL_SECONDS:-5}"
done

reports=()
for run in $(seq 1 "$RUNS"); do
    echo "Pass $run of $RUNS"
    # A wrong answer exits 1 and still writes the report: that is the measurement.
    python .github/scripts/eval_test_space.py --prompts "$PROMPTS" --data-dir app/data \
        --url "http://127.0.0.1:$PORT" --only "${QUESTIONS[@]}" \
        --json-report "$OUT/$run.json" > "$OUT/$run.log" 2>&1 || true
    [ -s "$OUT/$run.json" ] || { tail -n 40 "$OUT/$run.log" >&2; die "pass $run wrote no report"; }
    reports+=(--report "pr=$OUT/$run.json")
done

# Exits 3 when more than 10% of the answers are errors (bad token, no credits, outage),
# so losing one whole pass of five fails the run.
python .github/scripts/suitability_ab.py --prompts "$PROMPTS" --arm "pr=this PR's image" --max-error-rate 0.1 \
    "${reports[@]}" --markdown "$OUT/table.md" --json "$OUT/table.json"
