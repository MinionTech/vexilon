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
# Refusals (s06, s07, s41), dental cover from the agreement (s08), look-alike clause numbers (s15),
# clause citations (s19, s26),
# an oddly worded question the conduct rules do answer (s51), and off-topic questions, which must
# not be marked "not_found": that would read the whole agreement for nothing (s43, s50, #1088).
# A claimed rule that exists in a narrower form (s52~v1) and an answer that lost its marker (s33, #951).
# A benefit amount that only the government page has (s53, #1120).
QUESTIONS=(
    s06_neg_critical_illness_benefits
    s07_neg_nonexistent_article_99
    s08_dental_benefits_coverage
    s15_art_8_5_step_2_reply
    s19_art_10_2_dismissal_notice
    s26_art_20_1_bereavement_leave
    s33_conduct_conflicts_of_interest
    s41_neg_nonexistent_article_55
    s43_off_topic_farts_smelly
    s50_off_topic_appendicitis
    s51_boundary_harassment_silly_wording
    s52_relocation_remote_location_article_29~v1
    s53_massage_limit_points_to_benefits_page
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

# The settings TEST runs with. Without them the app sends short excerpts instead of whole articles, and the answers
# are not the ones members get.
settings=$(python -c '
import tomllib
spaces = tomllib.load(open(".github/space.toml", "rb"))["spaces"]
for name, value in spaces["bcgeu/navigator-test"]["variables"].items():
    print(f"{name}={value}")
') || die "could not read the TEST settings from .github/space.toml"
env_args=()
while IFS= read -r setting; do env_args+=(-e "$setting"); done <<< "$settings"

# SPACE_ID puts the app in production mode.
docker run -d --name "$NAME" -p "127.0.0.1:$PORT:7860" \
    -e SPACE_ID=eval-prompts "${env_args[@]}" -e HF_TOKEN \
    -e RATE_LIMIT_PER_MINUTE=999999 -e RATE_LIMIT_PER_HOUR=999999 "$IMAGE" > /dev/null

deadline=$((SECONDS + ${READY_SECONDS:-300}))
until curl -fsS --max-time 10 "http://127.0.0.1:$PORT/api/health" > /dev/null 2>&1; do
    [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" = true ] || die "the app exited before serving"
    [ "$SECONDS" -lt "$deadline" ] || die "the app did not answer /api/health in time"
    sleep "${POLL_SECONDS:-5}"
done

# The passes overlap: one after another, they ran past the job's 30 minutes (#1121). They start a minute apart
# because five first readings of the whole agreement at once took longer than the app waits for an answer (#1124).
echo "Asking ${#QUESTIONS[@]} questions in $RUNS overlapping passes"
for run in $(seq 1 "$RUNS"); do
    {
        sleep $(((run - 1) * ${PASS_GAP_SECONDS:-60}))
        # A wrong answer exits 1 and still writes the report: that is the measurement.
        python .github/scripts/eval_test_space.py --prompts "$PROMPTS" --data-dir app/data \
            --url "http://127.0.0.1:$PORT" --only "${QUESTIONS[@]}" \
            --json-report "$OUT/$run.json" > "$OUT/$run.log" 2>&1 || true
        echo "Pass $run finished after $SECONDS seconds"
    } &
done
wait

reports=()
for run in $(seq 1 "$RUNS"); do
    [ -s "$OUT/$run.json" ] || { tail -n 40 "$OUT/$run.log" >&2; die "pass $run wrote no report"; }
    reports+=(--report "pr=$OUT/$run.json")
done

# The counts below do not say what went wrong, so show each failed answer and why it failed.
echo "::group::Failed answers"
awk 'FNR == 1 { show = 0 } /^  - / { show = /^  - FAIL / } show' "$OUT"/[0-9]*.log
echo "::endgroup::"

# Exits 3 when more than 10% of the answers are errors (bad token, no credits, outage),
# so losing one whole pass of five fails the run.
python .github/scripts/suitability_ab.py --prompts "$PROMPTS" --arm "pr=this PR's image" --max-error-rate 0.1 \
    "${reports[@]}" --markdown "$OUT/table.md" --json "$OUT/table.json"
