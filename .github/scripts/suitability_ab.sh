#!/bin/bash
# Answer-level A/B of one image under two settings (#1000).
#
# Usage: suitability_ab.sh <command>
#   arm-b-settings  Read arm B's overrides from the PR body (a line "suitability-ab: K=V ...",
#                   read live with gh so an edited body counts on re-run; PR_BODY overrides
#                   it for tests) and write them to $AB_DIR/arm-b.env. Rehearse mode uses
#                   AB_REHEARSE_SETTINGS.
#   wait-build      Wait for the PR workflow's image build for HEAD_SHA to finish, and refuse
#                   to go on when it failed or was cancelled, or was skipped while the trigger
#                   check did not succeed or unit tests failed or were cancelled.
#   start           Record IMAGE's revision and check it holds the head's code under
#                   IMAGE_PATHS, start arm A (defaults) and arm B (overrides) from it, wait
#                   until they serve (live: /api/health, which proves only that HF_TOKEN is
#                   set and the Hugging Face router answers; rehearse: /api/version), and
#                   check each arm resolved the settings asked of it and the arms differ.
#   eval            Run the suitability suite AB_RUNS times against both arms, side by side
#                   in each run, and aggregate. MODE=rehearse scores synthetic answers.
#   stop            Print (live) or save (rehearse) the container logs, then remove the arms.
#
# Inputs (environment): MODE (live|rehearse), AB_DIR, IMAGE, PR_NUMBER, PR_BODY (tests),
# HEAD_SHA, GH_REPO, GH_TOKEN, HF_TOKEN (live only), AB_RUNS, AB_HF_PROVIDER,
# AB_REHEARSE_SETTINGS, AB_BUILD_WAIT_SECONDS, AB_POLL_SECONDS, AB_READY_SECONDS (per-arm
# startup deadline, default 600).
set -euo pipefail

AB_DIR="${AB_DIR:-.tmp/suitability-ab}"
# No trailing slash, so PRIVATE_DIR below is a sibling of AB_DIR, never inside it.
while [[ "$AB_DIR" == */ ]]; do AB_DIR="${AB_DIR%/}"; done
[ -n "$AB_DIR" ] || { echo "suitability-ab: AB_DIR must not be / or empty" >&2; exit 1; }
# The settings probe's raw output (it runs the PR's code, which holds the token in live
# mode). Kept out of AB_DIR, which is uploaded as a public artifact, and never printed:
# only the tail of its stderr reaches the step log, on failure. Live container logs go to
# the step log, where GitHub masks secrets; rehearsal container logs (no token) go into
# AB_DIR.
PRIVATE_DIR="$AB_DIR.private"
AB_RUNS="${AB_RUNS:-3}"
AB_HF_PROVIDER="${AB_HF_PROVIDER:-deepinfra}"
AB_REHEARSE_SETTINGS="${AB_REHEARSE_SETTINGS:-AGNAV_TOP_K=15 AGNAV_RRF_K=20}"
AB_POLL_SECONDS="${AB_POLL_SECONDS:-30}"
PROMPTS="app/tests/integration/suitability_prompts.json"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGGREGATE="$SCRIPT_DIR/suitability_ab.py"
# Job names in .github/workflows/pr.yml; tests/deploy_integrity pins them.
BUILD_JOB="Build & Push to GHCR"
UNIT_JOB="Unit Tests"
CHECK_JOB="Check Triggers"
# Paths whose change makes pr.yml rebuild the image (its diff-triggers 'image' filter).
IMAGE_PATHS=(app tests)
# Arm B may set only retrieval knobs that this script's start command reads back through
# KNOB_PROBE. Keys such as AGNAV_HF_PROVIDER (pinned for both arms), AGNAV_LLM_PROVIDER or
# AGNAV_PASSWORD would change what is measured or break the browser eval. Extend this
# list, and KNOB_PROBE below, to A/B another knob.
ALLOWED_KEYS="AGNAV_TOP_K AGNAV_RRF_K AGNAV_HEADING_REF_BOOST"
PORT_A=7861
PORT_B=7862

die() {
    echo "::error::$*" >&2
    exit 1
}

require_mode() {
    case "${MODE:-}" in
        live|rehearse) ;;
        *) die "MODE must be live or rehearse, got '${MODE:-}'" ;;
    esac
}

key_allowed() {
    local key="$1" allowed
    for allowed in $ALLOWED_KEYS; do
        [ "$key" = "$allowed" ] && return 0
    done
    return 1
}

# The app's integer bounds (indexing.positive_int_env) and, for the boost, a plain decimal
# (a subset of what the app's float() accepts), so a bad value fails here rather than as
# an arm that exits before serving. At most 4 digits, read as base 10: a longer number
# could wrap in bash arithmetic, and a leading zero must not read as octal.
value_ok() {
    local key="$1" value="$2"
    case "$key" in
        AGNAV_TOP_K) [[ "$value" =~ ^[0-9]{1,4}$ ]] && ((10#$value >= 1 && 10#$value <= 50)) ;;
        AGNAV_RRF_K) [[ "$value" =~ ^[0-9]{1,4}$ ]] && ((10#$value >= 1 && 10#$value <= 1000)) ;;
        *) [[ "$value" =~ ^[0-9]{1,6}(\.[0-9]{1,6})?$ ]] ;;
    esac
}

# Accept only allowlisted keys, each once, with values the app accepts, so a PR body
# cannot inject other variables or shell syntax into the container environment.
write_settings() {
    local settings="$1" out="$2" token key value seen=" "
    : > "$out"
    set -f  # no globbing while splitting untrusted text into tokens
    for token in $settings; do
        key="${token%%=*}"
        value="${token#*=}"
        if [[ "$token" != *=* ]] || ! key_allowed "$key" || ! value_ok "$key" "$value"; then
            set +f
            die "invalid arm B setting '$token': use KEY=value with KEY one of $ALLOWED_KEYS (AGNAV_TOP_K 1-50, AGNAV_RRF_K 1-1000, AGNAV_HEADING_REF_BOOST a decimal)"
        fi
        if [[ "$seen" == *" $key "* ]]; then
            set +f
            die "arm B setting $key is given more than once"
        fi
        seen+="$key "
        printf '%s=%s\n' "$key" "$value" >> "$out"
    done
    set +f
    [ -s "$out" ] || die "arm B has no settings"
}

cmd_arm_b_settings() {
    require_mode
    mkdir -p "$AB_DIR"
    local settings body
    if [ "$MODE" = rehearse ]; then
        settings="$AB_REHEARSE_SETTINGS"
    else
        if [ -n "${PR_BODY+set}" ]; then
            body="$PR_BODY"
        else
            : "${PR_NUMBER:?}" "${GH_REPO:?}"
            body=$(gh pr view "$PR_NUMBER" --repo "$GH_REPO" --json body --jq .body)
        fi
        # Every stage reads to EOF (no head), so pipefail cannot trip on SIGPIPE.
        settings=$(printf '%s\n' "$body" | tr -d '\r' | sed -n 's/^suitability-ab:[[:space:]]*//p')
        settings="${settings%%$'\n'*}"
        [ -n "$settings" ] || die "add a line 'suitability-ab: KEY=number ...' to the PR body for arm B (keys: $ALLOWED_KEYS)"
    fi
    write_settings "$settings" "$AB_DIR/arm-b.env"
    echo "Arm B settings:"
    cat "$AB_DIR/arm-b.env"
}

# Prints "<status> <conclusion>" for a job of the run, or "missing none".
job_state() {
    local run_id="$1" name="$2"
    gh api "repos/$GH_REPO/actions/runs/$run_id/jobs?per_page=100" \
        --jq "[.jobs[] | select(.name == \"$name\")][0] | \"\(.status // \"missing\") \(.conclusion // \"none\")\""
}

cmd_wait_build() {
    : "${HEAD_SHA:?}" "${GH_REPO:?}"
    local deadline=$((SECONDS + ${AB_BUILD_WAIT_SECONDS:-2400})) run_id build check unit run_status
    while :; do
        run_id=$(gh api "repos/$GH_REPO/actions/workflows/pr.yml/runs?head_sha=$HEAD_SHA&event=pull_request&per_page=1" --jq '.workflow_runs[0].id // empty')
        if [ -n "$run_id" ]; then
            build=$(job_state "$run_id" "$BUILD_JOB")
            case "$build" in
                "completed success")
                    echo "PR run $run_id: image build succeeded"
                    return 0
                    ;;
                "completed skipped")
                    # pr.yml skips the build when the PR leaves the image alone, but also
                    # when unit tests fail or the trigger check never succeeded; only the
                    # first means an ancestor image is current. start re-checks that the
                    # image's revision matches the head on the image paths.
                    check=$(job_state "$run_id" "$CHECK_JOB")
                    [ "$check" = "completed success" ] || die "PR run $run_id: image build skipped and '$CHECK_JOB' is '$check'; nothing to test"
                    unit=$(job_state "$run_id" "$UNIT_JOB")
                    case "$unit" in
                        "completed success"|"completed skipped")
                            echo "PR run $run_id: image build skipped (unit tests: ${unit#completed }); using the newest ancestor image"
                            return 0
                            ;;
                        *) die "PR run $run_id: image build skipped because '$UNIT_JOB' is '$unit'; fix the PR first" ;;
                    esac
                    ;;
                completed\ *) die "PR run $run_id: image build ${build#completed }; nothing to test" ;;
                "missing none")
                    run_status=$(gh api "repos/$GH_REPO/actions/runs/$run_id" --jq .status)
                    [ "$run_status" != completed ] || die "PR run $run_id has no job named '$BUILD_JOB'; update BUILD_JOB"
                    ;;
            esac
            echo "PR run $run_id: image build $build"
        else
            echo "No PR workflow run for $HEAD_SHA yet"
        fi
        [ "$SECONDS" -lt "$deadline" ] || die "timed out waiting for the PR image build"
        sleep "$AB_POLL_SECONDS"
    done
}

start_arm() {
    local name="$1" port="$2" settings_file="$3"
    local args=(run -d --name "ab-$name" -p "127.0.0.1:$port:7860"
        -e SPACE_ID=suitability-ab -e "AGNAV_HF_PROVIDER=$AB_HF_PROVIDER")
    if [ "$MODE" = live ]; then
        [ -n "${HF_TOKEN:-}" ] || die "HF_TOKEN is empty: the repository secret HF_INFERENCE_TOKEN is missing or not passed to this PR (fork and Dependabot PRs do not get it)"
        args+=(-e HF_TOKEN)
    fi
    [ -n "$settings_file" ] && args+=(--env-file "$settings_file")
    docker "${args[@]}" "$IMAGE" > /dev/null
}

wait_serving() {
    local name="$1" port="$2" path="/api/version" wait="${AB_READY_SECONDS:-600}"
    local deadline=$((SECONDS + wait))
    # Live arms use /api/health, which needs HF_TOKEN set and the Hugging Face router up. It
    # does not prove the token is valid: the error-rate gate catches a bad token.
    [ "$MODE" = live ] && path="/api/health"
    local left
    while true; do
        left=$((deadline - SECONDS))
        [ "$left" -gt 0 ] || die "arm $name did not answer $path within ${wait}s"
        # Bound each request too: an arm that accepts the connection but never answers
        # would otherwise hold curl past the deadline.
        [ "$left" -gt 10 ] && left=10
        curl -fsS --max-time "$left" "http://127.0.0.1:$port$path" > /dev/null 2>&1 && break
        if [ "$(docker inspect -f '{{.State.Running}}' "ab-$name" 2>/dev/null)" != true ]; then
            docker logs "ab-$name" 2>&1 | tail -n 50 >&2 || true
            die "arm $name exited before serving"
        fi
        sleep 5
    done
    echo "arm $name answers $path on port $port"
}

# The value the app resolved for each allowlisted key, read from inside the container.
KNOB_PROBE='
import json
import indexing
import services.llm as llm
print(json.dumps({
    "AGNAV_TOP_K": llm.PROD_TOP_K,
    "AGNAV_RRF_K": indexing._RRF_K,
    "AGNAV_HEADING_REF_BOOST": indexing._HEADING_REF_BOOST,
}))'

record_settings() {
    local name="$1"
    mkdir -p "$PRIVATE_DIR"
    # Bounded: the probe imports the PR's code, which must not hang the job.
    if ! timeout 120 docker exec "ab-$name" python -c "$KNOB_PROBE" > "$PRIVATE_DIR/settings-$name.raw" 2> "$PRIVATE_DIR/settings-$name.err"; then
        tail -n 20 "$PRIVATE_DIR/settings-$name.err" >&2
        die "could not read arm $name's settings from the app"
    fi
    # The app may log while importing; the probe's JSON is its last line. Only a JSON
    # object of the allowlisted numbers reaches AB_DIR, which is uploaded publicly.
    tail -n 1 "$PRIVATE_DIR/settings-$name.raw" > "$PRIVATE_DIR/settings-$name.last"
    python "$AGGREGATE" settings-json "$PRIVATE_DIR/settings-$name.last" "$AB_DIR/settings-$name.json" \
        || die "arm $name's settings probe did not print the expected JSON"
    echo "arm $name resolved: $(cat "$AB_DIR/settings-$name.json")"
}

cmd_start() {
    require_mode
    : "${IMAGE:?}"
    [ -s "$AB_DIR/arm-b.env" ] || die "run arm-b-settings first"
    docker pull -q "$IMAGE" > /dev/null
    local revision
    revision=$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$IMAGE")
    printf 'Image: %s\nImage revision: %s\nPR head: %s\n' "$IMAGE" "${revision:-unknown}" "${HEAD_SHA:-unknown}" > "$AB_DIR/image.txt"
    cat "$AB_DIR/image.txt"
    # The image must hold the head's code: an ancestor image is fine only when nothing
    # under the image paths changed since it was built.
    [ -n "$revision" ] || die "image $IMAGE has no revision label; cannot tell what code it holds"
    : "${HEAD_SHA:?}"
    # Squash merges leave an ancestor image's revision (the merged PR's head) off main, so
    # fetch it when the checkout lacks it.
    if ! git cat-file -e "$revision^{commit}" 2> /dev/null; then
        git fetch -q --no-tags origin "$revision" \
            || die "image revision $revision cannot be fetched; cannot tell what code it holds"
    fi
    git diff --quiet "$revision" "$HEAD_SHA" -- "${IMAGE_PATHS[@]}" \
        || die "image revision $revision differs from the PR head $HEAD_SHA under: ${IMAGE_PATHS[*]}"
    start_arm a "$PORT_A" ""
    start_arm b "$PORT_B" "$AB_DIR/arm-b.env"
    wait_serving a "$PORT_A"
    wait_serving b "$PORT_B"
    record_settings a
    record_settings b
    python "$AGGREGATE" check-settings "$AB_DIR/settings-a.json" "$AB_DIR/settings-b.json" "$AB_DIR/arm-b.env"
}

run_arm() {
    local name="$1" port="$2" run="$3" report="$AB_DIR/$1-$3.json"
    local args=(--prompts "$PROMPTS" --data-dir app/data --json-report "$report")
    if [ "$MODE" = rehearse ]; then
        args+=(--dry-run)
    else
        args+=(--url "http://127.0.0.1:$port")
    fi
    # A failing prompt exits 1 and still writes the report; that is a measurement. The
    # aggregator then fails the run if too many answers are errors rather than answers.
    python .github/scripts/eval_test_space.py "${args[@]}" > "$AB_DIR/$name-$run.log" 2>&1 || true
    [ -s "$report" ] || { tail -n 40 "$AB_DIR/$name-$run.log" >&2; die "arm $name run $run wrote no report"; }
}

# One-line summary of the settings an arm resolved, for the table.
effective() {
    python -c 'import json, sys; d = json.load(open(sys.argv[1])); print(", ".join("%s=%s" % kv for kv in sorted(d.items())))' "$1"
}

cmd_eval() {
    require_mode
    [[ "$AB_RUNS" =~ ^[1-9]$ ]] || die "AB_RUNS must be 1-9"
    local run pid_a pid_b status_a status_b reports=() notes=()
    for run in $(seq 1 "$AB_RUNS"); do
        echo "Run $run/$AB_RUNS: arms A and B side by side"
        run_arm a "$PORT_A" "$run" & pid_a=$!
        run_arm b "$PORT_B" "$run" & pid_b=$!
        # Wait for both before failing, so no arm is left writing into AB_DIR while the
        # workflow stops the containers and uploads it.
        status_a=0 status_b=0
        wait "$pid_a" || status_a=$?
        wait "$pid_b" || status_b=$?
        [ "$status_a" -eq 0 ] || die "arm a run $run failed"
        [ "$status_b" -eq 0 ] || die "arm b run $run failed"
        reports+=(--report "a=$AB_DIR/a-$run.json" --report "b=$AB_DIR/b-$run.json")
    done
    # Assignments, not inline $(...): a failing substitution must stop the script.
    local label_a label_b overrides line
    label_a=$(effective "$AB_DIR/settings-a.json")
    label_b=$(effective "$AB_DIR/settings-b.json")
    overrides=$(tr '\n' ' ' < "$AB_DIR/arm-b.env")
    if [ -s "$AB_DIR/image.txt" ]; then
        while IFS= read -r line; do
            notes+=(--note "$line")
        done < "$AB_DIR/image.txt"
    fi
    notes+=(--note "Provider: $AB_HF_PROVIDER on both arms")
    python "$AGGREGATE" --prompts "$PROMPTS" \
        --arm "a=defaults -> $label_a" \
        --arm "b=${overrides}-> $label_b" \
        "${notes[@]}" "${reports[@]}" --markdown "$AB_DIR/ab.md" --json "$AB_DIR/ab.json"
}

cmd_stop() {
    # The mode decides whether container logs are printed (live) or saved into the public
    # AB_DIR (rehearse), so it must be valid here too.
    require_mode
    mkdir -p "$AB_DIR"
    local name
    for name in a b; do
        if [ "${MODE:-}" = live ]; then
            echo "::group::arm $name container log"
            docker logs "ab-$name" 2>&1 || true
            echo "::endgroup::"
        else
            docker logs "ab-$name" > "$AB_DIR/container-$name.log" 2>&1 || true
        fi
        docker rm -f "ab-$name" > /dev/null 2>&1 || true
    done
}

case "${1:-}" in
    arm-b-settings) cmd_arm_b_settings ;;
    wait-build) cmd_wait_build ;;
    start) cmd_start ;;
    eval) cmd_eval ;;
    stop) cmd_stop ;;
    *) die "usage: $0 arm-b-settings|wait-build|start|eval|stop" ;;
esac
