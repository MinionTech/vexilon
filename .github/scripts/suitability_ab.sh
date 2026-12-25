#!/bin/bash
# Answer-level A/B of one image under two settings (#1000).
#
# Usage: suitability_ab.sh <command>
#   arm-b-settings  Read arm B's overrides from PR_BODY (a line "suitability-ab: K=V ...")
#                   and write them to $AB_DIR/arm-b.env. Rehearse mode uses AB_REHEARSE_SETTINGS.
#   wait-build      Wait for the PR workflow's image build for HEAD_SHA to finish.
#   start           Start arm A (defaults) and arm B (overrides) from IMAGE, wait until they
#                   serve, and record each arm's effective settings.
#   eval            Run the suitability suite AB_RUNS times against both arms, the two arms
#                   side by side in each run. MODE=rehearse scores synthetic answers (--dry-run).
#   stop            Save container logs and remove the arms.
#
# Inputs (environment): MODE (live|rehearse), AB_DIR, IMAGE, PR_BODY, HEAD_SHA, GH_REPO,
# GH_TOKEN, HF_TOKEN (live only), AB_RUNS, AB_HF_PROVIDER, AB_REHEARSE_SETTINGS.
set -euo pipefail

AB_DIR="${AB_DIR:-.tmp/suitability-ab}"
AB_RUNS="${AB_RUNS:-3}"
AB_HF_PROVIDER="${AB_HF_PROVIDER:-deepinfra}"
AB_REHEARSE_SETTINGS="${AB_REHEARSE_SETTINGS:-AGNAV_TOP_K=15 AGNAV_RRF_K=20}"
PROMPTS="app/tests/integration/suitability_prompts.json"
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

# Accept only AGNAV_* keys and plain values, one per token, so a PR body cannot
# inject other variables or shell syntax into the container environment.
write_settings() {
    local settings="$1" out="$2" token key value
    : > "$out"
    for token in $settings; do
        key="${token%%=*}"
        value="${token#*=}"
        if [[ "$token" != *=* ]] || ! [[ "$key" =~ ^AGNAV_[A-Z0-9_]{1,48}$ ]] || ! [[ "$value" =~ ^[A-Za-z0-9._:/-]{1,64}$ ]]; then
            die "invalid arm B setting '$token': use AGNAV_NAME=value (value: letters, digits, . _ : / -)"
        fi
        printf '%s=%s\n' "$key" "$value" >> "$out"
    done
    [ -s "$out" ] || die "arm B has no settings"
}

cmd_arm_b_settings() {
    require_mode
    mkdir -p "$AB_DIR"
    local settings
    if [ "$MODE" = rehearse ]; then
        settings="$AB_REHEARSE_SETTINGS"
    else
        settings=$(printf '%s\n' "${PR_BODY:-}" | tr -d '\r' | sed -n 's/^suitability-ab:[[:space:]]*//p' | head -n 1)
        [ -n "$settings" ] || die "add a line 'suitability-ab: AGNAV_NAME=value ...' to the PR body for arm B"
    fi
    write_settings "$settings" "$AB_DIR/arm-b.env"
    echo "Arm B settings:"
    cat "$AB_DIR/arm-b.env"
}

cmd_wait_build() {
    : "${HEAD_SHA:?}" "${GH_REPO:?}"
    local deadline=$((SECONDS + ${AB_BUILD_WAIT_SECONDS:-2400})) run_id status conclusion
    while :; do
        run_id=$(gh api "repos/$GH_REPO/actions/workflows/pr.yml/runs?head_sha=$HEAD_SHA&event=pull_request&per_page=1" --jq '.workflow_runs[0].id // empty')
        if [ -n "$run_id" ]; then
            read -r status conclusion < <(gh api "repos/$GH_REPO/actions/runs/$run_id/jobs?per_page=100" \
                --jq '[.jobs[] | select(.name == "Build & Push to GHCR")][0] | "\(.status // "missing") \(.conclusion // "none")"')
            case "$status $conclusion" in
                "completed success"|"completed skipped")
                    echo "PR run $run_id: image build $conclusion"
                    return 0
                    ;;
                completed\ *) die "PR run $run_id: image build $conclusion; nothing to test" ;;
            esac
            echo "PR run $run_id: image build $status"
        else
            echo "No PR workflow run for $HEAD_SHA yet"
        fi
        [ "$SECONDS" -lt "$deadline" ] || die "timed out waiting for the PR image build"
        sleep 30
    done
}

start_arm() {
    local name="$1" port="$2" settings_file="$3"
    local args=(run -d --name "ab-$name" -p "127.0.0.1:$port:7860"
        -e SPACE_ID=suitability-ab -e "AGNAV_HF_PROVIDER=$AB_HF_PROVIDER")
    if [ "$MODE" = live ]; then
        [ -n "${HF_TOKEN:-}" ] || die "HF_TOKEN is empty: the suitability-ab environment secret is missing"
        args+=(-e HF_TOKEN)
    fi
    [ -n "$settings_file" ] && args+=(--env-file "$settings_file")
    docker "${args[@]}" "$IMAGE" > /dev/null
}

wait_serving() {
    local name="$1" port="$2" deadline=$((SECONDS + 600))
    until curl -fsS "http://127.0.0.1:$port/api/version" > /dev/null 2>&1; do
        if [ "$(docker inspect -f '{{.State.Running}}' "ab-$name" 2>/dev/null)" != true ]; then
            docker logs "ab-$name" 2>&1 | tail -n 50 >&2 || true
            die "arm $name exited before serving"
        fi
        [ "$SECONDS" -lt "$deadline" ] || die "arm $name did not serve within 600s"
        sleep 5
    done
    echo "arm $name serving on port $port"
}

# Read the settings the app itself resolves, from inside each container.
record_settings() {
    local name="$1"
    docker exec "ab-$name" python -c '
import json, os
import indexing, services.llm as llm
print(json.dumps({
    "PROD_TOP_K": llm.PROD_TOP_K,
    "RRF_K": indexing._RRF_K,
    "AGNAV_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("AGNAV_")},
}))' 2>/dev/null | tail -n 1 > "$AB_DIR/settings-$name.json"
    echo "arm $name effective settings: $(cat "$AB_DIR/settings-$name.json")"
}

cmd_start() {
    require_mode
    : "${IMAGE:?}"
    [ -s "$AB_DIR/arm-b.env" ] || die "run arm-b-settings first"
    docker pull -q "$IMAGE" > /dev/null
    start_arm a "$PORT_A" ""
    start_arm b "$PORT_B" "$AB_DIR/arm-b.env"
    wait_serving a "$PORT_A"
    wait_serving b "$PORT_B"
    record_settings a
    record_settings b
    if cmp -s "$AB_DIR/settings-a.json" "$AB_DIR/settings-b.json"; then
        die "arms A and B resolved identical settings; arm B's overrides did not take effect"
    fi
}

run_arm() {
    local name="$1" port="$2" run="$3" report="$AB_DIR/$1-$3.json"
    local args=(--prompts "$PROMPTS" --data-dir app/data --json-report "$report")
    if [ "$MODE" = rehearse ]; then
        args+=(--dry-run)
    else
        args+=(--url "http://127.0.0.1:$port")
    fi
    # A failing prompt exits 1 and still writes the report; that is a measurement, not an error.
    python .github/scripts/eval_test_space.py "${args[@]}" > "$AB_DIR/$name-$run.log" 2>&1 || true
    [ -s "$report" ] || { tail -n 40 "$AB_DIR/$name-$run.log" >&2; die "arm $name run $run wrote no report"; }
}

# One-line summary of the settings an arm resolved, for the table.
effective() {
    python -c 'import json, sys; d = json.load(open(sys.argv[1])); print("top_k %s, rrf_k %s" % (d["PROD_TOP_K"], d["RRF_K"]))' "$1"
}

cmd_eval() {
    require_mode
    [[ "$AB_RUNS" =~ ^[1-9]$ ]] || die "AB_RUNS must be 1-9"
    local run pid_a pid_b reports=()
    for run in $(seq 1 "$AB_RUNS"); do
        echo "Run $run/$AB_RUNS: arms A and B side by side"
        run_arm a "$PORT_A" "$run" & pid_a=$!
        run_arm b "$PORT_B" "$run" & pid_b=$!
        wait "$pid_a" || die "arm a run $run failed"
        wait "$pid_b" || die "arm b run $run failed"
        reports+=(--report "a=$AB_DIR/a-$run.json" --report "b=$AB_DIR/b-$run.json")
    done
    # Assignments, not inline $(...): a failing substitution must stop the script.
    local label_a label_b overrides
    label_a=$(effective "$AB_DIR/settings-a.json")
    label_b=$(effective "$AB_DIR/settings-b.json")
    overrides=$(tr '\n' ' ' < "$AB_DIR/arm-b.env")
    python .github/scripts/suitability_ab.py --prompts "$PROMPTS" \
        --arm "a=defaults -> $label_a" \
        --arm "b=${overrides}-> $label_b" \
        "${reports[@]}" --markdown "$AB_DIR/ab.md" --json "$AB_DIR/ab.json"
}

cmd_stop() {
    mkdir -p "$AB_DIR"
    local name
    for name in a b; do
        docker logs "ab-$name" > "$AB_DIR/container-$name.log" 2>&1 || true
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
