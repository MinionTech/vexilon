#!/bin/bash
# TRIAL (#994), to be removed: time whole-agreement prompts on every provider with room for them.
# Inputs (environment): IMAGE, HF_TOKEN, OUT.
set -euo pipefail
OUT="${OUT:-.tmp/eval-prompts}"
[ -n "${IMAGE:-}" ] || { echo "::error::IMAGE is empty" >&2; exit 1; }
[ -n "${HF_TOKEN:-}" ] || { echo "::error::HF_TOKEN is empty" >&2; exit 1; }
mkdir -p "$OUT"
chmod 777 "$OUT"
PROVIDERS=(amazon-bedrock coreweave crusoe deepinfra featherless-ai friendli inferact-vllm inworld kt
    modelrun nextbit parasail primeintellect)
docker run --rm -e SPACE_ID=probe -e AGNAV_HF_PROVIDER=deepinfra -e AGNAV_FULL_AGREEMENT=true \
    -e AGNAV_LLM_MAX_RETRIES=0 -e HF_TOKEN \
    -v "$PWD/.github/scripts/probe_full_agreement.py:/tmp/probe.py:ro" -v "$PWD/$OUT:/out" \
    "$IMAGE" python /tmp/probe.py /out/probe.json "${PROVIDERS[@]}" 2> "$OUT/probe.log" | tee "$OUT/probe.out" ||
    { tail -n 40 "$OUT/probe.log" >&2; exit 1; }
grep '^|' "$OUT/probe.out" > "$OUT/table.md"
