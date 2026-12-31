#!/usr/bin/env bash
# Stop a deployment whose image was built from different app code than the commit being deployed.
# Happens when a pull request merges before its image is built: the newest older image is found instead.
# Usage: check_image_is_current.sh <image reference> <commit>
set -euo pipefail

IMAGE="${1:?image reference is required}"
COMMIT="${2:?commit is required}"

# One platform gives an object; several give a map of them.
revision="$(docker buildx imagetools inspect "$IMAGE" --format '{{json .Image}}' |
  jq -r '[.. | objects | .Labels? // empty | .["org.opencontainers.image.revision"] // empty] | unique | join(" ")')"
if [[ ! "$revision" =~ ^[0-9a-f]{40}$ ]]; then
  echo "::error::Cannot tell which commit $IMAGE was built from (label: '$revision')." >&2
  exit 1
fi

git fetch --quiet origin "$revision"
# app/ is everything the image is built from; the tests in it do not change how the app runs.
changed="$(git diff --name-only "$revision" "$COMMIT" -- app ':!app/tests')"
if [ -n "$changed" ]; then
  echo "::error::The image was built from ${revision:0:7}, which does not match ${COMMIT:0:7}. Wait for the pull request's \"Build & Push to GHCR\" job, then re-run this job." >&2
  echo "Files that differ:" >&2
  echo "$changed" >&2
  exit 1
fi
echo "✅ The image was built from ${revision:0:7}, which matches ${COMMIT:0:7}."
