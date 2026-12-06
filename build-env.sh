#!/usr/bin/env bash
# Build the agent's environment image with docker.
#
#   ./build-env.sh
set -euo pipefail
TAG="${TAG:-tiny-harness-env:latest}"
cd "$(dirname "$0")"
echo "building $TAG…"
docker build -t "$TAG" .
echo "done: $TAG"
