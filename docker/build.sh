#!/bin/bash
# Build the image from a committed tree (git archive: nothing uncommitted, no data, no caches) and a verified
# static ffmpeg tarball (not committed: GPL binary).
#   docker/build.sh FFMPEG_TARBALL [REF] [cpu|cu126]     -> image voice-analyser:<short sha>[-cpu]
set -euo pipefail
FF=${1:?ffmpeg tarball}
REF=${2:-HEAD}
FLAVOUR=${3:-cu126}
REPO=$(cd "$(dirname "$0")/.." && pwd)
SHA=$(git -C "$REPO" rev-parse --short "$REF")
CTX=$(mktemp -d)
trap 'rm -rf "$CTX"' EXIT
mkdir "$CTX/src"
git -C "$REPO" archive "$REF" | tar -x -C "$CTX/src"
cp "$CTX/src/docker/Dockerfile" "$CTX/Dockerfile"
cp "$FF" "$CTX/ffmpeg-static.tar.xz"
TAG="voice-analyser:$SHA"
ARGS=()
if [ "$FLAVOUR" = cpu ]; then
  ARGS+=(--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu)
  TAG="$TAG-cpu"
fi
docker build "${ARGS[@]}" -t "$TAG" "$CTX"
echo "$TAG"
