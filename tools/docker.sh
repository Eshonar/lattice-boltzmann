#!/usr/bin/env bash
# Runs a command in one of the build containers of docker/, with this repository at /work.
#
#   tools/docker.sh <linux|windows> build         build the image again
#   tools/docker.sh <linux|windows> [shell]       interactive shell
#   tools/docker.sh <linux|windows> <command...>  e.g. cargo test -p lbm-core --release
#
#   linux    CPU-only image (docker/linux/Dockerfile), for Linux hosts.
#   windows  CPU + CUDA image (docker/windows/Dockerfile) for Docker Desktop on Windows with
#            the WSL 2 backend, started with --gpus all. It is a Linux container: what it
#            builds are Linux executables.
#
# The image is built on first use. Build output goes to target-docker-<linux|windows>/ in the
# repository, apart from target/ of a native build; cargo's download cache is the volume
# `lbm-cargo`.
#
# Environment:
#   LBM_DOCKER_ARGS  extra `docker run` arguments, split at spaces, e.g.
#                    "-p 127.0.0.1:7777:7777 -v C:/runs:/runs"
#   LBM_DOCKER_GPUS  value of --gpus for the windows image, default `all`. Empty starts the
#                    container without a GPU (nvcc still compiles).
#
# The Git Bash (Windows) branches below have NOT been run: written on a Linux host.
set -euo pipefail

usage() {
    sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' >&2
    exit 2
}

kind="${1:-}"
case "$kind" in
linux | windows) shift ;;
*) usage ;;
esac

root="$(cd "$(dirname "$0")/.." && pwd)"
git_bash=0
case "$(uname -s)" in
MINGW* | MSYS*)
    git_bash=1
    # Windows form of the path for docker.exe, and no rewriting of /work and the like.
    root="$(cd "$root" && pwd -W)"
    export MSYS_NO_PATHCONV=1
    ;;
esac

dockerfile="$root/docker/$kind/Dockerfile"
# Without a carriage return: a checkout made with core.autocrlf before .gitattributes named
# the Dockerfiles still has CRLF line endings.
rust_version="$(sed -n 's/^ARG RUST_VERSION=//p' "$dockerfile" | tr -d '\r')"
[ -n "$rust_version" ] || {
    echo "docker.sh: no 'ARG RUST_VERSION=' in $dockerfile" >&2
    exit 1
}
image="lbm-dev-$kind:$rust_version"

build() {
    docker build -t "$image" -f "$dockerfile" "$root/docker"
}

if [ "${1:-}" = build ]; then
    build
    exit
fi
docker image inspect "$image" >/dev/null 2>&1 || build

args=(run --rm
    -v "$root:/work" -w /work
    -v lbm-cargo:/cargo
    -e "CARGO_TARGET_DIR=/work/target-docker-$kind")
if [ "$git_bash" = 0 ]; then
    # Files the container writes to the repository belong to the caller, not to root.
    args+=(--user "$(id -u):$(id -g)" -e HOME=/tmp)
fi
if [ "$kind" = windows ]; then
    gpus="${LBM_DOCKER_GPUS-all}"
    [ -z "$gpus" ] || args+=(--gpus "$gpus")
fi
run=(docker)
if [ -t 0 ] && [ -t 1 ]; then
    args+=(-it)
    # mintty is not a console: docker.exe needs winpty for an interactive session.
    if [ "$git_bash" = 1 ] && command -v winpty >/dev/null 2>&1; then
        run=(winpty docker)
    fi
fi
if [ -n "${LBM_DOCKER_ARGS:-}" ]; then
    read -r -a extra <<<"$LBM_DOCKER_ARGS"
    args+=("${extra[@]}")
fi

if [ $# -eq 0 ] || [ "$1" = shell ]; then
    set -- bash
fi
exec "${run[@]}" "${args[@]}" "$image" "$@"
