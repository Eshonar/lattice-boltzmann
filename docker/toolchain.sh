#!/usr/bin/env bash
# Installs the build tools the images of docker/ share: the C++ compiler, Python and the Rust
# toolchain. Run as root while an image is built:
#   RUST_VERSION=<x.y.z> bash toolchain.sh
set -euo pipefail

: "${RUST_VERSION:?set RUST_VERSION to the Rust toolchain to install}"

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl git pkg-config python3 python-is-python3
rm -rf /var/lib/apt/lists/*

# The toolchain lives in the image (/opt), readable by every user. CARGO_HOME of a running
# container is /cargo instead (set by the Dockerfiles): the registry and git caches go to the
# volume tools/docker.sh mounts there.
export RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
    sh -s -- -y --no-modify-path --profile minimal \
        --default-toolchain "$RUST_VERSION" --component rustfmt --component clippy
chmod -R a+rX /opt/rustup /opt/cargo

# World-writable with the sticky bit, like /tmp: a new named volume mounted here takes the mode
# over, so a container started as the host user (tools/docker.sh on Linux) can write to it.
mkdir -p /cargo
chmod 1777 /cargo
