# CPU-only build and test environment for Linux hosts: GCC, Python and the Rust toolchain,
# no CUDA. The build context is docker/ (tools/docker.sh linux build does this):
#   docker build -t lbm-dev-linux:<rust version> -f docker/linux/Dockerfile docker
FROM ubuntu:24.04

ARG RUST_VERSION=1.100.1
COPY toolchain.sh /tmp/toolchain.sh
RUN RUST_VERSION=${RUST_VERSION} bash /tmp/toolchain.sh && rm /tmp/toolchain.sh

# RUSTUP_TOOLCHAIN makes cargo use the toolchain of the image whatever rust-toolchain.toml
# names ("stable"), so that a container never downloads one.
ENV RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/cargo \
    RUSTUP_TOOLCHAIN=${RUST_VERSION} \
    PATH=/opt/cargo/bin:${PATH}
WORKDIR /work
