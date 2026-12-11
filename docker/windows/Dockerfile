# CPU + CUDA build and test environment for Windows hosts: a Linux container for Docker Desktop
# with the WSL 2 backend, started with `--gpus all` (tools/docker.sh windows). Windows-native
# containers cannot run CUDA, so this is the container route to the GPU on Windows; what it
# builds are Linux executables. The CUDA version follows the native Windows toolchain (13.5).
# The build context is docker/ (tools/docker.sh windows build does this):
#   docker build -t lbm-dev-windows:<rust version> -f docker/windows/Dockerfile docker
FROM nvidia/cuda:13.5.1-devel-ubuntu24.04

ARG RUST_VERSION=1.100.1
COPY toolchain.sh /tmp/toolchain.sh
RUN RUST_VERSION=${RUST_VERSION} bash /tmp/toolchain.sh && rm /tmp/toolchain.sh

# RUSTUP_TOOLCHAIN makes cargo use the toolchain of the image whatever rust-toolchain.toml
# names ("stable"), so that a container never downloads one. CUDA_PATH is where the kernel
# build scripts look for nvcc.
ENV RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/cargo \
    RUSTUP_TOOLCHAIN=${RUST_VERSION} \
    CUDA_PATH=/usr/local/cuda \
    PATH=/opt/cargo/bin:${PATH}
WORKDIR /work
