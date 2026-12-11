# Source this from Git Bash to get the build tools on PATH in a shell that was opened
# before they were installed:   source tools/env.sh
# Does nothing outside Git Bash (Linux, the containers of tools/docker.sh): the tools are
# already on PATH there, and CUDA_PATH must not become a Windows path.
case "$(uname -s)" in
MINGW* | MSYS*)
    export CUDA_PATH="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
    export PATH="/c/Users/$USERNAME/.cargo/bin:/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin:/c/Users/$USERNAME/AppData/Local/Programs/Python/Python312:/c/Users/$USERNAME/AppData/Local/Programs/Python/Python312/Scripts:$PATH"
    ;;
esac
