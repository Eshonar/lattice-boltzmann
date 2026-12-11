# Docker 빌드 환경

작성: 2026-12-11. Linux용 빌드와 테스트 환경을 Docker 이미지 둘로 둔다. Windows에서 MSVC로 하는
지금의 빌드(`source tools/env.sh` 후 `cargo`)는 그대로다.

| 이미지 | 어디서 쓰나 | 바탕 | 들어 있는 것 |
| --- | --- | --- | --- |
| `linux` (`docker/linux/Dockerfile`) | Linux 기기 | `ubuntu:24.04` | GCC 13.3, Python 3.12, Rust 1.100.1 (rustfmt, clippy). CUDA 없음 |
| `windows` (`docker/windows/Dockerfile`) | Windows의 Docker Desktop (WSL 2) | `nvidia/cuda:13.5.1-devel-ubuntu24.04` | 위와 같은 것 + CUDA Toolkit 13.5 (nvcc). `--gpus all`로 GPU를 쓴다 |

두 이미지의 공통 부분(컴파일러, Python, Rust)은 `docker/toolchain.sh` 하나가 설치한다.

**`windows` 이미지도 Linux 컨테이너다.** Windows 네이티브 컨테이너는 GPU 가속이 DirectX뿐이라
CUDA를 돌릴 수 없다. 그래서 Windows에서는 WSL 2 위의 Linux 컨테이너에 GPU를 넘기는 길을 쓴다.
이 컨테이너가 만드는 것은 Linux 실행 파일이고, Windows에서 바로 도는 `lbm.exe`는 지금처럼
MSVC로 빌드한다.

## 1. 사용법

```bash
tools/docker.sh linux build                             # 이미지를 (다시) 만든다
tools/docker.sh linux                                   # 셸
tools/docker.sh linux cargo test -p lbm-core --release  # 명령 하나
tools/docker.sh windows cargo test -p lbm-core --release
```

- 이미지는 처음 쓸 때 저절로 만들어진다. `docker/` 아래를 고쳤으면 `build`로 다시 만든다.
  이미지 이름은 `lbm-dev-<linux|windows>:<Rust 판>`이고, Rust 판은 Dockerfile의
  `ARG RUST_VERSION`에서 읽는다 (판을 올리면 새 이름의 이미지가 만들어진다).
- 저장소가 컨테이너의 `/work`에 붙는다. 빌드 결과는 저장소의 `target-docker-linux/`,
  `target-docker-windows/`에 생겨서 Windows 네이티브 빌드의 `target/`과 섞이지 않는다
  (`.gitignore`의 `/target-*/`에 걸린다).
- cargo가 내려받은 크레이트는 Docker 볼륨 `lbm-cargo`에 남아 두 이미지가 같이 쓴다.
- Linux 기기에서는 컨테이너가 호출한 사용자의 uid로 돈다. 저장소에 생기는 파일이 root 소유가
  되지 않는다.
- 컨테이너 안에서는 `rust-toolchain.toml`의 `stable` 대신 이미지에 든 판을 쓴다
  (`RUSTUP_TOOLCHAIN`). 실행 중에 툴체인을 내려받지 않는다.
- `source tools/env.sh`는 Git Bash 밖에서는 아무 일도 하지 않는다. 컨테이너에서는 필요 없다.

환경 변수:

| 변수 | 뜻 |
| --- | --- |
| `LBM_DOCKER_ARGS` | `docker run`에 덧붙일 인자 (빈칸으로 나눔). 포트, 폴더, 환경 변수 |
| `LBM_DOCKER_GPUS` | `windows` 이미지의 `--gpus` 값. 기본 `all`. 비우면 GPU 없이 뜬다 (nvcc 컴파일은 된다) |

`.cargo/config.toml`은 `cargo test`의 스레드 수를 48로 둔다 (원래 기기 기준). 코어가 적은 기기에서는
이미 있는 환경 변수를 덮지 않는 점을 써서 낮춘다:

```bash
LBM_DOCKER_ARGS="-e RAYON_NUM_THREADS=28 -e RUST_TEST_THREADS=28" tools/docker.sh linux cargo test -p lbm-ref --release
```

## 2. Windows에서 준비할 것

1. Docker Desktop을 WSL 2 백엔드로 설치하고, Linux 컨테이너 모드로 둔다.
2. WSL 2의 GPU를 지원하는 NVIDIA 드라이버를 설치한다 (지금의 일반 드라이버에 들어 있다).
   `wsl --update`로 WSL 커널을 최신으로 한다.
3. Git Bash에서 `tools/docker.sh windows nvidia-smi`로 GPU가 보이는지 확인한다.

저장소가 Windows 드라이브에 있으면 `/work`의 파일 입출력이 WSL 2 경계를 넘느라 느리다. 빌드가
느리면 저장소를 WSL 2 파일 시스템 안에 받아서 거기서 `tools/docker.sh`를 부른다.

## 3. Windows 도구와의 통신

Windows에서 도는 도구(실행 중 그림을 보여 주는 UI, CAD 전처리)는 컨테이너 안의 솔버와 두 길로
이어진다. 같은 방식이 Windows 네이티브로 돌린 솔버에도 통하므로, 도구는 솔버가 어디서 도는지
몰라도 된다.

- **TCP**: 컨테이너 포트를 Windows에 연다. Windows 프로그램은 `localhost:47800`으로 붙는다.

  ```bash
  LBM_DOCKER_ARGS="-p 127.0.0.1:47800:47800" tools/docker.sh windows <솔버 명령>
  ```

  솔버의 제어 서버(DESIGN 8장, `lbm-ctl`)가 한 줄에 JSON 하나로 상태 조회, 값 변경, 중지, 단면
  그림 요청을 받는다. **지금은 제어 서버가 `127.0.0.1`에만 붙어서 (`lbm-ctl/src/server.rs`)
  컨테이너 밖에서 닿지 않는다.** 컨테이너 안의 127.0.0.1은 컨테이너 자신뿐이기 때문이다. 붙는
  주소를 고를 수 있게 고쳐야 한다 (컨테이너에서는 `0.0.0.0`, 바깥 공개는 위처럼 `127.0.0.1:`로
  묶어 이 기기에서만 닿게 한다).
- **공유 폴더**: Windows 폴더를 컨테이너에 붙인다. 솔버가 쓴 PNG를 UI가 읽고, CAD 도구가 만든
  STL을 솔버가 읽는다.

  ```bash
  LBM_DOCKER_ARGS="-v C:/lbm-runs:/runs" tools/docker.sh windows <솔버 명령>
  ```

  Windows 드라이브를 붙인 폴더는 큰 파일(체크포인트, VTK)을 쓰기에 느리다. 큰 파일은 Docker
  볼륨이나 WSL 2 파일 시스템에 두고, 그림과 형상만 공유 폴더로 주고받는다. 경계를 넘는 파일 변경
  알림은 믿기 어려우니 도구는 주기적으로 확인하거나 TCP로 알림을 받는다 (솔버의 설정 파일 감시는
  원래 20 ms마다 수정 시각을 보는 방식이라 그대로 된다).

## 4. 지금 상태 (2026-12-11)

Linux 기기(GPU 없음, Docker 27.1, 커널 6.8, ext4)에서 확인한 것이다.

| 항목 | 결과 |
| --- | --- |
| `linux` 이미지 | 만들어짐 (1.13 GB). rustc 1.100.1, g++ 13.3.0, Python 3.12.3 |
| `windows` 이미지 | 만들어짐 (9.93 GB). 위와 같고 nvcc 13.5 (V13.5.79). `LBM_DOCKER_GPUS=`로 GPU 없이 띄워 확인 |
| 컨테이너가 만든 파일의 소유자 | 호출한 사용자 (`target-docker-linux/`에 다른 소유자의 파일 0개) |
| 커널에 기대지 않는 크레이트 12개의 `cargo test --release` (`linux` 이미지) | 528개 모두 통과, 무시 104개 |
| `lbm-kernels` 빌드 (`windows` 이미지, GPU 없이) | 지금 `build.rs` 그대로 된다. 테스트 실행 파일 19개가 CUDA 런타임과 링크됨 |
| 포트 공개 (`-p 127.0.0.1:47800:47800`, `linux` 이미지의 시험 서버) | 컨테이너 안에서 `0.0.0.0`에 붙은 서버는 호스트에서 닿고, `127.0.0.1`에 붙은 서버는 닿지 않음 |

- **테스트한 크레이트**: `lbm-bc`, `lbm-core`, `lbm-ctl`, `lbm-fxexp`, `lbm-geom`, `lbm-init`, `lbm-io`,
  `lbm-mesh`, `lbm-pack`, `lbm-ref`, `lbm-stab`, `lbm-wall`.
- **Linux에서 드러나 고친 것 하나**: `lbm-ctl`의 설정 감시가 수정 시각과 길이가 그대로인 편집을
  놓쳤다. 이 기기의 ext4는 수정 시각이 1 ms 단위로 찍혀서, 지우고 같은 길이로 곧바로 다시 쓰면 시각이
  그대로다 (200번 중 182번). NTFS는 100 ns 단위라 Windows에서는 드러나지 않았고, 여기서는
  `tests/watcher.rs`의 시험 하나가 8번 돌려 8번 실패했다. 감시가 그런 판을 한 번 더 읽게 고쳤다
  (`docs/reports/io_control.md` 4절). 고친 뒤 `lbm-ctl` 전체를 15번 돌려 15번 통과했다.
- **커널 크레이트(`lbm-kernels`, `lbm-fxgpu`)는 아직 다 되지 않는다.** `lbm-amr`, `lbm-cli`,
  `lbm-comp`(테스트), `lbm-pool`, `lbm-sim`이 `lbm-kernels`에 기댄다.
  - `linux` 이미지: C++ CPU 커널은 GCC 13으로 컴파일되지만, `lbm-kernels/build.rs`가 nvcc를 반드시
    요구해서 `nvcc not found at /usr/local/cuda/bin/nvcc`로 멈춘다. CUDA 없이 빌드하는 길은 다음
    작업이다.
  - `windows` 이미지: `lbm-kernels`는 빌드된다. `build.rs`의 GCC + nvcc 분기(지금까지 돌려 본 적 없다고
    적혀 있던 부분)가 그대로 통했다: CPU 라이브러리는 GCC 13, GPU 라이브러리는 nvcc 13.5. GPU 없이
    도는 `tests/collision.rs`는 11개 모두 통과했다. GPU가 필요한 테스트는 GPU 없는 이 기기에서
    실패한다 (`tests/constants.rs`의 `gpu_tables_equal_lbm_core`). GPU 코드를 실제로 돌려 본 것은 아니다.
  - `lbm-fxgpu`: `windows` 이미지에서 `build.rs`가 `nvcc.exe`를 고정해 찾다가 멈춘다
    (`nvcc not found at /usr/local/cuda/bin/nvcc.exe`). `linux` 이미지에서는 기대는 `lbm-kernels`가
    먼저 멈춰서 거기까지 가지 못한다.
- `cargo fmt --all --check`는 지금 코드에서 2,626곳이 다르다고 나온다 (이 문서의 변경과 무관하다.
  Rust 코드는 고치지 않았다).

**확인하지 못한 것** (Windows 기기가 필요하다):

- Docker Desktop에서 `windows` 이미지 실행, `--gpus all`로 GPU가 보이는지, GPU 테스트.
- `tools/docker.sh`의 Git Bash 분기 (경로 변환 끄기, `winpty`).
- 3절의 포트 공개와 공유 폴더를 Docker Desktop에서 쓰는 것 (포트 공개는 위 표처럼 Linux의
  Docker에서만 확인했다).
