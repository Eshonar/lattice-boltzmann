# Docker 빌드 환경

작성: 2026-12-11, 고침: 2026-12-11 (CUDA 없이 빌드하고 CPU만으로 돌리기, 4절과 5절).
Linux용 빌드와 테스트 환경을 Docker 이미지 둘로 둔다. Windows에서 MSVC로 하는 지금의 빌드
(`source tools/env.sh` 후 `cargo`)는 그대로다.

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
- CPU 장치를 NUMA 노드에 묶는 실행 (`devices.cpu_nodes`, `docs/spec/amr_pool.md` 14.53)은 메모리까지 묶으려면
  `CAP_SYS_NICE`가 필요하다 (Docker의 기본 seccomp가 `mbind`와 `set_mempolicy`를 막는다):
  `LBM_DOCKER_ARGS="--cap-add SYS_NICE"`. 없으면 스레드만 묶고, 실행이 시작할 때 그렇다고 알린다.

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

Linux 기기(GPU 없음, 28 스레드, Docker 27.1, 커널 6.8, ext4)에서 확인한 것이다.

| 항목 | 결과 |
| --- | --- |
| `linux` 이미지 | 만들어짐 (1.13 GB). rustc 1.100.1, g++ 13.3.0, Python 3.12.3 |
| `windows` 이미지 | 만들어짐 (9.93 GB). 위와 같고 nvcc 13.5 (V13.5.79). `LBM_DOCKER_GPUS=`로 GPU 없이 띄워 확인 |
| 컨테이너가 만든 파일의 소유자 | 호출한 사용자 (`target-docker-linux/`에 다른 소유자의 파일 0개) |
| 전체 워크스페이스 빌드 (`linux` 이미지, CUDA 없이) | 된다. 실행 파일, 예제, 테스트까지 5분 |
| 전체 워크스페이스의 `cargo test --release --workspace` (`linux` 이미지) | 970개 모두 통과, 무시 155개 (28분, 2026-12-11 바둑판 필터와 NUMA 장치를 더한 뒤) |
| `lbm run` (`linux` 이미지, `cases/cavity2d_re100_n32.toml` 2000 스텝) | CPU 28 스레드로 끝까지 돌고 체크포인트, VTK, 단면, `history.csv`를 쓴다 |
| `lbm-kernels`, `lbm-fxgpu` 빌드 (`windows` 이미지, GPU 없이) | GCC 13 + nvcc 13.5로 빌드되고 테스트 실행 파일이 CUDA 런타임과 링크된다 |
| 포트 공개 (`-p 127.0.0.1:47800:47800`, `linux` 이미지의 시험 서버) | 컨테이너 안에서 `0.0.0.0`에 붙은 서버는 호스트에서 닿고, `127.0.0.1`에 붙은 서버는 닿지 않음 |

- **GPU가 꼭 있어야 하는 테스트 63개**는 CUDA 없이 빌드했을 때 건너뛴다 (5절). 48개는 통째로, 15개는
  GPU가 필요한 부분만이다. 위의 970개에는 이렇게 건너뛴 것도 통과로 세어져 있다.
- **Linux에서 드러나 고친 것 둘**:
  - `lbm-ctl`의 설정 감시가 수정 시각과 길이가 그대로인 편집을 놓쳤다. 이 기기의 ext4는 수정 시각이
    1 ms 단위로 찍혀서, 지우고 같은 길이로 곧바로 다시 쓰면 시각이 그대로다 (200번 중 182번). NTFS는
    100 ns 단위라 Windows에서는 드러나지 않았다. 감시가 그런 판을 한 번 더 읽게 고쳤다
    (`docs/reports/io_control.md` 4절).
  - 압축성 실행이 호스트의 메모리를 Windows에서만 물었다. Linux에서는 `devices.balance.host_memory_gb`를
    적지 않으면 시작하지 못했고, 테스트 33개가 그래서 실패했다. Linux에서는 `/proc`을 읽는다
    (DESIGN 3.3).
- `windows` 이미지를 GPU 없이 띄우면 CUDA로 빌드된 채 장치가 없는 상태다. GPU가 필요한 테스트는
  `no CUDA device found`로 실패한다 (의도한 동작: GPU가 사라진 것을 건너뛴 테스트로 넘기지 않는다).
  그 상태에서 CPU 테스트만 돌리려면 `LBM_GPU=0`으로 빌드한다.
- `cargo fmt --all --check`는 지금 코드에서 2,625곳이 다르다고 나온다 (`lbm-ctl`은 0곳). CPU 전용
  작업 전에는 2,626곳이었고, 작업으로 늘어난 파일은 없다. `cargo clippy --workspace`는 `lbm-wall/src/detmath.rs`의 상수 두 개
  (`approx_constant`, 기본이 오류인 검사)에서 멈춘다. 그 검사를 끄고 보면 경고가 187개 있고, CPU 전용
  작업으로 바뀐 줄에는 없다.

**확인하지 못한 것** (Windows 기기나 GPU가 필요하다):

- Docker Desktop에서 `windows` 이미지 실행, `--gpus all`로 GPU가 보이는지, GPU 테스트.
- GCC + nvcc로 빌드한 GPU 커널을 실제로 돌리는 것. 빌드와 링크까지만 했다.
- `tools/docker.sh`의 Git Bash 분기 (경로 변환 끄기, `winpty`).
- 3절의 포트 공개와 공유 폴더를 Docker Desktop에서 쓰는 것 (포트 공개는 위 표처럼 Linux의
  Docker에서만 확인했다).
- Linux에서 낸 결과가 Windows의 결과와 비트 단위로 같은지 (DESIGN 9장 M4b의 기준). 두 기기의 결과를
  나란히 놓고 견준 적이 없다. Linux 안에서는 C++ CPU 커널이 Rust 참조 구현과 비트 단위로 같다는
  테스트들이 통과한다.

## 5. CUDA 없이 빌드하고 돌리기

GPU 커널을 빌드할지는 `lbm-kernels`와 `lbm-fxgpu`의 `build.rs`가 같은 규칙으로 정한다.

| `LBM_GPU` | 동작 |
| --- | --- |
| 없음 | Windows(MSVC)에서는 CUDA로 빌드한다. 그 밖에서는 nvcc가 있으면 (`CUDA_PATH`, `CUDA_HOME`, `/usr/local/cuda` 순) CUDA로, 없으면 CPU 전용으로 빌드한다 |
| `0` | CPU 전용으로 빌드한다 |
| `1` | CUDA로 빌드한다. Toolkit이 없으면 빌드가 실패한다 (`nvcc not found at …`) |

```bash
tools/docker.sh linux cargo build --release                                  # nvcc가 없어 CPU 전용
LBM_DOCKER_ARGS="-e LBM_GPU=0" tools/docker.sh windows cargo test -p lbm-kernels --release
```

- **CPU 전용 빌드가 하는 일**: GPU 라이브러리 자리에 대체 라이브러리를 넣는다. `build.rs`가 `.cu`
  소스에서 C ABI 함수의 정의를 읽어 (`lbm-kernels` 226개, `lbm-fxgpu` 12개), 같은 이름과 인자로 오류만
  돌려주는 함수를 만든다 (`LBM_ERR_NO_DEVICE`, `lbm-fxgpu`는 `FXK_ERR_CUDA`). `lbm_gpu_count`는 0을
  준다. Rust 쪽 선언과 코드는 그대로 링크되고, `lbm_kernels::gpu_built()`가 거짓이 된다. 빌드할 때
  `CPU-only build (…): the 226 GPU entry points fail with LBM_ERR_NO_DEVICE`라는 경고가 한 줄 나온다.
- **실행**: CUDA 없이 빌드한 실행 파일은 CPU 스레드가 혼자 계산한다. 케이스 파일의 `devices.gpus`는
  그대로 두어도 된다.
  - 등온 단일 레벨 실행은 두 장치가 격자를 나누는 것이 기본인데, CUDA 없이 빌드했으면 CPU가 모든
    patch를 맡고 로그에 `the kernels are built without CUDA: every patch is stepped by the CPU on 28
    threads`가 찍힌다. 압축성 실행도 CPU 하나로 돈다.
  - GPU를 콕 집어 요구하는 것은 시작하기 전에 오류로 끝난다: `LBM_SIM_OWNER=gpu`, `lbm devices`
    (`the GPU is asked to own every patch, but the kernels are built without CUDA (LBM_GPU=0, or no
    CUDA Toolkit at the build): there is no GPU to run on`).
  - **CUDA로 빌드했는데 CUDA 장치가 안 보이면 실행은 시작에서 오류로 끝난다** (사용자 결정
    2026-12-11, `Owner::on_this_machine`). CPU만으로 넘어가지 않는다: 드라이버나
    `CUDA_VISIBLE_DEVICES` 때문에 GPU가 사라진 것이 "몇 배 느린 실행"으로만 보이면 알아채기 어렵기
    때문이다. 케이스 파일을 읽기 전에 묻기 때문에 출력 디렉터리도 만들어지지 않는다. 오류는
    `no CUDA device is visible (…), and the kernels are built with CUDA: the run does not go on with
    the CPU alone. …`이다. 그런 기기에서 CPU만으로 돌리는 길은 둘이다: 실행할 때 `LBM_SIM_OWNER=cpu`를
    주거나, `LBM_GPU=0`으로 빌드한다. 압축성 pool 실행은 `devices.gpus`에 적힌 장치가 이 기기에 하나도
    없을 때도 같은 까닭으로 오류다 (일부만 없으면 전과 같이 있는 것만 쓴다, C-D37).
  - `cargo run`은 `.cargo/config.toml`의 스레드 수 48을 물려받는다. 빌드된 실행 파일을 직접 부르면
    논리 코어 수를 쓴다: `tools/docker.sh linux target-docker-linux/release/lbm run <케이스>`.
- **테스트**: GPU가 꼭 있어야 하는 테스트는 `lbm_kernels::gpu_for_test()`를 묻는다.
  - CUDA 없이 빌드했으면 건너뛴다고 한 줄 찍고 그 테스트(또는 GPU가 필요한 부분)를 넘어간다.
  - CUDA로 빌드했는데 장치가 없으면 `no CUDA device found`로 실패한다. Windows에서의 동작은 전과 같다.
  - `lbm-sim`과 `lbm-cli`의 테스트는 CUDA 없이 빌드했을 때 GPU의 몫을 CPU가 맡는다
    (`tests/common`의 `test_owner`). 장치끼리 견주는 곳은 CPU를 CPU와 견주게 되지만, 그 테스트가 보는
    나머지(재시작의 비트 일치, 질량 보존, 출력 파일, 캐비티 검증)는 그대로 검사한다. 격자를 두 장치가
    나누는 것 자체를 보는 테스트는 건너뛴다.
