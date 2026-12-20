# 벽만 D/1024인 원기둥: 다른 장치에서 돌려 속도 견주기

작성: 2026-12-19. 처음에는 32비트 산술로 쟀는데, 그 산술을 걷어내서 (`docs/spec/compressible.md` 17.10) 지금은 int64로 돈다.
**int64의 견줄 값은 아직 없다.**

이 문서만 읽고 빌드, 실행, 보고까지 할 수 있게 적었다. 다른 기기의 사람이나 코딩 에이전트가 읽는 것을 전제로 한다.

**할 일.** 같은 케이스를 같은 설정으로 20스텝 돌려 스텝당 시간을 재고, 8절의 표를 채워 돌려준다. 케이스의 물리 설정,
격자, 산술은 바꾸지 않는다. 소스를 고쳐야만 돌아간다면 고치기 전에 무엇이 막혔는지 먼저 알린다. 커밋은 하지 않는다.

## 1. 무엇을 도는가

- 원기둥 (지름 D = 1 m, 폭 0.25 D), Re 3.6e6, 마하 0.3. 케이스 파일은 `cases/cylinder_wall_d1024.toml`.
- 벽 둘레의 셀만 D/1024이고 후류는 D/256까지만 잘게 나뉜다 (`flow_max_level = 4`, `docs/spec/amr_pool.md` 14.60).
- 압축성 격자볼츠만 D3Q27, 64비트 정수 산술 (`arithmetic = "int64"`, 기본값), SA-DDES, 벽 모델.
- 레벨 0의 한 스텝이 레벨 6에서는 64스텝이다.

| 벽 셀 | `max_level` | `pixel_size` | 처음 셀 수 | 한 스텝의 셀 갱신 | GPU 메모리 (적어도) |
| --- | --- | --- | --- | --- | --- |
| D/1024 | 6 | 0.0009765625 | 2,831만 | 11.78억 | 약 21 GiB (어림) |
| D/512 | 5 | 0.001953125 | 약 560만 | 1.48억 | 약 6 GiB (어림) |
| D/256 | 4 | 0.00390625 | 227만 | 1,933만 | 약 3 GiB (어림) |

- D/1024의 21 GiB는 벽 표 9.4 (32비트 산술에서 잰 값이라 더 클 수 있다), 셀 9.5, 트리 1.0, 여유 1.2 GiB의 합이다. 남는 GPU
  메모리는 프로그램이 셀 자리로 미리 잡으므로 `nvidia-smi`에는 거의 가득 찬 것으로 보인다. 24 GB 장치에 들어가는지는
  int64로 아직 돌려 보지 않았다. 들어가지 않으면 D/512로 견준다.
- D/1024의 호스트 메모리는 벽을 자르는 동안 17 GiB쯤이다. Windows는 GPU에 잡은 메모리도 프로세스의 커밋으로 세므로
  그 둘을 더한 만큼 (40 GiB쯤) 커밋이 남아 있어야 한다.
- **벽 계산의 비중이 큰 케이스다.** D/1024에서는 가장 잔 셀 1,680만 개 가운데 벽 노드가 210만, 그 바깥 고리가 211만이다.
  그래서 셀 갱신 속도가 벽 없는 상자의 4분의 1쯤으로 나온다. 벽 없는 속도는 6절에서 따로 잰다.

## 2. 받기

이 문서와 케이스 파일은 아직 커밋하지 않았다. 다른 기기로는 소스 폴더를 그대로 옮긴다. 커밋한 뒤라면 저장소를 받고
`git rev-parse HEAD`를 보고에 적는다.

## 3. 빌드

공통: Rust stable (1.100에서 확인), C++17 컴파일러, GPU를 쓰려면 CUDA Toolkit (13.5에서 확인). Python 3.12는 표준 라이브러리만
쓴다.

GPU의 세대를 맞춘다. 기본은 `sm_86` (RTX 30)이다. 값은 `nvidia-smi --query-gpu=name,compute_cap --format=csv`의
`compute_cap`에서 점을 뺀 것이다 (8.9이면 `sm_89`, 9.0이면 `sm_90`, 12.0이면 `sm_120`).

**Windows (MSVC, Git Bash).** 견줄 값을 잰 길이다.

```bash
source tools/env.sh                 # CUDA 13.5의 기본 설치 경로를 쓴다. 다른 판이면 CUDA_PATH를 직접 둔다
export LBM_CUDA_ARCH=sm_86          # 장치에 맞게
cargo build --release -p lbm-cli
```

**Linux (GCC + nvcc).**

```bash
export LBM_GPU=1                    # nvcc를 못 찾으면 CPU 전용으로 넘어가지 않고 실패한다
export CUDA_PATH=/usr/local/cuda    # 설치한 곳
export LBM_CUDA_ARCH=sm_90          # 장치에 맞게
cargo build --release -p lbm-cli
```

- Linux의 GPU 빌드는 **빌드와 링크까지만 확인했고 GPU에서 돌려 본 적이 없다** (`docs/docker.md` 4절). 4절의 확인이
  그래서 더 중요하다.
- 컨테이너를 쓰려면 `docs/docker.md`의 `windows` 이미지다 (이름과 달리 CUDA가 든 Linux 이미지다).
- `LBM_FMAD`와 `LBM_CXX_DEFINES`는 두지 않는다. 결과의 비트가 바뀌어 견줄 수 없다.
- 실행 파일은 `target/release/lbm` (Windows는 `lbm.exe`)이다.

## 4. 먼저 작은 것으로 확인 (D/256, 20스텝)

몇 분이면 끝난다. 빌드가 맞는지, 값이 같은지 본다.

```bash
mkdir -p runs
sed -e 's/cylinder_wall_d1024"/cylinder_wall_d256_speed"/' \
    -e 's/^max_level = 6 /max_level = 4 /' \
    -e 's/^pixel_size = [0-9.]*/pixel_size = 0.00390625/' \
    -e 's/^max_time = .*/max_steps = 20/' \
    cases/cylinder_wall_d1024.toml > cases/cylinder_wall_d256_speed.toml
LBM_SIM_OWNER=gpu ./target/release/lbm run cases/cylinder_wall_d256_speed.toml > runs/d256_speed.log 2>&1
cut -d, -f1,3,4 runs/cylinder_wall_d256_speed/forces.csv
```

- 새 케이스 파일은 `cases/` 안에 둔다: 형상 파일의 경로 (`geometry/cylinder_span4.stl`)가 케이스 파일을 기준으로 한다.
- 돌기 전에 `grep -nE "^max_|^pixel|^output_dir" <케이스 파일>`로 네 줄이 바뀌었는지 본다.

힘의 견줄 값은 아직 없다. 정수 경로는 장치가 달라도 같은 비트가 나오게 만들었고, 같은 기기의 CPU와 GPU 사이에서
시험한다. 그래서 `LBM_SIM_OWNER=cpu`로 한 번 더 돌려 두 `forces.csv`가 같은지 본다 (앞의 것을 먼저 다른 이름으로 옮겨 둔다). 컴파일러나 운영체제가 다르면 뒷자리가
달라질 수 있다 (재 본 적 없다). 앞의 네 자리쯤이 다르면 속도를 재지 말고 알린다.

## 5. 속도 재기 (D/1024, 20스텝)

```bash
sed -e 's/cylinder_wall_d1024"/cylinder_wall_d1024_speed"/' \
    -e 's/^max_time = .*/max_steps = 20/' \
    cases/cylinder_wall_d1024.toml > cases/cylinder_wall_d1024_speed.toml
LBM_SIM_OWNER=gpu ./target/release/lbm run cases/cylinder_wall_d1024_speed.toml > runs/d1024_speed.log 2>&1
python tools/step_speed.py runs/d1024_speed.log
```

- **시작이 길다.** 벽을 자르고 표를 만드는 일은 CPU가 한다 (48스레드로 16분). 그동안 로그는 조용하고 GPU는 논다. 멈춘
  것이 아니다. `cpu_threads`는 그 기기의 논리 코어 수에 맞춰도 된다 (비트가 바뀌지 않는다).
- `LBM_SIM_OWNER=gpu`를 빼면 CPU와 GPU가 격자를 나눠 돈다. 장치 하나의 속도를 보려면 꼭 둔다.
- GPU가 여럿이면 `[devices] gpus = [0]`의 번호로 하나를 고른다.
- 다른 일이 GPU를 쓰지 않을 때 잰다. `nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu
  --format=csv -l 10`을 옆에 켜 두면 클럭이 떨어졌는지 알 수 있다.
- 끝에 `threads should not terminate unexpectedly`라는 패닉이 찍힐 수 있다. `ran steps 0..20` 줄이 나온 뒤라면 프로그램이
  닫힐 때의 알려진 문제이고 결과와 상관없다.
- D/512로 견줄 때는 4절의 명령에서 `max_level = 5`, `pixel_size = 0.001953125`로 바꾼다.

**재는 값.** 로그의 `step times` 줄이 레벨 0 한 스텝의 시간이고 4스텝마다 하나씩 나온다. `tools/step_speed.py`가 그 줄과
레벨마다의 patch 수에서 초당 셀 갱신을 셈한다. 처음 4스텝은 예열이 섞여 평균에서 뺀다. 20스텝 동안 격자는 바뀌지 않는다.

**견줄 값.** 시작은 Threadripper 3970X의 48스레드에서 967초였다 (벽을 자르는 일이라 산술과 상관없다). 스텝당 시간은 int64로
아직 재지 않았다.

## 6. 벽 없는 상자의 속도 (있으면 좋은 값)

`LBM_SIM_OWNER` 없이 4절의 D/256 케이스를 `max_steps = 2`로 돌리면, 프로그램이 시작할 때 장치마다 한 레벨 상자의 속도를 재어
`devices:` 줄에 적는다 (`GPU 0 (... M cell updates/s on a box of one level ...)`).

견줄 값: RTX 3090에서 60.1, Threadripper 3970X의 48스레드에서 6.6 (100만 셀 갱신/초). 64비트 정수가 느린 장치인지 여기서
드러난다.

## 7. CUDA가 아닌 장치라면

이 프로그램에는 CUDA 말고 다른 가속기용 커널이 **없다**. 그런 장치에서 지금 할 수 있는 것은 CPU로 도는 것뿐이다
(`LBM_GPU=0`으로 빌드하고 `LBM_SIM_OWNER=cpu`). 그때는 `[amr] memory_gb`를 줄인다 (D/256이면 8). 60을 그대로 두면 프로그램이
호스트 메모리를 70 GiB 넘게 미리 잡는다. CPU의 값을 그 가속기의 속도로 적지 않는다.

옮기려면 큰 일이므로 먼저 묻는다. 어디를 보아야 하는지만 적는다.

- 셀과 벽의 계산은 `crates/lbm-kernels/cxx/include/lbm/`의 헤더에 있고 CPU와 GPU가 같은 것을 쓴다. 장치마다 다른 것은
  `cxx/src/cpu/*.cpp`와 `cxx/src/gpu/*.cu`의 호출부이고, 겉모양은 C ABI (`cxx/include/lbm_*.h`) 하나다.
- 이 케이스가 쓰는 장치 쪽 부분: `pool_comp_step`, `pool_step`, `comp`, `wall_comp` (스텝), `indicator`, `pool_plan`,
  `pool_tree`, `pool_move`, `pool_move_comp` (재격자화).
- 맞게 옮겼는지는 CPU와 같은 비트인지로 확인한다 (4절, `cargo test -p lbm-sim --release --test comp_pool_devices`).

## 8. 돌려줄 것

| 항목 | 값 |
| --- | --- |
| 소스의 판 (커밋이 있으면 `git rev-parse HEAD`), 고쳤으면 그 내용 | |
| 장치, 메모리, 드라이버, CUDA 판, `LBM_CUDA_ARCH` | |
| CPU, 스레드 수, 운영체제, C++ 컴파일러 | |
| 4절의 힘이 CPU와 GPU에서 같은가 (다르면 몇째 자리부터) | |
| D/1024 (또는 D/512) 스텝당 시간, 초당 셀 갱신 | |
| 시작에 걸린 시간 | |
| 도는 동안의 클럭과 전력 | |
| 6절의 상자 속도 | |

`runs/*_speed.log`와 `forces.csv`도 같이 둔다.

## 9. 끝까지 돌릴 때 (선택)

케이스 파일을 그대로 돌리면 1,120스텝 (0.104 s)이다.

```bash
LBM_SIM_OWNER=gpu ./target/release/lbm run cases/cylinder_wall_d1024.toml > runs/d1024.log 2>&1
python tools/lbmctl.py --run-dir runs/cylinder_wall_d1024 --timeout 0 stop      # 중간에 멈출 때
```

- 시작 램프는 527스텝에 끝난다. 박리 위치와 항력은 800스텝부터 본다 (`forces.csv`의 `drag_coefficient`,
  `slice_data/wake_*.vti`의 속도, 80스텝마다).
- 이 실험이 보려는 것은 벽 셀이 작아지면 박리가 실험값 (앞 정체점에서 115 ~ 125°) 쪽으로 오는지다. 지금까지 D/128에서
  154 ~ 157°, D/256에서 130 ~ 135°다 (폭 0.5 D).
