# 압축성 AMR 풀을 CXL 메모리와 MX1에 연결하는 방법

조사 기준은 `674f84d`다. 아래 행은 리팩토링 전 위치다. 경로 앞의 P는
`crates/lbm-pool/src`, S는 `crates/lbm-sim/src`, K는 `crates/lbm-kernels`다.
작업 A는 메모리와 연산기 선택, 작업 B는 pxl과 MU 구현을 맡는다.

## 1. 어디에 사본이 필요한가

먼저 **풀의 소유권**과 **그 풀을 만지는 연산기**를 구분한다. 같은 슬롯 번호와 같은
저장소를 쓰는 CPU와 MU는 단계가 끝날 때 쓰기를 공개하고 다음 쪽에서 읽으면 된다.
CPU가 직접 읽을 수 있다는 이유만으로 다른 소유자의 슬롯 번호와 이웃 표까지 같아지지는
않는다. 독립 풀 둘이 경계를 맞대면 여전히 상대 patch의 일부가 필요하다.

| 저장소 | 할당과 주소 | 넘기는 방법 |
| --- | --- | --- |
| 호스트 DRAM | Rust가 소유한다. CPU가 직접 읽고 쓴다. NUMA 배치와 실행 스레드 귀속은 별개다. | 스레드가 끝난 뒤 같은 주소를 쓴다. 서로 다른 풀은 행을 모아 보낸다. |
| CUDA | 장치 번호를 고르고 cudaMalloc으로 잡는다. 호스트가 그 포인터를 역참조할 수 없다. | H2D/D2H 복사와 스트림 완료가 필요하다. 비동기 전송에는 완료 때까지 수명이 보장된 고정 호스트 버퍼를 쓴다. |
| MX1의 CXL | system-ram으로 편입한 DAX 메모리는 NUMA 배치 대상으로 보일 수 있다. pxl의 장치 매핑은 호스트 가상 주소와 MU에서 쓸 주소의 대응도 소유한다. | 호스트 load/store가 가능하다. 호스트 쓰기 공개, 장치 캐시 처리, MU 완료 대기, 호스트 재읽기 전 무효화가 필요하다. 같은 풀에 별도의 DRAM 거울은 필요 없다. |

CXL 노드에 CPU가 없을 수 있다. CPU가 있는 노드를 요구하는 `devices.cpu_nodes`만으로
MU가 접근 가능한 주소나 캐시 일관성이 보장되지 않는다. 실제 매핑과 주소 변환은 SDK에서
확인해야 한다. pxl 자료 `architecture/SKILL.md:71-95`, `memory-analysis/SKILL.md:57-100`,
`api-surface/SKILL.md:80`, `performance/SKILL.md:33,54-58,165-166`을 참고했다.
특히 V2P 변경과 L2 처리는 비용이 있으므로 매 패스 재할당을 피한다.

## 2. 기존 소유자와 데이터 흐름

| 대상 | 잡는 곳과 쓰는 곳 | 복사와 완료 시점 |
| --- | --- | --- |
| 슬롯과 트리 | P/cpu.rs:13-39, P/gpu.rs:15-35의 SlotPool, P/tree_cpu.rs:16-106의 노드·목록·이웃·원점 Vec, P/tree_gpu.rs:14-86의 장치 핸들, K/cxx/src/gpu/pool_tree_gpu.cu:342 | S/comp/pool.rs:1749-1795,1925-2039에서 forest를 각 장치에 읽고 탐색용 두 번째 트리도 둔다. 원본 forest는 버린다. 트리 복제와 분포 복제는 구별한다. |
| CPU 상태 | P/comp_move.rs:33-80의 E·r·A·M·flags, P/comp_step.rs:119-277의 F·flux·역할·소유자·벽 마스크, P/tree_cpu.rs:1213-1320의 계면 누산기와 패스 | AA는 F 한 벌을 패리티에 따라 해석한다. 스레드가 같은 행을 직접 사용한다. 성장 때 기존 행을 보존하고 E의 새 셀을 ENERGY_NONE으로 채운다. P/numa.rs:98-105,172-197,234-293에서 affinity와 페이지 배치를 요청한다. |
| GPU 상태 | P/comp_move.rs:132-172, P/comp_step.rs:434-555의 장치별 버퍼와 범위·누산기, P/devbuf.rs:17-110, K/cxx/src/gpu/indicator_gpu.cu:106-138 | 고정 풀은 장치에 직접 만들고 초깃값은 최대 8 MiB 조각으로 쓴다. H2D 뒤 기본 스트림 완료를 기다려 별도 트리 스트림과 순서를 맞춘다. P/tree_gpu.rs:988-1019,1124에서 패스를 걸고 동기화한다. 가변 풀 성장(P/comp_step.rs:596-615)은 전체를 내려받아 키우고 다시 올리는 예외다. |
| 속도 측정과 초기화 | S/comp/pool.rs:1693-1724,2043-2075,5373-5410 | 측정 상자는 호스트에서 채워 CPU는 복제하고 GPU는 올린다. 본 실행은 최대 8192 patch씩 호스트에서 만들어 장치가 가진 슬롯에만 scatter한다. 전체 호스트 사본이 상주하지 않는다. |
| 경계 교환과 재분할 | P/comp_devices.rs:134-218,594-696,1058-1189,1374-1458, P/comp_step.rs:319-369,565-590, P/tree_gpu.rs:1254-1280 | 송신 측이 목록에 따라 행을 모아 호스트 Vec&lt;u8&gt;로 넘긴다. 수신 측은 scatter 또는 push 병합을 한다. GPU는 양쪽에서 각각 명시적 복사가 든다. 이동 전 원본과 재분할 행도 보존한다. |
| 부하 이동 | S/comp/pool.rs:735-829,2846-2958, P/transit.rs:155-209,383-467,524-609,1120-1170,1242-1450, P/comp_devices.rs:875-963 | 원래 풀의 빈 슬롯 또는 별도 호스트 행에 대기한다. CPU 버퍼는 호스트 행을 쓰고 GPU는 여러 세트의 장치 필드와 고정 호스트 메모리, 전용 스트림을 쓴다(K/cxx/src/gpu/pool_comp_step_gpu.cu:316-340). 진행 중에는 원래 주소를 키우거나 해제하면 안 된다. |
| 열린 경계와 벽 | S/comp/pool.rs:2080-2133,2186-2230,4232-4254,4335-4381, S/comp/pool_wall.rs:101-130,548-590,919-985, P/comp_open.rs:42, P/comp_wall.rs:68 | 호스트가 전체 벽 표와 장치별 조각·마스크를 만든다. 각 장치가 자기 표와 상태를 사용하고 경계별 통신을 한다. 재격자화 때 입력이 같으면 재사용하고 달라지면 상태를 모아 다시 나눈다. GPU에 올릴 표와 호스트 조각의 공간을 따로 남긴다. |
| 관측과 체크포인트 | S/comp/pool.rs:499-555,3139-3285,4586-4723,4877-4999, S/comp/pool_pack.rs:57-159,184-249,289-328,381-443 | 소유 장치에서 행을 조각으로 꺼내 호스트에서 기록한다. 판 2는 ghost를 뺀 F와 A·E·r을 블록으로 처리한다. 복구 때 트리와 배치를 다시 만들고 행·패리티·경계 상태를 복원한다. 장치 주소와 캐시 상태는 저장하지 않는다. |

GPU에서 벽 표는 P/tree_gpu.rs:1331-1408와 K/src/wall_comp.rs:411을 거쳐
K/cxx/src/gpu/wall_comp_gpu.cu:52-61에서 장치에 올린다. 같은 파일 374-396,706-732의
버퍼·행 전송은 필요하면 장치 임시 영역을 잡아 복사하고 스트림을 기다린 뒤 풀어 준다.
열린 경계는 P/tree_gpu.rs:1414-1459와 K/src/comp_open.rs:1216-1315에서 핸들과 관측용
호스트 배열을 다룬다. K/cxx/src/gpu/comp_gpu.cu:717-720,799-899,1043-1060,1134의
표 생성과 상태 복사를 쓴다. 단일 레벨의 F·M·A·E·flux와 이웃·마스크·원점은 같은 파일
246-250,279-300,395-427과 K/src/comp.rs:1316,1408-1455에서 별도로 관리한다.

## 3. 기존 제약과 바꿀 경계

- S/comp/pool.rs:139-220,273-369,1755-1787에서 장치 목록과 두 종류의 필드 표현이
  함께 고정돼 있다. P/comp_step.rs:644-790의 연관 타입은 커널 인자를 검증할 때 유용하지만
  연산기 하나를 추가할 때마다 트리·경계·벽 구현을 모두 복제할 이유는 없다.
  P/comp_devices.rs:373-427의 동적 인터페이스에 도달하기 전부터 확장할 수 있어야 한다.
- S/device.rs:40-97, S/comp.rs:1845, S/comp/pool.rs:154-199에서 기본 선택과 CUDA 검사
  순서가 결합돼 있다. GPU 전용은 이미 환경 변수로 첫 GPU를 고를 수 있다. 명시적인 목록은
  CPU 전용 기동 때 GPU를 조회할 필요가 없고, 없는 장치를 요청하면 조용히 빼지 않아야 한다.
- S/comp/pool.rs:757-825,1797-1921,2438-2442,2574-2596의 CPU 수, 호스트 예산,
  GPU 여유량, 측정 대상과 이동 버퍼 수를 구분한다. CXL의 가용량을 GPU 한도로 자르거나
  호스트 RAM과 이중 계상하면 안 된다. 공유 풀은 한 번만 센다.
- 등온은 S/sim.rs:107,505-510,607,1063-1115, S/split.rs:197-206,250-287,574-576,651-664에
  HostLevel과 GpuLevel, 양방향 M/F 링크, 분할 변경 시 복사가 있다. K/src/pool.rs:72-165의
  SpinPool은 CPU 작업자의 수명을 관리한다. K/cxx/src/gpu/level_gpu.cu:1056-1064,
  aa_gpu.cu:946-954, boundary_gpu.cu:279-294에서 링크·경계의 고정 메모리를 잡는다.
  링크의 완료 조건을 유지하면서 먼저 레벨 버퍼를 메모리 층으로 옮기고 이후 고정된 장치
  번호와 분할점 하나를 목록과 구간으로 바꾼다.
- 압축성 단일 레벨은 S/comp.rs:270-273,426-448,684-690,1231-1241에서 한 연산기를
  고르고 GPU라면 CompLevel을 올리고 관측 전에 내려받는다. 먼저 레벨·열린 경계·벽 핸들의
  수명을 한 장치에 묶고, 같은 패스와 메모리 인계 규칙을 적용한다. 두 단일 레벨 경로는 A에서 유지한다.

## 4. 선행 코드에서 가져올 것

`/home/chpark/lbm/airfoil3d_amr`의 `src/host.rs:881-925,1536-1605`는 Part별 빈 슬롯을
재사용한다. `1680-1775`의 ensure와 rw_sets는 **다른 부분**의 낡은 사본만 읽기 직전에
갱신한다. 같은 매핑을 쓰는 호스트와 MU 사이의 인계와는 별개다.
`host.rs:536-616,727-736`은 mbind, sched_setaffinity, pxl_host_cache_flush 또는
clflushopt 묶음과 mfence를 쓴다. `host.rs:650-737`, `src/kernel.rs:1823`의 실행 단위와
`src/lbm.rs:216,392`, `src/num.rs:123-147,252-270`의 공통 산술을 참고한다.
이전 코드는 두 분포와 소수부 58비트를 쓴다(README.md:3-5). 현재 모델의 식을 그대로
대체할 수 없다. REPORT.md:25의 초기 분담 범위와 뒤의 호스트 실행 경로도 구별한다.

이전 실험의 비교 항목은 results/step1_layout.md:5, step2_transfer.md:1-20,
step3_wall.md:43-49,72-85의 배치·레벨 전달·벽·캐시 비용, step9_multidevice.md:9-21,56의
사본과 이동, step15_kernel.md:80-85,107과 step16_cpu_vs_mx1p.md:23-33의 체크섬과 산술이다.
이 수치를 현재 솔버의 성능이나 비트 일치 증거로 쓰지 않는다.

## 5. 제안과 작업 B의 경계

기존 lbm-pool에 메모리와 패스 실행 계약을 둔다. 이 크레이트가 이미 필드 수명과 C ABI를
소유한다. 설정 해석은 lbm-sim에 남긴다. 새 크레이트나 SDK 의존성은 A에 필요 없다.
장치 목록의 한 항목은 한 소유자다. 호스트 가시 풀에서는 CPU가 트리·경계·재격자화를
맡고 외부 연산기가 지원하는 패스만 같은 필드에서 수행할 수 있다. 패스 안의 동시 쓰기는
허용하지 않는다. 두 항목으로 만든 별개의 풀은 기존 교환 프로토콜을 따른다.

작업 B의 순서는 다음과 같다.

1. 카드의 일련번호, 현재 장치 번호, NUMA 위치와 실제 할당 가능량을 확인한다.
   `mx1-gnr3-device-memory.md:7-20`처럼 재부팅 뒤 번호가 바뀔 수 있다. DAX와 system-ram의
   예산 출처, 호스트 트리와 장치 필드의 개별 한도, 같은 카드의 중복 예약을 검증한다.
2. pxl 매핑의 정렬·수명·주소 변환을 구현한다. 슬롯 외에 목록·이웃·원점·역할·벽 마스크·범위
   기록 등 호스트 메타데이터의 MU용 표현과 결과 회수를 정한다. 읽고 쓰는 범위별로 캐시를
   처리하고 완료 후에만 호스트에 넘긴다. 오류도 완료 대기와 자원 반환을 거쳐야 한다.
3. 패스 번호·인자·AA 패리티·정수 범위·fp64 합산 순서와 FMA 금지를 지킨 MU 커널을 만든다.
   pxl-rs build-flow:25-48, cfg-flags:12-29, docker-env:41, troubleshoot:18-25에 따라
   SDK 이미지에서 MuBuilder와 cfg(host), cfg(mu)를 분리한다. pxl build와 debugging:123-129로
   드라이버와 매핑을 점검한다.
4. mu-plan과 mu-optimize, `mx1-arith-op-cost.md:13-32`를 참고해 나눗셈·곱셈 경합,
   스택 크기, 작업 수, 캐시 비용을 따로 잰다. 전체 공개를 범위별 공개로 줄일 때는
   이웃으로 밀어 쓴 값까지 포함한다. 장치 전용 부하 이동과 다른 카드 사이의 지연 복사는 후속 최적화다.
5. build-in-sdk, pc-reservation과 run-remote:61-85 절차로 예약과 SDK 버전을 확인한 뒤
   CPU 기준으로 조합별 재격자화·벽·체크포인트 왕복까지 대조한다. 실행 중 강제 종료하면
   자원 격리가 생길 수 있다(`mx1-never-kill-device-runs.md:10-19`). STOP과 커널 완료 대기를 쓴다.

## 6. 구현 전 확인한 세부 경계

- P/lib.rs:89, P/cpu.rs:13-40,94-153, P/gpu.rs:23-42,110-172의 슬롯 할당기는
  사용 중인 번호와 빈 번호를 관리한다. 슬롯 번호를 키우는 것과 물리적인 필드 배열을 키우는
  것은 별개다. K/cxx/src/gpu/pool_tree_gpu.cu:134-142,219,345,416-425,472-476,526-560은
  트리 내부 배열을 장치 안에서 옮기고 스캔 임시 영역과 분할점을 잡으며 목록과 표를 호스트와 교환한다.
  이 수명은 트리 핸들에 남긴다. P/tree_gpu.rs:968-980의 계면 누산기는 prepare마다 고친다.
- P/tree_cpu.rs:1280-1320과 P/tree_gpu.rs:988-1020에서 같은 패스를 실행한다. 전자는 슬롯
  목록 포인터, 후자는 트리 핸들과 목록의 시작 번호를 받는다. K/src/pool_comp_step_ffi.rs:16-54의
  인자와 포인터의 주소 공간을 함께 보존한다. 호스트가 볼 수 있는 배열이라도 MU가 실행 중일 때
  호스트가 동시에 쓸 수는 없다. 특히 이동 창의 전송 스레드와 풀 전체를 비우는 작업이 겹치지
  않게 한다. 고정 호스트 버퍼와 복사 스트림은 K/cxx/src/gpu/pool_comp_step_gpu.cu:331-359에 있다.
- S/comp/pool.rs:3880-3910,4153-4165,4201-4254,4322-4365,4604-4632,4872에서 재배치
  예행, 슬롯 확장, 전송 종료, 경계 재구성과 저장 전 정리를 확인한다. 트리·벽 장치 핸들은
  P/comp_step.rs:644 이하의 연관 타입을 유지하고 슬롯 배열의 할당과 패스만 분리할 수 있다.
- crates/lbm-io/src/config/schema.rs:1740-1776, validate.rs:123,1233-1266,
  compressible.rs:533이 설정 형식과 오류·경고를 맡고 S/comp/pool.rs:154-199가 실제 장치를
  고른다. 같은 파일 163,186,1801,1836의 CUDA 조회와 227,2439,2582,2660의 NUMA·스레드·이동
  처리를 구별한다. 3110,5021-5038의 상태 표시는 호스트와 GPU 두 칸만 갖는다. 단일 레벨의
  S/comp.rs:353,1806, S/run.rs:258, S/sim.rs:447은 이전 선택을 유지한다.
- 명시한 목록은 순서와 존재 여부를 엄격히 확인한다. 목록을 생략하면 기존의 GPU 선별과 CPU
  추가 규칙을 따른다. 호스트에서 보이는 외부 풀은 당분간 호스트 예산을 나눠 쓰고 추가로
  매핑의 한도를 적용한다. 독립 DAX 용량을 모두 활용하려면 B에서 호스트 트리 비용과 장치
  필드 비용을 따로 집계해야 한다. 외부 풀이 부하 이동의 한쪽 끝이면 캐시와 전송 범위를
  함께 관리할 수 있을 때까지 해당 이동을 끈다. CPU와 GPU 사이의 기존 이동은 가능하다.

## 7. 작업 A에서 실제로 나눈 경계

이 절에서만 새 코드의 위치를 쓴다. 설정 예와 순서는 [설계 7.1](../DESIGN.md)과
[풀 사양 14.55](../spec/amr_pool.md)에 있다.

| 경계 | 구현 | 작업 B에서 연결할 때 |
| --- | --- | --- |
| 할당과 복사 | P/memory.rs의 `Memory`, `Buffer`, `Mapping`, `Field<T>`와 P/devbuf.rs의 CUDA 버퍼 | 매핑 소유자가 정렬과 주소 안정성, 해제를 보장한다. 장치별 한도를 `capacity`로 알려 준다. |
| 공유하는 배열 | P/comp_move.rs의 `CompSlotFields`, P/comp_step.rs의 `in_memory`와 `try_grow` | AA에서는 F·E·r·A·M·flags·flux 일곱 배열이 한 벌이다. 크기를 키울 때 두 세대가 공존하는 순간의 용량을 확인한다. |
| 연산과 인계 | P/compute.rs의 `Compute`, `SharedDevice`, `MappedPass`, P/tree_cpu.rs와 P/tree_gpu.rs의 `comp_pass` | 처음에는 구현한 패스만 `supports`에서 고른다. `handoff`가 패스와 현재 슬롯 목록을 받으므로 범위별 처리가 가능하다. 실패한 호출도 완료된 뒤에만 반환한다. |
| 장치 선택 | S/comp/pool/adapters.rs의 `register_adapter`, S/comp/pool.rs의 `PoolDevice::of_run`, `load_devs`, `speed_of` | 호스트 진입점에서 `register_adapter("mx1", factory)`를 한 번 호출한다. 생성 함수는 번호로 카드 하나를 열어 메모리와 실행기를 반환한다. 기존 트리 종류나 설정 해석기를 고칠 필요가 없다. |

GPU 가변 풀은 성장 전 트리 스트림을 기다리고 기기별 고정 호스트 버퍼를 통해 한 번에 8 MiB
이하씩 옮긴다. 같은 GPU 안에서도 이 경로는 D2H와 H2D를 모두 수행한다. 호스트 임시 공간이
줄었고 전송량은 여전히 옛 배열 크기에 비례한다. GPU의 옛 배열과 새 배열은 교체할 때까지
둘 다 살아 있다. 고정 풀에서는 성장 자체가 없다. 호스트 가시 풀의 속도 측정용 초기장은
매핑에서 바로 채운다. 체크포인트를 위한 일시적인 행 모음, 독립 풀의 사본과 교환 버퍼,
탐색용 트리는 유지했다.

작업 B가 참고할 모의 구현은 `crates/lbm-sim/tests/comp_pool_devices/adapters.rs`다.
실제 장치가 없는 환경에서 인계 순서, 살아 있는 매핑 주소, 다른 패스와의 비트 일치 및
오류 전달을 검사한다. 물리적인 캐시 무효화나 MU의 산술·성능은 이 시험으로 확인할 수 없다.

## 8. 검증 기록 (2026-12-14)

Linux Docker의 CPU 전용 빌드다. 아래 명령은 저장소 루트에서 실행했다.

```bash
tools/docker.sh linux cargo test -p lbm-pool --release --no-run
tools/docker.sh linux cargo test --release --workspace --no-run
LBM_DOCKER_ARGS="-e RAYON_NUM_THREADS=28 -e RUST_TEST_THREADS=28" tools/docker.sh linux cargo test --release --workspace
LBM_DOCKER_ARGS="-e RAYON_NUM_THREADS=28 -e RUST_TEST_THREADS=28" tools/docker.sh linux cargo test -p lbm-sim --release --test comp_pool_devices adapters::
LBM_DOCKER_ARGS="-e RAYON_NUM_THREADS=28 -e RUST_TEST_THREADS=28" tools/docker.sh linux cargo test --release -p lbm-pool --test memory -p lbm-sim --test comp_pool_devices -- adapters:: memory:: staged_copy aligned_growth failed_growth cuda_staging
LBM_DOCKER_ARGS="-e RAYON_NUM_THREADS=28 -e RUST_TEST_THREADS=28" tools/docker.sh linux cargo test -p lbm-sim --release --test no_device
tools/docker.sh linux cargo clippy --release -p lbm-io -p lbm-pool -p lbm-sim --tests
tools/docker.sh linux cargo clippy --release -p lbm-io -p lbm-pool -p lbm-sim --tests --no-deps --message-format short
tools/docker.sh linux cargo fmt --all --check
git diff --check
```

- 전체 시험은 1,004개 통과, 실패 0개, `ignored` 155개다. `comp_pool` 8개, `comp_pool_devices`
  20개, `comp_pool_initial` 2개, `comp_pool_walls` 7개가 모두 통과했다. 초기 빌드에서 드러난
  참조 반복자와 모듈 선언 문제는 수정하고 다시 빌드했다.
- 전체 시험이 돌아가는 동안 인계 실패 처리와 한도 검사, 시험을 보강했다. 최신 코드로
  메모리 4개, 어댑터 2개, `no_device` 2개를 별도로 다시 실행해 통과했다. 중복 실행은
  전체 수에 더하지 않았다.
- CUDA 없이 빌드했으므로 GPU 시험이 성공으로 집계돼도 장치 전용 부분은 건너뛴다. 이 기기에서
  확인한 것은 CPU와 모의 매핑 조합의 int64·fp64 결과다. 실제 GPU 전송과 실행, CXL 일관성,
  MX1 성능과 비트 일치는 별도 검증이 필요하다.
- 의존성 포함 Clippy는 수정하지 않은 `crates/lbm-wall/src/detmath.rs:13-14`의
  `approx_constant` 두 건에서 멈췄다. `--no-deps`는 통과했고 새 코드에서 경고가 나오지 않았다.
  전체 포맷 검사는 기존 차이 때문에 종료 코드 1이다. 차이 구간은 2,766개에서 2,755개로
  줄었다. `git diff --check`는 통과했다.
