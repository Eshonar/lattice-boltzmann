# 한 버퍼 스트리밍 (AA 방식, M4 첫 부분)

작성: 2026-12-06. `crates/lbm-kernels`에 분포 버퍼 하나로 한 레벨을 계산하는 커널을 넣었다
(`docs/spec/layout.md` 8절, `docs/DESIGN.md` 4.3절). 두 버퍼 커널은 바꾸지 않고 비교 기준으로 둔다.
장비는 RTX 3090 한 장과 Threadripper 3970X (32코어 64스레드)다.

## 1. 요약

- 한 버퍼 레벨의 단계 (a), (b)를 CPU와 GPU에 넣었다. fp64, fx64 store-only, int64 산술과
  specialised, generic, subgrid-pass 사본이 모두 있다. 짝수와 홀수 스텝은 컴파일 시간에 갈린 사본이다.
- **매 스텝 (짝수 뒤와 홀수 뒤 모두) 유체 셀의 F와 M 전체가 두 버퍼 결과와 비트 단위로 같다.**
  움직이는 벽 + 체적력 + 구배 블렌드 + WALE 상자, patch가 빠진 레벨, 고체에 둘러싸인 비활성 셀에서
  세 산술, 세 사본, CPU와 GPU (GPU 스레드 배치 둘) 모두 40스텝 동안 0개 다르다.
- 한 레벨을 CPU와 GPU에 나눠 한 버퍼로 계산해도 (DESIGN 7.2의 순서, 경계 먼저) 한 장치 결과와 비트 단위로
  같다. 교환 값 수는 두 버퍼와 같다.
- **메모리는 셀당 466.7 → 250.7바이트 (−46 %)**. GPU가 실제로 잡는 크기도 정확히 F 버퍼 하나만큼 줄었다.
  24 GB에 담기는 셀이 1.86배가 된다.
- **속도는 거의 같다.** GPU 64³에서 0.98~1.01배. CPU fp64는 1~16스레드에서 0.92~0.96배,
  32~64스레드 (128³)에서 1.02~1.05배다. CPU int64는 0.89~0.99배다.
- CPU에서 이득이 작은 까닭: 짝수 스텝은 두 버퍼보다 훨씬 빠르지만 (충돌 단계 64스레드 112 대 63 MLUPS)
  홀수 스텝은 느리다 (57 MLUPS, 매크로 패스는 1스레드에서 짝수의 1/4). 홀수 스텝은 읽기에도 방향마다
  이웃 patch를 찾는다. 고칠 길은 6.4절에 적었다.

## 2. 만든 것

새 파일:

| 파일 | 내용 |
| --- | --- |
| `cxx/include/lbm/aa_layout.h` | 홀짝별 자리 규칙 (`odd_source`, `target_of`, `send_place`, `send_place_interior`) |
| `cxx/include/lbm/step_aa.h` | fp64 셀 단위 코드: `load_cell`, `macro_cell`, `send_dir`, `collide_push_cell` |
| `cxx/include/lbm/step_aa_int.h` | 정수 셀 단위 코드 (같은 이름, `lbm::aa::ik`) |
| `cxx/src/cpu/aa_cpu.cpp` | CPU 진입점 `lbm_cpu_aa_macro`, `lbm_cpu_aa_collide_push`, 그리고 `_list` 형 |
| `cxx/src/gpu/aa_gpu.cu` | GPU 레벨 `lbm_gpu_aa_level`: 버퍼, 전송, 두 단계, patch 목록, 교환 링크, 타이머, 표시 |
| `src/aa.rs` | `Parity`, `AaLevel`, `CpuStepper::aa_*`, `GpuAaLevel`, `AaDirectionLists`, `aa_direction_lists` |
| `tests/aa.rs` | 4절의 테스트 11개 |
| `examples/aa_bench.rs` | 6절의 측정 (`cpu`, `cpu-parts`, `gpu`) |

공유 파일에는 표시한 블록 하나씩만 더했다: `lbm_capi.h` (C 선언), `src/ffi.rs` (extern 선언),
`src/cpu.rs` (`aa_pool()` 접근자), `src/lib.rs` (`pub mod aa`와 재수출). 기존 줄은 건드리지 않았다.
`step.h`, `step_int.h`, `variant.h`, `level_gpu.cu`, `step_cpu.cpp`와 `docs/spec/`은 바꾸지 않았다.

Rust API (요지):

```rust
pub enum Parity { Even, Odd }                    // 다음 스텝의 홀짝 = 지금 버퍼의 배치
pub struct AaLevel { .. }                        // 호스트 버퍼: F 하나, M, 플래그, 이웃 표, 벽 표
AaLevel::new(n_patches, storage, wall_u) / from_host(&HostLevel)
    .parity() / set_parity() / advance()
    .place(p, c, q) -> Option<usize>             // 셀 (p, c)의 방향 q 충돌 전 값의 자리
    .cell_bits / cell_df / set_cell_df           // 지금 배치에서 읽고 쓰기
    .normal_f_bits() / make_even()               // 정상 배치로 바꾸기
CpuStepper::aa_step(&mut AaLevel, &Params)       // (a), (b), advance
    aa_macro_pass / aa_macro_range / aa_macro_list
    aa_collide_push / aa_collide_push_range / aa_collide_push_list
pub struct GpuAaLevel { .. }                     // GpuLevel과 같은 모양의 메서드
    from_host / upload_level / download_level / step / macro_* / collide_push_* / advance
    create_patch_list / create_send_link / create_recv_link / link_send / link_wait / ...
pub fn aa_direction_lists(from, to) -> AaDirectionLists   // M, 짝수 뒤 F, 홀수 뒤 F
```

- 단계 (a), (b)는 레벨의 홀짝으로 돈다. `aa_step`, `GpuAaLevel::step`이 끝에 `advance`를 부른다.
  단계를 따로 부를 때는 부르는 쪽이 (b) 뒤에 `advance`를 부른다 (두 버퍼의 `swap`과 같다).
- GPU에서 F는 `Buffer::FSrc` 하나다. `Buffer::FDst`는 오류다. 스레드 배치는 patch당 64스레드인
  `PatchPerBlock`과 `FourPatchesPerBlock`만 된다. `Kernels::Shared`는 `Specialised`로 돈다.

## 3. 단계 (a)가 읽는 자리

단계 (a)는 단계 (b)가 같은 스텝에 읽는 27자리를 그대로 읽는다.

- **짝수 스텝**: 셀 x 자신의 자리 F[x][q], q = 0..26. 두 버퍼의 F_src와 같은 주소 패턴이다.
- **홀수 스텝**: 이웃 셀의 반대 방향 자리 F[x − c_q][26 − q]. 정지 방향 13은 자기 자리.
  출처 patch가 없으면 (−1) 자기 자리 F[x][q] (짝수 스텝에 그쪽으로 보낸 값의 반사값이 있다),
  출처 셀이 비활성이면 0을 쓴다.
- 안쪽 patch (6³ 블록이 모두 유체이고 26 이웃이 있는 patch)의 사본은 플래그를 읽지 않는다.

단계 (a)가 끝까지 끝난 뒤 (b)가 시작하고, (b)는 셀마다 읽은 27자리에만 쓰므로 순서 문제가 없다.

## 4. 검증

비교는 매 스텝 뒤, 유체 셀마다 27개 충돌 전 값을 지금 배치의 자리에서 읽어 (`cell_bits`) 두 버퍼 레벨의
F_src와 비교하고, M은 버퍼 전체를 비교한다. 고체 셀의 F 자리는 비교하지 않는다. 한 버퍼 방식은 짝수 스텝의
반사값을 고체 셀 자리에 두므로 두 버퍼와 다른 것이 맞다. 두 버퍼 결과는 CPU에서 계산했다 (CPU와 GPU의 두 버퍼
결과가 비트 단위로 같음은 `tests/devices.rs`가 이미 확인한다).

| 테스트 | 경우 | 결과 |
| --- | --- | --- |
| `cpu_one_buffer_equals_two_buffers_after_every_step` | 벽 상자 24×16×12 (움직이는 벽 y, z, 체적력, σ = 0.9, WALE), 3 산술 × (specialised 1스레드, specialised/generic/subgrid-pass 8스레드), 40스텝 | 12개 실행, 매 스텝 F 0 / 90720, M 0. 40스텝 뒤 버퍼 원본도 유체 자리 0개 다름 |
| `cpu_one_buffer_with_inactive_cells_in_a_solid_block` | 고체 patch 안 비활성 셀 8개 + 움직이는 벽 층, 3 산술 × 3 사본 | 9개 실행, 매 스텝 0. 비활성 셀의 M은 그대로 |
| `missing_patches_on_the_cpu` | `tests/missing.rs`의 레벨 (고체 patch 3개를 뺀 것)과 뺀 patch를 둔 두 버퍼 레벨, 3 × 3 | 9개 실행, 짝수 뒤·홀수 뒤 모두 F 0, M 0 |
| `cpu_phases_on_ranges_and_lists_equal_the_full_step` | 단계를 patch 범위 셋 (짝수), patch 목록 둘 (홀수)로 나눠 뒤섞인 순서로 | 4스텝 모두 0 |
| `normal_layout_after_an_odd_step_continues_bit_for_bit` | 7스텝 뒤 `make_even`, 6스텝 더 | 3 산술 모두 0 |
| `gpu_one_buffer_equals_two_buffers` | 벽 상자, 3 산술 × 3 사본 × 2 배치 | 18개 실행, 39스텝 뒤 (홀수 배치) 와 40스텝 뒤 F 0 / 90720, M 0, 범위 기록 0 |
| `gpu_one_buffer_with_missing_patches_and_inactive_cells` | 빠진 patch (F 92016자리), 비활성 셀 (76032자리), 3 × 3 | 18개 실행, 모두 0 |
| `gpu_phases_on_ranges_and_lists` | GPU에서 범위와 목록으로 나눠서 | 4스텝 모두 0 |
| `one_level_on_cpu_and_gpu_equals_the_whole_level` | 벽 상자를 판 모양 (x로 둘)과 바둑판 모양 (patch마다 번갈아)으로 CPU와 GPU에 나눔, 3 산술 | 6개 실행, 매 스텝 소유 patch의 F 0, M 0 |
| `memory_per_cell_drops_by_one_f_buffer` | 호스트와 GPU 할당 | 466.7 → 250.7 B/셀, GPU 2150668 → 1155340바이트 (차이 = F 버퍼 하나) |
| `the_comparison_sees_one_changed_bit_and_a_wrong_parity` | 비교 자체의 점검 | 비트 하나 바꾸면 1자리 다름, 홀수 배치를 짝수로 읽으면 87360 / 90720 다름. 벽 상자 72 patch 중 12개가 안쪽 patch (specialised 안쪽 사본이 실제로 돈다). GPU와 CPU의 안쪽 표시가 같다 |

CPU와 GPU의 한 버퍼 결과는 둘 다 같은 두 버퍼 CPU 결과와 비트 단위로 같으므로 서로도 같다 (fp64, GPU는 FMA 축약 끔).
`cargo test -p lbm-kernels --release`의 기존 테스트도 모두 통과한다.

## 5. 메모리

| | 두 버퍼 | 한 버퍼 |
| --- | --- | --- |
| F | 432 | 216 |
| M | 32 | 32 |
| 플래그, 이웃 표 (108/64), 안쪽 표시 (1/64) | 2.7 | 2.7 |
| 합 (바이트/셀) | 466.7 | 250.7 |

벽 표와 subgrid-pass 버퍼 (8바이트/셀, 그 사본을 쓸 때만)는 빠져 있다. GPU의 `bytes()`도 같은 값이다.

## 6. 속도

`examples/aa_bench.rs`. 한 회차에서 두 방식을 번갈아 잰다 (순서도 회차마다 바꾼다). 회차 안의 비율이 절대값보다
믿을 만하다. 기본 파라미터 (σ = 0.98, WALE 켬), Taylor-Green 소용돌이, 측정 하나에 0.4초. 원본 출력은
`runs/aa/bench_*.md`에 있다.

### 6.1 GPU (64³, 장치 시간, 5회차)

측정 시작 때 다른 프로그램이 GPU를 25 % 쓰고 있었다. 사용자와 GPU를 함께 쓰므로 작은 격자만 쟀다.
절대값은 kernel_bench.md의 128³ 값보다 낮다.

| 상자 | 산술 | 두 버퍼 MLUPS | 한 버퍼 MLUPS | 회차별 비율 | 비율 중앙값 |
| --- | --- | ---: | ---: | --- | ---: |
| 주기 | fp64 | 198 | 196 | 1.08 1.01 0.98 0.99 0.98 | 0.99 |
| 주기 | int64 | 468 | 466 | 1.01 0.99 0.99 0.98 0.99 | 0.99 |
| 벽 | fp64 | 172 | 174 | 1.01 1.01 1.01 1.01 1.00 | 1.01 |
| 벽 | int64 | 406 | 394 | 0.98 0.96 0.98 1.00 0.96 | 0.98 |

GPU는 fp64에서 연산이 한계라 (200 MLUPS × 약 710바이트 = 140 GB/s, 3090 대역폭의 15 %) 옮기는 바이트가
같은 이상 속도도 같다. GPU 쓰기는 캐시 줄을 먼저 읽지 않으므로 두 버퍼 쪽도 쓰기 전 읽기가 없다.

### 6.2 CPU 전체 스텝

96³ (88만 셀), CPU 부하 0 %에서 잰 값:

| 상자 | 산술 | 스레드 | 두 버퍼 | 한 버퍼 | 비율 중앙값 |
| --- | --- | ---: | ---: | ---: | ---: |
| 주기 | fp64 | 1 | 2.3 | 2.2 | 0.95 |
| 주기 | fp64 | 8 | 16.1 | 15.2 | 0.95 |
| 주기 | fp64 | 16 | 27.3 | 26.7 | 0.96 |
| 주기 | fp64 | 32 | 37.7 | 37.7 | 1.00 |
| 주기 | int64 | 1 / 8 / 16 / 32 | 1.4 / 10.3 / 18.9 / 28.2 | 1.4 / 10.3 / 18.0 / 28.1 | 0.98 / 0.99 / 0.95 / 0.99 |
| 벽 | fp64 | 1 / 8 / 16 / 32 | 2.3 / 16.3 / 27.5 / 38.1 | 2.1 / 15.3 / 26.1 / 37.4 | 0.92 / 0.94 / 0.95 / 0.98 |
| 벽 | int64 | 1 / 8 / 16 / 32 | 1.4 / 10.3 / 18.7 / 27.7 | 1.3 / 10.0 / 17.3 / 27.0 | 0.96 / 0.98 / 0.94 / 0.97 |

128³ (210만 셀), 많은 스레드:

| 상자 | 산술 | 스레드 32 / 48 / 64: 두 버퍼 | 한 버퍼 | 비율 중앙값 |
| --- | --- | --- | --- | --- |
| 주기 | fp64 | 39.8 / 46.4 / 48.3 | 40.6 / 48.1 / 50.9 | 1.02 / 1.04 / 1.04 |
| 벽 | fp64 | 38.2 / 45.3 / 47.2 | 39.9 / 46.1 / 49.7 | 1.04 / 1.03 / 1.05 |
| 주기 | int64 | 26.8 / 34.7 / 37.6 | 25.4 / 31.8 / 34.4 | 0.95 / 0.92 / 0.92 |
| 벽 | int64 | 28.4 / 34.0 / 37.2 | 25.7 / 31.3 / 33.8 | 0.89 / 0.92 / 0.91 |

### 6.3 CPU 단계별 (주기 상자, fp64, MLUPS)

| 스레드 | 두 버퍼 (a) | 두 버퍼 (b) | 한 버퍼 (a) 짝수 | (b) 짝수 | (a) 홀수 | (b) 홀수 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26.3 | 2.6 | 27.5 | 4.5 | 6.5 | 2.0 |
| 8 | 123.5 | 19.2 | 132.2 | 34.0 | 43.6 | 14.5 |
| 16 | 153.0 | 33.9 | 166.6 | 61.1 | 67.9 | 27.8 |
| 32 | 155.0 | 49.4 | 170.3 | 93.0 | 92.1 | 41.5 |
| 64 | 149.6 | 62.8 | 159.6 | 110.7 | 103.5 | 56.4 |
| 64 (128³) | 181.2 | 62.9 | 184.6 | 111.7 | 119.2 | 57.1 |

96³, 64스레드 줄만 128³. 이 상자는 모든 patch가 안쪽 patch라 specialised 안쪽 사본만 돈다.

- **짝수 스텝의 (b)는 두 버퍼 (b)보다 1.7배 빠르다** (1스레드 4.5 대 2.6, 64스레드 112 대 63). 자기 자리만 읽고
  쓰므로 이웃 찾기가 없고, 방금 읽은 캐시 줄에 쓰므로 쓰기 전 읽기 (셀당 216바이트)가 없다.
  64스레드 112 MLUPS × 약 464바이트 = 52 GB/s, 두 버퍼 (b)는 63 MLUPS × 약 680바이트 = 43 GB/s다.
- **홀수 스텝은 느리다.** (a)는 1스레드에서 짝수의 1/4 (6.5 대 27.5)이고, (b)도 두 버퍼보다 10~25 % 느리다.
  홀수 스텝은 읽기 27개와 쓰기 27개 모두 방향마다 이웃 표를 거쳐 이웃 patch의 자리를 찾는다. 두 버퍼는 쓰기만 그렇다.
  두 단계가 같은 자리를 두 번 찾는다.
- 둘을 평균하면 적은 스레드에서는 홀수 스텝의 손해가, 대역폭이 한계인 많은 스레드에서는 짝수 스텝의 이득이 크다.
  그래서 fp64 1~16스레드 0.92~0.96배, 32~64스레드 1.02~1.05배가 된다. 정수 산술은 계산 자체가 더 무거워
  대역폭 한계에 덜 걸리므로 64스레드에서도 0.91~0.92배다.

### 6.4 CPU 홀수 스텝을 빠르게 하는 길 (하지 않음)

홀수 스텝의 셀 단위 계산은 그대로 두고, 읽기와 쓰기만 patch 단위로 바꾸면 된다.

1. patch 하나의 27 × 64 값을 스택의 작은 타일로 모은다. 방향 q마다 출처 셀은 같은 오프셋만큼 밀린 셀이므로,
   x 방향 줄 단위로 연속 복사가 되고 이웃 patch 번호는 patch당 27번만 읽는다.
2. 타일에서 짝수 스텝과 같은 (a), (b) 셀 코드를 돌린다. 셀마다 더하는 순서가 같으므로 비트는 바뀌지 않는다.
3. (b)의 결과는 타일에 쓴 뒤 같은 방식으로 흩뿌린다.

이렇게 하면 홀수 스텝이 짝수 스텝과 두 버퍼 사이 정도가 될 것으로 본다 (재지 않은 추정). GPU는 연산이 한계라
이 변경이 필요 없다. CPU의 몫은 전체의 1/4쯤이므로 (kernel_bench.md 8절) 우선순위는 낮다.

## 7. 한 레벨을 CPU와 GPU에 나눠 계산하기

`aa_direction_lists(from, to)`가 한 방향의 목록을 준다. M 목록은 두 버퍼와 같다. F 목록은 방금 끝낸 스텝의
홀짝에 따라 두 벌이다.

- **짝수 스텝 뒤**: 보내는 쪽 소유 유체 셀 x의 F[x][26 − q] 가운데, 이웃 x + c_q가 받는 쪽의 유체 셀인 것.
  보내는 쪽은 자기 patch에서 읽고, 받는 쪽은 자기 사본 patch에 푼다. 받는 쪽 셀이 홀수 스텝에 그 자리를 읽는다.
- **홀수 스텝 뒤**: 두 버퍼의 F 목록과 같은 쌍이다. 보내는 쪽이 사본 patch에 쓴 F[x + c_q][q]를 받는 쪽 소유
  patch에 푼다.
- 반사값 (대상이 고체)은 어느 스텝이든 계산한 장치가 다음 스텝에 다시 읽으므로 보내지 않는다.
- 두 목록의 길이는 같다 (방향마다 쌍이 하나씩 대응한다). 그래서 교환 바이트는 두 버퍼와 같다.
  벽 상자 판 모양 분할에서 방향당 M 1536개, F 2240개, 바둑판 분할에서 M 7296개, F 13440개였다.
- 순서는 DESIGN 7.2 그대로다: (a) 경계 → M 보내기 → (a) 안쪽 → M 풀기 → (b) 경계 → 홀짝에 맞는 F 보내기 →
  (b) 안쪽 → F 풀기 → 홀짝 넘기기. 푸는 자리는 받는 쪽 안쪽 patch가 읽지도 쓰지도 않는 자리라 겹침이 그대로 된다.
- GPU 쪽은 F 보내기 링크 둘, 받기 링크 둘 (홀짝별), M 링크 하나씩이다. CPU 쪽은 기존 `pack`/`unpack`을 F 버퍼
  하나에 쓴다.

`one_level_on_cpu_and_gpu_equals_the_whole_level`가 이 순서를 테스트 안에서 직접 돌린다 (링크는 비동기로
보내고 안쪽을 계산한 뒤 기다린다). `CoupledLevel`에 해당하는 한 버퍼용 드라이버와 그 속도 측정은 만들지 않았다.

## 8. 하지 않은 것, 안 되는 것

- 한 버퍼용 `CoupledLevel` (카운터, 타이머, 분할 측정)은 없다. 위 테스트의 순서를 옮기면 된다.
- GPU 레벨에서 정상 배치로 바꾸는 장치 커널은 없다. 홀수 배치에서 출력이나 이동이 필요하면 내려받아
  `AaLevel::make_even`을 쓰거나 짝수 스텝에서 한다.
- GPU의 warp 배치 두 가지 (`WarpPerPatch`, `FourWarpsPerBlock`)는 한 버퍼에서 거부한다. kernel_bench.md에서
  배치 간 차이가 측정 흔들림 수준이었다.
- `Kernels::Shared`의 정수 공유 메모리 사본은 한 버퍼에 없다. `Specialised`로 돈다.
- CPU 홀수 스텝 최적화 (6.4절)는 하지 않았다.
- 비활성 셀이 유체 셀과 맞닿은 경우는 비교하지 않았다. 두 방식 모두 그 유체 셀 결과가 무효이고 (두 버퍼는 묵은 값,
  한 버퍼는 0), 사양도 그렇게 정한다.
- 다단 격자 스텝은 범위 밖이다.
- **빌드 시간이 늘었다.** 이 crate의 release 빌드가 새 C++ 전 3분 7초에서 9분 34초가 됐다 (같은 날 다른 빌드가
  함께 돌던 때라 흔들린 값이다). 거의 전부 `aa_gpu.cu`의 nvcc 시간이다. GPU 커널 사본이 홀짝마다 한 벌씩이라
  두 버퍼 GPU 코드의 약 두 배다. 줄이려면 홀짝을 실행 시간 인자로 바꾸거나 fx64 저장의 specialised 사본을 빼면
  된다 (속도는 재지 않았다). `build.rs`는 nvcc를 한 번에 모든 .cu 파일로 부르므로 파일을 나눠도 병렬이 되지 않는다.
- `cargo clippy`는 빌드 스크립트를 다시 돌려 C++을 처음부터 컴파일하므로 10분 안에 끝나지 않았다.
  `links = "lbm_kernels"` 덮어쓰기로 빌드 스크립트를 건너뛰어 돌렸다:
  `--config 'target.x86_64-pc-windows-msvc.lbm_kernels.rustc-link-lib=[...]'` (와 `rustc-link-search`).
  새로 생긴 clippy 경고는 없다 (`coupling.rs`의 경고 하나는 전부터 있던 것이다).

## 9. 사양, 설계와 다른 점

- 사양의 식과 규칙은 그대로 구현했고 바꾼 것은 없다. 틀린 곳도 찾지 못했다.
- 사양 8절이 정하지 않은 것 하나: 두 방식의 고체 셀 F 자리 값은 다르다 (한 버퍼는 짝수 스텝의 반사값을 둔다).
  "비트 단위로 같다"는 유체 셀의 F와 M에 대한 말로 읽었다. 사양에 한 줄 적어 두면 좋겠다.
- 설계 4.3은 "바꾼다"고 했지만 두 버퍼 레벨을 바꾸지 않고 따로 두었다 (과제 지시). `HostLevel`, `GpuLevel`은
  F 버퍼 둘을 늘 잡으므로 한 버퍼용 타입 `AaLevel`, `GpuAaLevel`과 C 핸들 `lbm_gpu_aa_level`을 새로 만들었다.
  두 버퍼 GPU 코드 (`level_gpu.cu`)는 건드리지 않아서 링크와 목록 코드가 `aa_gpu.cu`에 한 벌 더 있다.
- CPU 단계는 `CpuStepper`의 메서드로 `aa.rs`에 두었다. 스레드 풀을 쓰려고 `cpu.rs`에 `pub(crate) fn aa_pool()`
  하나를 더했다.

## 10. 다른 crate가 할 일

`lbm-sim`:

1. 레벨마다 홀짝을 들고 다닌다 (`AaLevel::parity`, `GpuAaLevel::parity`). 단계를 따로 부르면 (b) 뒤에 `advance`.
2. 출력, 체크포인트, 재격자화, patch 이동은 짝수 스텝에서 한다. 아니면 `normal_f_bits`/`make_even`으로 정상
   배치를 만든다. 홀수 배치에서는 한 patch의 값 일부가 이웃 patch 자리에 있다. 체크포인트에는 홀짝을 적는다
   (사양 8절).
3. 레벨 간 결합 (DESIGN 4.5)은 F를 직접 읽거나 쓰면 `place` 규칙을 따라야 한다. M만 읽는 ghost 채우기는 그대로다.
   조밀 레벨은 성긴 스텝마다 두 스텝을 가므로 동기 시점에 늘 짝수 배치다.
4. 장치 분할은 `direction_lists` 대신 `aa_direction_lists`를 쓰고, 스텝마다 방금 끝낸 스텝의 홀짝으로 F 목록과
   링크를 고른다 (7절).
5. 초기 상태는 두 버퍼 레벨에서 `AaLevel::from_host`로 만들거나, 짝수 배치에서 `set_cell_df`로 채운다.
6. 메모리 계획은 셀당 250.7바이트 (+ 벽 표, subgrid-pass를 쓰면 8바이트)로 잡는다.

`lbm-core`: 바꿀 것 없다. 체크포인트 형식을 정하는 crate가 홀짝 칸을 가져야 한다.
