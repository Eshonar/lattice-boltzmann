# 체적력의 반 스텝 분할 사양 (Strang 분할, 힘 함수)

> 상태: **승인된 설계, 계약 개정 (2026-12-08).** 사용자 방향: "체적력을 넣어야 해. 어차피 회전 격자 같은 거
> 들어가면 필요하지 않아?" (`amr_pool.md` 14.28 FV-6의 답). 코디네이터 지시: 플럭스에서 절반을 빼는 안이 아니라
> 정확한 보존을 지키는 일반 방식, 회전 좌표계처럼 위치와 속도에 따라 변하고 처음부터 0이 아닌 힘까지 견딜 것, 결합
> V 규칙의 "채울 때 a = 0" 조건도 없앨 것.
> **승인 (코디네이터, 2026-12-08).** 검토 반영: 벽 작업의 7가지, 압축성 작업의 [1]-[4] (E를 w와 짝짓는다: 2.3절,
> 정수 범위, 체크포인트, 에너지 면 플럭스).
> **개정 (2026-12-08, 사용자 요청).** "힘은 어차피 다 통합이니 균일한 힘과 일반 힘을 합쳐서 넣도록 일반화하고 힘을
> 계산하는 부분만 따로 만들어 함수에 집어넣도록". 균일한 힘 (F1)과 일반 힘 (F2)을 나누지 않는다. 커널은 힘을
> 계산하는 함수 하나 (`lbm/force.h`)를 부르고, 균일한 램프는 그 함수의 한 경우다. 커널 매개변수의 `accel_prev`
> 대신 힘 서술자 (`lbm_force_step`)를 둔다 (2.4절).

기호는 `collision.md`를 따른다. 수식의 양은 그 양이 속한 레벨의 격자 단위다. ρ는 밀도, j = Σ c_q δf_q는 저장
분포의 운동량이다.

## 1. 지금의 방식과 문제

지금의 충돌 (`collision.md` 3, 5, 6.1절)은 힘의 절반을 충돌 앞에, 나머지 절반을 충돌 뒤에 넣는다.

```
V_n = j_n / ρ                      저장 분포의 속도 = 시각 n의 속도
u_n = V_n + a_n / 2                충돌과 M이 쓰는 속도 (스텝의 중간)
충돌 뒤 운동량 = j_n + ρ a_n = ρ (V_n + a_n)       1차 중심 모멘트 +ρa_n/2
```

전달되는 분포는 스텝 끝의 운동량 ρ(V_n + a_n)을 나른다. 한 레벨 안에서는 상태를 어디서 재느냐의 문제일 뿐이지만,
시간 간격이 다른 두 레벨이 같은 면을 지나는 양을 세면 다르다. 성긴 한 스텝은 ρ(V + a_0)을, 조밀 두 스텝은 평균
ρ(V + ¾a_0)을 나른다 (성긴 단위). refluxing (`coupling.md` 7절)은 이 차이 ρa_0/4를 흐름의 차이로 보고 경계면 성긴
셀에 넣는다. RAE 2822 램프에서 동압의 약 1 %인 압력파가 되어 지표 문턱의 20배다 (`amr_pool.md` 14.28 FV-6).

시간에 대해 맞는 플럭스는 스텝 중간의 운동량 ρ(V + a/2) = ρu다. 전달되는 분포가 이것을 나르게 하는 것이 이
사양이다. 지금의 방식은 속도에 따른 힘 (코리올리)을 셀마다 정확히 풀 수도 없다.

## 2. 새 방식: 반 스텝, 충돌, 전달, 반 스텝

한 스텝을 `반 스텝 힘 → 충돌 (힘 없음) → 전달 → 반 스텝 힘`으로 나눈다 (Strang 분할). 뒤의 반 스텝은 전달된
뒤 그 분포가 도착한 셀에서 넣는다. 따로 패스를 두지 않고 다음 스텝의 앞 반 스텝과 합친다. 그래서 저장 분포는
"뒤의 반 스텝을 아직 받지 않은" 상태다.

### 2.1 힘 함수와 두 반 스텝

힘은 셀의 위치 x와 속도 u의 아핀 함수 하나로 쓴다.

```
a(x, u) = c(x) + m u,     c(x) = a0 + g (x − x0)
```

x는 셀 중심을 레벨 0의 셀 단위로 잰 값, a0 (벡터), g, m (3 × 3), x0 (벡터)는 그 레벨, 그 스텝에서 영역 전체에
같다. 균일한 힘 (램프, 중력)은 g = m = 0, 회전 좌표계는 5절의 계수다. 다른 힘은 이 꼴로 쓸 수 있으면 함수의 새
경우로 더한다 (커널은 바꾸지 않는다).

스텝 n의 힘을 a_n, 그 레벨의 바로 앞 스텝의 힘을 a_{n−1}이라 하면 두 반 스텝은

```
w     = j / ρ                                     저장 분포의 평균 속도 (전달된 그대로)
V_n   = Q w + c_{n−1}(x) / 2,   Q = I + m_{n−1}/2    남은 반 스텝 (명시적): 시각 n의 속도
u_n   = V_n + a_n(x, u_n) / 2                     앞의 반 스텝 (암시적)
      = P (Q w + (c_{n−1}(x) + c_n(x)) / 2),   P = (I − m_n/2)⁻¹
충돌 뒤 운동량 = ρ u_n                             1차 중심 모멘트 0
```

- a_{−1} = 0이다. 처음 상태는 남은 반 스텝이 없는 물리 상태다.
- 앞의 반 스텝은 u = V + a(x, u)/2를 u에 대해 셀마다 정확히 푼 것이다 (`DESIGN.md` 4.6의 "3×3 연립으로 정확히").
  P, Q는 영역 전체에 같아 호스트가 한 번 셈한다.
- 이 사양에서 **충격 (kick)** k = u − w는 셀마다 힘이 바꾼 속도다. 균일한 힘이면 k = (a_{n−1} + a_n)/2다.
- 전달되는 분포는 ρu_n을 나른다. 균일한 힘, 균일한 흐름이면 저장 분포는 w_{n+1} = u_n이고
  V_{n+1} = V_n + a_n이다. 운동량은 지금과 같이 스텝마다 ρa_n 늘어난다.
- M의 u (스텝 중간)와 V (시각 n)는 지금과 같은 뜻이다. j와 u, V 사이의 환산이 바뀌고, 압축성의 E는 짝이 되는
  속도가 저장 분포의 w로 바뀐다 (2.3절).

### 2.2 충돌

`collision.md`와 `compressible.md`의 충돌을 다음처럼 바꾼다.

| 자리 | 지금 | 새 방식 |
| --- | --- | --- |
| 속도 (3절) | u = j/ρ + a/2 | u = kick(w) (2.4절의 사상), w = j/ρ |
| 2차 중심 모멘트 (3절) | u 둘레: P − u j − j u + ρ u u | w 둘레: P − w j − j w + ρ w w |
| 충돌 앞 1차 중심 모멘트 | k = j − ρu = −ρa/2 | 쓰지 않는다 (힘은 속도의 이동으로만 들어간다) |
| 충돌 뒤 1차 중심 모멘트 (5절) | −k = +ρa/2 | 0 |
| 충돌 뒤 보정 (6.1절) | r_α = Σ c d − ρ a_α | r_α = Σ c d − ρ k_α, k = u − w |
| 완화, 갈릴레이 보정, 결함 항, 역변환 (4, 6절) | u | u (그대로) |

- **왜 w 둘레인가.** 반 스텝 힘은 분포를 속도 공간에서 통째로 옮기는 것으로 본다 (갈릴레이 이동). 그러면 중심
  모멘트가 바뀌지 않으므로, 힘을 받은 분포의 u 둘레 중심 모멘트는 받기 전 분포의 w 둘레 중심 모멘트다. u
  둘레로 재면 ρk²만큼 가짜 비평형 응력이 생긴다. 균일하게 가속하는 흐름에서 w 둘레로 재면 N = 0이 정확하다
  (지금의 방식도 그 방식 안에서는 정확하다: 1차 중심 모멘트 ρa/2를 가진 분포를 u 둘레로 재기 때문이다).
  속도에 따른 힘에서 사상 w → u는 이동에 회전이 붙은 것이고, 회전된 분포의 2차 모멘트는 회전된다. 첫 판은 이
  회전을 응력에 넣지 않는다 (코리올리의 스텝당 회전각은 Ω_l이라 응력에 2차로 작다. F-T8에서 잰다).
- **힘이 없으면 비트가 그대로다.** 2.4절의 규칙에서 a0의 반 스텝은 늘 더하고 (0을 더하는 것은 지금의
  `0.5 * accel`과 같은 비트), 위치 항과 행렬은 서술자의 표시가 있을 때만 쓴다. 그래서 힘이 없으면 u, k, 보정
  목표가 지금과 같은 비트이고, a_{n−1} = 0인 균일한 힘이면 u = w + a·0.5가 지금의 u와 같은 비트다.

### 2.3 M과 에너지

- 매크로 단계: u = kick(w) (M에 쓰는 값). **E는 저장 분포의 속도 w = j/ρ와 짝이다**: 내부 에너지는 E − KE(ρ, w).
  매크로 단계의 운동 에너지 코드 (`raw_velocity` = j/ρ = w)는 그대로다.
- 에너지 단계의 일은 W = KE(ρ, u) − KE(ρ, w)이다. 운동 에너지와 같은 함수 (`kinetic_energy`, 정수 경로는 그 정수
  함수)로 셈한다. **일은 충돌 단계가 E에 바로 더한다 (결정 F-D1, 2026-12-08, 압축성 작업의 안 [B], 벽 작업 확인
  끝).** 에너지 단계와 벽의 kc7은 충돌 뒤라 M의 u만 있고 unkick(u)는 반올림만큼 w와 달라 E − KE(w)의 비트 보존이
  깨진다. 충돌은 매크로와 같은 저장 F에서 같은 연산으로 ρ, j, w, u를 다시 세므로 (`comp.h` collide, `comp_int.h`
  collide) w와 u가 매크로와 비트까지 같다. 그래서 충돌이 자기 셀의 A를 쓰는 자리에서 E ← E + W_e (fp64:
  `energy_to_fix(KE(ρ,u) − KE(ρ,w))`, 정수 경로: KE(U) − KE(W), E 없음이면 그대로, 바꿀 수 없으면 E 없음)를 쓴다.
  에너지 단계 (`energy_cell`)와 kc7의 일 항은 없어진다. 벽 표 노드는 노드 충돌에서 W_e · V를 더한다. 정수 덧셈이라
  (E + W_e) − Σ플럭스는 순서와 상관없이 같은 비트다. 힘이 없으면 충돌은 E를 읽지도 쓰지도 않는다 (W = 0, 지금과 같은
  비트, 같은 메모리 통행). M 행을 더하는 안 (처음의 F-D1)은 M이 fp64라 정수 W (소수 60비트)를 담으려면 비트
  재해석이나 새 int64 버퍼가 들고 셀당 8바이트와 M을 채우는 모든 곳 (ghost_macro, prolong, refresh, cm_store)이 바뀌어
  버렸다. **조건: 충돌과 에너지 단계 사이에 E를 읽는 곳이 없다.** 매크로, 면 플럭스, A 패스는 읽지 않는다. 열린 경계의
  띠 (`band_patch`)는 읽는데 아래 [C]로 그 E가 u와 짝인 값이 된다. 레벨 결합: ghost는 성긴 스텝의 시작에, 덮인 셀은
  끝에 만들어지고 (일정표: Macro(l), Prolong(l+1), Collide(l), …, Energy(l)) refluxing은 플럭스만 쓰므로 E를 중간에
  읽지 않는다. 장치 사이 E 교환은 CKID (레벨 스텝 끝)뿐이다. 벽 단계: E를 읽는 곳은 C1 (`kc1_macro`, `kc1_ring`)과
  C7 (`kc7_node`, `kc7_ring`)뿐이고 C4–C6은 M, 충돌 뒤 분포, A 행만 읽는다 (벽 작업 확인). 벽은 `kc3_collide`가 노드 E에
  `energy_to_fix(W · V)`를 더하고 `kc7_node`의 일 블록을 지운다. 충격과 일이 같은 셀, 같은 식이라 내부 에너지 E − KE(w)는 힘을 받아도 바뀌지 않는다 (정수 경로는
  비트까지, fp64는 덧셈의 반올림까지). 힘의 모양 (위치, 속도에 따른 힘)과 흐름의 모양에 상관없다. 균일한 힘의
  정상 흐름에서는 W = ρ a · V로 물리적 일과 같다. 코리올리 힘만 있으면 셀의 사상이 Cayley 회전이라 W = 0이다
  (5.1절).
- `unforced(u, a)` = u − a/2를 쓰던 곳 중 `comp_select_theta`는 w를 쓴다 (w를 가진 곳은 그 값, u만 가진 곳은
  `unkick(u)`, 2.4절). 열린 경계 (압축성 작업의 안 [C]): F-D1 때문에 띠가 읽는 E는 충돌 뒤라 이미 u와 짝이다
  (E + W = 내부 + KE(ρ, u)). 그래서 PML의 de = d4/(γ − 1) + KE(ρ_n, u_n) − KE(ρ, u)이고 흡수층·정합층의 목표 E는
  내부 + KE(ρ_t, u_t) (u_t는 목표 스텝의 중간 속도)로 바로 쓴다. `comp_open.h`는 unkick, 셀 위치, 힘 서술자가 필요 없다 (`ref_dist`도 평형).
- **E를 V와 짝짓지 않는 까닭 (압축성 작업의 검토).** 처음 안은 E를 V와 짝짓고 일을 ρ u · a로 매겼다. 근거인
  V_{n+1} − V_n = a_n, V_{n+1} + V_n = 2u_n은 균일한 흐름에서만 맞다. 뒤 반 스텝은 전달 뒤 도착한 셀에서
  운동량을 ρ'w'에서 ρ'(w' + a/2)로 바꾸는데 그 일은 출발한 셀에서 매겨져, 셀마다 스텝당 약 (a/2) · (ρ'w' − ρu)의
  내부 에너지 오차가 생긴다. 일정한 힘의 정상 흐름이면 w' = w = u − a라 스텝마다 약 ρa²/2의 가짜 가열 (물리적 일
  ρ a · V에 대한 비율 a/(2V))이고, 위치에 따른 힘과 코리올리 항 (|Ω × w|²)이 있으면 힘이 있는 내내 가열, 냉각이
  되며 셀마다의 Cayley 보존도 깨진다. 합은 운동량 보존으로 맞지만 셀마다 틀린다.
- **대가: 레벨 사이의 E.** 같은 물리 상태라도 레벨마다 남은 반 스텝이 달라 E가
  h_l = KE(ρ, V) − KE(ρ, w_l)만큼 다르다 (E_l + h_l이 레벨에 무관한 물리 에너지, V = pend(w_l)). 레벨 사이로 E를
  옮기는 곳 (prolong, ghost, `restrict_energy`, 재격자화의 새 셀)은 E + h로 읽고 받는 레벨의 h를 빼서 쓴다.
  restrict는 Σ(E_f + H_f) − H_c를 정수로 셈해 물리 에너지 Σ(E + H)가 비트까지 보존된다. 처음 채울 때는
  a_{−1} = 0이라 h = 0이다. 면 플럭스와 refluxing은 그대로다.

### 2.4 힘 서술자, 힘 함수, 반올림 (계약, 2026-12-08 개정)

세 작업 (풀, 압축성, 벽)이 같이 쓰는 약속이다. 바꾸려면 코디네이터를 거친다.

**C 구조체** (`lbm_force.h`, 새 C ABI 머리. `lbm_capi.h`, `lbm_comp.h`, `lbm_wall.h`, `lbm/collision.h`가 포함한다):

```c
/* a(x, u) = a0 + g (x - x0) + m u: lattice units of the level, x the cell centre in level-0
 * cells. Zero-filled = no force. */
typedef struct lbm_force {
    double a0[3];
    double g[3][3];   /* g[a][b] = d a_a / d x_b */
    double x0[3];
    double m[3][3];   /* m[a][b] = d a_a / d u_b */
} lbm_force;

/* The force of a step of a level, that of the level's previous step and the matrices of the
 * two half steps, made by the host (lbm_kernels::force::ForceStep). Zero-filled = no force. */
typedef struct lbm_force_step {
    lbm_force now;        /* a_n */
    lbm_force prev;       /* a_{n-1}: the half step the stored distributions still carry */
    double p[3][3];       /* P = (I - now.m / 2)^-1 */
    double p_inv[3][3];   /* I - now.m / 2 */
    double q[3][3];       /* Q = I + prev.m / 2 */
    double q_inv[3][3];   /* Q^-1 */
    double cell;          /* a cell of the level in level-0 cells, 2^-l */
    int32_t kind;         /* LBM_FORCE_FIELD | LBM_FORCE_SPIN | LBM_FORCE_SPIN_PREV */
    int32_t reserved;
} lbm_force_step;

enum { LBM_FORCE_FIELD = 1,      /* now.g or prev.g nonzero: the cell position is read */
       LBM_FORCE_SPIN = 2,       /* now.m nonzero: P, P^-1 are applied */
       LBM_FORCE_SPIN_PREV = 4   /* prev.m nonzero: Q, Q^-1 are applied */ };
```

| 구조체 (C++ ↔ Rust) | 필드 |
| --- | --- |
| `lbm::Params` (`lbm/collision.h`), `lbm_params` (`lbm_capi.h`) ↔ `ffi::LbmParams`, 빌더 `lbm_kernels::Params` | `accel` 바로 뒤에 `lbm_force_step force` / `force: LbmForceStep` (빌더는 `force: ForceStep`) |
| `lbm_comp_params` (`lbm_comp.h`) ↔ `lbm_kernels::comp::CompParams`, `lbm_comp::CompParams` (`base`의 `lbm_ref::Params`) | 같음 |
| `lbm_wall_params` (`lbm_wall.h`) ↔ `wall_ffi::LbmWallParams` | 같음. `wall_cpu.cpp`, `wall_gpu.cu`가 `lbm::Params`로 옮겨 적을 때 `force`도 |
| `lbm_int_consts` (`lbm_capi.h`) ↔ `ffi::LbmIntConsts` | `accel` (A = to_fix(now.a0)), `accel_prev` (A_prev = to_fix(prev.a0)), `kick` (K = half2(A_prev, A)): 표시가 없을 때의 지름길. `half_accel`은 없앤다 |
| `lbm_bc_step` (`lbm_boundary.h`) | 없음. 등온 경계는 a를 쓰지 않는다 (G가 평형, 운동량 환산이 ρu). 압축성 열린 경계는 `lbm_comp_params`의 `force`로 `unkick`만 쓴다 |

- `accel`은 옮기는 동안 남긴다: 각 작업이 자기 커널을 `force`로 바꾸면 읽지 않게 되고, 모두 바뀐 뒤 풀 작업이
  모든 구조체와 빌더에서 지운다 (F-end, 7절). 그동안 호스트는 `accel` = `force.now.a0`로 둘을 같이 넣는다.
- **모든 호출자가 `force`를 넣는다.** `now`만 넣고 `prev`를 0으로 둔 호출은 오류 없이 첫 스텝처럼 돈다. 그래서
  매개변수를 만드는 곳 (구동부, 벽 스테이지, 경계, 결합, 시험의 참조)은 `ForceStep::new(now, prev, level)`로 만든다.
- 커널은 `cell`과 patch 원점으로 셀 중심을 만든다: x_α = ((o_α · 4 + i_α) + 0.5) · cell (o는 그 레벨의 patch 좌표,
  곧 셀 단위 아래 모서리의 1/4, i는 patch 안의 셀 0..3, fp64에서 정확). **틀 (결정 F-D2, 2026-12-08):** o는 풀 트리의
  patch 좌표다. 열린 면이 있는 축은 상자 아래에 경계층 patch 하나 (레벨 0에서 4셀, 레벨 l에서 2^l patch)가 있어
  상자 셀 c (레벨 0)는 x = c + pad0 + 0.5, pad0 = 4 (열린 축) 또는 0 (주기 축)이다. 단일 레벨 실행도 원점 배열을 이
  틀로 준다 (patch 원점에 pad0/4 · 2^l patch를 더한다). 그래서 풀과 단일 레벨이 같은 셀에서 같은 x 비트를 쓴다. x0도
  이 틀로 준다: 설정의 점 p (m)는 x0 = (p − domain.min)/dx0 + pad0. 벽 표의 노드 셀 (`node_cell`, 레벨 셀 단위
  o · 4 + i, 풀은 lo + c + pad)도 같은 틀이라 첫 노드와 이웃 셀이 같은 x를 쓴다. 커널 view는 `const int32_t* origin` ([patch 또는
  슬롯][3])을 갖는다. `LBM_FORCE_FIELD`가 있는데 origin이 null이면 호스트가 거부한다. 벽의 표 노드는 그 셀의
  중심이다.

**힘 함수와 사상** (`lbm/force.h`, `namespace lbm::force`, CPU와 GPU가 같은 머리, 축약 없음):

```
field(f, x)    c = a0 + ((g[α][0]·d0 + g[α][1]·d1) + g[α][2]·d2),  d = x − x0     FIELD가 없으면 c = a0 (x를 읽지 않음)
mat(M, v)      (M[α][0]·v0 + M[α][1]·v1) + M[α][2]·v2
kick(w)        y = SPIN_PREV ? mat(Q, w) : w
               y_α = y_α + (cp_α + cn_α) · 0.5          cp = field(prev, x), cn = field(now, x): 합 먼저, 그다음 0.5배
               u = SPIN ? mat(P, y) : y
pend(w)        V = (SPIN_PREV ? mat(Q, w) : w) + cp · 0.5
unpend(V)      w = SPIN_PREV ? mat(Q⁻¹, V − cp · 0.5) : V − cp · 0.5
unkick(u)      y = (SPIN ? mat(P⁻¹, u) : u) − (cp + cn) · 0.5,   w = SPIN_PREV ? mat(Q⁻¹, y) : y
```

`field`가 힘을 계산하는 함수다. 힘의 새 경우는 이 함수와 서술자만 늘린다. 커널이 부르는 것은 다섯 사상뿐이다.

fp64 규칙:

```
w_α  = j_α 를 ρ로 나눈 값                        각 커널이 지금 j/ρ를 구하는 식 그대로 (등온 j · inv_rho, 압축성 j / ρ)
u    = kick(w)                                  힘이 없으면 u_α = w_α + 0 (지금과 같은 비트)
k_α  = u_α − w_α                                 충격
충돌 뒤 보정 목표    ρ k_α                       곱 한 번, 지금의 `rho * accel` 자리
W    = ke(ρ, u) − ke(ρ, w)                      압축성의 일, 운동 에너지와 같은 함수. 충돌이 E에 더한다 (F-D1, 지금의 에너지 단계 ρ u · a 자리)
h    = ke(ρ, pend(w)) − ke(ρ, w)                압축성 E의 레벨 차 (결합, 재격자화)
재구성              w = unpend(V) (받는 레벨), u = kick(w), 1차 중심 모멘트 0
재격자화 보존 (S-D7) 운동량 ρ · pend(w) = ρV (F-0 앞의 고침 뒤로 지금은 날 j)
```

정수 경로 (`fixedpoint.md`, `compressible.md` 17절): 사상은 같은 꼴을 고정 소수로 셈한다.

```
C = to_fix(field(f, x), s)            fp64로 셈한 값을 그 셀에서 바꾼다 (압축성 R4의 accel_of 규칙).
                                      FIELD가 없으면 to_fix(a0) (등온은 lbm_int_consts의 A, A_prev를 쓴다: 같은 값)
M_fix = to_fix(M, w)                  P, P⁻¹, Q, Q⁻¹: 단위 형식 (등온 w, 압축성 60). 쓰는 곳에서 바꾼다 (스레드마다
                                      한 번 해도 같은 비트). su는 mul(·, ·, w): 올림 쪽 중간 (`fx_mul`)
mat_fix(M, v) = (su(M[α][0], v0) + su(M[α][1], v1)) + su(M[α][2], v2)
kick:  Y = SPIN_PREV ? mat_fix(Q, W) : W;   Y = Y + half2(Cp, Cn);   U = SPIN ? mat_fix(P, Y) : Y
pend:  V = (SPIN_PREV ? mat_fix(Q, W) : W) + half(Cp)
unpend, unkick: fp64와 같은 꼴 (half, half2)
K = U − W (정확),  rk = su(K, rho)                충돌 뒤 운동량 변화 (지금의 su(A, rho) 자리)
충돌 뒤 1차 중심 모멘트 0                          (지금의 half(ra) 자리)
N은 w 둘레: rw = su(W, rho), N_αα = P_αα − ss(W_α, 2 j_α − rw_α) − dr3,
            N_αβ = P_αβ − ss(W_α, j_β) − ss(W_β, j_α − rw_α)
W_e = KE(U) − KE(W),  H = KE(pend(W)) − KE(W)      압축성의 일과 레벨 차, 운동 에너지의 정수 함수 그대로
half2(x, y) = s + (r >> 1) + ((r & 1) & s),  s = (x >> 1) + (y >> 1),  r = (x & 1) + (y & 1)
```

- half2(x, y)는 half(x + y) (`fixedpoint.md` 2절: 가장 가까운 값, 중간이면 짝수)와 같은 값이고 합이 넘치지 않는다.
  A_prev = A이면 A, A_prev = 0이면 half(A) (지금의 AH)다. 힘이 없으면 모든 값이 지금과 같은 비트다.
- 범위: 호스트가 레벨마다 상자 꼭짓점 여덟에서 |c(x)|의 성분 ≤ 1/64 (c는 x의 아핀 함수라 꼭짓점이 끝값), m의
  성분 ≤ 1/64를 검사한다 (지금의 1/64 검사를 넓힌 것). |u| ≤ 3/4 (R2)이고 충격이 작으므로 |w|는 3/4 + 1/64 남짓까지
  간다 (SPIN이 있으면 unkick에서 성분이 약 0.80까지: P⁻¹, Q⁻¹이 성분마다 3 · (1/128) · 0.78 남짓을 더한다, 압축성 작업의
  [D]). R2의 검사를 u와 w 둘 다에 걸고 w의 한계는 0.81로 둔다. `fixedpoint.md` 9절 4번 행의 넘침 없음 시험 (`lbm-kernels`)을
  a_prev ≠ a, 행렬이 있는 표본으로 다시 한다.

**Rust** (`lbm_kernels::force`): `Force { a0, g, x0, m }` (`Force::NONE`, `Force::uniform(a)`, `Force::frame(..)`
(5절)), `Force::at_level(l)`: a0, g, m을 2^-l배 (x0와 x는 레벨 0 단위라 그대로, 5.2절), `ForceStep::new(now, prev, l)`:
행렬 P, P⁻¹, Q, Q⁻¹과 `cell`, `kind`를 셈해 `LbmForceStep`을 만든다 (3 × 3 역행렬은 수반 행렬과 행렬식, 정한 순서,
호스트에서 한 번이라 CPU와 GPU가 같은 수를 읽는다). Rust 참조 (`lbm-ref`, `lbm-comp`, 경계 참조)는 같은 `ForceStep`과
다섯 사상의 Rust 판 (`ForceStep::centre`, `fields`, `kick`, `pend`, `unpend`, `unkick`과 정수판 `kick_fix` 등,
같은 연산 순서)을 쓴다. F-T0이 CPU, GPU, Rust의 비트를 맞춘다 (`lbm-kernels/tests/force.rs`).

## 3. 다른 부분과의 관계

| 부분 | 바뀌는 것 | 그대로인 것 |
| --- | --- | --- |
| refluxing (`coupling.md` 7절) | 없음. 세는 값이 시간 중간의 플럭스가 되어 FV-6이 없어진다 | 교차의 정의, 매기는 셀, 보정 |
| 레벨 결합 (`coupling.md` 3, 4, 4.1절) | 읽을 때 V = pend(w) (보내는 레벨, 그 셀의 위치), 쓸 때 저장 분포를 w = unpend(V) (받는 레벨, 받는 셀의 위치)에서 1차 중심 모멘트 0으로 만든다. 압축성 E는 E + h로 읽고 받는 레벨의 h를 빼서 쓴다 (prolong, ghost, `restrict_energy`, 2.3절) | V를 옮기는 규칙과 그 식, 구배, 응력 재구성 |
| 재구성 (`reconstruct.md`, `coupling.md` 5절) | 분포를 u가 아니라 w에서 만들고 1차 중심 모멘트 0, 닫기의 목표 운동량 ρw | N (u = kick(w)로 계산), 3차 이상 cumulant 0 |
| "채울 때 a = 0" (`coupling.md` 4.1) | 조건이 없어진다. 채움은 시각 0의 물리 상태 V를 모든 레벨에 같은 j = ρV로 쓴다 (a_{−1} = 0, h = 0) | |
| 재격자화 보존 (`amr_pool.md` 13.8, S-D7) | 맞추는 운동량은 ρV = ρ · pend(w). 새 셀의 E는 E + h로 옮긴다 | 질량, 나누는 방식 |
| 열린 경계 (`boundary.md`, `compressible.md` 14절) | 기준 분포 G(ρ, u, a) → 평형 G(ρ, u) (1차 중심 모멘트 항이 없어진다. Σ c G = ρu). 면에서의 운동량 환산 ρ(u + a/2) → ρu. 띠 (`band_patch`)는 충돌 뒤 에너지 단계 앞이라 E를 u와 짝으로 읽는다: 흡수층·정합층의 목표 E = 내부 + KE(ρ_t, u_t) (u_t는 목표 스텝의 중간 속도), PML de = d4/(γ − 1) + KE(ρ_n, u_n) − KE(ρ, u) (2.3절, F-D1). `comp_open.h`는 unkick, 셀 위치, 힘 서술자가 필요 없다 | 면 값과 층의 목표는 스텝 중간 값 X_n, 계수기 (지나간 분포를 센다) |
| 벽 (`wall.md`, `wall_kernel.md`) | 벽 셀과 표 노드의 충돌은 2.2절대로 (`wall_step.h`의 K3 뒤 `post_correction`, 압축성 kc1의 u). 호스트가 만드는 가린 셀의 M (`lbm-sim` `comp_wall.rs` `node_macros`, `comp/pool_wall.rs` `refresh`)도 u = kick(w)로 커널과 같게, 운동 에너지는 w와 짝 (지금은 u = j/ρ라 a ≠ 0이면 출력만 a/2 어긋난다). kc7의 체적력 일은 W · V_b (2.3절). 표 노드의 위치는 그 셀의 중심. 반사되는 분포가 스텝 중간 운동량을 나르므로 벽 속도는 지금처럼 스텝 중간 값 | 반사 규칙, 벽 모델, surfel 에너지 |
| 체크포인트 | 저장 분포에 남은 반 스텝이 있고 압축성 E는 w와 짝이다. 이전 힘은 지령에서 다시 정해지지만, 이을 때 지령을 바꾼 실행에서도 F에 남은 반 스텝과 맞도록 레벨마다 `prev` 서술자 (`lbm_force`, f64 24개)의 비트를 머리에 쓰고 그 값을 쓴다 (지령에서 정한 값과 다르면 알린다). 옛 파일은 F의 j = ρV, E가 V와 짝이라 이 키가 없는 파일은 이전 힘이 0인 스텝에서만 받는다 (그때는 두 형식이 같은 비트) | F를 그대로 쓰는 방식 |
| 에너지 면 플럭스 | 없음. 전달되는 상태가 스텝 중간 값이 되어 시간에 더 맞는다 | 이중 에너지 A, 램프 시험의 기대값 |
| 출력, 표본 | 보여 주는 속도가 M의 u (다음 스텝의 중간 속도)에서 시각 n의 실제 속도 V로 바뀐다 (3.1절, 2026-12-08 사용자 결정) | M 자체 (커널이 쓰는 u), 밀도, 온도, 에너지 |
| 여러 장치 | 없음. 서술자는 지령에서 정해지므로 모든 장치가 같은 값을 쓰고 교환할 것이 없다 (벽 교환 포함). 슬롯 원점은 장치마다 자기 슬롯의 것 | |

**벽의 위치.** 뒤 반 스텝을 도착한 셀의 속도 이동으로 넣으면, 힘을 충돌 뒤 분포에 넣는 지금의 꼴과 달리 halfway
bounce-back이 정하는 벽의 위치 (벽에서의 미끄럼)가 체적력이 있을 때 달라질 수 있다. 차이는 힘의 크기와 스텝의 곱
정도로 보이지만 셈하지 않았다. F-T7에 벽이 있는 경우를 넣어 잰다.

**재격자화 보존 (S-D7)은 지금도 맞지 않았다.** 13.8은 "ρu = j + ρa/2로 맞춘다"였다. FV (14.28)가 레벨 사이로 V를
옮기게 된 뒤로는 새 자식의 j = ρV가 이미 부모와 같은데, 보정이 ρu를 맞추느라 자식의 운동량에
ρ(a_c − a_f)/2 = ρa_f/2를 더한다. 램프 중에 세분되는 patch는 V가 a_f/2만큼 뛴다 (RAE 램프 최대 a_0 3.4e-3이면 레벨
1에서 8.5e-4, 자유류의 약 0.6 %). **고침 (2026-12-08): F-0 앞에 따로 넣었다** (`pool_comp_step.h`, `pool_step.h`의
`h * prm.accel` 항을 뺐다, 날 j, `amr_pool.md` 13.8). 새 방식에서는 위 표대로 ρ · pend(w)다.

### 3.1 출력의 속도 (2026-12-08 사용자 결정)

사용자 결정: 출력은 실제 속도를 보여 준다. 매크로 패스가 M에 쓰는 u = kick(w)는 다가오는 충돌이 쓰는 속도라 시각 n보다
다가오는 힘의 반 스텝만큼 앞서 있다 (균일한 힘이 계속 걸리면 늘 a/2만큼). 그래서 출력과 표본은 시각 n의 속도 V를 쓴다.

- 식: V = u − a_n(x, u)/2. 2.1절의 u = V + a_n(x, u)/2를 V에 대해 푼 것이고, P⁻¹u − c_n(x)/2 = pend(unkick(u))와
  같다 (두 사상의 반올림 없이). a_n은 M을 만든 매크로 패스의 서술자 (`now`)이고, 위치는 그 셀의 중심 (2.4절의 틀).
  다가오는 힘이 0이면 V는 u와 같은 비트다 (램프가 끝난 뒤, 힘 없는 실행). 남은 반 스텝 (`prev`)은 식에 들어가지 않는다.
- 호스트가 출력할 때 셈한다 (`lbm-sim` `time_velocity.rs`의 `TimeVelocity`). M과 커널은 그대로다. 레벨마다 그 레벨의
  서술자를 쓴다.
- 쓰는 곳: 단면과 볼륨 파일의 속도, 속도 크기, 국소 마하수, 속도 구배에서 나오는 필드 (와도, Q, 와점성, 충격파
  센서), 압축성 기록 (`history.csv`)의 운동량 ΣρV와 mach_max, 등온 감시 (`Monitor`)의 최대 속도와 정상 판정의 속도
  변화, `dense_macros`, 벽 표 노드의 합 (`NodeValues::velocity`). 등온, 압축성 단일 레벨, 풀, 벽이 모두 같다.
- 쓰지 않는 곳: 저장 분포에서 바로 센 운동량 (`Simulation::mass_and_momentum`, Σj = Σρw)은 분포의 값이라 그대로다.
  체크포인트는 F와 서술자를 저장하므로 바뀌지 않는다.
- 시험 (`lbm-sim/tests/time_velocity.rs`): 프레임 램프로 가속하는 균일한 주기 상자에서 출력 속도가 시각 n의 명령 속도
  (등온, 1.4e-17) 또는 Σ_{k<n} a_k (압축성 단일 레벨과 풀, fp64와 int64, 1.7e-16)와 같다. 그때 a_n/2는 1.9e-4,
  5.9e-3이다.

## 4. 레벨마다의 이전 힘

`prev`는 "그 레벨이 저장 분포에 남긴 반 스텝"의 힘이다. 레벨마다 서술자 하나를 두고, 그 레벨의 스텝이 끝날
때마다 prev ← now로 바꾼다.

- 풀과 M5에서 레벨 l의 힘은 레벨 0 스텝 안에서 일정하다 (서술자 전체를 2^-l배, `compressible.md` 19.2). 그래서
  레벨 0 스텝 n 안에서 레벨 l의 첫 미세 스텝은 prev = a_l(n − 1), 나머지는 prev = a_l(n)이다.
- ghost (성긴 스텝의 시작에 만든다): 조밀 레벨의 그때 서술자로 쓴다. 덮인 셀 (성긴 스텝의 끝): 자식은 조밀
  레벨의 서술자 (방금 끝난 미세 스텝 뒤의 prev)로 읽고, 성긴 레벨의 서술자 (방금 끝난 성긴 스텝 뒤의 prev)로
  쓴다.
- 재격자화 (레벨 0 스텝 사이): 모든 레벨의 prev = a_l(n). 새 셀은 그 서술자로 쓴다.
- 압축성 E의 레벨 차 h_l (2.3절)도 운동량과 같은 규칙으로 그 레벨의 서술자로 셈한다.
- 구동부 (`CompMultiStep`, `MultiLevel`, 단일 레벨 실행)가 패스마다 그 레벨의 `ForceStep`을 넣는다.
- 여러 장치: 모든 장치가 같은 서술자를 쓴다 (지령에서 정해지므로 교환할 것이 없다).

## 5. 회전 좌표계: 힘 함수의 한 경우

### 5.1 계수

회전하는 좌표계 (`DESIGN.md` 4.6)의 가속도는

```
a(x, u) = −Ȧ_틀 − Ω̇ × (x − x0) − Ω × (Ω × (x − x0)) − 2 Ω × u
```

이다 (직선 가속, 오일러 힘, 원심력, 코리올리). 2.1절의 꼴로

```
a0 = −Ȧ_틀,   g = −[Ω̇×] − [Ω×]²,   m = −2 [Ω×]          ([Ω×] v = Ω × v)
```

이다. 앞의 반 스텝의 P = (I + [Ω×])⁻¹ = (I − [Ω×] + Ω Ωᵀ) / (1 + |Ω|²)이고 `ForceStep::new`의 일반 역행렬과
정확한 셈에서 같다.

- 두 반 스텝을 합치면 균일한 흐름에서 u_{n+1} = (I + Ω×)⁻¹ ((I − Ω×) u_n + c)이고, c = 0, Ω_prev = Ω이면 셀의
  사상 w → u = (I + [Ω×])⁻¹ (I − [Ω×]) w가 Cayley 회전이라 |u| = |w|이다. 코리올리 힘은 셀마다 일을 하지 않는다
  (W = 0, 반올림까지).
- 일 W = KE(u) − KE(w) (2.3절)가 원심력과 오일러 힘의 일까지 셀마다 정확히 맞춘다.
- 2.1절의 균일한 힘은 Ω = 0, a0 = a인 경우다.

### 5.2 위치와 레벨

- c(x)는 분포가 있는 셀의 중심에서 잰다. 남은 반 스텝은 도착한 셀의 c_prev(x)다 (Strang 분할의 뒤 반 스텝).
- 레벨 l의 격자 단위: 속도 단위는 같고 한 스텝의 시간이 2^-l이므로 직선 가속은 a_l = a_0/2^l, Ω_l = Ω_0/2^l
  (한 스텝의 회전각)이다. 원심 항은 레벨 l의 단위로 Ω_l² r_l = (Ω_0/2^l)² (2^l x) = Ω_0² x / 2^l (x는 레벨 0
  단위, r_l = 2^l x는 레벨 l의 셀 단위)이고 오일러 항도 같다. 그래서 x를 레벨 0 단위로 두면 서술자 전체 (a0, g, m)가
  2^-l배다 (`coupling.md` 1절의 a 규칙과 같다). `Force::at_level(l)`이 이것이다.
- 커널은 셀의 위치를 patch 원점과 `cell`로 만든다 (2.4절). 단일 레벨은 레벨의 patch 원점 배열, 풀은 슬롯마다
  원점 (재격자화 때 새 슬롯에 쓴다, 셀당 비용 없음). 실행 시 원심력 장을 배열로 두는 안은 셀당 24바이트가 더
  들어 쓰지 않는다.
- **위치 공급 (2026-12-08, 풀 작업).** 원점은 그 레벨의 patch 좌표 (int32 × 3)이고 x는 구동부의 틀에서 잰다.
  구동부는 축 점 x0를 같은 틀로 준다.
  - 풀: 트리 표 `LBM_POOL_TABLE_ORIGIN` (슬롯마다 int32 × 3, 표 칸 하나에 둘). derive가 이웃 행과 같은 목록
    (그 장치가 갖는 patch)으로 `LBM_POOL_MAP_TABLE_ORIGIN` 패스를 돌려 노드의 Morton 키를 풀어 쓴다. 슬롯은 다시
    배정될 때까지 자기 칸을 지키므로 재격자화의 옮기기가 읽는 옛 슬롯 (부모, 병합되는 자식)도 원점이 맞다. GPU
    진입점은 필드의 `origin`을 트리 표로 바꿔 쓰고, CPU는 Rust가 표를 넘긴다. 틀은 트리 키 (lbm-sim 풀 실행에서는
    pad를 포함해 0부터).
  - 단일 레벨 (`lbm-sim` 등온 `Grid::level_origins`, 압축성 `PaddedBox::position`): 영역 틀 (영역의 아래 면이 0,
    pad patch는 음수). 두 장치가 나누는 레벨은 GPU 몫 (자기 patch와 사본)의 원점을 호스트 원점에서 골라 쓴다
    (`split.rs` `part_origin`).
  - `lbm-amr` `MultiLevel`: patch 키 좌표 (풀과 같은 틀).
  - 그래서 같은 설정을 풀과 단일 레벨로 돌릴 때 풀의 x0는 영역 틀의 x0 + 4·pad (레벨 0 셀)다. 지금 `lbm-sim`이
    만드는 힘은 균일한 힘뿐이라 (`[frame] omega` 설정 전) 이 차이는 회전 틀을 넣을 때 구동부가 맞춘다.

### 5.3 레벨 결합

V ↔ w, u 환산이 (x, u)의 아핀 함수이고 계수가 영역 전체에 같으므로, 결합의 선형 연산 (3차 보간, 질량 가중 평균)과
순서를 바꿔도 같다 (c가 x의 1차식이라 3차 보간이 정확히 재현한다). 그래서 3절의 규칙을 셀마다 "보내는 셀의 위치와
그 레벨의 서술자로 pend, 받는 셀의 위치와 그 레벨의 서술자로 unpend"로 그대로 쓴다. 덮인 셀은 자식마다 자기
위치에서 V로 바꾼 뒤 질량 가중 평균하고, 성긴 셀의 위치에서 w로 바꾼다.

### 5.4 시간에 따라 바뀌는 계수

`DESIGN.md` 4.9의 지령 값과 같이: 직선 가속은 a_n = U(t_{n+1}) − U(t_n) (정확한 증분), Ω_n은 스텝 중간 값
(Ω(t_n) + Ω(t_{n+1}))/2, 오일러 항의 Ω̇은 Ω(t_{n+1}) − Ω(t_n)이다. `Force::frame`이 레벨 0의 서술자를 만든다.

### 5.5 이 사양 밖

- 원심력의 well-balanced 처리 (강체 회전 평형에서 압력 구배와 힘의 이산 균형, `DESIGN.md` 4.6)는 따로 정한다.
  분할은 그 처리와 무관하다.
- 회전 영역 (`[[rotating]]`)과 정지 영역 사이의 결합 (틀 사이 속도 변환)은 따로 정한다. 그 결합도 V를 옮긴다.
- 사상 w → u의 회전 부분이 응력에 주는 영향 (2.2절).

## 6. 시험

| 번호 | 무엇 | 기준 |
| --- | --- | --- |
| F-T0 | `lbm/force.h`의 사상 (CPU, GPU, Rust 판), 무작위 서술자와 위치, fp64와 정수 | 세 판이 같은 비트. pend 다음 unpend, kick 다음 unkick이 반올림까지 제자리. 균일한 힘에서 kick = w + (a_prev + a)·0.5 |
| F-T1 | 체적력 없는 모든 기존 시험 | 같은 비트 |
| F-T2 | 체적력 있는 비트 시험 (`comp_step` sutherland, `comp_aa`, `comp_int`, `lbm-comp` 커널 대 참조, 경계 참조, `comp_walls` W4a) | 참조를 같은 식으로 바꾼 뒤 같은 비트 |
| F-T3 | 균일한 흐름의 램프, 2·3 레벨, refluxing 끔과 켬 (질량·운동량), fp64, Fx64, 정수 경로 (`comp_accel`, `lbm-amr/tests/accel.rs`) | refluxing 끔: 실제, ghost, 덮인 셀의 V가 V(t)와 반올림까지 같고 δρ 변화도 반올림, 운동량 증가 = 질량 × 힘 (반올림). refluxing 켬: 질량 반올림, V와 δρ의 차이는 힘의 2차 (상자의 모서리·꼭짓점도 면과 같은 차수, 2026-12-08 개정, `coupling.md` 7.2) |
| F-T4 | 램프 중 재격자화 (세분과 병합) | 새 셀의 V가 연속 (반올림), 보존 |
| F-T5 | 램프 중 체크포인트에서 이은 실행 | 끊지 않은 실행과 같은 비트 |
| F-T6 | 여러 장치 (CPU + GPU) | 장치 하나와 같은 비트 |
| F-T7 | 일정한 힘의 정상 흐름 (주기 관로). 벽: 축에 맞는 관로, 기울어진 관로 (tan = 1/2)의 bounce-back과 벽 요소, 압축성 쌍 (벽 작업의 W 상자) | 지금 방식과 해의 차이가 2차, 질량 정확. 벽의 실효 위치 (미끄럼)를 지금 방식과 비교해 적는다. 압축성: 정상 상태의 가열이 점성 소산과 같다 (가짜 가열 ρa²/2가 없다) |
| F-T8 | 회전 틀의 균일 흐름과 비균일 흐름, 단일 레벨과 2 레벨 | 셀마다 |u| = |w| (반올림), 힘이 있는 동안 내부 에너지 E − KE(w)가 그대로 (정수 경로 비트, fp64 반올림). 2 레벨에서 V가 경계면에서 연속 |
| F-T9 | 원심력: 강체 회전 평형 | 가짜 속도의 크기를 잰다 (5.5의 처리 전후) |

**F-T7 결과 (2026-12-08, 벽 작업, `wall_kernel.md` 8.12 5번, 옛 방식의 출력 `runs/wall/prev_force/`).**

- 등온, 축에 맞는 면 벽 (`aligned.rs`): `lbm_ref::Sim`과 같은 비트. Poiseuille 미끄럼은 옛 방식과 같다.
- 등온, 기울어진 관로 (`inclined.rs`, 가장 고운 H의 max 오차 / u_max, 옛 → 새): bounce-back은 거의 같고 (tan 1/2
  8.20e-2 → 7.98e-2), 벽 모델 (surfel)은 줄었다: tan 1/3 8.2e-2 → 3.8e-2, tan 1/1 5.1e-2 → 3.2e-2, tan 1/2 6.3e-2 →
  4.8e-2. L2 차수는 2 그대로. 벽 모델의 표면 적분 (마찰)이 체적력과 맞게 됐다 (옛 −6.7e-3 → 1e-14). 교환 운동량은 두
  방식 모두 체적력과 1e-12 안. 3절의 "벽의 위치" 걱정은 bounce-back에서 차이가 오차보다 작고, 벽 모델에서는 나아졌다.
- 압축성 (`comp_walls.rs` `forced_channel_heats_by_the_work_of_the_force`, 닫힌 기울어진 관로): 스텝마다 저장 에너지
  합의 변화가 Σ ρ a · V vol (V = pend(w))과 노드당 한 단위 안. 정상 상태에서 내부 에너지의 증가 = 힘의 일 = 점성
  소산 (상대 1e-6 ~ 3e-5). 옛 방식의 가짜 가열 Σ ρa²/2 vol이 없다.

## 7. 단계

- **F-0: 서술자와 힘 함수.** `lbm_force.h`, `lbm/force.h` (다섯 사상의 fp64와 정수 판), Rust `lbm_kernels::force`,
  모든 매개변수 구조체에 `force` (0으로 채움, 커널은 아직 읽지 않는다), `lbm_int_consts`의 `accel_prev`, `kick`,
  F-T0. 풀 작업이 한다. 기존 시험이 같은 비트인지 확인한 뒤 세 작업이 F를 시작한다.
  **F-0 결과 (2026-12-08, `runs/pool/f1`).** 빌드 오류 없음 (`target-f1`). F-T0 5/5 (`lbm-kernels/tests/force.rs`):
  세 판 (CPU, GPU, Rust)이 fp64와 정수에서 같은 비트, 균일한 힘의 kick이 전의 kick. 첫 실행에서 정수 역사상
  (`unkick(kick)`)이 60비트에서 35단위 어긋나 허용치 8을 넘었다. 원인은 시험의 허용치다: P와 Q⁻¹을 fp64에서
  수반행렬로 만들므로 그 원소의 반올림이 2⁻⁵³ 정도이고, 60비트 형식에서는 P Q − I가 |w| · 2⁷ 단위쯤이 된다 (정수
  행렬이 fp64 원소보다 정밀할 수 없다). 허용치를 `8 + 4e-16 · 2^vbits` (fp64 사상과 같은 4e-16)로 고쳤다. 40비트에서는
  그대로 9다. F-T1: `lbm-kernels` 19개 시험 파일, `lbm-comp` 14, `lbm-pool` 압축성 11, `lbm-amr` 4, `lbm-sim` 압축성 7
  (lib 포함)이 같은 비트로 통과, 나머지 98개 실행 파일 (등온 `lbm-sim`, `lbm-wall`, `lbm-bc`, `lbm-ref`, `lbm-mesh` 등)도
  통과. 모두 153개 실행 파일, 889개 시험 통과, 0 실패 (`t1_summary.txt`, `t2_summary.txt`, `t3_summary.txt`). 회귀 하나: `comp_level_params`가 레벨 ℓ에 자기
  힘 단계 (cell 2^-ℓ, 단위 행렬)를 주게 되어, 매개변수를 힘까지 비교하던 곳이 거절했다. `lbm-sim` `WallPlan::build`
  (재격자화 + `[[geometry]]`, 벽 작업이 찾음)는 비교에 실행의 힘을 넣어 고쳤고 (`want.force = params.force`), 그 경우를
  `comp_pool_walls.rs`에 넣었다 (레벨 1과 2, 자유류가 바뀌는 동안 재격자화 3번, CPU 1·3스레드와 GPU 같은 비트).
  `lbm-pool/tests/comp_walls.rs` W4b의 같은 검사도 레벨의 힘을 넣어 고쳤다 (5/5).
- **F: 모든 커널.** 2, 3, 4절과 위치 공급을 모든 충돌 커널 (등온, 압축성, 두 정수 경로, 벽 셀과 표 노드), 결합과
  재구성, 열린 경계, 재격자화 보존, 구동부 (`ForceStep`), 체크포인트, Rust 참조에 넣는다. FV-6과 S-D7이 함께
  풀린다. RAE 램프가 refluxing을 켠 채 돌 수 있게 된다. 회전 틀 (`[frame] omega`, `[[rotating]]`의 설정)은 이
  계약 위에서 설정과 `Force::frame`만 더하면 된다.
  **F 결과, 풀 작업 몫 (2026-12-08, `runs/pool/f1`).**
  - F-T3 (`lbm-amr/tests/accel.rs`, `lbm-pool/tests/comp_accel.rs`). refluxing 끔: V, δρ, 운동량 증가가 반올림
    (1e-15 안). refluxing 켬: 질량 반올림 (1e-17), V의 차이가 힘의 2차. 8스텝 램프 (속도 변화 0.02, 최대 힘
    a = 3.67e-3)에서 등온 2레벨 판 2.14e-6 (0.16 a²), 상자 2.66e-6 (0.20 a²), 3레벨 2.53e-6 (0.19 a²); 압축성 판
    2.02e-6, 상자 2.54e-6, 3레벨 2.03e-6. fp64, Fx64, 정수 경로가 같고 GPU가 같은 비트. 속도 변화를 1/2, 1/4로
    하면 차이가 1/4, 1/16이다. 처음에는 상자가 2.45e-4 (0.067 a, 힘의 1차)였다. 조밀 교차를 두 스텝에 나누는
    방식 때문이었고, `coupling.md` 7.2를 고쳤다 (사용자 승인, `multilevel.md` 11.9). 시험 기준은 0.25 a².
  - F-T4. 등온: `lbm-pool/tests/step.rs` `regrid_chain_conserves_during_a_ramp` (질량과 ρV 반올림, 분할과 GPU
    같은 비트). 압축성: `comp_accel`의 재격자 사슬, `lbm-sim/tests/comp_pool_walls.rs` (자유류 60 → 72 m/s 동안
    재격자화 3번, 최고 레벨 1과 2, CPU 1·3스레드와 GPU 같은 비트). 벽이 있는 재격자에서 Σ (E + h) N + r이
    1.3e6 단위 어긋났다. 보존 보정 패스가 자식의 ρ, w를 바꾸면서 E를 h의 변화만큼 옮기지 않았고, h를 저장된
    F가 아니라 상태에서 구했다. 셀의 F를 쓰는 세 곳 (세분 저장, 병합 저장, 보존 보정)에서 저장된 F0의 h로 E를
    다시 맞추도록 고쳤다 (`pool_comp_step.h` `comp_rebase_debt`). 이제 정확히 같다.
  - F-T5. `lbm-sim/tests/ramp.rs`의 재시작 시험 3개 (틀 가속, 뚜껑 램프, 실행 중 바뀜) 0 슬롯 차이,
    `comp_pool_devices.rs` P-T5 (램프 중 체크포인트가 장치 수를 바꿔 이어짐, 같은 비트).
  - F-T6. `lbm-pool/tests/step_devices.rs` `devices_step_like_one_with_a_frame_force` (2·3 장치, 회전 틀 힘,
    refluxing 켬), `comp_pool_devices.rs` P-T5 (정수 경로, 여러 장치).
  - 그 밖에: `set_equilibrium`이 앞선 실행의 이전 힘을 남겨 PML 시험 (`farfield` matched layers)이 4.7e-2
    어긋났다. 새 출발이므로 이전 힘 없음으로 고쳤다. `lbm-sim/tests/ramp.rs`의 운동량 측정을 계약
    (V = j/ρ + a_prev/2)에 맞췄다.
- **F-end: `accel` 지우기.** 모든 커널이 `force`만 읽게 된 뒤 `accel`을 모든 구조체, 빌더, 시험에서 지운다 (풀
  작업).
  **F-end 결과 (2026-12-08).**
  - `accel`을 지운 곳: `lbm_params`, `lbm_comp_params`, `lbm_wall` 매개변수, `lbm_bc_step` (656 → 632바이트),
    `lbm::Params`, Rust의 `Params`, `CompParams`, 벽 매개변수, `BcStep::new(storage, face)`, 구동부 (`set_accel` →
    `set_force`).
  - 지운 압축성 전달 함수 (C-F2): `comp::velocity(j, rho, accel, u)`, 중심 없는 `collide`, `collide_scalars`의
    옛 꼴, `comp_select_theta`, `comp_prolong_state`·`comp_prolong_cell`의 옛 꼴, Rust `collide_cell`,
    `int::macro_cell`, `int::collide_cell`, `level::rebuild_cell`, `gpu::rebuild_cells`, `lbm_comp::collide`,
    `CompSim::set_accel`.
  - 시험 40개 파일과 `kernel_bench` 예제를 `force`로 옮겼다. 자기 균일 가속을 가진 `lbm-bc`, `lbm-stab`의
    상자, `lbm-init`의 모델, 설정 키는 그대로다.
  - 정수 실험 `lbm-fxgpu`의 C++ 커널을 참조 (`lbm-fxexp`, F에서 새 계약)에 맞췄다: kick `half2(A_prev, A)`,
    w 둘레의 2차 모멘트, 첫 중심 모멘트 0, w의 R2 (13/16). `bitwise.rs` 4/4.
  - 작업공간의 모든 대상이 경고 없이 빌드된다. 155개 실행 파일의 905개 시험이 통과한다
    (`runs/pool/f1/test_all.log`; `lbm-fxgpu`는 고친 뒤 따로 4/4).

F에서 고칠 자리 (2026-12-08 조사):

| 묶음 | 파일 |
| --- | --- |
| 등온 충돌 | `lbm/collision.h` (`macro_of`, 2차 모멘트, k, `post_correction`), `lbm/intk.h`, `lbm/step*.h`, `lbm/wall_step.h`, `lbm-ref` |
| 압축성 충돌 | `lbm/comp.h` (`velocity`, 2차 모멘트, k1, `post_correction`, 충돌이 E에 일 W_e를 더함 (F-D1), 에너지 단계의 일 항 없앰, `unforced` 자리와 `comp_select_theta`), `lbm/comp_int.h` (R2를 u와 w에), `lbm/step_comp.h`, `lbm/wall_comp_step.h`, `lbm-comp` |
| 결합과 재구성 | `lbm/coupling.h`, `lbm/comp_level.h` (`comp_prolong_state`, `comp_restrict_cell`, 재구성의 k, E의 h), `lbm-amr/src/reference.rs`, `lbm-comp/src/level.rs` |
| 열린 경계 | `lbm/boundary.h` (`RefDist`, 운동량 환산), `lbm/comp_open.h` (`ref_dist` 평형, 층 목표 E와 PML de를 u와 짝으로), 경계 참조 |
| 풀 | `lbm/pool_step.h`, `lbm/pool_comp_step.h` (보존의 운동량, ghost와 재격자화 새 셀의 E + h), 슬롯 원점, `lbm-pool` `CompMultiStep`·`step`의 `ForceStep` |
| 위치 공급 | 단일 레벨의 patch 원점 배열 (등온과 압축성 레벨, `lbm-kernels`), 풀의 슬롯 원점, 벽 표 |
| 정수 범위 시험 | `lbm-kernels` (`fixedpoint.md` 9절 4번 행, a_prev ≠ a와 행렬 표본) |
| 구동부 | `lbm-sim` 단일 레벨과 풀 (`apply_commands`, 체크포인트), `lbm-amr` `MultiLevel` |
| 벽 | `lbm_wall.h`, `wall_cpu.cpp`·`wall_gpu.cu` (`lbm::Params`로의 복사), `lbm/wall_step.h`, `lbm/wall_comp_step.h` (kc1의 u와 `raw_velocity`), `lbm-wall` (`WallSim`, `CompWallSim`의 이전 힘 상태와 `macro_pass` 힘 블록), `lbm-sim` `comp_wall.rs` `node_macros`, `comp/pool_wall.rs` `refresh` |
| 벽 시험 | `wall_level.rs`, `wall_on_level.rs`, `wall_comp.rs`, `lbm-sim` `bodies.rs`·`comp_bodies.rs`, `lbm-pool` `comp_walls.rs`·`comp_walls_devices.rs` |

분담 (코디네이터, 2026-12-08): 풀 작업 = F-0, F-end, `collision.h`, `intk.h`, 등온 `step*.h`, `coupling.h`,
`boundary.h`, `pool_step.h`, `pool_comp_step.h`, `lbm-ref`, `lbm-amr`, 경계 참조, `lbm-pool`, `lbm-sim` 풀과 단일
레벨 구동부, `comp/pool_wall.rs` `refresh`, 체크포인트, 통합 시험. 압축성 작업 = `comp.h`, `comp_int.h`,
`step_comp.h`, `comp_level.h`, `comp_open.h`, `lbm-comp`. 벽 작업 = `lbm_wall.h`, `wall_cpu.cpp`·`wall_gpu.cu`,
`wall_step.h`, `wall_comp_step.h`, `lbm-wall`, `comp_wall.rs` `node_macros`.

F-D1의 이름 (압축성 작업, 2026-12-08): `lbm_comp_collision`에 `work` (double)와 `work_e` (int64)를 더한다. `comp::collide`와
`ci::collide_scalars`는 셀 중심 인자 `const double* x`를 받는다 (FIELD일 때만 읽는다). `ci::collide_scalars`의 출력은
`lbm_comp_collision& info` 하나로 모은다. `comp::add_work(int64_t* e, int64_t work_e)`가 E에 일을 더한다 (E 없음이면
그대로, 바꿀 수 없던 일이면 E 없음). `comp::centre_of(View, prm, CellRef, x[3])`가 View의 `origin`과 `force::centre`로
셀 중심을 만든다. `M_ROWS`는 7 그대로다.
