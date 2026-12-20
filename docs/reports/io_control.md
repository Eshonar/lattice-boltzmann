# 입출력과 실행 제어 (`lbm-io`, `lbm-ctl`)

작성: 2026-12-05, 고침: 2026-12-06 (열린 경계, 좌표계와 시간표, 외부 해에서 시작, 정상 판정, 출력
정밀도의 설정 키와 체크포인트 보관 순서), 2026-12-11 (수정 시각과 크기가 그대로인 편집을 놓치지 않게
함, 4절). 수치는 모두 `cargo test -p lbm-io -p lbm-ctl --release`의
출력에서 옮긴 것이다. 시간 측정은 다른 작업이 같은 기기를 쓰는 중에 한 것이라 참고값이고, 5절의 시간
표는 12-05에 잰 값 그대로다 (12-06에는 다시 재지 않았다).

**12-06에 더한 설정 키는 대부분 솔버가 아직 쓰지 않는다.** 이 크레이트는 키를 읽고 검증해 `Config`로
넘길 뿐이다. 솔버가 오늘 지키는 키와 그렇지 않은 키는 2.5절에 있다.

`lbm-io`는 설정 파일, ParaView 파일(체적 `.vtu`, 벽 표면 `.vtp`, 시계열 `.pvd`), PNG 단면,
체크포인트를 담당한다. `lbm-ctl`은 실행 중인 계산을 밖에서 조종하는 부분이다: 설정 파일 감시,
TCP 제어 서버, 중지 처리. 두 크레이트는 격자, 커널, 시간 루프를 모른다. 솔버가 버퍼와 작은
구조체를 넘겨 호출한다.

아래 사용법은 솔버가 4절의 방식대로 이 크레이트를 호출한다고 보고 쓴 것이다. 12-06 현재 `lbm-sim`은
설정, 실행 제어(`RunControl`), 체적 파일, PNG 단면, 체크포인트를 이 크레이트로 하고 있고, 벽 표면
파일(`write_vtp`)은 아직 부르지 않는다. 솔버 없이도 `fake_sim` 예제(1.9절)로 같은 동작을 볼 수 있다.

## 1. 사용법

### 1.1 실행 디렉터리

설정의 `case.output_dir` (없으면 `runs/<case.name>`) 아래에 다음 파일이 생긴다.

| 경로 | 내용 |
| --- | --- |
| `<case>.pvd` | 체적 파일의 시계열. ParaView에서 이 파일을 연다 |
| `vtk/<case>_<스텝 8자리>.vtu` | 체적 파일 |
| `<case>_wall.pvd` | 벽 표면 파일의 시계열 |
| `vtk/<case>_wall_<스텝 8자리>.vtp` | 벽 표면 파일 |
| `slices/<단면 이름>_<스텝 8자리>.png` | PNG 단면 |
| `slices/<단면 이름>_latest.png` | 각 단면의 가장 최근 그림. 파일이 바뀌면 다시 읽는 이미지 뷰어로 열어 두면 진행을 볼 수 있다 |
| `checkpoints/chk_<스텝 10자리>.chk` | 체크포인트 |
| `checkpoints/latest.json` | 가장 새 체크포인트의 이름, 스텝, 시각, 크기 |
| `control.json` | 실행 중에만 있다. 제어 서버의 포트와 프로세스 번호 |
| `STOP` | 이 이름의 파일을 만들면 실행이 멈춘다 |

### 1.2 실행 중에 바꿀 수 있는 설정 키

아래 키만 실행 중에 바뀐다. 나머지는 고정 키다. 고정 키를 실행 중에 고치면 값은 그대로이고,
무엇이 무시되었는지 로그에 남으며, 다음에 시작할 때 쓰인다.

| 키 | 뜻 |
| --- | --- |
| `run.stop` | `true`로 하면 다음 스텝 경계에서 체크포인트를 쓰고 끝낸다 |
| `run.max_steps`, `run.max_time`, `run.max_wall_hours` | 실행 한도: 스텝 수, 모사 시간(s), 실제 시간(h) |
| `run.steady_tolerance` | 정상 상태 판정의 허용값. 지우면(`unset`) 정상 판정으로 멈추지 않는다 (2.4절) |
| `output.vtk.interval`, `.fields`, `.compress`, `.solid_cells`, `.precision` | 체적 파일의 주기, 필드, 압축, 고체 셀 포함 여부, 실수 배열의 정밀도 |
| `output.surface.interval`, `.fields`, `.compress` | 벽 표면 파일의 주기, 필드, 압축 |
| `output.slice`, `output.slice[i]`, `output.slice[i].*` | PNG 단면 목록 전체, 단면 하나, 단면의 키 하나 |
| `checkpoint.interval`, `checkpoint.keep`, `checkpoint.compress` | 체크포인트 주기, 보관 개수, 다단계 압축성 실행의 압축 (`amr_pool.md` 14.54) |
| `amr.max_cells`, `amr.memory_gb`, `amr.quality`, `amr.buffer_width` | 다음 재격자화부터 쓰인다 |
| `amr.regrid_interval` | 레벨별 재격자화 주기 배열. l번째 값이 레벨 l의 주기이고 단위는 그 레벨의 스텝이다 |
| `amr.sensors.*` | 세분화 센서의 가중치 |
| `compressible.amr.flow_threshold`, `density_threshold`, `temperature_threshold`, `acoustic_threshold`, `cells_per_wave`, `merge_ratio` | 압축성 실행의 세분화 문턱 (`amr_pool.md` 14.58). 다음 재격자화부터 쓰인다 |
| `compressible.amr.flow_max_level` | 그 문턱이 나누는 가장 잔 레벨. 그보다 잔 레벨은 벽 둘레에만 있다 (`amr_pool.md` 14.60) |
| `compressible.amr.threshold_distance` | 벽에서 이 거리(m)를 넘으면 흐름의 문턱이 거리에 비례해 커진다 (`amr_pool.md` 14.61) |
| `collision.sigma`, `collision.wale_constant` | 응력 혼합 계수, WALE 상수 |
| `fluid.viscosity`, `fluid.bulk_viscosity_ratio` | 동점성 계수(m²/s), 체적 점성 비 ζ/ν |
| `startup.ramp_time` | 지령 속도를 0에서 목표까지 부드럽게 올리는 시간(s). 바꾼 값은 그 뒤에 시작하는 가속에 쓰인다 |
| `boundary.<면>.velocity`, `boundary.<면>.pressure` | 벽·속도 지정·원거리 면의 속도(m/s), 압력 지정·원거리 면의 압력(Pa) |
| `boundary.<면>.pressure_gradient`, `boundary.<면>.velocity_gradient` | 열린 면의 법선 방향 구배: 압력(Pa/m), 속도(1/s) |
| `frame.free_stream`, `frame.omega` | 자유류 속도(m/s), 영역 전체 좌표계의 각속도(rad/s) |
| `rotating[i].omega` | 회전 영역의 각속도(rad/s) |
| `rotating_wall[i].omega` | 제자리에서 도는 벽의 각속도(rad/s) |
| `devices.balance.*` | 장치 사이 부하 분산: `enabled`, `window`, `tolerance`, `max_patches`, `gpu_memory_gb` |
| `control.poll_file` | 설정 파일을 다시 읽을지 |

`boundary.<면>`, `rotating[i]`, `rotating_wall[i]`, `[frame]`은 묶음으로 다룬다. 같은 묶음 안의 고정
키(예: 경계 종류 `type`, 회전축 `axis`)가 함께 바뀌면 그 묶음의 런타임 키도 적용하지 않는다. 종류가
바뀐 경계에 속도만 적용하면 뜻이 달라지기 때문이다. 흡수층(`boundary.<면>.layer`)은 예외다. 층의 키는
고정 키지만 그 면의 값과 뜻이 얽혀 있지 않아서, 층을 고친 편집에 함께 든 속도·압력 변경은 적용된다.

속도, 압력, 구배, 각속도, 자유류는 지령 값이다 (2.2절). 실행 중에 바꾸면 값이 바로 뛰지 않고
`startup.ramp_time` 동안 부드럽게 옮겨 간다. 시간표(`[[schedule]]`)는 고정 키다. 실행 중의 변경은 값
키로 한다.

유체 물성(`fluid.viscosity`, `fluid.bulk_viscosity_ratio`)은 물리값이지만 런타임 키로 두었다.
Reynolds 수를 서서히 올리는 계산에 쓰인다. 고정 키로 바꾸려면 `lbm-io/src/config/runtime.rs`의
표에서 두 줄을 지우면 된다.

`flatplate.toml`에서는 키 104개 가운데 70개가 런타임 키다.

### 1.3 설정 파일을 고쳐서 바꾸기

실행 중에 설정 파일을 편집해 저장하면 다음 성긴 스텝 경계에서 반영된다.

- 파일을 들여다보는 일은 계산 스레드가 하지 않는다. 별도의 스레드(파일 조회 스레드)가 20 ms마다
  설정 파일의 수정 시각과 크기, 그리고 `STOP` 파일이 있는지를 조회해 결과를 원자 변수로 내놓는다.
  계산 스레드는 스텝마다 그 변수만 읽는다. 바뀐 것이 없는 동안 계산 스레드는 두 파일에 대해
  시스템 호출을 하지 않는다.
- 수정 시각이나 크기가 바뀌면 계산 스레드가 파일을 읽는다. 읽은 내용의 길이와 CRC-32가 마지막으로
  살펴본 판과 같으면 해석하지 않고, 아무 일도 일어나지 않는다. 고치지 않고 다시 저장했거나 시각만
  바뀐 경우다. 다르면 해석하고 검증해서 적용한다.
- 파일 내용은 주기적으로 읽지 않는다. 읽는 것은 수정 시각이나 크기가 바뀐 뒤 한 번이다. 다만 쓴 지
  2초가 안 된 판을 읽었으면, 수정 시각이 2초 지났을 때 한 번 더 읽어 내용을 비교한다. 같은 길이로
  곧바로 다시 저장한 것은 시각과 크기에 드러나지 않을 수 있기 때문이다 (4절).
- 저장 뒤 0.2초 동안은 읽지 않는다. 편집기가 파일을 쓰는 도중에 읽지 않기 위해서다. 그래서 편집이
  반영되기까지는 저장 뒤 약 0.2초다 (측정: 200.5 ms). 조회 스레드의 20 ms는 이 0.2초 안에
  들어가므로 더해지지 않는다.
- 문법이 틀렸거나 값이 검증을 통과하지 못하면 그 파일은 쓰지 않는다. 실행은 쓰던 설정으로
  계속되고, 이유가 로그에 한 번 나온다. 파일을 고쳐 저장하면 다시 읽는다.
- `lbmctl set`으로 바꾼 값은 파일 편집으로 되돌아가지 않는다. 파일의 이전 판과 새 판을 비교해
  편집으로 달라진 키만 적용하기 때문이다. 파일에서 같은 키를 고치면 파일 값이 적용된다.
- `lbmctl set`으로 바꾼 값은 설정 파일에 기록되지 않는다. 다시 시작하면 파일의 값으로 시작한다.

로그의 모양:

```text
configuration changed through the configuration file
  applied: collision.sigma: 0.98 -> 0.95
  ignored: storage.format: "fp64" -> "fx64" (fixed while the run is in progress; used on the next start)
```

### 1.4 제어 명령

`tools/lbmctl.py`는 Python 표준 라이브러리만 쓴다. 포트는 `--port`, 없으면 `--run-dir`가 가리키는
출력 디렉터리의 `control.json`, 없으면 환경 변수 `LBM_PORT`, 없으면 47800이다.

| 명령 | 하는 일 | 예 |
| --- | --- | --- |
| `status` | 스텝, 시각, 레벨별 셀 수, MLUPS, 메모리, 마지막 체크포인트 | `python tools/lbmctl.py --run-dir runs/cavity3d status` |
| `get [키]` | 키 하나의 값. 키가 없으면 설정 전체 | `python tools/lbmctl.py get collision.sigma` |
| `set 키 값` | 런타임 키를 다음 스텝 경계에서 바꾼다 | `python tools/lbmctl.py set boundary.zmax.velocity "[2.0, 0.0, 0.0]"` |
| `unset 키` | 선택 키를 "지정하지 않음"으로 되돌린다 | `python tools/lbmctl.py unset run.steady_tolerance` |
| `keys` | 런타임 키 목록. `--all`이면 모든 키와 현재 값 | `python tools/lbmctl.py keys` |
| `pause` | 다음 스텝 경계에서 멈춰 기다린다 | `python tools/lbmctl.py pause` |
| `resume` | 이어서 계산한다 | `python tools/lbmctl.py resume` |
| `checkpoint` | 지금 체크포인트를 쓰고 계속한다 | `python tools/lbmctl.py checkpoint` |
| `slice` | 지금 PNG 단면을 쓴다. 설정에 있는 단면의 이름, 또는 새 단면 | `python tools/lbmctl.py slice --plane z --position 0.5 --field velocity_x --open` |
| `stop` | 체크포인트를 쓰고 끝낸다. 체크포인트가 디스크에 놓인 뒤에 응답한다 | `python tools/lbmctl.py stop` |
| `list` | 서버가 아는 명령 목록 | `python tools/lbmctl.py list` |
| `raw JSON` | 요청 한 줄을 그대로 보내고 응답을 그대로 출력한다 | `python tools/lbmctl.py raw '{"cmd": "status"}'` |

- `status`, `get`, `keys`, `list`는 서버 스레드가 바로 답한다. 나머지는 계산 스레드가 다음 스텝
  경계에서 처리한 뒤 답한다. 스텝 하나가 오래 걸리면 그만큼 기다린다 (`--timeout`, 기본 600초).
- 멈춘(pause) 상태에서도 `set`, `checkpoint`, `slice`, `stop`은 처리된다.
- `set`의 값은 JSON으로 읽고, JSON이 아니면 문자열로 본다: `0.95`, `true`, `"[1.0, 0.0, 0.0]"`, `viridis`.
- `slice --name mid_speed`는 설정에 있는 단면을 지금 그린다. `--position`, `--field`, `--range`,
  `--colormap`, `--outlines`, `--wireframe`, `--grid`, `--pixel-size`, `--scale`, `--max-side`, `--window`를
  붙이면 그 값만 바꿔 그린다.
  설정에 없는 단면은 `--plane`, `--position`, `--field`가 있어야 한다. 음수로 시작하는 범위는
  `--range=-0.5,0.5`처럼 등호로 붙여 쓴다.
- `--json`을 붙이면 결과를 JSON 한 줄로 출력한다.
- 종료 코드: 0 성공, 1 서버가 거절함, 2 연결할 수 없거나 사용법이 틀림.

거절되는 경우의 출력:

```text
$ python tools/lbmctl.py set domain.dx0 0.5
lbmctl: `domain.dx0` cannot be changed while the run is in progress; it is read when a run starts; the command `keys` lists the keys that can be changed (not_runtime)
$ python tools/lbmctl.py set collision.sigma 7
lbmctl: `collision.sigma`: must be between 0 and 1 (got 7) (invalid_value)
```

### 1.5 중지

실행은 다음 가운데 하나로 멈춘다. 어느 것이든 같은 경로를 지난다: 스텝 경계에서 체크포인트를
쓰고, 그 파일을 다시 열어 끝까지 쓰인 지금 스텝의 파일인지 확인한 다음 끝낸다.

| 방법 | 중지 사유 코드 |
| --- | --- |
| `python tools/lbmctl.py stop` | `command` |
| 출력 디렉터리에 `STOP` 파일을 만든다 (`touch runs/cavity3d/STOP`) | `stop_file` |
| 설정 파일에서 `run.stop = true` | `config_flag` |
| Ctrl+C | `interrupt` |
| `run.max_steps`, `run.max_time`, `run.max_wall_hours`에 도달 | `step_limit`, `time_limit`, `wall_clock_limit` |
| 솔버가 스스로 요청 (발산, 정상 상태 도달 등) | `solver` |

- 여러 사유가 겹치면 먼저 온 것이 남는다.
- 정상 상태에서 멈추는 것(`run.steady_tolerance`, 2.4절)은 솔버가 판정해 요청하므로 사유 코드가
  `solver`이고, 이유는 함께 오는 메시지에 있다. 정상 판정 전용 코드는 만들지 않았다.
- `stop` 명령, Ctrl+C, 실행 한도는 바로 다음 스텝 경계에서 본다. `STOP` 파일은 조회 스레드가 본
  다음의 스텝 경계에서 보므로 최대 20 ms쯤 늦다 (측정: 가장 짧게 1.5 ms, 중앙값 11.6 ms, 가장 길게
  20.3 ms). 설정 파일의 `run.stop`은 저장 뒤 0.2초가 지나야 읽힌다.
- `STOP` 파일은 실행이 끝날 때 지워진다. 시작할 때 이미 있던 `STOP` 파일도 지우고 로그에 알린다.
- `run.stop = true`는 파일에 남는다. 그대로 두고 다시 시작하면 첫 스텝 경계에서 체크포인트를
  쓰고 끝나며, 로그에 그 이유가 나온다. 이어서 계산하려면 `false`로 고친다.
- Ctrl+C를 한 번 누르면 위의 경로로 멈춘다. 두 번 누르면 체크포인트 없이 바로 끝난다 (종료 코드 130).
- 콘솔 창을 닫아 끝내는 경우는 시험하지 않았다. Windows가 프로세스를 곧 끝내므로 마지막
  체크포인트가 완성된다고 보장할 수 없다. 완성되지 못하면 이전 체크포인트가 그대로 남는다.

### 1.6 체크포인트와 재시작

- 위치: `<output_dir>/checkpoints/chk_<스텝>.chk`. 가장 새것은 `checkpoints/latest.json`에 적힌다.
- `checkpoint.interval` 스텝마다 쓰고, 멈출 때는 이 값과 관계없이 쓴다. 0이면 멈출 때만 쓴다.
- 새것부터 `checkpoint.keep`개만 남기고 지운다. "새것"은 **나중에 쓴 것**이다. 스텝 번호가 큰 것이
  아니다. 파일마다 그 디렉터리에서 몇 번째로 쓴 파일인지(`sequence`)가 머리말에 들어 있고, 보관과
  "가장 새것"은 그 순서를 따른다. 앞선 실행이 더 뒤 스텝까지 간 디렉터리에서 처음부터 다시 시작해도
  새 실행이 쓴 체크포인트가 남고, 앞선 실행의 파일이 오래된 것부터 지워진다.
- 같은 스텝을 다시 쓰면 그 스텝의 옛 파일을 대신하고 가장 새것이 된다.
- 순서 번호가 없는 파일(12-06 이전에 쓴 파일)은 번호가 있는 어느 파일보다 오래된 것으로 보고, 그
  안에서는 스텝 순이다. 옛 디렉터리는 전과 같게 동작한다.
- 머리말이 깨졌거나 잘린 파일은 보관 개수에 세지 않고 지우지도 않는다. 살펴볼 수 있게 남긴다.
- 쓰는 중에는 `chk_<스텝>.chk.tmp`라는 이름이고, 디스크에 내려쓴 뒤 이름을 바꾼다. 쓰는 도중에
  죽으면 이전 체크포인트가 그대로 남고, 남은 `.tmp` 파일은 다음에 쓸 때 정리된다.
- `run.restart`: `auto`는 온전한 체크포인트가 있으면 가장 새것(가장 나중에 쓴 것)에서 이어 가고
  없으면 처음부터 시작한다. `never`는 항상 처음부터, `always`는 체크포인트가 없으면 오류다.
- 가장 새 파일이 잘렸거나 머리말이 깨졌으면 그다음으로 새 파일에서 이어 간다. 섹션 데이터만
  손상된 파일은 열리고, 그 섹션을 읽을 때 CRC 오류가 난다. 이때는 자동으로 이전 파일로 넘어가지
  않는다. 손상된 파일을 지우고 다시 시작하면 그 앞의 체크포인트에서 이어 간다.

### 1.7 ParaView에서 보기

`<case>.pvd`를 열면 체적 시계열이, `<case>_wall.pvd`를 열면 벽 표면 시계열이 열린다. 두 출력은
주기와 필드 목록이 따로다 (`[output.vtk]`, `[output.surface]`).

체적 파일:

- 셀 하나가 voxel 하나다. 값은 모두 셀 값(Cell Data)이다.
- 기본으로 유체 셀만 들어간다. 물체는 빈 자리로 보인다. `output.vtk.solid_cells = true`면 고체
  셀도 들어간다. 비활성 셀과, 더 조밀한 patch에 덮인 성긴 patch는 어느 쪽이든 빠진다.
- 벽이 지나가는 셀(cut cell)은 유체 셀이어서 voxel 전체로 그려진다. 벽의 정확한 모양은 표면
  파일에 있다. 필드 `fluid_fraction`을 켜면 셀에서 유체가 차지하는 부피 비가 들어가므로
  Threshold나 Contour로 벽 근처를 가려 볼 수 있다.
- 점은 patch 안에서만 공유한다. 등치면이나 유선이 patch 경계에서 끊기면 Clean to Grid 필터를
  먼저 건다.

벽 표면 파일:

- 형상 파일(STL)이 아니라 격자가 재구성한 벽이다. 솔버가 계산에 쓰는 바로 그 면이고, 힘과
  모멘트를 적분하는 면이다.
- 삼각형마다 값이 하나씩 있다 (Cell Data). 필드: `pressure`(Pa), `pressure_coefficient`,
  `wall_shear_stress`(벡터, Pa), `y_plus`, `temperature`(K), `heat_flux`(W/m²),
  `wall_distance`(m), `area_vector`(벡터, m²), `level`, `element`.
- `pressure`, `temperature`, `level`은 체적 파일의 같은 이름과 같은 양, 같은 단위다.
- 삼각형은 꼭짓점을 공유하지 않는다. 매끄러운 음영이나 Surface 법선이 필요하면 Clean 필터를 건다.
- 같은 벽 요소(벽이 지나가는 셀)에 속한 삼각형은 `element` 값이 같다.

### 1.8 PNG 단면

`[[output.slice]]` 블록 하나가 단면 하나다. 개수 제한은 없다.

| 키 | 뜻 | 기본값 |
| --- | --- | --- |
| `name` | 파일 이름의 앞부분 | 필수 |
| `plane` | 절단면의 법선: `x`, `y`, `z` | 필수 |
| `position` | 법선 방향 좌표(m) | 필수 |
| `field` | 색으로 나타낼 스칼라. 벡터는 성분이나 크기로 고른다 (`velocity_x`, `velocity_magnitude`) | 필수 |
| `range` | `"auto"` 또는 `[최소, 최대]` | `"auto"` |
| `colormap` | `viridis`, `diverging`(파랑-흰색-빨강), `grey`, `rainbow`(파랑-청록-초록-노랑-빨강) | `viridis` |
| `interval` | 그림 사이의 스텝 수. 0이면 요청할 때만 그린다 | 0 |
| `outlines` | patch 외곽선을 그린다. 세분화 레벨이 보인다 | `false` |
| `wireframe` | 셀을 칠하지 않고 셀마다 변을 그 값의 색으로 그린다. 안쪽은 검정 | `false` |
| `grid` | 셀을 그 값의 색으로 칠하고 셀마다 변을 회색(128)으로 그린다. `wireframe`과 함께 쓸 수 없다 | `false` |
| `pixel_size` | 픽셀 한 변의 길이(m) | 단면이 지나는 가장 작은 셀 |
| `scale` | 정수 배율. 픽셀 한 변이 `pixel_size / scale`이 된다 | 1 |
| `max_side` | 그림의 긴 변이 이 픽셀 수를 넘으면 맞을 때까지 픽셀 크기를 두 배씩 키운다 | 4096 |
| `window` | 그릴 범위 `[u최소, u최대, v최소, v최대]`(m) | 단면 전체 |

- 그림의 가로·세로 축: x 평면은 (y, z), y 평면은 (x, z), z 평면은 (x, y).
- `diverging`에서 `range = "auto"`면 범위를 0에 대칭으로 잡아 흰색이 0이 된다.
- `wireframe`은 셀의 왼쪽 변과 아래쪽 변을 한 픽셀 두께로 그린다. 나머지 두 변은 이웃 셀이 그린다.
  셀 안쪽이 보이려면 셀 한 변에 픽셀이 둘 이상 있어야 한다. 가장 작은 셀까지 보려면 `pixel_size`를
  그 셀의 크기로 두고 `scale`을 4 이상으로 준다. 그러면 그림이 커지므로 `max_side`도 함께 올린다.
  `max_side`에 걸리면 픽셀이 셀보다 커져 셀이 뭉개지므로, 셀을 보는 그림은 걸리지 않게 잡는다.
- `grid`는 같은 두 변을 회색으로 그리고 나머지 픽셀을 값의 색으로 칠한다 (격자는 회색, 값은 contour).
  변은 셀 한 변에 픽셀이 둘 이상일 때만 그린다. 그보다 작은 셀은 값의 색만 남는다. 가려진 셀의 변은
  `wireframe`과 같은 색이다.
- `lbm grid <case.toml> [<디렉터리>]`는 실행 없이 첫 격자를 만들어 레벨별 셀 수와 벽에서 레벨이 끝나는
  거리를 적고, 단면마다 레벨 그림(`{name}_levels.png`, `rainbow`, `grid`)을 그린다. 디렉터리를 주지
  않으면 출력 디렉터리의 `first_grid`다 (`amr_pool.md` 14.41).
- 색: 가려진 셀(고체, 비활성)은 회색(120), patch가 없는 곳은 밝은 회색(235), NaN과 무한대는
  자홍색이다. `grey` 색상표에서는 가려진 셀의 회색이 중간 값과 비슷하게 보인다. 고체가 있는
  단면에는 `viridis`가 낫다.
- 오른쪽에 색 막대와 눈금, 위에 제목이 들어간다.

### 1.9 솔버 없이 시험해 보기

`fake_sim` 예제는 솔버의 시간 루프를 흉내 낸다. 유동은 꾸며 낸 것이고, 나머지(설정과 파일 감시,
제어 서버, 일시정지, 체적·표면·단면 출력, 체크포인트, 재시작, 중지 경로)는 실제 코드다.

```bash
source tools/env.sh
cargo run -p lbm-ctl --release --example fake_sim -- cases/cavity3d.toml --step-ms 20
# 다른 창에서
python tools/lbmctl.py --run-dir runs/cavity3d status
python tools/lbmctl.py --run-dir runs/cavity3d set output.slice[0].interval 10
python tools/lbmctl.py --run-dir runs/cavity3d slice --name mid_speed
python tools/lbmctl.py --run-dir runs/cavity3d stop
```

## 2. 설정 파일

TOML이다. 주석을 단 예제가 `cases/cavity3d.toml`과 `cases/flatplate.toml`에 있고, 런타임 키에는
`[runtime]` 표시가 있다. 물리량은 SI 단위, 스텝 수는 성긴 레벨의 스텝이다.

| 섹션 | 키 |
| --- | --- |
| `[case]` | `name`, `output_dir` |
| `[reference]` | `length`, `velocity`, 그리고 `lattice_velocity`와 `sound_speed` 가운데 하나 |
| `[fluid]` | `density`(기본 1), `viscosity`(필수), `bulk_viscosity_ratio`(기본 0.6, 공기) |
| `[domain]` | `min`, `max`, `dx0`, `periodic` |
| `[boundary.xmin]` … `[boundary.zmax]` | `type` = `wall`, `velocity_inlet`, `pressure_outlet`, `outflow`, `far_field`, `symmetry`, `periodic`과 그 종류의 값, 열린 면의 `[boundary.<면>.layer]` (2.1절) |
| `[[geometry]]` | `name`, `file`, `scale`, `rotate`, `translate`, `surface` = `no_slip`, `free_slip`, `wall_model` |
| `[frame]` | `free_stream`, `axis`, `origin`, `omega` (2.2절) |
| `[amr]` | `max_level` 또는 `min_dx`, `max_cells`, `memory_gb`, `quality`, `buffer_width`, `regrid_interval`, `[amr.sensors]` |
| `[collision]` | `sigma`(기본 0.98), `wale_constant`(기본 0.325) |
| `[startup]` | `ramp_time`(s, 선택) |
| `[initial]` | `file`, `data`, `equilibrium_only`, `scale`, `rotate`, `translate`, `[initial.columns]`, `[initial.source]`, `[initial.frame]`, `[initial.interpolation]` (2.3절) |
| `[storage]` | `format` = `fp64` 또는 `fx64`, `frac_bits` |
| `[[rotating]]` | `name`, `axis`, `origin`, `omega`, `shape` = 원통 또는 구 |
| `[[rotating_wall]]` | `face` 또는 `geometry`, `axis`, `origin`, `omega` (2.2절) |
| `[[schedule]]` | `key`, `start`, `value`, `duration` (2.2절) |
| `[output.vtk]` | `interval`, `fields`, `compress`, `solid_cells`, `precision` (2.4절) |
| `[output.surface]` | `interval`, `fields`, `compress` |
| `[[output.slice]]` | 1.8절 |
| `[checkpoint]` | `interval`, `keep`, `compress` (기본 `true`, 다단계 압축성 실행만) |
| `[control]` | `tcp`, `port`(기본 47800, 0이면 시스템이 고른다), `poll_file` |
| `[run]` | `max_steps`, `max_time`, `max_wall_hours`, `steady_tolerance`(2.4절), `stop`, `restart` |
| `[devices]` | `cpu_threads`(0이면 논리 코어 전부), `cpu_nodes`(Linux, 압축성 다단 실행의 CPU를 NUMA 노드마다 한 장치로, `amr_pool.md` 14.53), `gpus`, `[devices.balance]` |

12-06 이전의 설정 파일은 그대로 읽힌다. 새 키는 모두 선택이고, 없을 때의 값은 전과 같은 동작이다
(좌표계 정지, 구배 0, 흡수층 없음, 시간표 없음, 정지 상태에서 시작, 정상 판정 없음, Float32 출력).

장치: 계산은 항상 CPU 스레드와 GPU가 함께 한다. GPU만 쓰는 방식은 없다. `gpus`는 하나 이상이어야
하고, 빈 목록은 오류다. `[devices.balance]`는 patch를 장치 사이에서 옮기는 규칙이다:
`enabled`(기본 `true`), `window`(스텝 시간을 재는 구간, 기본 20스텝), `tolerance`(허용하는 불균형
비율, 기본 0.1), `max_patches`(한 번에 옮기는 patch 수의 상한, 기본 4096),
`gpu_memory_gb`(GPU 메모리 한도, 없으면 장치 전체). 다섯 값 모두 실행 중에 바꿀 수 있다.

부드러운 시작 (`docs/DESIGN.md` 4.9절): 유동은 정지 상태에서 시작해 `startup.ramp_time` 동안
목표 속도까지 부드럽게 가속한다. 키가 없으면 기준 길이 / 기준 속도의 5배다 (`cavity3d.toml`은
5 s, `flatplate.toml`은 0.5 s). 0이면 가속 없이 목표 값에서 바로 시작한다. 음수, NaN, 무한대는
검증 오류다. 실제로 쓰이는 시간은 `Config::ramp_time()`이 준다. 기본값은 이 함수 한 곳에만 있다.
이 크레이트는 값을 읽고 검증할 뿐이고, 가속 자체는 솔버가 한다.

검증:

- 모르는 키는 오류다. 오타가 조용히 무시되지 않는다.
- 값의 범위와 키 사이의 관계는 한 번에 끝까지 검사하고, 문제가 있는 키와 이유를 모두 알려 준다.
  문법 오류, 모르는 키, 형식이 틀린 값은 처음 만난 하나만 나온다.
- 오류는 키 경로와 이유로 나온다. 파일에서 읽은 것이면 줄 번호도 나온다.

```text
`collision.sigmma` (line 23): unknown key (expected `sigma` or `wale_constant`)
`collision.sigma`: must be between 0 and 1 (got 7)
`boundary.xmin.type` (line 19): unknown value `slippery`, expected one of `wall`, `velocity_inlet`, `pressure_outlet`, `outflow`, `periodic`, `symmetry`, `far_field`
TOML syntax error at line 16, column 7: string values must be quoted, expected literal string
```

예제에서 계산되는 값: `cavity3d.toml`은 64³셀, dt0 = 7.8125e-4 s, Re = 1000, 레벨 0 격자 점성
3.2e-3, 격자 Mach 0.087이다. `flatplate.toml`은 128×8×32셀에 최대 레벨 3, dt0 = 1e-4 s,
Re = 6.67e5, 레벨 0 격자 점성 1.5e-5, 격자 Mach 0.173이다.

두 예제의 쓰임: `cavity3d.toml`은 실제로 도는 계산의 설정이라 동작을 바꾸지 않았다. 새 키는 주석으로만
들어 있다 (`[[rotating_wall]]`, `[[schedule]]`, `steady_tolerance`). `flatplate.toml`은 외부 유동의 키를
보이는 예제로 고쳤다: 자유류(`[frame]`), 원거리 면과 자유 유출 면, 흡수층 둘, 시간표 하나, 주석으로 든
`[initial]` 전체. 이 파일은 지금의 솔버로는 돌지 않는다 (2.5절).

### 2.1 열린 경계와 흡수층

식은 `docs/spec/boundary.md`, 근거는 `docs/DESIGN.md` 4.11절이다. 면마다 속도와 압력 각각에 대해 값을
지정하거나(Dirichlet) 바깥 법선 방향의 구배를 지정한다(Neumann, 기본 0).

| `type` | 속도 | 압력 | 키 (없을 때의 값) |
| --- | --- | --- | --- |
| `wall` | 벽 속도 | | `velocity` ([0, 0, 0]. 면에 평행해야 한다) |
| `velocity_inlet` | 값 | 구배 | `velocity` (필수), `pressure_gradient` (0) |
| `pressure_outlet` | 구배 | 값 | `pressure` (0), `velocity_gradient` ([0, 0, 0]) |
| `outflow` (새 종류) | 구배 | 구배 | `pressure_gradient` (0), `velocity_gradient` ([0, 0, 0]) |
| `far_field` | 값 | 값 | `velocity` ([0, 0, 0]), `pressure` (0) |
| `symmetry`, `periodic` | | | 없음 |

- 단위: `velocity` m/s, `pressure` Pa(기준 상태에 대한 값), `pressure_gradient` Pa/m,
  `velocity_gradient` 1/s (성분마다 하나).
- 그 종류에 없는 키는 오류다. 예: `outflow`에 `pressure`, `wall`에 `layer`.
- **열린 면의 값은 관성계 값이다** (DESIGN 4.6). `[frame]`으로 영역이 움직이면 솔버가 좌표계 속도를 빼서
  쓴다. 그래서 자유류가 있는 외부 유동의 원거리 면은 `type = "far_field"` 한 줄이면 된다: 속도 0, 압력
  0이 방해받지 않은 공기이고, 물체가 보는 자유류다. 자유류를 면에도 적으면 두 번 세는 것이어서
  `Config::lints()`가 알려 준다 (오류는 아니다).
- **벽 속도는 영역에 대한 값이다.** 좌표계가 움직여도 `velocity = [0, 0, 0]`인 벽은 영역과 함께 간다.
- `far_field`의 `velocity`는 전에는 필수였고 이제 선택이다 (없으면 0). 값을 적은 옛 파일은 그대로다.
- 종류 이름 `velocity_inlet`, `pressure_outlet`은 바꾸지 않았다. 사양의 말로는 "속도 지정", "압력
  지정"이고 흐름은 어느 쪽으로도 지날 수 있지만, 옛 파일이 읽혀야 한다.

흡수층 `[boundary.<면>.layer]`. 열린 면 네 종류에만 둘 수 있다.

| 키 | 뜻 | 없을 때 |
| --- | --- | --- |
| `kind` | 방식. 지금은 `"sponge"` 하나다 (`spec/boundary.md` 8절) | 필수 |
| `thickness` | 두께(m). 면에서 안쪽으로 잰다 | 필수. 가장 긴 관심 파장의 2배를 권한다 |
| `attenuation` | 세기 = σ_max × 두께(셀 수). 격자와 무관하다 | 1.25 |
| `viscosity_thickness` | 점성을 올리는 구간의 두께(m). 면에서 잰다. `thickness`와 달라도 된다 | 점성을 올리지 않는다 |
| `viscosity_added` | 면에서 더하는 점성, 격자 단위(dx²/dt) | 위와 함께 주거나 함께 뺀다 |

- `kind`를 필수로 둔 것은 방식이 바뀔 예정이기 때문이다 (PML 검토 중). 파일이 어느 방식에 맞춘 값인지
  적혀 있어야, 방식이 늘었을 때 옛 파일의 뜻이 바뀌지 않는다. 다른 방식의 키는 그때 정한다.
- 층의 목표 상태는 그 면이 지정한 값이다. 면이 지정하지 않은 양(예: `outflow`의 속도와 압력)은
  방해받지 않은 상태(압력 0, 관성계에서 정지)를 쓴다. 목표를 외부 해로 주는 키는 없다 (6절).
- 검증: `thickness` > 0이고 그 축의 영역 폭 이하, `attenuation` > 0, 점성 키 둘은 함께.
  σ_max = `attenuation` × `dx0` / `thickness`가 1을 넘으면 오류다 (사양의 0 ≤ σ ≤ 1. 레벨 0이 셀이 가장
  커서 가장 크다). 층이 겹치는 곳에서는 σ가 더해지므로(사양 8절) 서로 다른 축의 층들, 그리고 한 축의
  두 층이 영역 폭보다 두꺼워 만나는 경우의 합도 1 이하여야 한다. `LayerConfig::sigma_max(dx)`가 값을 준다.
- 층의 키는 모두 고정 키다. 층 안의 σ는 격자를 만들 때 정해진다.

```text
`boundary.xmin.pressure`: unknown key (expected one of `pressure_gradient`, `velocity_gradient`, `layer`)
`boundary.xmin.layer`: unknown key (expected `velocity`)
`boundary.xmin.layer.kind`: unknown value `pml`, expected `sponge`
`boundary.xmin.layer.thickness`: the layer is too thin for its attenuation: the damping rate per step at the face, attenuation * domain.dx0 / thickness = 1.1161, must not exceed 1; make the layer at least 0.078125 m thick
`boundary.xmin.layer.thickness`: the layers of xmin, zmax overlap, and where they do their damping rates per step add up: 0.6250 + 0.6250 = 1.2500, which must not exceed 1; make the layers thicker or lower their attenuation
`boundary.xmin.layer.viscosity_thickness`: required together with viscosity_added: the thickness in m of the zone with raised viscosity
```

### 2.2 운동과 지령 값

근거는 `docs/DESIGN.md` 4.6절과 4.9절이다. 운동을 주는 대상은 셋이고 각각 섹션이 하나다.

**영역 전체의 좌표계 `[frame]`.**

| 키 | 뜻 | 없을 때 |
| --- | --- | --- |
| `free_stream` | 자유류 속도(m/s): 물체에서 먼 유체가 영역에 대해 움직이는 속도 | [0, 0, 0] |
| `axis` | 좌표계가 도는 고정 축의 방향 (길이는 상관없다) | 돌지 않는다 |
| `origin` | 그 축 위의 한 점(m) | [0, 0, 0] |
| `omega` | 각속도(rad/s). 축에 대해 오른손 방향 | 0 |

- "x 방향 자유류 30 m/s"는 `free_stream = [30.0, 0.0, 0.0]` 한 줄이다. 뜻: 영역(과 거기 고정된 물체)이
  정지한 유체 속을 −30 m/s로 움직인다. DESIGN의 좌표계 원점 속도 V로는 V = −`free_stream`이다
  (`FrameConfig::origin_velocity()`). 키를 V가 아니라 자유류로 둔 것은 설정을 쓰는 사람이 아는 양이
  자유류이고 부호를 틀릴 일이 없기 때문이다.
- 솔버는 경계 속도만 올리지 않고 모든 유체 셀에 균일한 체적력을 준다 (DESIGN 4.9). 설정에서는 이 키
  하나가 그 방식을 고른다. 면마다 유입 속도를 적는 방식은 덕트 같은 내부 유동에 쓴다.
- `omega`가 0이 아니거나 `frame.omega`에 시간표가 있으면 `axis`가 필수다. 축은 고정 키다 (DESIGN 4.6:
  회전축은 시간에 따라 바뀌지 않는다). 그래서 축 없이 시작한 실행에서 `frame.omega`를 켤 수는 없다.
- 각속도 벡터는 `FrameConfig::angular_velocity()`가 준다 (축을 정규화해 `omega`를 곱한 값).

**회전 영역 `[[rotating]]`.** 전과 같다. 격자가 함께 도는 영역이다.

**제자리에서 도는 벽 `[[rotating_wall]]`.** 형상과 격자는 그대로이고 벽의 표면 속도만
ω × (r − r0)이다. 바퀴, 축, 회전하는 뚜껑.

| 키 | 뜻 |
| --- | --- |
| `face` 또는 `geometry` | 어느 벽인가: `type = "wall"`인 영역 면의 이름(`"zmax"`), 또는 `[[geometry]]`의 이름. 둘 중 하나만 |
| `axis` | 회전축의 방향. 면이면 그 면의 법선이어야 한다 (벽은 자기 평면 안에서만 움직인다) |
| `origin` | 축 위의 한 점 r0(m) |
| `omega` | 각속도(rad/s) |

- 벽 하나에 항목 하나다. 면의 `velocity`(미끄러지는 벽)와 함께 쓰면 두 속도가 더해진다.
- 벽 표에 키를 더하지 않고 섹션을 따로 둔 까닭: `lbm-sim`과 `lbm-cli`가 `BoundaryCondition::Wall { velocity }`를
  필드를 모두 적어 받고 있어서 벽에 필드를 더하면 컴파일되지 않는다. 따로 둔 덕에 영역 면과 형상을
  같은 방식으로 가리킨다.

**지령 값과 시간표 `[[schedule]]`.** 지령 값은 솔버가 부드럽게 옮기는 양이다:

`frame.free_stream`, `frame.omega`, `rotating[i].omega`, `rotating_wall[i].omega`,
`boundary.<면>.velocity`, `.pressure`, `.pressure_gradient`, `.velocity_gradient`

(`lbm_io::config::COMMANDED_KEYS`. 모두 런타임 키다.) 시간표의 항목 하나가 전이 하나다.

| 키 | 뜻 | 없을 때 |
| --- | --- | --- |
| `key` | 지령 값의 키 경로. 이 설정에 있는 키여야 한다 | 필수 |
| `start` | 전이를 시작하는 시각(s, 모사 시간) | 필수 |
| `value` | 닿을 값. 키와 같은 단위, 같은 모양(수 하나 또는 셋) | 필수 |
| `duration` | 전이에 걸리는 시간(s). 0이면 바로 뛴다 | `startup.ramp_time` |

값이 시간에 따라 정해지는 규칙 (설계에 없어서 여기서 정했다):

1. 시각 0에 정지 상태(외부 해에서 시작하면 그 해의 조건)에서 **키 자체의 값**으로 가는 첫 전이가
   시작하고 `startup.ramp_time`이 걸린다. 시간표가 없으면 이것이 전부이고, 전과 같은 동작이다.
2. 시간표의 항목은 `start`에 그때의 값에서 `value`로 `duration` 동안 옮긴다. 곡선은 DESIGN 4.9의
   s(τ)다.
3. 전이가 끝나기 전에 다음 전이가 시작하면 그 순간의 값, 변화율, 가속도에서 이어 간다 (DESIGN 4.9의
   5차 다항식). 값도 변화율도 끊기지 않는다.
4. 실행 중에 값 키를 바꾸면(`lbmctl set`이나 파일 편집) 그 순간에 새 값으로 가는 전이가 시작하고
   `startup.ramp_time`이 걸린다. 아직 시작하지 않은 시간표 항목은 제 시각에 그대로 시작한다.
5. 시간표 자체는 고정 키다. 실행 중에 고치면 무시되었다고 로그에 나오고 다음 시작에 쓰인다. 이어하기가
   한 번에 돈 결과와 같으려면 전이의 계수가 체크포인트에 있어야 하는데(DESIGN 4.9), 시간표가 실행
   중에 바뀌면 그 대응이 깨진다.

검증: `key`가 지령 값이 아니면, 그 설정에 없는 키면(예: 벽에는 `pressure`가 없다), 값의 모양이 키와
다르면, 벽 속도의 법선 성분이 0이 아니면, `start`나 `duration`이 음수면, 같은 키에 같은 `start`가 둘이면
오류다. `run.max_time` 뒤에 시작하는 항목은 `lints()`가 알려 준다.

```text
`schedule[0].key`: `fluid.viscosity` is not a commanded quantity; a schedule can be given for frame.free_stream, frame.omega, rotating[].omega, rotating_wall[].omega, boundary.*.velocity, boundary.*.pressure, boundary.*.pressure_gradient, boundary.*.velocity_gradient
`schedule[0].key`: `boundary.zmax.pressure` does not exist in this configuration (boundary.zmax.type is "wall")
`schedule[0].value`: `boundary.zmax.velocity` takes three numbers, like the key itself (got one number)
`schedule[1].start`: `frame.omega` already has a schedule entry that starts at 1 s
`frame.axis`: required because the frame turns (frame.omega is not zero or has a schedule): the direction of the rotation axis
`rotating_wall[0].face`: boundary.zmax is `symmetry`, not a wall
`rotating_wall[0].geometry`: there is no [[geometry]] named `weel`; the geometries are `wheel`, `shaft`
```

솔버가 읽는 방법: `config.schedule_of(key)`가 그 키의 항목을 시작 시각 순으로, `config.transition_time(entry)`가
전이 시간(기본값 적용)을, `config.commanded_value(key)`가 키 자체의 값을 `ScheduleValue`(수 하나 또는
셋)로 준다.

### 2.3 외부 해에서 시작하기 `[initial]`

근거는 `docs/DESIGN.md` 4.10절, 구현은 `crates/lbm-init`이다. 섹션이 없으면 전처럼 정지 상태에서
시작한다. 온전한 체크포인트가 있고 `run.restart`가 허락하면 체크포인트에서 이어 가고 이 섹션은 쓰이지
않는다. 키는 모두 고정 키다.

| 키 | 뜻 | 없을 때 |
| --- | --- | --- |
| `file` | `.vtu`, `.vtk`, 또는 머리 줄이 있는 표(`.csv`, `.txt`, `.dat`). 설정 파일 기준 상대 경로 | 필수 |
| `data` | VTK 파일에서 읽을 자료: `"cell"`, `"point"`, `"auto"`(속도가 있는 쪽) | `"auto"` |
| `equilibrium_only` | `true`면 응력 없이 평형 분포만 넣는다 (비교용) | `false` |
| `scale`, `rotate`, `translate` | 원본 좌표를 이 계산의 좌표로 놓는 변환. `[[geometry]]`와 같은 키, 같은 순서: 배율, x·y·z 축 순서의 회전(도), 이동(m) | 1, [0, 0, 0], [0, 0, 0] |
| `columns.velocity` | 3성분 열 하나의 이름, 또는 스칼라 열 이름 셋 | `"velocity"` |
| `columns.pressure` | 압력 열 | `"pressure"` |
| `columns.density` | 밀도 열. 주면 압력 대신 쓴다 | 없음 |
| `columns.temperature`, `columns.eddy_viscosity` | 온도, 난류 점성 열 | 없음 |
| `columns.mask`, `columns.mask_value` | 이 열의 값이 `mask_value`인 점만 쓴다 | 없음, 0 |
| `columns.coordinates` | 표의 좌표 열 이름 셋. 둘이면 평면 표(z = 0) | `["x", "y", "z"]` |
| `source.length_unit`, `.velocity_unit`, `.pressure_unit` | 원본 값 1이 몇 m, m/s, Pa인가 | 1, 1, 1 |
| `source.velocity` | 원본의 기준 속도(m/s). 속도를 `reference.velocity` / 이 값으로 환산한다 | `reference.velocity` |
| `source.pressure` | 원본의 기준 압력 (원본의 단위) | 0 |
| `source.density` | 원본의 기준 밀도 | `fluid.density` |
| `frame.free_stream`, `.axis`, `.origin`, `.omega` | 원본이 이 계산과 다른 좌표계의 해일 때. `[frame]`과 같은 키, 같은 뜻 | 같은 좌표계 |
| `interpolation.neighbors` | 셀 중심 하나의 맞춤에 쓰는 원본 점의 수 | 32 |
| `interpolation.average_min_points` | 셀 안에 원본 점이 이만큼 있으면 평균한다 | 8 |
| `interpolation.cover_factor` | 가장 가까운 점이 국소 점 간격의 이 배수보다 멀면 덮이지 않은 셀 | 2.0 |
| `interpolation.cover_distance` | 위의 판정을 거리(m)로. 주면 `cover_factor` 대신 쓴다 | 없음 |
| `interpolation.blend_width` | 덮이지 않은 곳을 기준 상태와 섞는 폭(m) | 섞지 않는다 |

- 기본 열 이름은 이 솔버의 체적 파일의 이름이다. 솔버가 쓴 `.vtu`에서 시작할 때는 `file` 한 줄이면 된다.
  그 파일은 `float64`로 쓰였거나 `pressure` 필드가 있어야 한다 (2.4절).
- `docs/reports/init.md` 6절의 제안과 다르게 한 곳:
  - 변환 키를 `[initial.transform]`이 아니라 `[initial]` 바로 아래에 두었다. `[[geometry]]`에서도 `file`
    옆에 `scale`, `rotate`, `translate`가 온다. 회전 행렬은 같은 함수가 만든다 (`InitialConfig::rotation()`).
  - 표의 좌표 열은 `x`, `y`, `z` 세 키와 빈 문자열 대신 `coordinates` 목록 하나다. `velocity`와 같은
    모양이고, 평면 표는 이름 둘이다.
  - `[initial.frame]`은 `velocity`, 각속도 벡터 대신 `[frame]`의 네 키를 쓴다. 원본이 실험실 좌표계(유체
    정지)의 해이면 `[frame]`을 그대로 옮겨 적는다. 이 계산과 같은 좌표계의 해(자유류가 해 안에 있는
    보통의 FVM 결과)이면 섹션을 적지 않는다. `lbm-init`의 `Conditions.frame_velocity`에는
    `initial.frame.origin_velocity()`를, `frame_omega`에는 `angular_velocity()`를 넣으면 된다.
  - `[initial.settle]`은 넣지 않았다. 그 기능이 정해지지 않았다. 적으면 모르는 키 오류다.
- 파일이 있는지, 열이 실제로 있는지는 검증하지 않는다. 읽을 때 `lbm-init`이 알려 준다. 검증하는 것은
  확장자, 열 이름의 개수(속도 1 또는 3, 좌표 2 또는 3), 빈 이름, 양수여야 하는 값이다.
- 절대 경로는 `InitialConfig::resolved_file(설정 파일의 디렉터리)`가 준다.

```text
`initial.file`: must be a .vtu or .vtk file or a table (.csv, .txt, .dat) (got `solution.h5`)
`initial.columns.velocity`: must be the name of one three-component column or three names of scalar columns (got ["u", "v"])
`initial.settle`: unknown key (expected one of `file`, `data`, `equilibrium_only`, `scale`, `rotate`, `translate`, `columns`, `source`, `frame`, `interpolation`)
```

### 2.4 정상 상태에서 멈추기, 체적 파일의 정밀도

`run.steady_tolerance` (선택, 런타임 키). 유체 셀의 속도가 대류 시간(`reference.length` /
`reference.velocity`) 하나 동안 바뀐 양의 최댓값을 `reference.velocity`로 나눈 것이 이 값 아래로
유지되면, 체크포인트를 쓰고 멈춘다. `lbm-sim`의 `SteadyCriterion::tolerance`와 같은 양이다
(`docs/reports/cavity.md`). 키가 없으면 정상 판정을 하지 않는다. 0 이하와 유한하지 않은 값은 오류다.
실행 중에 `set`으로 주거나 바꾸고 `unset`으로 지울 수 있다. 몇 번 연속으로 아래여야 하는지는 솔버가
정한다. 그 키는 만들지 않았다.

`output.vtk.precision` (런타임 키): `"float32"`(기본) 또는 `"float64"`. 체적 파일의 실수 배열을 쓰는
정밀도다. `VtkConfig::array(name, view)`가 이 값에 맞는 `CellArray`를 만든다. `u8`, `i32` 배열은 그대로다.

- 다른 실행의 시작점(`[initial]`)이 될 파일은 `float64`로 쓰거나 필드에 `pressure`를 넣는다. `density`는
  기준 밀도 근처의 값이어서 Float32로 쓰면 작은 편차가 깎인다. `docs/reports/init.md`가 잰 밀도 편차의
  오차는 `density`에서 5.0e-8, `pressure`에서 3.8e-11이다. 이 크레이트의 시험에서 같은 변환을 값만으로
  해 보면 4.9e-8과 1.9e-13이 나온다 (편차 5e-6 이하, 기준 밀도 1.2).
- `pressure` 필드는 전부터 있다 (`fields`에 `"pressure"`). 새로 더한 것은 정밀도 키다. 기본 필드 목록
  (`density`, `velocity`)은 바꾸지 않았다.
- 파일 크기는 실수 배열에 대해 두 배가 된다.

### 2.5 솔버가 오늘 지키는 키

2026-12-06 오후의 `crates/lbm-sim`, `crates/lbm-cli`를 기준으로 적었다 (통합 작업 보고와 시험 59개로
확인). 이 크레이트는 아래의 어느 것도 솔버에 요구하지 않는다.

| 키 | 오늘의 솔버 |
| --- | --- |
| `boundary.<면>.type = "wall"`, `"periodic"`, 벽의 `velocity` | 지킨다 |
| `startup.ramp_time` | 지킨다. 벽과 좌표계는 스텝 가운데 값 (U(t_n) + U(t_{n+1}))/2를 쓰고, 실행 중 새 지령은 현재의 값, 속도, 가속도에서 이어지는 5차 곡선으로 간다 (DESIGN 4.9) |
| 그 밖의 면 종류: `velocity_inlet`, `pressure_outlet`, `outflow`, `far_field`, `symmetry` | 시작할 때 거절한다 (`boundary.<면>.type = "…" (walls and periodic faces only)`). 구배와 `layer`도 이 면들에만 있으므로 함께 막힌다 |
| `[[geometry]]`, `[[rotating]]`, 세분화(`amr.max_level` > 0) | 시작할 때 거절한다 |
| `[frame]`, `[[rotating_wall]]`, `[[schedule]]`, `[initial]` | 시작할 때 이유를 적어 거절한다 |
| `run.steady_tolerance` | 지킨다 (실행 중 변경 가능). 연속 2표본에서 대류 시간당 속도 변화가 허용치보다 작으면 체크포인트를 쓰고 끝난다. `lbm run --steady`가 우선한다 |
| `output.vtk.precision` | 지킨다 (`config.output.vtk.array`로 배열을 만든다) |
| `[devices.balance]`의 `enabled`, `window`, `tolerance`, `max_patches` | 지킨다 (실행 중 변경 가능). `gpu_memory_gb`는 읽기만 하고 적용하지 않는다 (메모리 중재, DESIGN 7.4는 아직 없음) |
| `devices.cpu_threads = 0` | CPU+GPU 실행에서는 논리 코어의 3/4(48)를 쓴다 (64스레드가 48보다 느렸다). `cases/cavity3d.toml`의 주석 "0 = every logical core"와 다르다 |
| 체크포인트의 쓰기 순서 보관 (1.6절) | 지킨다. 시작 스텝보다 뒤의 체크포인트는 `checkpoints/replaced/`로 치워 둔다 |

## 3. 파일 형식

### 3.1 체적 파일 `.vtu`

- VTK XML UnstructuredGrid, `version="1.0"`, `byte_order="LittleEndian"`, `header_type="UInt64"`.
- 배열은 모두 `<AppendedData encoding="raw">` 블록에 있고, XML 머리말의 `offset`이 블록 안의
  위치를 가리킨다.
- 압축하지 않으면 배열마다 [바이트 수 u64][데이터]다. 압축하면 `compressor="vtkZLibDataCompressor"`이고
  배열마다 [블록 수][블록 크기][마지막 블록의 크기][블록별 압축 크기…][zlib 블록…]이다.
  블록은 1 MiB, 기본 압축 수준은 1이다.
- 셀은 `VTK_VOXEL`(11)이다. patch 하나가 점 125개를 가진다. 점 좌표는 Float32이고, 셀이 좌표에
  비해 너무 작아 단정밀도로 꼭짓점을 구분하기 어려우면 Float64로 쓴다.
- 셀 배열은 Float32, Float64, UInt8, Int32의 스칼라 또는 3성분 벡터다. fp64 버퍼를 Float32로
  쓰게 할 수 있다 (파일 크기 절반). 설정의 `output.vtk.precision`을 따르려면 배열을
  `config.output.vtk.array(name, view)`로 만든다 (2.4절).
- 모사 시각과 스텝 수가 FieldData의 `TimeValue`, `Step`에 들어간다.
- 배열을 블록 단위로 만들면서 바로 쓴다. 작업 메모리는 셀 수와 관계없이 블록 두세 개(수 MiB)에
  patch당 8바이트다.
- 임시 이름으로 쓴 뒤 이름을 바꾼다.

### 3.2 벽 표면 파일 `.vtp`

- VTK XML PolyData. 인코딩은 `.vtu`와 같다: appended raw, 선택적 zlib 블록, `TimeValue`와 `Step`.
  표면은 삼각형 목록이므로 삼각형을 `.vtu`에 넣지 않고 표면 전용 형식인 PolyData로 썼다.
- 입력은 삼각형마다 꼭짓점 3개(공유 없음)와 삼각형이 속한 벽 요소의 번호 `element_of`다.
  `Polys`의 `connectivity`는 0, 1, 2, …이고 `offsets`는 3, 6, 9, …이다.
- 배열은 삼각형별 또는 요소별로 넘긴다. 요소별 배열은 쓰는 동안 `element_of`를 따라 삼각형별로
  펼쳐지므로 호출하는 쪽이 펼친 사본을 만들 필요가 없다. 파일에서는 모두 삼각형별 Cell Data다.
- 스칼라와 3성분 벡터, Float32·Float64·UInt8·Int32. fp64를 Float32로 쓰는 선택과 `값 × 배율 + 이동`
  변환(격자 단위에서 SI로)이 있다.
- `element` 배열(UInt32)을 선택으로 넣는다.
- 점 좌표는 Float32이고, 삼각형의 변이 좌표에 비해 너무 짧으면 Float64로 쓴다. `.vtu`와 같은
  규칙이다.
- 꼭짓점이 유한한 수가 아니거나, 배열 길이가 삼각형 수나 요소 수와 맞지 않거나, `element_of`가
  요소 수를 넘으면 쓰지 않고 오류를 낸다. 삼각형이 없는 벽은 빈 파일(유효한 PolyData)이 된다.
- 시계열은 `.vtu`와 같은 `.pvd` 형식의 별도 파일(`<case>_wall.pvd`)이다.

체적 파일과의 관계에 대한 두 가지 사실:

1. **체적 `.vtu`가 고체 셀을 숨기는가.** writer는 넘겨받은 셀 마스크에 따라 셀을 뺀다.
   `output.vtk.solid_cells`(기본 `false`)에서 마스크를 만드는 `VtkConfig::mask(flags)`가 있다.
   기본값이면 플래그 0(유체)인 셀만 남고, `true`면 비활성 셀(255)만 빠진다. 솔버가 이 마스크를
   넘겨야 적용된다. writer가 스스로 플래그를 읽지는 않는다.
2. **cut cell의 유체 부피 비를 셀 배열로 쓸 수 있는가.** 지금의 `CellArray`로 된다:
   `CellArray::new("fluid_fraction", FieldView::scalar(&fraction))`, 여기서 `fraction[p·64 + c]`는
   f32나 f64 버퍼다. 설정의 필드 이름 `fluid_fraction`을 추가했다. 값은 `lbm-geom`이 계산한 것을
   솔버가 patch 순서의 버퍼로 넘겨야 한다. 그 버퍼를 만드는 코드는 이 작업에 없다.

### 3.3 시계열 `.pvd`

VTK Collection 파일이다. 스텝을 더할 때마다 목록 전체를 임시 이름으로 쓰고 이름을 바꾸므로
ParaView는 언제 열어도 온전한 파일을 본다. 체크포인트에서 이어 갈 때는 그 시각보다 뒤의 항목을
지운 다음 이어 쓴다.

### 3.4 PNG

8비트 RGB다. 픽셀 중심의 좌표가 속한 셀의 값을 그대로 칠한다 (보간 없음). 여러 레벨이 겹친 곳은
가려지지 않은 patch의 값이 나온다. 글자는 내장 5×7 비트맵 글꼴이다. patch 외곽선은 바탕색에
40% 섞어 그리며, 어두운 바탕에는 흰색, 밝은 바탕에는 검은색을 쓴다. 임시 이름으로 쓴 뒤 이름을
바꾼다.

### 3.5 체크포인트 컨테이너

```text
위치   크기  내용
   0     8  "LBMCHKPT"
   8     4  형식 버전 (u32, 현재 1)
  12     4  머리말 영역의 크기 (u32)
  16     8  JSON 머리말의 길이 (u64). 파일이 완성되기 전에는 0
  24     4  JSON 머리말의 CRC-32 (u32)
  28     4  예약, 0
  32     8  파일 전체의 길이 (u64)
  40   cap  JSON 머리말, 공백으로 채움
 ...        섹션. 각 섹션은 4096바이트의 배수에서 시작한다
```

- 정수는 모두 little endian이다.
- JSON 머리말에는 스텝, 시각(읽기 쉬운 값과 비트 그대로의 값), 순서 번호 `sequence`, 자유 형식의
  메타데이터, 그리고 섹션마다 이름, 원소 형식(`u8`, `i32`, `u32`, `i64`, `u64`, `f32`, `f64`, `utf8`),
  원소 수, 위치, 바이트 수, CRC-32(zlib과 같은 IEEE 다항식)가 있다.
- `sequence`는 그 디렉터리에서 몇 번째로 쓴 체크포인트인지다 (1부터). `CheckpointStore::begin`이
  디렉터리에 있는 온전한 파일의 가장 큰 번호와 `latest.json`의 번호 가운데 큰 것에 1을 더해 매긴다.
  "가장 새것"과 보관(`checkpoint.keep`)은 이 번호를 따른다 (1.6절). 스토어를 거치지 않고
  `CheckpointWriter::create`로 쓴 파일과 이 필드가 없는 옛 파일은 0이다. 형식 버전은 1 그대로다: 필드가
  하나 늘었을 뿐이고, 옛 판독 코드는 모르는 필드를 지나치며, 새 코드는 없는 필드를 0으로 읽는다.
  `latest.json`에도 같은 번호가 들어간다. `CheckpointReader::sequence()`가 값을 준다.
- 섹션 데이터는 8 MiB씩 지나간다. 쓸 때도 읽을 때도 버퍼의 두 번째 사본을 만들지 않는다. 수십
  GB의 분포 버퍼를 솔버 버퍼에서 바로 쓰고 솔버 버퍼로 바로 읽는다.
- 열 때 magic, 버전, 머리말 CRC, 파일 길이를 확인한다. 섹션의 CRC는 그 섹션을 읽을 때 확인한다.
  확인에 실패하면 어느 섹션인지와 함께 오류가 나온다.
- 압축하지 않는다.
- 섹션에 무엇을 넣을지는 솔버가 정한다. 이 크레이트는 컨테이너만 제공한다.

### 3.6 제어 프로토콜

127.0.0.1의 TCP다. 요청과 응답은 한 줄에 JSON 객체 하나다.

```text
요청   {"id": 7, "cmd": "set", "key": "collision.sigma", "value": 0.95}
성공   {"id": 7, "ok": true, "result": {"key": "collision.sigma", "value": 0.95, "step": 1200, "applied": [{"key": "collision.sigma", "old": 0.98, "new": 0.95}]}}
실패   {"id": 7, "ok": false, "error": {"code": "invalid_value", "message": "`collision.sigma`: must be between 0 and 1 (got 7)"}}
```

- `id`는 어떤 JSON 값이든 되고 응답에 그대로 돌아온다. 없으면 `null`이다.
- 명령: `status`, `get`(`key` 선택), `set`(`key`, `value`. `null`이면 선택 키를 지운다), `keys`,
  `pause`, `resume`, `stop`, `checkpoint`, `slice`(`name`, `plane`, `position`, `field`, `range`,
  `colormap`, `outlines`, `wireframe`, `grid`, `pixel_size`, `scale`, `max_side`, `window`. 모두 선택), `list`.
- 큐에 들어가는 명령(`set`, `pause`, `resume`, `stop`, `checkpoint`, `slice`)의 응답은 늦게, 보낸
  순서와 다르게 올 수 있다. `id`로 구분한다.
- 클라이언트 여러 개가 동시에 붙을 수 있다 (최대 16개). 각자 자기 요청의 응답만 받는다.
- 잘못된 입력에는 오류 응답이 가고 연결은 유지된다. 한 줄은 64 KiB까지다.
- 오류 코드: `bad_json`, `bad_request`, `unknown_command`, `bad_argument`, `too_long`,
  `too_many_connections`, `busy`(대기 중인 명령이 256개를 넘음), `unknown_key`, `bad_key`,
  `bad_value`, `not_runtime`, `invalid_value`, `failed`, `checkpoint_failed`, `no_checkpoint`,
  `stopping`, `dropped`.
- `stop`의 결과에는 중지 사유와 마지막 체크포인트의 경로, 스텝, 시각, 크기가 있다.
- 설정한 포트가 쓰이고 있으면 빈 포트를 골라 쓰고 로그에 알린다. 실제 포트는 `control.json`에 있다.

## 4. 솔버가 호출하는 방법

```rust
let mut control = RunControl::start(config_path, ControlOptions::default())?;
loop {
    for action in control.poll(&progress) {          // 성긴 스텝마다 한 번, 스텝 경계에서
        match action {
            Action::ConfigChanged { .. } => { /* control.config()를 다시 읽는다 */ }
            Action::Checkpoint(request) => control.complete_checkpoint(request, write_checkpoint()),
            Action::Slice(request) => control.complete_slice(request, draw(&request)),
            other => log(other.to_string()),
        }
    }
    if control.should_stop().is_some() { break; }
    if control.is_paused() { control.idle(Duration::from_millis(100)); continue; }
    step();
}
let finished: Finalised = control.finalise(&progress, |_reason| write_checkpoint())?;
```

중지 계약: 실행을 끝내는 길은 `RunControl::finalise` 하나다. `finalise`는 넘겨받은 체크포인트
작성 함수를 부르고, 쓰인 파일을 열어 머리말과 파일 길이가 맞는지, 지금 스텝의 파일인지 확인한
다음에만 `Finalised`를 돌려준다. 섹션 데이터를 다시 읽어 CRC를 대조하지는 않는다. 수십 GB를 한
번 더 읽게 되기 때문이다. `Finalised`는 다른 방법으로는 만들 수 없다. 솔버의 실행 함수가
`Finalised`를 반환하게 하면 체크포인트 없이 끝나는 경로는 컴파일되지 않는다. 작성 함수가
실패하거나, 파일이 잘렸거나, 다른 스텝의 파일이면 `finalise`는 오류를 돌려주고 `stop`을 기다리던
클라이언트도 그 오류를 받는다.

`poll`은 기다리지 않는다. 하는 일은 순서대로 인터럽트 플래그 확인, 조회 스레드가 내놓은 설정 파일의
세대 번호 확인(바뀌었을 때만 감시기를 부른다), 대기 중인 명령 처리(한 번에 64개까지), `STOP` 표시와
한도 확인, 상태 게시다.

파일 조회는 계산 스레드 밖에 있다.

- 파일 조회 스레드(`lbm-ctl/src/probe.rs`)가 `ControlOptions::file_check_interval`(기본 20 ms)마다
  설정 파일의 수정 시각과 크기, `STOP` 파일의 존재를 조회한다. 설정 파일의 시각이나 크기가 앞의
  조회와 다르면 세대 번호(원자 변수)를 하나 올리고, `STOP` 파일의 존재는 원자 변수에 그대로 적는다.
- `poll`은 두 원자 변수를 읽는다. 세대 번호가 지난번과 같고 `STOP` 표시가 없으면 파일에 대해
  아무 시스템 호출도 하지 않는다. 시험에서 `poll` 20만 번 동안 감시기의 메타데이터 조회는 0번이었다.
- 세대 번호가 바뀌면 `poll`이 감시기(`ConfigWatcher::poll`)를 부른다. 감시기는 전과 같은 길을 간다:
  저장 뒤 0.2초를 기다리고, 읽고, 체크섬이 다르면 해석하고 검증한다. 0.2초를 기다리는 동안에는
  감시기가 알려 준 시각(`ConfigWatcher::retry_at`)에 한 번 다시 부를 뿐이고 스텝마다 부르지 않는다.
  편집 한 번에 계산 스레드가 감시기를 부르는 횟수는 두 번이고 (시험: 편집 6번에 13번), 메타데이터
  조회로는 세 번이다.
- 체크섬은 내용의 길이와 CRC-32다 (`crc32fast`, 체크포인트가 쓰는 것과 같은 크레이트). 마지막으로
  살펴본 판과 같으면 해석도 동작(`Action`)도 없다. 거절된 판도 살펴본 판이어서, 틀린 파일을 그대로
  다시 저장해도 같은 오류가 다시 보고되지 않는다.
- 수정 시각과 크기가 그대로인 편집 (2026-12-11). 수정 시각은 파일 시스템 시계의 눈금으로 찍힌다
  (NTFS 100 ns, Linux의 ext4 등은 1 ~ 10 ms, FAT은 2초). 어떤 판을 읽은 직후 같은 눈금 안에 같은
  길이로 다시 저장하면 시각과 크기가 그대로여서, 조회 스레드도 감시기도 바뀐 줄 모른다. Linux에서
  `tests/watcher.rs`의 시험 하나가 이 때문에 늘 실패했다 (ext4, 1 ms 눈금: 지우고 같은 길이로 다시 쓴
  200번 가운데 182번이 같은 시각). 두 가지로 막는다.
  - 다시 읽기: 읽을 때 수정 시각이 `ControlOptions::stamp_resolution`(기본 2초, 가장 성긴 FAT의
    눈금)보다 젊었던 판은, 수정 시각이 그만큼 지났을 때 한 번 더 읽어 체크섬을 비교한다. 그 시각은
    `retry_at`으로 알리므로 조회 스레드를 쓸 때도 그때 한 번만 감시기가 불린다. 그 뒤에는 같은 시각이
    찍히는 저장이 있을 수 없으므로 그 판은 더 읽지 않는다. 내용이 같으면 해석도 동작도 없고, "고치지
    않고 저장한 횟수"에도 넣지 않는다 (`ConfigWatcher::confirmations`가 센다). 0.2초를 기다렸다 읽은
    편집은 2초보다 젊으므로, 편집 한 번에 읽기가 한 번 는다.
  - 없어졌던 파일: 파일이 없는 것을 한 번이라도 보면, 다시 생겼을 때 시각과 크기에 상관없이 읽는다
    (전에는 없어진 것을 보고한 뒤에만 그랬다).
  - 시험: 수정 시각과 크기를 그대로 둔 편집이 조회 스레드가 있든 없든 다시 읽는 시각에 적용된다
    (눈금 500 ms로 두고 쓴 뒤 498 ms). 두 장치를 하나씩 빼면 각각 시험이 실패한다.

할 일이 없는 `poll` 한 번의 시간:

| 방식 | 시간 |
| --- | --- |
| 조회 스레드 없이 계산 스레드가 직접 조회 (바꾸기 전의 방식, `file_check_interval = 0`) | 263 µs |
| 조회 스레드 사용 (기본) | 2.1 µs |
| 조회 스레드 사용, 제어 서버 없음 (`control.tcp = false`) | 0.08 µs |

조회 스레드를 쓸 때 남는 2.1 µs는 제어 서버에 상태를 게시하는 시간이고 파일과는 관계가 없다.

`ControlOptions::file_check_interval`의 뜻:

- 0보다 크면 조회 스레드의 조회 간격이다. 기본값은 20 ms다.
- 0이면 조회 스레드를 만들지 않고 `poll`이 매번 직접 조회한다. 스텝마다 메타데이터 조회 두 번이
  든다. 스레드를 두고 싶지 않을 때 쓰는 방식이다.
- 조회 스레드를 넣을 때는 새 필드를 더하지 않았다. 12-11에 `stamp_resolution`을 더하면서,
  `ControlOptions`의 필드를 전부 적어 만들던 `lbm-sim` 시험 코드(`tests/common/mod.rs`)는 나머지를
  기본값에서 받게 고쳤다.

조회 스레드의 수명과 비용:

- `finalise`가 끝나거나 `RunControl`이 버려질 때(오류로 돌아가거나 패닉으로 풀릴 때 포함) 끝난다.
  두 경우 모두 스레드가 끝난 것을 확인한 뒤 돌아온다. 기다리는 시간은 10 ms 안팎이다 (측정:
  8.7~10.2 ms). 조회 간격이 길어도 늘지 않는다 (한 시간 간격으로 재운 스레드가 0.11 ms 만에 끝났다).
- 스레드는 프로세스 종료를 막지 않는다. `main`이 끝나면 프로세스가 끝난다.
- 스레드를 만들지 못하면 실행은 계속되고, `poll`이 직접 조회하는 방식으로 바뀌며, 로그에 알린다.
- 비용: 초당 48번 조회, 한 번에 363 µs, 초당 17.6 ms다 (코어 하나의 1.8%).
  운영체제가 이 스레드에 매긴 프로세서 시간은 초당 26 ms였다.
- `RunControl::file_probe()`가 조회 횟수, 조회에 쓴 시간, 스레드가 살아 있는지를 알려 준다.

주기 출력은 솔버가 판단한다. `poll`은 주기에 따른 동작을 만들어 내지 않는다. 솔버는 스텝마다
`due(step, config.output.vtk.interval)`처럼 물어서 체적 파일, 표면 파일, 단면, 체크포인트를 쓴다.
설정은 `control.config()`에서 스텝마다 다시 읽으므로 실행 중에 바뀐 주기가 바로 쓰인다. 주기
체크포인트를 쓴 뒤에는 `control.checkpoint_written(&info)`를 불러 `status`에 나오게 한다.

체적 파일을 쓸 때 솔버는 셀 마스크 `config.output.vtk.mask(flags)`와 더 조밀한 patch에 덮인 patch의
표시(`PatchSet::with_hidden`)를 넘긴다. 넘기지 않으면 모든 셀이 쓰인다. 배열은
`config.output.vtk.array(name, view)`로 만들어야 `output.vtk.precision`이 적용된다. 지금의 `lbm-sim`은
`CellArray::new(..).as_f32()`를 직접 불러서 이 키가 듣지 않는다 (`lbm-sim/src/output.rs`).

12-06에 더한 키를 솔버가 읽는 곳:

| 키 | 읽는 방법 |
| --- | --- |
| 면의 종류, 값, 구배, 층 | `config.face(face)`를 `BoundaryCondition`의 일곱 종류로 받는다. `bc.is_open()`, `bc.layer()`, `layer.sigma_max(dx)` |
| 좌표계 | `config.frame.origin_velocity()`(V = −자유류), `angular_velocity()`, `origin`, `is_at_rest()` |
| 도는 벽 | `config.rotating_wall`의 `face` 또는 `geometry`, `axis`, `origin`, `omega` |
| 시간표 | `config.schedule_of(key)`, `config.transition_time(entry)`, `config.commanded_value(key)`, `COMMANDED_KEYS`, `is_commanded_key(key)` |
| 외부 해 | `config.initial`: `resolved_file(dir)`, `is_table()`, `rotation()`, `columns`, `source`, `frame`, `interpolation`. `lbm-init`의 `Conditions`, `FieldMap`, `CsvOptions`, `InterpOptions`로 옮기는 일은 솔버 쪽에 있다 (`lbm-io`는 `lbm-init`에 의존하지 않는다) |
| 정상 판정 | `control.config().run.steady_tolerance`. 스텝 경계에서 다시 읽으면 실행 중의 `set`, `unset`이 듣는다. 정상이면 지금처럼 `control.request_stop(..)` |
| 출력 정밀도 | `config.output.vtk.array(name, view)` |

체크포인트 보관이 쓰기 순서를 따르게 되었으므로 `lbm-sim`의 우회 코드는 지워도 된다:
`lbm-sim/src/run.rs`의 `REPLACED_DIR`, `set_aside_later_checkpoints`, 그 호출과 "was moved to" 로그,
그리고 `lbm-sim/tests/run_loop.rs`의 `a_new_start_sets_the_checkpoints_of_an_earlier_run_aside`가
`replaced/`를 기대하는 부분. 지우지 않아도 틀리지는 않는다 (옮겨진 파일은 스토어가 보지 않는다).
지우면 달라지는 것이 하나 있다: 처음부터 다시 시작한 실행이 **첫 체크포인트를 쓰기 전에** 죽으면,
앞선 실행의 파일이 디렉터리에 그대로 있으므로 다음 `run.restart = "auto"` 시작은 앞선 실행의 가장 새
체크포인트에서 이어 간다. 우회 코드가 있으면 그 파일들이 치워져 있어서 처음부터 시작한다. 스토어는
파일을 쓴 순서만 알고 어느 실행이 썼는지는 모른다.

출력 쪽 호출은 `lbm-ctl/examples/fake_sim.rs`에 전부 한 번씩 나온다: `write_vtu`, `write_vtp`,
`PvdIndex`, `render_slice`, `CheckpointStore`, `OutputLayout`.

## 5. 검증 결과

`cargo test -p lbm-io -p lbm-ctl --release`: `lbm-io` 106개, `lbm-ctl` 49개와 문서 테스트 1개가 모두
통과한다. 기본(병렬) 실행과 단일 스레드 실행에서 결과가 같다.

| 항목 | 방법 | 결과 |
| --- | --- | --- |
| 설정 | 예제 두 개 읽기와 다시 쓰기, 기본값, 잘못된 키의 메시지, 런타임 diff, 표면 출력 키, `startup.ramp_time`(기본값, 0, 음수·NaN·무한대 거절, 실행 중 변경) | 16개 통과 |
| 설정, 12-06의 키 | 옛 파일이 그대로 읽히고 새 키가 기본값인 것. 열린 면 네 종류와 구배, 흡수층(거절되는 입력 20가지: 종류에 없는 키, 빠진 키, 모르는 방식, 두께와 세기, 겹치는 층의 합, 점성 키 한쪽만, 줄 번호). 층을 고친 편집이 그 면의 값 변경을 막지 않는 것. `[frame]`(자유류 한 줄, 두 번 적었을 때의 알림, 축 없는 회전 거절, 실행 중 변경). `[[rotating_wall]]`(거절 9가지). `[[schedule]]`(순서, 기본 전이 시간, 거절 13가지, 고정 키, 지령 값 8종이 모두 런타임 키). `[initial]`(`file`만 준 경우의 기본값, 키 29개 가운데 28개를 쓴 예와 그 키가 모두 고정 키인 것, 거절 14가지, `[[geometry]]`와 같은 변환 행렬). `run.steady_tolerance`와 `output.vtk.precision`(설정과 해제, 거절, 파일에 쓰인 배열 형식) | 8개 통과 |
| `.vtu` | 쓰고, 표준 라이브러리만 쓰는 Python 판독기(`tests/check_vtu.py`)로 다시 읽어 머리말, 위치, 블록 머리말, 압축 해제 크기, 모든 배열의 모든 비트, voxel 기하를 비교. 비압축, zlib, Int64 색인, Float64 점 | 7개 통과 |
| `.vtp` | 같은 판독기의 `vtp` 방식. 삼각형 79개에 배열 8종(요소별·삼각형별, 스칼라·벡터, f32·f64·u8·i32, 배율, NaN 비트 보존), 비압축, 64바이트 블록 zlib, 기본 설정, Int64·Float64. 빈 표면. 오류 입력 15가지 | 10개 통과 |
| 판독기 자체 | 온전한 파일의 비트 하나를 뒤집거나, 파일을 자르거나, 기대값을 바꾼 6가지 | 6가지 모두 거절 |
| PNG | 복호화해 픽셀 단위로 비교: 셀 값과 색, 가려진 셀, 외곽선, 색 막대, 글자 | 8개 통과 |
| 체크포인트 | 쓰고 읽기, 독립 판독기(`tests/check_chk.py`), 섹션 CRC 손상 검출, 쓰는 도중 죽은 경우, 회전 | 7개 통과 |
| 체크포인트의 쓰기 순서 | 앞선 실행이 스텝 500~2000을 쓴 디렉터리(`keep = 2`라 1500, 2000이 남음)에서 다시 시작해 스텝 100을 쓰면: `keep = 1`에서 100만 남고, `keep = 2`에서 {2000, 100}이 남으며 가장 새것은 100. 이어서 200을 쓰면 {100, 200}. 순서 번호는 앞선 실행의 4에 이어 5, 6. 같은 스텝을 다시 쓰면 옛 파일을 대신하고 가장 새것이 됨. 번호 없는 파일은 가장 오래된 것, 깨진 파일은 세지도 지우지도 않음. 번호 없는 머리말과 `latest.json` 읽기. 정렬을 스텝 순으로 되돌리면 새 시험 3개가 실패하는 것을 확인함 (고치기 전의 동작: `keep = 1`에서 스텝 100을 쓴 직후 남은 파일이 2000뿐) | 3개와 단위 시험 1개 통과 |
| 설정 감시 | 변하지 않는 파일 1000번 조회에 읽기 0번. 문법 오류, 검증 실패, 모르는 키, 빈 파일, 텍스트가 아닌 파일, 사라진 파일에서 옛 설정 유지와 보고 한 번. 같은 내용을 다시 저장하거나 시각만 바꾸면 읽기만 하고 해석하지 않음 (저장 7번에 읽기 7번, 해석 3번). 결론 없이 끝난 조회가 다시 볼 시각을 알려 줌 | 9개 통과 |
| 제어 서버 | 왕복, 잘못된 입력 9가지와 긴 줄·UTF-8이 아닌 바이트·조각난 요청, 클라이언트 두 개가 각 200개 요청, 연결·큐 한도, 종료 | 8개 통과 |
| 중지 경로 | 8가지 사유 각각이 사유 하나와 체크포인트 하나로 끝남. 작성 실패·없는 파일·잘린 파일·다른 스텝의 파일에서 `finalise`가 오류 | 9개 통과 |
| 제어 연결로 본 12-06의 키 | `frame.free_stream`, `run.steady_tolerance`, `output.vtk.precision`의 `set`과 `null`로 지우기. `frame.omega`(축 없음), `frame.axis`, `schedule`, 0인 허용값, 모르는 정밀도의 거절. 스텝 1000, 2000 뒤에 50을 쓴 디렉터리에서 `restart = "auto"`가 50에서 이어 감 | 위 시험들에 넣음 |
| 파일 조회 스레드 | `poll` 20만 번에 메타데이터 조회 0번. 편집과 `STOP` 파일이 조회 스레드를 거쳐 도착하는 시간. 바꾸지 않은 저장에 해석도 동작도 없음. `control.poll_file = false` 동안의 편집이 `true`가 된 뒤 적용됨. 명령·인터럽트·한도는 조회 간격과 무관. `finalise`(성공과 실패), 버림, 패닉 뒤에 스레드가 끝나 있음. 단위 시험 5개: 세대 번호와 `STOP` 표시, 긴 간격에서의 종료, 프로세서 시간 | 12개 통과 |
| `lbmctl.py` | `fake_sim` 루프를 약 7초 돌리며 `lbmctl.py`로 모든 명령을 실행하고, 멈춘 뒤 이어서 실행 | 통과 (460스텝. 실행마다 440~475스텝) |
| 재시작 | 60스텝을 한 번에 돌린 것과 25, 47, 60스텝에서 끊어 이어 돌린 것의 상태 CRC 비교 | 같음 (`670c0da1`) |
| 인터럽트 | 예제 바이너리를 별도 프로세스로 띄우고 콘솔 제어 이벤트를 보냄 | 41 ms 뒤 종료 코드 0, 체크포인트 있음 (실행마다 32~62 ms) |

자동 시험 밖에서 한 번 손으로 확인한 것: 예제 바이너리를 `cases/cavity3d.toml`(출력 디렉터리와
포트만 바꾼 사본, 262,144셀)로 띄우고 `lbmctl.py`로 주기를 바꾸고 단면과 체크포인트를 요청한 뒤
`stop`으로 끝냈다. 463스텝에서 종료 코드 0으로 끝났고, `.vtu` 4개(각 3.45 MB), `.vtp` 4개(각 93 kB),
PNG 10개, 8.07 MiB 체크포인트가 생겼다. PNG 한 장을 열어 제목, 색 막대, 눈금이 읽히는 것을 보았다.

파일 조회 스레드를 넣은 뒤에도 같은 방법으로 한 번 확인했다: `startup.ramp_time`을 `get`, `set`,
`unset`으로 다루고 음수는 거절되는 것, 설정 파일을 고쳐 저장하면 로그에 변경이 한 번 나오고 같은
내용을 다시 저장하면 아무것도 나오지 않는 것, `STOP` 파일을 만들면 0.08초 뒤(8 MiB 체크포인트를
쓰는 시간 포함)에 종료 코드 0으로 끝나고 `STOP`과 `control.json`이 지워지는 것.

측정값 (마지막 전체 실행의 값):

| 대상 | 크기 | 시간 | 처리량 |
| --- | --- | --- | --- |
| `.vtu` 2,097,152셀, 비압축 | 152.9 MiB | 0.095 s | 2210만 셀/s |
| `.vtu` 같은 격자, zlib 수준 1 | 40.7 MiB (26.6%) | 0.515 s | 410만 셀/s |
| `.vtu` 같은 격자, zlib 수준 4 | 27.8 MiB (18.2%) | 1.848 s | 110만 셀/s |
| `.vtp` 삼각형 799,999개(요소 40만), 비압축 | 58.7 MiB | 0.068 s | 1180만 삼각형/s |
| `.vtp` 같은 표면, zlib 수준 1 | 20.2 MiB (34.3%) | 0.326 s | 250만 삼각형/s |
| 체크포인트 쓰기 (CRC, 쓰기, 디스크 내려쓰기, 이름 바꾸기) | 192 MiB | 0.777 s | 247 MiB/s |
| 체크포인트 읽기 (읽기, CRC. 파일이 캐시에 있음) | 192 MiB | 0.068 s | 2820 MiB/s |
| 메타데이터 조회 한 번 (감시기, 변하지 않은 파일) | | 95 µs | |
| 할 일이 없는 `poll` 한 번, 계산 스레드가 직접 조회 (바꾸기 전) | | 263 µs | |
| 할 일이 없는 `poll` 한 번, 조회 스레드 사용 (기본) | | 2.1 µs | |
| 같은 것, 제어 서버 없음 | | 0.08 µs | |
| 편집 저장에서 `ConfigChanged`까지, 기본 설정 (0.2초 대기 포함), 6번 | | 200.1 / 200.5 / 200.7 ms (최소 / 중앙 / 최대) | |
| 같은 것, 0.2초 대기를 끈 경우, 20번 | | 1.3 / 1.9 / 24.3 ms | |
| `STOP` 파일 생성에서 `should_stop`까지, 12번 | | 1.5 / 11.6 / 20.3 ms | |
| 조회 스레드, 간격 20 ms | | 한 번에 363 µs | 초당 48번, 초당 17.6 ms (코어 하나의 1.8%) |
| 멈춘 상태에서 5초를 기다리는 중에 100 ms 뒤 명령이 옴 | | 100 ms에 깨어남 | |

실행 사이의 차이: 체크포인트 쓰기는 네 번의 전체 실행에서 0.557~0.824 s였다. 디스크에 내려쓰는
시간이 들어 있고 다른 작업이 같은 기기를 쓰고 있었다. 계산 스레드가 직접 조회하는 `poll`은
193~278 µs였다. 체적·표면 파일과 체크포인트 읽기는 실행 사이의 차이가 약 12% 이내였다.

조회 스레드에 관한 값은 다섯 번 쟀고 위 표에는 그 가운데 한 번의 값을 적었다. 조회 스레드를 쓰는
`poll`은 2.07~2.14 µs, `STOP` 파일이 보이기까지는 최소 0.5~2.2 ms, 중앙값 11.0~13.6 ms, 최대
19.9~20.4 ms였다. 0.2초 대기를 끈 편집은 최소 1.3~1.7 ms, 최대 19.0~24.3 ms였고 중앙값은
1.9~13.3 ms로 실행마다 달랐다. 시계를 파일 쓰기가 끝난 뒤에 시작하는데, 쓰기가 끝나기 전에 조회
스레드가 이미 바뀐 시각을 본 경우가 섞이기 때문이다.

조회 스레드의 프로세서 시간 두 값은 재는 방법이 다르다. 초당 17.6 ms(네 번 재어 16.0~18.3 ms)는
스레드가 조회에 쓴 시간을 스스로 잰 것이고, 초당 26 ms(네 번 재어 15.6~26.0 ms)는 운영체제가 매긴
것이다. 운영체제의 값은 15.6 ms 단위로 올라가서 3초 동안 잰 이 값에는 초당 5 ms쯤의 오차가 있다.

압축 수준 1을 기본으로 한 근거가 위 표다. 수준 4는 파일이 3분의 1 작아지지만 시간이 3.6배다.

## 6. 하지 않은 것과 알려진 한계

12-06의 키에 관한 것:

- **솔버가 대부분 쓰지 않는다** (2.5절). `[frame]`, `[[rotating_wall]]`, `[[schedule]]`, `[initial]`,
  `run.steady_tolerance`, `output.vtk.precision`은 지금 오류 없이 읽히고 무시된다.
- **경계 값의 분포는 키가 없다.** DESIGN 4.11은 값이 위치의 함수일 수 있다고 한다 (유입 속도 분포).
  면의 값은 균일 값 하나다.
- **흡수층은 면에 붙은 띠뿐이다.** 물체를 둘러싼 껍질 모양, 목표 상태를 외부 해로 주는 것은 없다.
  방식은 `sponge` 하나다. 층 부분은 PML 검토가 끝나면 다시 정한다.
- **겹치는 층의 σ 합은 위쪽 한계로 검사한다.** 각 층의 σ_max를 더한 값이 1을 넘으면 거절한다. 실제 셀의
  값은 그보다 조금 작으므로(가장 바깥 셀의 σ는 σ_max보다 작다) 합이 1을 살짝 넘는 설정은 사양으로는
  허용인데도 거절된다.
- **좌표계의 회전축은 고정이다** (DESIGN 4.6). `frame.axis`, `frame.origin`은 실행 중에 바꿀 수 없다.
- **시간표는 실행 중에 바꿀 수 없다.** 전이를 예약하는 제어 명령도 없다. 실행 중에는 값 키를 바꾸면
  그 순간에 전이가 시작한다.
- **`[initial]`의 파일과 열은 읽어 보지 않는다.** 없는 파일, 없는 열은 솔버가 `lbm-init`으로 읽을 때
  드러난다.
- **정상 판정의 연속 표본 수는 키가 없다.** 솔버의 값(`SteadyCriterion::samples`)을 쓴다. 정상 상태로
  멈춘 것의 중지 사유 코드는 `solver`다.
- **체크포인트 스토어는 어느 실행이 쓴 파일인지 모른다.** 아는 것은 쓴 순서다. 처음부터 다시 시작한
  실행이 첫 체크포인트를 쓰기 전에 죽은 경우는 4절 끝에 적었다. 두 프로세스가 같은 디렉터리에 동시에
  쓰는 것은 지원하지 않는다 (번호가 겹칠 수 있고, 겹치면 스텝 순으로 본다).

그 밖의 것:

- **ParaView로 직접 열어 보지 않았다.** 이 기기에 ParaView와 VTK Python 모듈이 없다. `.vtu`,
  `.vtp`, `.pvd`는 형식 문서를 따라 쓴 독립 판독기로 검증했다. 실제 ParaView에서 여는 확인이
  남아 있다. `fake_sim`을 돌리면 열어 볼 파일이 생긴다.
- **솔버와의 연결은 솔버 쪽 일이다.** 12-06 현재 `lbm-sim`이 부르지 않는 것은 벽 표면 파일이다.
  표면 파일의 값(Cp, y+, 열유속 등)과 `fluid_fraction`을 계산해 넘기는 것, 체크포인트에 넣을 섹션을
  정하는 것은 솔버가 한다.
- **설정 파일과 `STOP` 파일은 20 ms마다 조회한다.** 스텝이 20 ms보다 길면 매 스텝 새 조회 결과를
  보고, 짧으면 같은 조회 결과를 여러 스텝이 본다. DESIGN 8절의 "매 스텝 수정 시각을 확인한다"와
  글자 그대로는 다르다: 매 스텝 확인하는 것은 조회 스레드가 내놓은 값이다. `STOP` 파일이 보이기까지
  최대 20 ms쯤 걸린다.
- **조회 스레드가 코어 하나의 약 1.8%를 쓴다.** 이 기기에서 메타데이터 조회 한 번이 0.1 ms 안팎으로
  느리기 때문이다. `file_check_interval`을 늘리면 그만큼 준다.
- **체크섬은 길이와 CRC-32다.** 길이가 같고 CRC-32도 같은 다른 내용은 바뀌지 않은 것으로 본다.
  우연히 그렇게 될 확률은 40억분의 1 정도다. 그런 편집은 무시된다.
- **쓰는 도중의 설정 파일.** 파일의 앞부분만 쓰인 상태가 그 자체로 유효한 설정이면 오류와 구분할
  수 없다. 시험에서 앞부분만 남긴 47가지 가운데 43가지는 거절되었고, 필수 키가 모두 들어간 뒤에
  잘린 4가지는 받아들여졌다. 이때 잘려 나간 뒤쪽의 런타임 키는 기본값으로 돌아갔다가, 완성된
  파일이 읽히면 파일의 값이 된다. 그 키를 `lbmctl set`으로 바꿔 두었다면 그 값은 잃는다. 고정 키는
  바뀌지 않는다. 저장 뒤 0.2초를 기다리는 것이 이 경우를 줄인다. 편집기가 임시 파일에 쓰고 이름을
  바꾸는 방식이면 생기지 않는다.
- **설정 변경 감지는 수정 시각과 크기에 의존한다.** 같은 시각 눈금 안에서 크기가 같은 내용으로 다시
  저장한 것은 한 번 더 읽어서 잡는다 (4절). 남는 경우는 둘이다. 수정 시각을 일부러 되돌려 놓는
  도구로 2초보다 오래된 시각과 같은 크기를 유지한 채 내용을 바꾸면 모른다. 파일 시스템의 시계가 이
  기기의 시계와 2초 넘게 어긋나 있으면(네트워크 드라이브) 다시 읽을 판을 잘못 고를 수 있다.
- **인증이 없다.** 서버는 127.0.0.1에만 열린다. 같은 기기의 다른 사용자는 명령을 보낼 수 있다.
- **키보드 Ctrl+C 자체는 자동 시험하지 않았다.** Windows에서는 Ctrl+C를 프로세스 하나에만 보낼
  수 없어 Ctrl+Break 이벤트로 시험했다. 두 이벤트는 같은 처리기로 간다. 두 번째 Ctrl+C로 바로
  끝나는 동작과 콘솔 창을 닫는 경우는 시험하지 않았다.
- **압축은 스레드 하나로 한다.** 큰 격자에서 zlib 수준 1의 400만 셀/s가 출력 시간의 대부분이다.
  빨라야 하면 `compress = false`로 한다. 블록이 서로 독립이라 병렬화할 수 있지만 하지 않았다.
- **셀 값만 쓴다.** 점 값(Point Data), 여러 파일로 나눈 병렬 형식(`.pvtu`)은 없다.
- **PNG 단면은 축에 정렬된 평면뿐이다.** 벡터 화살표, 등치선, 벽 표면 그림은 없다.
- **체크포인트는 압축하지 않는다.** `latest.json`이 가리키는 파일을 열 때는 구조만 확인하고,
  섹션의 CRC는 읽을 때 확인한다.
- **`lbmctl.py slice --open`은 Windows에서만 그림을 연다.**
