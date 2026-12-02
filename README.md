# isaaclab-batch-eval

Isaac Lab 시뮬레이터에서 VLA 같은 정책을 **env 여러 개를 동시에 띄우고 모델 추론도 한 번에 묶어서** 평가하는 예시 코드입니다. 에피소드를 하나씩 차례로 돌리는 평가(env 1개, 배치 1)를 그대로 옮길 수 있게, 바뀌는 부분(태스크, 모델)과 공용 부분(배치 루프)을 나눴습니다.

- 공용 코드 `batch_eval/`는 numpy만 씁니다. Isaac Lab 도우미만 Isaac 안에서 씁니다.
- 각자 구현할 것은 **`EnvAdapter`**(시뮬레이터 쪽)와 **`PolicyAdapter`**(모델 쪽) 두 개입니다.
- 예시는 두 가지입니다.
  - `examples/isaaclab_lift/`: Isaac Lab 기본 태스크와 가짜 정책. 배선만 보여 줍니다.
  - `examples/dexverse_pi05/`: DexVerse 다지손 태스크와 pi0.5(LeRobot). 실제로 쓰고 검증한 코드입니다.

## 얼마나 빨라지나 (DexVerse, pi0.5, 한팔 24셀 × 50에피소드 = 1,200에피소드)

| | env 1개 순차 (CPU 물리, 추론 배치 1) | env 50개 배치 (GPU 물리, 추론 배치 ≤50) |
|---|---|---|
| 5090, 프로세스 1개 | 초당 30.3 env 스텝 (스텝당 33 ms), 약 11 GB | 초당 133 env 스텝, 약 30 GB (**4.4배**) |
| 5090, VRAM 채운 순차 (프로세스 2개, 3개는 메모리 초과) | 초당 43.5, 약 22 GB | 초당 133 (**3.1배**) |
| 4090, 프로세스 1개 | 초당 9.7, 약 11 GB | 초당 61, 약 22~23 GB (**6.3배**) |
| 1,200에피소드 GPU 시간 | 프로세스 1개 24.3 h (환산) · 실제(5090은 2개) 19.7 h | 4.8 h (**5.1배** · 4.1배) |
| 성공률 | 50.1% | 46.7% (짝지은 차이 -3.4%p, 95% CI -6.2..-0.7) |

- 5090 단독 33 ms/스텝은 한 셀 속도 측정 값이고, 나머지는 실제 실행 기록 집계입니다.
- VRAM: 순차 프로세스 하나는 약 11 GB(CPU 물리 Isaac 약 2.9 GB + pi0.5 서버 약 8.2 GB)만 쓰고, 배치는 카드 메모리를 거의 다 씁니다. 같은 VRAM으로 비교하면 5090에 순차 프로세스 2개를 겹친 실제 원본 실행이 기준이고, 이때 3.1배(GPU 시간 4.1배)입니다.
- 4090에서 순차 프로세스 2개를 겹친 실행은 재지 않았습니다. 5090처럼 2개가 1.5배를 낸다면 VRAM 기준 약 4배로 추정됩니다.
- 4090의 6.3배는 부풀었을 수 있습니다. 원본 실행 때 그 서버의 CPU 물리가 스텝당 약 66 ms로 느렸습니다(다른 서버 약 27 ms, 같은 서버 나중 벤치 32.7 ms).

- 같은 에피소드끼리 짝지어 비교하면, 성공·실패가 갈린 비율이 24%입니다. 같은 순차 평가기를 두 번 돌린 것끼리도 40~48%가 갈렸습니다.
- 배치 쪽 병목은 모델 추론입니다. 셀 시간의 62%가 정책 쪽, 37%가 시뮬레이터였습니다.

### waves vs refill 실측 (데모 50개 × 2회 = 100에피소드, env 50개, 최대 3,000스텝)

| 셀 (GPU) | 방식 | 성공 | 걸린 시간 | 처리량 (env 스텝/초) |
|---|---|---|---|---|
| GraspKettle inspire (4090) | waves | 73/100 | 25.0분 | 66.6 |
| | refill | 72/100 | 21.2분 (**-15%**) | 80.9 |
| HammerStrike allegro (3090) | waves | 46/100 | 51.5분 | 55.9 |
| | refill | 50/100 | 46.5분 (**-10%**) | 58.1 |

- **성공률:** 같은 데모끼리 짝지은 차이가 -1%p(±9.9), +4%p(±14.2)로 유의한 차이가 없습니다.
- **도중에 채워 시작한 에피소드:** 도중에 시작한 쪽과 0스텝에 시작한 쪽의 성공률이 비슷합니다(38 vs 34/50, 26 vs 24/50).
- **첫 화면 픽셀 차이:** 도중에 채운 env의 첫 화면과 waves 첫 화면의 평균 픽셀 차이는 같은 데모를 다시 돌렸을 때의 차이보다 크지 않았습니다(3인칭 0.9 vs 1.2~1.3).
- **복원 오차:** 최대 1.9e-6입니다.
- **단축 폭:** 이 시험은 에피소드 수가 env 수의 2배뿐이라 단축이 10~15%에 그쳤습니다. 에피소드 수가 많거나 길이 차이가 클수록 더 줄어듭니다.

## 구조

```
 Isaac Sim python                       정책 python (모델 의존성 있는 venv)
 ┌──────────────────────────┐            ┌────────────────────────────────────┐
 │ runner.run               │  ids, obs  │ policy_server.serve                │
 │  - env N개 스케줄         │ ─────────▶ │  - env별 action 대기열              │
 │  - EnvAdapter.step(전부) │            │  - 10스텝마다 infer_batch 1회       │
 │  - 성공 판정·기록         │ ◀───────── │    (살아 있는 env 전부)             │
 │ EnvAdapter (내 태스크)    │  actions   │ PolicyAdapter (내 모델)             │
 └──────────────────────────┘            │  - to_policy_obs / to_env_action   │
        PolicyLink (localhost)           │    (ParallelMap, BLAS 스레드 1)     │
                                         └────────────────────────────────────┘
```

- 두 프로세스로 나눈 이유는 두 가지입니다.
  - Isaac Sim은 자체 python을 쓰고, 모델은 보통 다른 venv가 필요합니다.
  - 한쪽이 죽어도 다른 쪽이 GPU 메모리를 잡고 남지 않습니다. `PolicyLink`가 정책 쪽 프로세스 그룹을 통째로 정리합니다.
- 모델 서버를 또 다른 프로세스로 띄워도 됩니다. DexVerse 예시가 그렇게 합니다.

### 스케줄: waves vs refill

- **`refill=False`(waves):** N개를 동시에 시작하고, 가장 늦은 에피소드가 끝나야 다음 N개를 시작합니다.
- **`refill=True`:** 끝난 env를 다음 추론 시점(replan 경계)에 다음 에피소드로 복원합니다.
  - 모든 env가 같은 시점에 추론하므로 배치가 쪼개지지 않습니다.
  - 대가는 에피소드당 최대 `replan - 1`스텝을 쉬는 것뿐입니다.
- 에피소드 수가 env 수보다 많을 때(예: 100에피소드, env 50개) refill이 빠릅니다. 같을 때는 차이가 없습니다. 어차피 가장 늦은 에피소드를 기다려야 합니다.

## 빠른 시작: Isaac Lab 기본 태스크

```bash
# Isaac Lab 설치 폴더에서
./isaaclab.sh -p /path/to/isaaclab-batch-eval/examples/isaaclab_lift/run_lift.py \
    --num_envs 16 --episodes 32 --max_steps 250 --refill --headless
cat runs/lift/eval/metrics.json   # 에피소드별 success/steps, timing(처리량, 정책·시뮬 시간)
```

정책은 가짜(작은 랜덤 action)라 성공률은 0% 근처가 정상입니다. 배선, 스케줄, 기록이 어떻게 도는지 보는 용도입니다. 4090 한 장에서 32에피소드가 약 14초 걸렸습니다.

Isaac 없이 스케줄러만 확인하려면 다음을 실행합니다(numpy만 필요).

```bash
python tests/test_runner.py
```

## 내 태스크·모델에 붙이기

1. **`EnvAdapter` 구현**(`batch_eval/adapters.py` 참고). Isaac 프로세스 안에서 씁니다.
   - `reset_all()`: 전체 reset
   - `restore(env_ids, episodes)`: **지정한 env만** 해당 에피소드 시작 상태로 만듭니다. 다른 env는 건드리지 않아야 refill이 됩니다.
     - 녹화된 시작 상태가 있으면 `env.unwrapped.reset_to(state, env_ids, is_relative=True)`를 씁니다(DexVerse 예시).
     - 시드로 정의하면 `isaaclab_utils.reset_envs_seeded`를 씁니다(Lift 예시).
   - `observe(env_ids, images, refresh)`: state와 이미지(numpy)를 돌려줍니다. `refresh`면 `isaaclab_utils.refresh_cameras`를 먼저 부릅니다.
   - `step(actions)`: env 전부를 한 스텝 진행하고 `(success, ended)`를 돌려줍니다.
2. **자동 reset 끄기:** `isaaclab_utils.take_over_terminations(cfg, ("time_out", "success"))`로 빼고, 성공은 `TermProbe`로 판정합니다.
3. **카메라가 있으면:**
   - `env_spacing`을 카메라 far clip + 장면 크기보다 크게 잡습니다(`check_camera_spacing`).
   - 바닥이 원점에 하나뿐이면 `floor_per_env`를 씁니다.
4. **`PolicyAdapter` 구현.** 정책 python에서 씁니다.
   - `setup(config)`: 모델 로드
   - `infer_batch(obs_list)`: (B, H, D) 행동 청크를 **한 번의 호출로** 돌려줍니다. 메모리가 모자라면 이 안에서 나눠 넣습니다.
   - 필요하면 `to_policy_obs` / `to_env_action`(정규화, IK 등)을 구현하고, 무거우면 `ParallelMap`으로 병렬화합니다.
5. **실행:** `PolicyLink([정책 python, "-m", "batch_eval.policy_server", "--adapter", "모듈:클래스", "--config", cfg.json])`로 연결하고 `runner.run(...)`을 부릅니다.
6. **검증(꼭 하세요):**
   - 기존 평가기와 같은 에피소드를 돌려 `python -m batch_eval.compare <기존 결과> <배치 결과>`로 짝 비교합니다.
   - `--save_first_frames`로 env별 첫 화면이 env 1개일 때와 같은지 봅니다.
   - 실제로 겪은 함정은 [docs/pitfalls.md](docs/pitfalls.md)에 있습니다.

### GPU 여러 장

- Isaac에 `--device cuda:1`을 직접 주면 멈춥니다. 프로세스(셀)마다 `CUDA_VISIBLE_DEVICES=0`, `=1`로 나누고 안에서는 `cuda:0`을 씁니다.
- 같은 컨테이너에서 카드별로 동시에 돌려도 됩니다.
- 시뮬레이터 카드와 모델 카드를 나누는 것보다, **카드마다 시뮬레이터와 모델을 함께 올려 셀을 나눠 맡기는 편**이 처리량이 높았습니다. 추론이 병목이기 때문입니다.

### 메모리·배치 크기 고르기

| 항목 | 고정 | 하나 추가당 |
|---|---|---|
| Isaac env (480×640 카메라 2대, GPU 물리) | 약 5 GB, 스텝 약 50 ms | 약 0.1 GB, 스텝 약 0.6 ms |
| pi0.5 추론 (bf16) | 가중치 약 7 GB | 샘플당 약 0.15 GB |

- pi0.5 샘플당 추론 시간은 배치 32쯤에서 바닥에 닿습니다. B200 약 11 ms, 5090 약 36 ms, 4090 약 49 ms입니다.
- env를 그 이상 늘려도 추론 시간은 비례해서 늘어납니다.
- 5090(32 GB)은 env 50개 + 배치 50 한 번에, 4090(24 GB)은 env 50개 + 16개씩 나눠 넣기가 한계였습니다.

### env 수·배치 크기별 속도 (구성요소 따로 측정, 4090)

시뮬레이터와 pi0.5 추론을 따로 잰 값입니다. 시뮬레이터는 정책 없이 녹화 action만 재생(DexVerse GraspPan wuji, 480×640 카메라 2대), 추론은 가짜 입력입니다. 처리량 단위는 초당 env 스텝입니다.

**시뮬레이터: env 수 N**

| N | GPU 물리 스텝당 | GPU 물리 처리량 | GPU 메모리 | CPU 물리 스텝당 | CPU 물리 처리량 |
|---|---|---|---|---|---|
| 1 | 50.7 ms | 19.7 | 5.1 GB | 32.7 ms | 31 |
| 4 | 51.8 ms | 77 | 5.4 GB | 71.2 ms | 56 |
| 8 | 57.4 ms | 139 | 5.9 GB | 113 ms | 71 |
| 16 | 62.3 ms | 257 | 6.5 GB | 197 ms | 81 |
| 32 | 79.6 ms | 402 | 8.5 GB | 415 ms | 77 |
| 64 | 98.2 ms | 652 | 11.1 GB | — | — |
| 128 | 129.1 ms | 991 | 17.5 GB | — | — |

- GPU 물리는 N=128까지 스텝 시간이 2.5배만 늘어 처리량이 50배가 됩니다. N=256은 렌더 메모리 부족이었습니다.
- CPU 물리는 N=16에서 포화합니다(env 1개의 2.6배). env 1개만 띄우면 CPU 물리가 GPU 물리보다 빠릅니다.

**pi0.5 추론: 배치 크기 (bf16, flow 디노이징 10스텝)**

| 배치 | 1회 | 샘플당 | 최대 메모리 |
|---|---|---|---|
| 1 | 278 ms | 278 ms | 7.2 GiB |
| 4 | 385 ms | 96 ms | 7.6 GiB |
| 8 | 533 ms | 67 ms | 8.2 GiB |
| 16 | 855 ms | 53 ms | 9.4 GiB |
| 32 | 1,589 ms | 50 ms | 11.7 GiB |
| 64 | 3,129 ms | 49 ms | 16.5 GiB |
| 128 | 메모리 부족 | — | — |

**두 값을 합친 이론 상한: 4090 한 장, env 32개, 시뮬레이터·모델 같은 카드**

| 한 스텝 | env 1개 순차 | env 32개 배치 (추정) |
|---|---|---|
| 시뮬레이터 | CPU 물리 | 80 ms (GPU 물리) |
| 추론 (10스텝마다 1회, 스텝당 환산) | 배치 1 | 1,589 ms ÷ 10 ≈ 159 ms |
| 스텝당 합계 | 약 93 ms | 약 240 ms |
| 처리량 (초당 env 스텝) | 약 11 | **약 130 (약 12배)** |

- 셀 하나(50에피소드) 기준으로는 약 7~8배입니다. 실패한 에피소드가 최대 3,000스텝까지 가서, 끝물에는 남은 env 몇 개만 돌기 때문입니다.
- **12배는 추정 상한이고 실측이 아닙니다.** 실제 4090 배치 평가(env 50개, 추론 16개씩)는 61로 6.3배였습니다. 계산에서 빠진 것은 IK·행동 변환(실측 스텝당 약 0.14 s), 메모리 때문에 추론을 16개씩 쪼갠 것, 끝물, 관측 전송입니다. IK를 줄이고 refill로 끝물을 메우면 상한에 가까워집니다.

## DexVerse + pi0.5 예시

`examples/dexverse_pi05/`는 실제로 1,200에피소드 평가에 쓴 코드를 공용 코드 위로 옮긴 것입니다.

- `run_eval.py`: `DexVerseEnv(EnvAdapter)`. 데모 pkl의 녹화 시작 상태, 활성 물체 마스크, 태스크 상태를 env별로 복원하고, 성공 항을 직접 판정합니다.
- `policy.py`: `XlvlaPi05(PolicyAdapter)`. cross_dex `dexverse_xlvla`의 state/action 변환(손목 IK)을 작업 프로세스 8개로 돌리고, pi0.5는 별도 venv의 `serve_lerobot_batch.py`로 띄웁니다(`eval_ext.Backend`).
- `make_cell.py`, `run_cell.sh`: 셀 설정과 실행 스크립트입니다.
- 실행하려면 DexVerse, cross_dex 코드와 손목 보정 파일, 데모 pkl, 모델이 필요합니다. 경로는 `run_cell.sh` 머리의 환경변수로 줍니다.
- **옮긴 뒤 확인:** GraspKettle inspire 50에피소드(4090, env 50개, refill)를 돌렸습니다.
  - 성공은 38/50이었습니다. 원래 평가기로 같은 데모를 4번 돌린 결과는 34~38/50이었습니다.
  - 에피소드별 성공·실패가 원래 평가기와 일치한 수는 38~41/50이었습니다. 원래 평가기끼리 일치한 수(36~37/50)보다 낮지 않습니다.
  - 시간은 12.3분이었고, 원래 평가기는 50개 한 묶음에 12.3~12.8분이었습니다.

```bash
DVEVAL_ROOT=/workspace/xhand/dveval_261127 SIDE_PYTHON=/path/to/side/python PI05_MAX_BATCH=16 GPU=0 \
  bash examples/dexverse_pi05/run_cell.sh pi05_xlvla_single_20k Dexverse-GraspKettle-v0 inspire 0-49 runs/kettle_inspire
```

## 라이선스

MIT
