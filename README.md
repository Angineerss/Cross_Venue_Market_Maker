# CEX–DEX Cross-Venue Optimal Execution Environment

Binance (CEX) ↔ Hyperliquid (DEX/CLOB) block-trade 최적 집행 연구 스택.

## 연구 가설 (블록 단위)

HL `l2Book`은 블록 주기(~0.5s) 스냅샷이라 **ms 단위 cancel은 관측 불가**.

검증 가능한 claim:

> 블록 N에서 Binance 대형 체결 → 블록 N+1 HL book에서 해당 방향 잔량이 X% 감소  
> (블록 단위 latency mismatch / adverse selection)

## 데이터 전략

### 권장 (녹화 없이) — 무료 과거 데이터

블록 가설 검증에 필요한 건 **양쪽 풀 오더북이 아니라**:

| 역할 | 소스 | 비용 |
|------|------|------|
| CEX 대형 체결 | Binance aggTrades (`data.binance.vision`) | 무료 |
| HL 블록 book | `hyperliquid-archive` S3 L2 | requester-pays (보통 소액) |

```bash
pip install -r requirements.txt
# HL S3용 무료 AWS 계정 1회 설정: aws configure

python download_history.py --start 2025-03-01 --end 2025-03-02
# 결과: data/historical/block_study/block_events.parquet
```

### 대안 — Plan A 상시 녹화

양쪽 book이 필요한 집행 RL까지 가려면 녹화 또는 유료 데이터가 필요합니다.

| 저장 | 경로 |
|------|------|
| Raw | `data/raw/{binance,hyperliquid}/*.jsonl` |
| Aligned | `data/aligned/*.parquet` |
| Train | `data/processed/market_states.parquet` |

## 프로젝트 구조

```
cross_venue_execution/
├── config.yaml
├── download_history.py      # 무료 과거 데이터 + 블록 이벤트 스터디
├── create_dataset.py        # record / merge / synthetic(테스트용)
├── train.py                 # 실데이터 없으면 에러 (synthetic 자동생성 없음)
├── backtest.py
├── testnet_order.py
├── main.py
└── src/
    ├── data/                # Binance aggTrades + HL S3 L2 + block study
    ├── sync/                # feeds + LongRunningRecorder
    ├── alpha/               # XGBoost
    ├── execution/           # AC + PPO
    └── oms/
```

## Plan A 워크플로 (녹화)

```bash
pip install -r requirements.txt
cp .env.example .env

# 권장: 먼저 무료 과거 데이터로 가설 검증 + PPO 학습셋 생성
python download_history.py --start 2025-03-01 --end 2025-03-01
# → data/historical/block_study/...
# → data/processed/market_states.parquet

python train.py --mode all --timesteps 10000

# (선택) 상시 녹화 — 양쪽 book이 필요할 때
python create_dataset.py --mode verify-feeds --duration 15
python create_dataset.py --mode record
python create_dataset.py --mode merge
python train.py --data data/processed/market_states.parquet
```

### synthetic은 학습 경로에서 차단

```bash
python create_dataset.py --mode synthetic --rows 50000   # 유닛테스트/배관용
# train.py / backtest.py 기본값은 data/processed/ 만 사용. 없으면 SystemExit.
```

## 파이프라인 (학습·집행)

```
record (raw + aligned)  또는  download_history (무료 과거 데이터)
    → merge / build_training_states
    → XGBoost 단기 방향 예측 (PPO의 feature)
    → AC open-loop 베이스라인 + PPO residual closed-loop (Curriculum Stage 1~4)
    → backtest (TWAP vs AC vs AC+RL, IS bps)
    → paper / testnet
```

## 설계 결정 (검토 반영)

이 스택은 초기 리뷰에서 나온 결함을 코드에 반영했습니다.

| 항목 | 결정 |
|------|------|
| **가설 해상도** | HL `l2Book`은 ~0.5s 블록 스냅샷 → ms cancel 관측 불가. 가설을 **블록 단위 latency mismatch**로 확정 (`src/data/block_study.py`). |
| **Adverse selection** | 대형 CEX 프린트 후 HL 잔량이 줄어드는 효과를 `fill_simulator`의 **반응형 depletion** + **확률적 latency(stale book)**로 모델링. `block_study` 요약의 `adverse_depletion_coef_hint`로 캘리브레이션. |
| **비선형 impact** | AC 베이스라인은 선형(영구충격 상수화). 현실의 **멱함수(concave) temporary impact**는 시뮬레이터/보상에만 존재 → 레이어 분리. |
| **액션 스페이스** | `action_dim=2 = [speed_residual, venue_routing_tilt]`, AC 앵커 대비 `±residual_bound` 이내로만 조정. |
| **벤치마크** | TWAP(λ=0), AC-optimal, AC+RL을 **IS(bps)**로 비교. AC+RL이 AC를 이기는지가 핵심 기준. |
| **XGBoost 스코프** | 방향 확률 예측을 PPO의 **feature**로만 사용(독립 시그널 아님) → execution이 directional bet로 번지는 것 방지. |
| **Curriculum** | Stage별로 `residual_bound`를 넓히는 Relative Deviation Mapping (`rl.curriculum`). |
| **Funding/Basis** | BN(USDT futures)과 HL(USDC perp)은 다른 상품 → `fees.hl_funding_bps_per_slice`, `fees.usdt_usdc_basis_bps` 훅. |

> **테스트넷 ≠ 전략 검증.** 테스트넷 유동성은 가짜라 slippage/impact/adverse selection을
> 알려주지 않음. 테스트넷은 주문·인증 **배관 검증** 전용. 전략 검증은 고충실도
> historical replay(`smoke_simulator.py`, `backtest.py`) + 메인넷 소액 A/B.

## ⚠️ 보안 (.env)

`.env`에는 거래소 키·프라이빗 키·AWS 키가 들어갑니다. **절대 커밋 금지** (`.gitignore` 등록됨).
과거에 실수로 커밋했다면 **키를 즉시 로테이션**하고, 필요 시 git 히스토리를 purge하세요
(커밋 이력에 남은 키는 삭제해도 히스토리에 영구 보존됨).

## CLI 요약

| 스크립트 | 용도 |
|----------|------|
| `download_history.py` | **무료 과거 데이터** + 블록 이벤트 스터디 |
| `create_dataset.py --mode record` | Plan A 장시간 녹화 |
| `create_dataset.py --mode merge` | aligned → processed |
| `create_dataset.py --mode synthetic` | 테스트 전용 난수 데이터 |
| `train.py` | Alpha + RL (실데이터 필수) |
| `backtest.py` | AC vs AC+RL |
| `testnet_order.py` | Testnet BUY/SELL 주문 검증 (`--place --side SELL`) |
| `main.py` | Paper / Live |

## Hyperliquid 지갑

| 역할 | 변수 |
|------|------|
| API wallet | `HYPERLIQUID_PRIVATE_KEY` |
| Master wallet | `HYPERLIQUID_MASTER_ADDRESS` |
