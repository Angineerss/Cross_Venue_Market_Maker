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
record (raw + aligned)
    → merge
    → XGBoost 단기 방향
    → AC open-loop + PPO residual closed-loop
    → backtest / paper / testnet
```

## CLI 요약

| 스크립트 | 용도 |
|----------|------|
| `download_history.py` | **무료 과거 데이터** + 블록 이벤트 스터디 |
| `create_dataset.py --mode record` | Plan A 장시간 녹화 |
| `create_dataset.py --mode merge` | aligned → processed |
| `create_dataset.py --mode synthetic` | 테스트 전용 난수 데이터 |
| `train.py` | Alpha + RL (실데이터 필수) |
| `backtest.py` | AC vs AC+RL |
| `testnet_order.py` | Testnet 주문 검증 |
| `main.py` | Paper / Live |

## Hyperliquid 지갑

| 역할 | 변수 |
|------|------|
| API wallet | `HYPERLIQUID_PRIVATE_KEY` |
| Master wallet | `HYPERLIQUID_MASTER_ADDRESS` |
