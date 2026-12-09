# Cross_Venue_Market_Maker

CEX-DEX Cross-Venue Optimal Execution Environment.

Block Trade 를 CEX(Binance)와 DEX(Hyperliquid)에 **어떤 속도와 비율로 쪼개서 집행할지**
결정하는 연구 환경이다. Almgren-Chriss 로 기준 궤적을 잡고(open-loop),
PPO 기반 RL 로 실시간 보정한다(closed-loop). 성과는 TWAP 대비로 평가한다.

## 왜 Binance 와 Hyperliquid 인가

- Binance: 크립토 시장에서 유동성이 가장 깊은 CEX.
- Hyperliquid: 온체인 L1 기반이면서 CLOB 을 구현한 DEX.

두 venue 사이에는 latency mismatch 가 존재하고, 이로 인해 adverse selection 이
발생할 수 있다. 특히 Hyperliquid 는 cancel 주문을 일반 주문보다 우선 처리하므로,
CEX 에서 체결이 발생하면 DEX 쪽 호가 잔량이 취소되거나 arbitrageur 가 유동성을
먼저 흡수하는 현상이 나타날 수 있다. 이 구조가 cross-venue routing 결정의 핵심이다.

## 구조

```
configs/         default.yaml (공개) + local.yaml (로컬 전용)
data/            raw / interim / processed  (전부 gitignore)
src/
  config.py      2단 설정 로딩 + 비밀값 분리
  data/          수집, 스키마 정규화, CEX-DEX 시계 정렬
  features/      microstructure feature
  ac/            Almgren-Chriss 캘리브레이션 및 궤적
  signals/       XGBoost 단기 예측
  rl/            env, reward, PPO, curriculum
  evaluation/    TWAP / AC 벤치마크 비교
  execution/     mock / testnet / live 어댑터
notebooks/       개념 단위 학습용 노트북
scripts/         실행 스크립트
```

## 설정과 비밀값 관리

역할을 엄격히 분리한다.

| 대상 | 위치 | 커밋 여부 |
|------|------|-----------|
| API 키, 프라이빗키 | `.env` | 안 함 |
| 필요한 키의 목록 | `.env.example` | 함 |
| 연구 결정값 (기간, 간격, risk_aversion 등) | `configs/default.yaml` | 함 |
| 머신 의존 값 (외부 디스크 경로 등) | `configs/local.yaml` | 안 함 |

핵심 규칙 세 가지.

1. 비밀값은 설정 dict 에 들어가지 않는다. `config.get_secret()` 으로만 읽는다.
   따라서 설정을 출력하거나 리포트에 덤프해도 키가 새지 않는다.
2. `APP_ENV=local` 이면 `configs` 내용과 무관하게 집행 어댑터가 `mock` 으로 강제된다.
   로컬 실험 중 실수로 주문 함수를 호출해도 네트워크로 나가지 않는다.
3. Hyperliquid 는 메인 지갑 키를 쓰지 않는다. 주문 권한만 있고 출금 권한이 없는
   API wallet(agent wallet) 을 별도로 발급해서 쓴다.

## 시작하기

```bash
pip install -r requirements.txt

cp .env.example .env        # Windows: copy .env.example .env
python scripts/check_setup.py
```

`check_setup.py` 는 설정 병합, kill switch, 경로 변환, TODO 처리, 비밀값 격리를
한 번에 점검한다. 비밀값은 채워짐 여부만 표시하고 값은 출력하지 않는다.

Maker / 슬리피지 캡 Guard 데모:

```bash
python tests/test_maker_guard.py
python scripts/demo_maker_guard.py
```

## 진행 상태

- [x] 레포 / 설정 / 비밀값 분리
- [x] 집행 Guard: Maker 지정가 + 슬리피지 캡 (mock)
- [ ] 데이터 레이어 (수집, 정규화, 시계 정렬)
- [ ] microstructure feature
- [ ] AC 캘리브레이션 및 baseline 궤적
- [ ] TWAP 벤치마크와 cost 측정
- [ ] XGBoost 단기 신호
- [ ] RL 환경과 보상 함수
- [ ] PPO + curriculum (stage 1-4)
- [ ] testnet 집행

## 미결정 사항

`configs/default.yaml` 에서 값이 `TODO` 인 항목은 아직 결정되지 않았다.
임의 기본값으로 채우지 않고, 읽으려 하면 `config.require()` 가 예외를 던진다.
검토가 끝난 값과 그렇지 않은 값을 결과에서 구분하기 위한 장치다.

주요 미결정 항목:

1. AC 의 범위 — 총 집행 속도만 담당할지, venue 배분까지 포함할지 (`ac.scope`)
2. XGBoost 의 역할 — RL state feature 로 쓸지, 별도 action head 로 쓸지 (`xgboost.role`)
3. 보상 설계 — cost 최소화만 할지, TWAP 대비 상대 보상을 학습 신호로 쓸지 (`rl.reward.mode`)
4. 데이터 범위 — 심볼 수, 기간, L2 만 쓸지 L3 까지 갈지, 현물 / 선물
5. 매도 전제 — liquidate-only 로 갈지, 매수까지 대칭으로 다룰지
