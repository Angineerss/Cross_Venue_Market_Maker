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
                 (단기 예측기는 두지 않음 — RL 이 feature 에서 직접 학습)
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
- [x] 데이터 레이어 (합성 생성기 + 실거래소 loader 인터페이스, 정규화 스키마)
- [x] microstructure feature
- [x] AC 캘리브레이션 및 baseline 궤적
- [x] TWAP / AC 벤치마크와 cost 측정 (동일 simulator)
- [x] RL 환경과 보상 함수 (실현비용 기반, TWAP 상대 보상)
- [x] PPO + curriculum (stage 1-4), SB3 없으면 CEM fallback
- [ ] 실데이터 loader 구현 (Binance / Hyperliquid)
- [ ] testnet 집행

## 파이프라인 실행

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py            # 합성 데이터로 end-to-end
python scripts/run_pipeline.py --quick    # 짧게 (배선 확인)
python tests/test_ac.py && python tests/test_simulator.py
```

`run_pipeline.py` 흐름: 데이터 → feature → AC 캘리브레이션/궤적
→ curriculum(stage1-4) RL 학습 → TWAP/AC/RL 을 같은 simulator 로 집행해 비용 비교.

## 결정된 설계 사항 (구 '미결정')

검토를 거쳐 아래처럼 확정했다. 근거는 각 config 주석에 있다.

1. `ac.scope = speed_only` — AC 는 단일 venue 모델이라 venue 배분 closed-form 이 없다.
   AC 는 **집행 속도 궤적만** 잡고, CEX/DEX 배분은 RL 이 담당한다.
2. **단기 예측기(XGBoost) 제외** — 예측을 잘하면 그건 execution 이 아니라 alpha 라
   목적이 오염되고, 예측기+집행기 두 모델은 설계를 복잡하게 한다. RL 이 microstructure
   feature 에서 직접 학습한다. (되살리려면 `src/signals` 와 config 블록 복원)
3. `rl.reward.mode = relative_to_twap` — 보상은 simulator 의 **실현** 비용을
   TWAP 과 비교한 개선분. AC 이론 비용을 보상으로 쓰면 RL 은 AC 를 재현할 뿐이다.
4. 시장 유형 = **perp/perp** (`venues.cex.market_type = usdm_futures`). Hyperliquid 가
   perp 이므로 CEX 도 perp 로 맞춘다. spot vs perp 를 섞으면 같은 exposure 가 아니다.
5. 데이터 = L2 + trades, 1s 리샘플. 우선 **liquidate-only(매도)** 로 시작.

## ⚠ 한계와 검증 (반드시 읽을 것)

이 프로젝트의 가장 큰 과학적 위험은 **backtest 반사실(counterfactual) 문제**다.

- 과거 L2/L3 데이터에는 **내 주문에 대한 시장의 반응이 들어있지 않다.** 이 연구의
  핵심 가설(“CEX 체결 → Hyperliquid cancel-우선 → DEX 유동성 증발/toxic flow”)은
  본질적으로 **반응형** 현상이라, 데이터를 그대로 재생하는 단순 백테스트로는 절대
  포착되지 않는다. 그런 백테스트는 adverse selection 을 과소평가하고 fill rate 를
  과대평가해, 백테스트에서 훌륭하지만 실집행에서 죽는 정책을 학습시킨다.
- 따라서 `src/rl/simulator.py` 는 반응을 **명시적으로 심어 넣은 축약 모델**이다.
  `ImpactParams` 의 계수(k_temp, adverse_gamma, adverse_price …)는 **testnet/실측으로
  캘리브레이션하기 전에는 절대 수치를 신뢰하지 않는다.** simulator 는 정책 간
  **상대 비교**용이지 실집행비용 예측용이 아니다.
- 최종 검증은 **testnet A/B 집행**으로만 한다: 같은 블록을 TWAP vs RL 로 번갈아
  집행하고 실현 슬리피지를 비교한다. mainnet 대비 testnet 유동성이 다르다는 점도
  감안한다(플러밍 검증용이지 성과 검증용이 아님).
