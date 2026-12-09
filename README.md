# Cross-Venue Market Maker

Block Trade를 CEX(Binance)와 DEX(Hyperliquid)에 어떤 속도와 비율로 나눠 집행할지 연구하는 프로젝트입니다.

| 폴더 | 내용 |
|---|---|
| [`v2-market-maker/`](v2-market-maker/) | **현재 버전.** Almgren-Chriss 기준 궤적 + PPO 보정, 설정·비밀값 분리, mock/testnet/live 어댑터와 maker guard |
| [`v1-cross-venue/`](v1-cross-venue/) | 첫 버전. 블록 단위 집행 환경, 데이터 수집·백테스트, 테스트넷 주문(OMS) 스크립트 |

두 폴더는 각각 독립된 Python 프로젝트입니다. 실행과 테스트는 해당 폴더 안에서 합니다.

```bash
cd v2-market-maker   # 또는 v1-cross-venue
pip install -r requirements.txt
```

비밀값은 각 폴더의 `.env.example`을 `.env`로 복사해 채웁니다. `.env`는 커밋하지 않습니다.

> `v1-cross-venue/`는 원래 별도 저장소(`Cross-venue`)였고, `git subtree`로 커밋 이력째 가져왔습니다. 가져오면서 예전에 커밋됐던 `.env`는 이력에서 제거했습니다.
