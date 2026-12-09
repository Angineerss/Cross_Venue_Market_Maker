"""설정 로딩이 의도대로 동작하는지 눈으로 확인하는 스크립트.

확인 항목:
  1) default.yaml + local.yaml 병합
  2) APP_ENV=local 일 때 실주문 차단(kill switch)
  3) 경로가 절대경로로 변환되는지
  4) TODO 값을 읽으면 즉시 실패하는지
  5) 비밀값이 설정 dict 에 섞여 들어가지 않는지

실행:  python scripts/check_setup.py
"""

import json
import sys
from pathlib import Path

# scripts/ 에서 실행해도 src 를 import 할 수 있게 레포 루트를 경로에 추가한다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg  # noqa: E402


def main() -> None:
    conf = cfg.load_config()

    print("=" * 70)
    print("1) APP_ENV / kill switch")
    print("=" * 70)
    print(f"  app_env           : {conf['app_env']}")
    print(f"  execution.adapter : {cfg.get(conf, 'execution.adapter')}")
    print(f"  execution.dry_run : {cfg.get(conf, 'execution.dry_run')}")

    print()
    print("=" * 70)
    print("2) 경로 (절대경로로 변환되어야 한다)")
    print("=" * 70)
    for key, value in conf["paths"].items():
        print(f"  {key:16s}: {value}")

    print()
    print("=" * 70)
    print("3) TODO 값 처리")
    print("=" * 70)
    print(f"  get(ac.risk_aversion)     : {cfg.get(conf, 'ac.risk_aversion')!r}")
    try:
        cfg.require(conf, "ac.risk_aversion")
    except ValueError as e:
        print(f"  require(...) -> 예상대로 실패: {e}")
    else:
        print("  require(...) 가 실패하지 않았다. 값이 이미 결정된 상태다.")

    print()
    print("=" * 70)
    print("4) 비밀값 (채워짐 여부만 표시, 값은 절대 출력하지 않는다)")
    print("=" * 70)
    for name, filled in cfg.secret_status().items():
        print(f"  {'O' if filled else '.'}  {name}")

    print()
    print("=" * 70)
    print("5) 설정 dict 에 비밀값이 섞였는지 검사")
    print("=" * 70)
    dumped = json.dumps(conf, ensure_ascii=False).lower()
    suspicious = [w for w in ("secret", "private_key", "api_key") if w in dumped]
    if suspicious:
        print(f"  경고: 설정에 비밀값 관련 키가 보인다 -> {suspicious}")
    else:
        print("  통과: 설정 dict 에는 비밀값이 없다.")


if __name__ == "__main__":
    main()
