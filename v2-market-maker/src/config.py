"""설정 로딩.

설계 원칙 두 가지를 코드로 강제한다.

1) 2단 설정: configs/default.yaml (공개) 위에 configs/local.yaml (로컬 전용) 을 덮어쓴다.
2) 비밀값 분리: .env 의 값은 설정 dict 에 절대 넣지 않고, get_secret() 으로만 꺼낸다.
   설정 dict 를 print / 로깅 / 리포트에 찍어도 키가 새지 않게 하기 위한 것이다.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# yaml 에서 아직 결정되지 않은 값을 나타내는 표식
TODO = "TODO"

_ENV_LOADED = False


def repo_root() -> Path:
    """레포 루트를 찾는다.

    노트북에서 실행할 때와 scripts/ 에서 실행할 때 현재 작업 디렉터리가 달라지므로,
    cwd 에 의존하지 않고 이 파일 위치에서 위로 올라가며 표식을 찾는다.
    """
    for parent in [Path(__file__).resolve(), *Path(__file__).resolve().parents]:
        if (parent / "configs" / "default.yaml").exists():
            return parent
    raise FileNotFoundError("configs/default.yaml 을 찾을 수 없다. 레포 루트 판별 실패.")


def _load_dotenv_once() -> None:
    global _ENV_LOADED
    if not _ENV_LOADED:
        # .env 가 없어도 에러를 내지 않는다. 공개 데이터 수집은 키 없이도 되어야 한다.
        load_dotenv(repo_root() / ".env", override=False)
        _ENV_LOADED = True


def app_env() -> str:
    """실행 환경. local / testnet / live. 기본값은 가장 안전한 local."""
    _load_dotenv_once()
    return os.environ.get("APP_ENV", "local").strip().lower()


def _deep_merge(base: dict, override: dict) -> dict:
    """override 를 base 위에 재귀적으로 덮어쓴다.

    dict 는 키 단위로 병합하고, 그 외 타입(리스트 포함)은 통째로 교체한다.
    리스트를 병합하지 않는 이유: curriculum stages 처럼 순서가 의미를 갖는 값은
    부분 병합하면 결과를 예측하기 어렵다.
    """
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(local_name: str = "local.yaml") -> dict:
    """설정을 읽어서 병합하고, 안전장치를 적용한 dict 를 돌려준다."""
    root = repo_root()
    config = _read_yaml(root / "configs" / "default.yaml")
    config = _deep_merge(config, _read_yaml(root / "configs" / local_name))

    env = app_env()
    config["app_env"] = env

    # 안전장치: 로컬에서는 설정 파일이 무엇이라 적혀 있든 실주문을 막는다.
    if env == "local":
        config.setdefault("execution", {})
        config["execution"]["adapter"] = "mock"
        config["execution"]["dry_run"] = True

    # 상대경로는 레포 루트 기준 절대경로로, 이미 절대경로면 그대로 resolve 한다.
    # 노트북과 스크립트가 같은 파일을 가리키게 하려는 목적이다.
    for key, value in config.get("paths", {}).items():
        path = Path(value)
        config["paths"][key] = str(
            path.resolve() if path.is_absolute() else (root / path).resolve()
        )

    return config


def get(config: dict, dotted_key: str, default: Any = None) -> Any:
    """중첩 dict 를 'ac.risk_aversion' 같은 점 표기로 읽는다."""
    node: Any = config
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def require(config: dict, dotted_key: str) -> Any:
    """아직 TODO 인 설정을 조용히 넘기지 않고 즉시 실패시킨다.

    설계 결정이 안 끝난 값을 임의 기본값으로 대체하면, 나중에 결과를 볼 때
    그 숫자가 검토된 값인지 알 수 없게 된다.
    """
    value = get(config, dotted_key, TODO)
    if value is None or value == TODO:
        raise ValueError(f"설정 '{dotted_key}' 이(가) 아직 결정되지 않았다 (TODO).")
    return value


def get_secret(name: str, required: bool = True) -> str:
    """.env 의 비밀값을 읽는다. 설정 dict 에는 절대 담지 않는다.

    에러 메시지에도 값을 넣지 않는다. 예외가 로그에 남을 수 있기 때문이다.
    """
    _load_dotenv_once()
    value = os.environ.get(name, "").strip()
    if not value and required:
        raise KeyError(f"환경변수 '{name}' 이(가) 비어 있다. .env 를 확인하라.")
    return value


def secret_status() -> dict[str, bool]:
    """어떤 키가 채워져 있는지만 True/False 로 보고한다. 값은 노출하지 않는다.

    설정이 제대로 잡혔는지 확인할 때 print(os.environ) 을 하고 싶어지는 것을
    막기 위한 안전한 대안이다.
    """
    names = [
        "BINANCE_API_KEY",
        "BINANCE_API_SECRET",
        "BINANCE_TESTNET_API_KEY",
        "BINANCE_TESTNET_API_SECRET",
        "HYPERLIQUID_ACCOUNT_ADDRESS",
        "HYPERLIQUID_API_WALLET_PRIVATE_KEY",
        "HYPERLIQUID_TESTNET_ACCOUNT_ADDRESS",
        "HYPERLIQUID_TESTNET_API_WALLET_PRIVATE_KEY",
    ]
    _load_dotenv_once()
    return {name: bool(os.environ.get(name, "").strip()) for name in names}
