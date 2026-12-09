"""PPO 학습 (closed-loop 보정기).

설계상 이 파일은 두 백엔드를 지원한다:
  - stable-baselines3 가 있으면 PPO 로 학습한다 (연구/실사용 기본).
  - 없으면 numpy 만으로 도는 CEM(cross-entropy method) 로 선형 정책을 학습한다.
    torch 설치 없이도 파이프라인 전체가 돌아가게 하려는 fallback 이다.

두 백엔드 모두 predict(obs)->action 을 가진 policy 를 돌려준다. 그래서
evaluation 코드는 백엔드를 몰라도 된다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .env import OBS_DIM


# --------------------------------------------------------------------------- #
#  공통 policy 인터페이스
# --------------------------------------------------------------------------- #
class Policy:
    def predict(self, obs: np.ndarray, deterministic: bool = True):
        raise NotImplementedError


@dataclass
class LinearPolicy(Policy):
    """action = tanh(W obs + b). CEM 이 W,b 를 학습한다."""

    W: np.ndarray  # (2, OBS_DIM)
    b: np.ndarray  # (2,)

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        obs = np.nan_to_num(np.asarray(obs, dtype=float))
        a = np.tanh(self.W @ obs + self.b)
        return a.astype(np.float32), None

    def flat(self) -> np.ndarray:
        return np.concatenate([self.W.ravel(), self.b])

    @staticmethod
    def from_flat(v: np.ndarray) -> "LinearPolicy":
        W = v[: 2 * OBS_DIM].reshape(2, OBS_DIM)
        b = v[2 * OBS_DIM:]
        return LinearPolicy(W=W, b=b)


class SB3Policy(Policy):
    def __init__(self, model):
        self.model = model

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        return self.model.predict(obs, deterministic=deterministic)


# --------------------------------------------------------------------------- #
#  평가 유틸
# --------------------------------------------------------------------------- #
def rollout_return(env, policy: Policy, episodes: int = 5, seed: int = 0) -> float:
    """policy 로 episodes 번 굴려 평균 누적 보상을 돌려준다."""
    total = 0.0
    for e in range(episodes):
        obs, _ = env.reset(seed=seed + e)
        done = False
        ep = 0.0
        while not done:
            action, _ = policy.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            ep += r
            done = term or trunc
        total += ep
    return total / episodes


# --------------------------------------------------------------------------- #
#  CEM 백엔드 (numpy only)
# --------------------------------------------------------------------------- #
def train_cem(
    make_env: Callable[[], object],
    iterations: int = 20,
    pop: int = 32,
    elite_frac: float = 0.25,
    episodes_per_eval: int = 3,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> LinearPolicy:
    """CEM 으로 LinearPolicy 를 학습한다."""
    rng = np.random.default_rng(seed)
    dim = 2 * OBS_DIM + 2
    mean = np.zeros(dim)
    std = np.ones(dim) * 0.5
    n_elite = max(2, int(pop * elite_frac))
    env = make_env()

    best_policy = LinearPolicy.from_flat(mean.copy())
    best_score = -np.inf

    for it in range(iterations):
        samples = rng.normal(mean, std, size=(pop, dim))
        scores = np.empty(pop)
        for i in range(pop):
            pol = LinearPolicy.from_flat(samples[i])
            scores[i] = rollout_return(env, pol, episodes=episodes_per_eval, seed=1000 + it)
        elite_idx = np.argsort(scores)[-n_elite:]
        elite = samples[elite_idx]
        mean = elite.mean(axis=0)
        std = elite.std(axis=0) + 1e-3   # 조기수렴 방지

        it_best = scores[elite_idx[-1]]
        if it_best > best_score:
            best_score = it_best
            best_policy = LinearPolicy.from_flat(samples[elite_idx[-1]])
        log(f"[CEM] iter {it+1}/{iterations}  best_reward={it_best:+.3f}  mean_elite={scores[elite_idx].mean():+.3f}")

    return best_policy


# --------------------------------------------------------------------------- #
#  SB3 PPO 백엔드
# --------------------------------------------------------------------------- #
def train_ppo_sb3(make_env, total_timesteps: int, seed: int = 0, log=print, warm_model=None):
    """warm_model 이 주어지면 그 PPO 를 이어서 학습한다(curriculum warm-start)."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    env = Monitor(make_env())
    if warm_model is None:
        model = PPO("MlpPolicy", env, seed=seed, verbose=0)
        log(f"[PPO] 새 모델 학습 total_timesteps={total_timesteps}")
        model.learn(total_timesteps=total_timesteps)
    else:
        # 이전 stage 의 정책을 이어받아 더 넓은 action 범위에서 계속 학습한다.
        model = warm_model
        model.set_env(env)
        log(f"[PPO] warm-start 이어학습 total_timesteps={total_timesteps}")
        model.learn(total_timesteps=total_timesteps, reset_num_timesteps=False)
    return SB3Policy(model)


def train(make_env, config: dict, seed: int = 0, log=print, warm_start: Policy | None = None) -> Policy:
    """백엔드 자동 선택. SB3 있으면 PPO, 없으면 CEM.

    warm_start: 이전 curriculum stage 에서 받은 policy. SB3 면 이어학습한다.
    """
    total_timesteps = int(config.get("rl", {}).get("train", {}).get("total_timesteps", 20000) or 20000)
    try:
        import stable_baselines3  # noqa: F401
        warm_model = warm_start.model if isinstance(warm_start, SB3Policy) else None
        return train_ppo_sb3(make_env, total_timesteps=total_timesteps, seed=seed, log=log, warm_model=warm_model)
    except Exception as e:
        log(f"[train] SB3 미사용({type(e).__name__}) -> CEM fallback 으로 학습한다.")
        iters = max(8, min(30, total_timesteps // 1000))
        return train_cem(make_env, iterations=iters, seed=seed, log=log)
