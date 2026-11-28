from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from econlab.core.parameters import ModelParameters
from econlab.core.state import MacroState
from econlab.envs.cb_env import CentralBankEnv
from econlab.policy.taylor import TaylorRule


@dataclass
class Trajectory:
    states: list[MacroState] = field(default_factory=list)
    actions: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for i, s in enumerate(self.states):
            row = {
                "inflation": s.inflation,
                "output_gap": s.output_gap,
                "unemployment": s.unemployment,
                "credit_growth": s.credit_growth,
                "credit_spread": s.credit_spread,
                "bank_leverage": s.bank_leverage,
                "default_rate": s.default_rate,
                "asset_price_gap": s.asset_price_gap,
                "policy_rate": s.policy_rate,
                "action": self.actions[i] if i < len(self.actions) else np.nan,
                "reward": self.rewards[i] if i < len(self.rewards) else np.nan,
            }
            rows.append(row)
        return pd.DataFrame(rows)

    @property
    def total_reward(self) -> float:
        return sum(self.rewards)

    @property
    def n_crisis_periods(self) -> int:
        return sum(1 for s in self.states if s.default_rate > 0.08)

    @property
    def peak_leverage(self) -> float:
        return max((s.bank_leverage for s in self.states), default=0.0)

    @property
    def peak_spread(self) -> float:
        return max((s.credit_spread for s in self.states), default=0.0)


def run_taylor_episode(
    params: ModelParameters | None = None,
    horizon: int = 120,
    seed: int = 0,
    shock_mode: str = "stochastic",
) -> Trajectory:
    params = params or ModelParameters()
    env = CentralBankEnv(
        params=params, horizon=horizon,
        shock_mode=shock_mode, use_discrete=True
    )
    obs, _ = env.reset(seed=seed)
    rule = TaylorRule()

    traj = Trajectory()
    traj.states.append(env.state)

    for _ in range(horizon):
        rate = rule(env.state, params)
        # Map continuous rate to nearest discrete grid action
        action = int(np.argmin(np.abs(env.rate_grid - rate)))
        obs, reward, _, truncated, _ = env.step(action)
        traj.actions.append(env.state.policy_rate)
        traj.rewards.append(reward)
        traj.states.append(env.state)
        if truncated:
            break

    return traj


def run_random_episode(
    params: ModelParameters | None = None,
    horizon: int = 120,
    seed: int = 0,
    shock_mode: str = "stochastic",
) -> Trajectory:
    params = params or ModelParameters()
    env = CentralBankEnv(
        params=params, horizon=horizon,
        shock_mode=shock_mode, use_discrete=True
    )
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    traj = Trajectory()
    traj.states.append(env.state)

    for _ in range(horizon):
        action = int(rng.integers(0, env.action_space.n))
        obs, reward, _, truncated, _ = env.step(action)
        traj.actions.append(env.state.policy_rate)
        traj.rewards.append(reward)
        traj.states.append(env.state)
        if truncated:
            break

    return traj


def run_policy_episode(
    policy_fn,
    params: ModelParameters | None = None,
    horizon: int = 120,
    seed: int = 0,
    shock_mode: str = "stochastic",
    continuous: bool = False,
) -> Trajectory:
    """
    Run one episode with a trained policy function.
    policy_fn: callable(obs) -> action
    continuous: if True, env uses continuous action space (SAC/TD3)
    """
    params = params or ModelParameters()
    env = CentralBankEnv(
        params=params, horizon=horizon,
        shock_mode=shock_mode,
        use_discrete=not continuous,
    )
    obs, _ = env.reset(seed=seed)

    traj = Trajectory()
    traj.states.append(env.state)

    for _ in range(horizon):
        action = policy_fn(obs)
        obs, reward, _, truncated, _ = env.step(action)
        traj.actions.append(env.state.policy_rate)
        traj.rewards.append(reward)
        traj.states.append(env.state)
        if truncated:
            break

    return traj
