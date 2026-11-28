from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from econlab.agents.bank_agent import HeuristicBankAgent
from econlab.core.parameters import ModelParameters
from econlab.core.state import MacroState
from econlab.model.macro_model import MacroModel
from econlab.model.shocks import ShockSchedule


class TwoAgentMacroEnv(gym.Env):
    """
    Two-agent macro-finance environment.
    
    Central bank (RL): sets policy rate continuously.
    Bank agent (heuristic): sets leverage and loan standards endogenously.
    
    Key difference from single-agent env:
    - Bank leverage and credit conditions are no longer exogenous — 
      they respond endogenously to policy AND to their own adaptive rules.
    - This creates a genuine game: CB tightens → bank deleverages → 
      credit crunch → CB must loosen. The CB must anticipate bank behaviour.
    - The reward includes a financial stability term that the CB can only
      influence INDIRECTLY through the bank's reaction function.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        params: ModelParameters | None = None,
        bank_agent: HeuristicBankAgent | None = None,
        horizon: int = 120,
        shock_mode: str = "stochastic",
    ) -> None:
        super().__init__()

        self.params = params or ModelParameters()
        self.bank = bank_agent or HeuristicBankAgent()
        self.model = MacroModel(self.params)
        self.horizon = horizon
        self.shock_mode = shock_mode

        # CB action: target policy rate (continuous)
        self.action_space = spaces.Box(
            low=np.array([self.params.min_policy_rate], dtype=np.float32),
            high=np.array([self.params.max_policy_rate], dtype=np.float32),
            dtype=np.float32,
        )

        # State: [inflation, output_gap, unemployment, credit_growth,
        #         credit_spread, bank_leverage, default_rate,
        #         asset_price_gap, policy_rate,
        #         loan_tightening]   ← extra bank signal
        obs_low = np.array(
            [-0.20, -1.00, self.params.min_unemployment, -1.00,
             self.params.min_credit_spread, self.params.min_bank_leverage,
             self.params.min_default_rate, self.params.min_asset_gap,
             self.params.min_policy_rate, 0.0],
            dtype=np.float32,
        )
        obs_high = np.array(
            [0.30, 1.00, self.params.max_unemployment, 1.00,
             self.params.max_credit_spread, self.params.max_bank_leverage,
             self.params.max_default_rate, self.params.max_asset_gap,
             self.params.max_policy_rate, 1.0],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        self.rng = np.random.default_rng()
        self.shock_schedule: ShockSchedule | None = None
        self.state: MacroState | None = None
        self.loan_tightening: float = 0.0
        self.step_count = 0

    def _get_obs(self) -> np.ndarray:
        obs = np.append(self.state.as_array(), self.loan_tightening).astype(np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _reward(self, prev: MacroState, new: MacroState) -> float:
        inflation_gap = new.inflation - self.params.inflation_target
        output_gap = new.output_gap
        credit_spread_gap = max(new.credit_spread - 0.03, 0.0)
        default_excess = max(new.default_rate - 0.04, 0.0)
        rate_change = new.policy_rate - prev.policy_rate
        tightening_penalty = self.loan_tightening ** 2

        raw = (
            2.0 * inflation_gap**2
            + 1.0 * output_gap**2
            + 0.1 * (credit_spread_gap**2 + default_excess**2)
            + 0.2 * rate_change**2
            + 0.15 * tightening_penalty   # penalise credit crunches
        )
        return float(np.clip(-raw / 0.002, -20.0, 0.0))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.shock_schedule = ShockSchedule(
            mode=self.shock_mode,
            rng=np.random.default_rng(seed),
        )
        self.state = self.model.initial_state(self.rng)
        self.loan_tightening = 0.0
        self.step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        prev_state = self.state

        cb_rate = float(np.clip(action[0],
                                self.params.min_policy_rate,
                                self.params.max_policy_rate))

        # Bank agent responds to CURRENT state (before CB rate takes effect)
        new_leverage, self.loan_tightening = self.bank.step(prev_state)

        # Override model's leverage with bank agent's endogenous decision
        shock = self.shock_schedule.get(self.step_count) if self.shock_schedule else None
        self.state = self.model.step(prev_state, cb_rate, self.rng, shock=shock)

        # Inject bank's endogenous leverage back into the state
        self.state = MacroState(
            inflation=self.state.inflation,
            output_gap=self.state.output_gap,
            unemployment=self.state.unemployment,
            credit_growth=self.state.credit_growth * (1.0 - 0.3 * self.loan_tightening),
            credit_spread=self.state.credit_spread + 0.01 * self.loan_tightening,
            bank_leverage=new_leverage,
            default_rate=self.state.default_rate + 0.01 * self.loan_tightening,
            asset_price_gap=self.state.asset_price_gap,
            policy_rate=self.state.policy_rate,
        )

        reward = self._reward(prev_state, self.state)
        self.step_count += 1
        truncated = self.step_count >= self.horizon

        info = {
            "policy_rate": self.state.policy_rate,
            "inflation": self.state.inflation,
            "output_gap": self.state.output_gap,
            "credit_spread": self.state.credit_spread,
            "default_rate": self.state.default_rate,
            "bank_leverage": self.state.bank_leverage,
            "loan_tightening": self.loan_tightening,
        }
        return self._get_obs(), reward, False, truncated, info

    def render(self):
        return None
