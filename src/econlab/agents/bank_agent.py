from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from econlab.core.parameters import ModelParameters
from econlab.core.state import MacroState


@dataclass(slots=True)
class HeuristicBankAgent:
    """
    A bank agent that sets leverage and loan standards using adaptive heuristics.
    
    Leverage rule:
        target_leverage = base_leverage - alpha * credit_spread
                        - beta * default_rate + gamma * asset_price_gap
    
    Loan standard rule:
        tightening = kappa * (leverage - max_safe_leverage)
                   + mu * (default_rate - normal_default)

    Both rules create endogenous financial cycles:
    - When spreads are low and assets are booming, banks lever up.
    - When leverage gets too high, they tighten lending, amplifying downturns.
    """

    base_leverage: float = 10.0
    alpha: float = 5.0       # spread sensitivity
    beta: float = 15.0       # default sensitivity  
    gamma: float = 2.0       # asset price sensitivity
    kappa: float = 0.5       # leverage→tightening
    mu: float = 3.0          # default→tightening
    max_safe_leverage: float = 12.0
    normal_default: float = 0.04
    leverage_inertia: float = 0.7   # partial adjustment speed

    def compute_target_leverage(self, state: MacroState) -> float:
        target = (
            self.base_leverage
            - self.alpha * state.credit_spread
            - self.beta * state.default_rate
            + self.gamma * state.asset_price_gap
        )
        return float(np.clip(target, 4.0, 20.0))

    def compute_loan_tightening(self, state: MacroState) -> float:
        """Returns a tightening factor in [0, 1]. 0 = open lending, 1 = full crunch."""
        excess_leverage = max(state.bank_leverage - self.max_safe_leverage, 0.0)
        excess_default = max(state.default_rate - self.normal_default, 0.0)
        tightening = self.kappa * excess_leverage + self.mu * excess_default
        return float(np.clip(tightening, 0.0, 1.0))

    def step(self, state: MacroState) -> tuple[float, float]:
        """
        Returns (new_leverage, loan_tightening) given current state.
        Uses partial adjustment toward target leverage.
        """
        target = self.compute_target_leverage(state)
        new_leverage = (
            self.leverage_inertia * state.bank_leverage
            + (1 - self.leverage_inertia) * target
        )
        tightening = self.compute_loan_tightening(state)
        return float(new_leverage), float(tightening)
