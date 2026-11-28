from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from econlab.core.parameters import ModelParameters
from econlab.core.state import MacroState
from econlab.model.macro_model import MacroModel
from econlab.model.shocks import ShockSchedule
from econlab.policy.taylor import TaylorRule


@dataclass
class CounterfactualPath:
    """A single simulated path under one policy."""
    policy_name: str
    states: list[MacroState] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    intervention_period: int = 0

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for t, s in enumerate(self.states):
            rows.append({
                "period": t,
                "policy": self.policy_name,
                "intervention_period": self.intervention_period,
                "inflation": s.inflation,
                "output_gap": s.output_gap,
                "unemployment": s.unemployment,
                "credit_spread": s.credit_spread,
                "bank_leverage": s.bank_leverage,
                "default_rate": s.default_rate,
                "asset_price_gap": s.asset_price_gap,
                "policy_rate": s.policy_rate,
                "reward": self.rewards[t] if t < len(self.rewards) else np.nan,
            })
        return pd.DataFrame(rows)

    @property
    def total_reward(self) -> float:
        return float(sum(self.rewards))

    @property
    def post_intervention_reward(self) -> float:
        return float(sum(self.rewards[self.intervention_period:]))


@dataclass
class CounterfactualExperiment:
    """
    Replay a trajectory from period T with a different policy,
    using the SAME shock sequence (same RNG seed).

    This gives a clean causal estimate: same world, different policy.
    The gap between paths is entirely due to the policy switch.
    """

    params: ModelParameters = field(default_factory=ModelParameters)
    horizon: int = 120
    seed: int = 42
    intervention_period: int = 40

    # Shock scenario: 'stochastic', 'none', or 'scenario'
    shock_mode: str = "scenario"

    # Scenario shocks — injected at specific periods regardless of policy
    scenario_shocks: dict | None = None

    def _make_reward(self, prev: MacroState, new: MacroState) -> float:
        p = self.params
        inflation_gap = new.inflation - p.inflation_target
        output_gap = new.output_gap
        credit_spread_gap = max(new.credit_spread - 0.03, 0.0)
        default_excess = max(new.default_rate - 0.04, 0.0)
        rate_change = new.policy_rate - prev.policy_rate
        raw = (
            2.0 * inflation_gap**2
            + 1.0 * output_gap**2
            + 0.1 * (credit_spread_gap**2 + default_excess**2)
            + 0.2 * rate_change**2
        )
        return float(np.clip(-raw / 0.002, -20.0, 0.0))

    def run(
        self,
        baseline_policy_fn: Callable | None = None,
        alternative_policy_fn: Callable | None = None,
        baseline_name: str = "Taylor Rule",
        alternative_name: str = "SAC",
        continuous_alt: bool = True,
    ) -> tuple[CounterfactualPath, CounterfactualPath]:
        """
        Run baseline for full horizon.
        Run alternative: baseline up to intervention_period,
        then switch to alternative for the rest.

        Both use identical shock sequences.
        """
        model = MacroModel(self.params)

        # Build shock schedule — same seed used for both paths
        shock_kwargs = dict(
            mode=self.shock_mode,
            scenario_shocks=self.scenario_shocks or {},
            rng=np.random.default_rng(self.seed + 1000),
        )

        # ── Baseline path ────────────────────────────────────────────
        rng_b = np.random.default_rng(self.seed)
        shocks_b = ShockSchedule(**shock_kwargs)
        shocks_b.rng = np.random.default_rng(self.seed + 1000)

        state = model.initial_state(rng_b)
        baseline = CounterfactualPath(
            policy_name=baseline_name,
            intervention_period=self.intervention_period,
        )
        baseline.states.append(state)

        taylor = TaylorRule()

        for t in range(self.horizon):
            if baseline_policy_fn is None:
                rate = taylor(state, self.params)
            else:
                obs = np.array(state.as_array(), dtype=np.float32)
                action = baseline_policy_fn(obs)
                rate = float(action[0]) if hasattr(action, "__len__") else float(
                    [-0.01, 0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10][int(action)]
                )

            shock = shocks_b.get(t)
            new_state = model.step(state, rate, rng_b, shock=shock)
            baseline.rewards.append(self._make_reward(state, new_state))
            state = new_state
            baseline.states.append(state)

        # ── Alternative path ─────────────────────────────────────────
        # Replay from scratch with identical shocks up to T,
        # then switch policy at intervention_period
        rng_a = np.random.default_rng(self.seed)
        shocks_a = ShockSchedule(**shock_kwargs)
        shocks_a.rng = np.random.default_rng(self.seed + 1000)

        state = model.initial_state(rng_a)
        alternative = CounterfactualPath(
            policy_name=alternative_name,
            intervention_period=self.intervention_period,
        )
        alternative.states.append(state)

        for t in range(self.horizon):
            if t < self.intervention_period:
                # Pre-intervention: same as baseline
                if baseline_policy_fn is None:
                    rate = taylor(state, self.params)
                else:
                    obs = np.array(state.as_array(), dtype=np.float32)
                    action = baseline_policy_fn(obs)
                    rate = float(action[0]) if hasattr(action, "__len__") else float(
                        [-0.01, 0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10][int(action)]
                    )
            else:
                # Post-intervention: use alternative policy
                obs = np.array(state.as_array(), dtype=np.float32)
                action = alternative_policy_fn(obs)
                if continuous_alt:
                    rate = float(np.clip(action[0], self.params.min_policy_rate,
                                          self.params.max_policy_rate))
                else:
                    grid = [-0.01, 0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
                    rate = float(grid[int(action)])

            shock = shocks_a.get(t)
            new_state = model.step(state, rate, rng_a, shock=shock)
            alternative.rewards.append(self._make_reward(state, new_state))
            state = new_state
            alternative.states.append(state)

        return baseline, alternative


def run_monte_carlo_counterfactual(
    experiment_kwargs: dict,
    alternative_policy_fn: Callable,
    n_runs: int = 200,
    baseline_name: str = "Taylor Rule",
    alternative_name: str = "SAC",
    continuous_alt: bool = True,
) -> tuple[list[CounterfactualPath], list[CounterfactualPath]]:
    """
    Run N counterfactual experiments with different seeds.
    Returns lists of baseline and alternative paths.
    """
    baselines, alternatives = [], []
    for i in range(n_runs):
        exp = CounterfactualExperiment(seed=i, **experiment_kwargs)
        b, a = exp.run(
            baseline_name=baseline_name,
            alternative_name=alternative_name,
            alternative_policy_fn=alternative_policy_fn,
            continuous_alt=continuous_alt,
        )
        baselines.append(b)
        alternatives.append(a)
    return baselines, alternatives


def plot_counterfactual_paths(
    baselines: list[CounterfactualPath],
    alternatives: list[CounterfactualPath],
    variables: list[str] | None = None,
    title: str = "Causal Counterfactual: Policy Switch at Period T",
    save_path: Path | None = None,
) -> None:
    """
    Plot median paths + 10-90th pct bands for baseline and alternative.
    Vertical dashed line at intervention period.
    """
    if variables is None:
        variables = ["inflation", "output_gap", "credit_spread", "default_rate",
                     "policy_rate", "bank_leverage"]

    getter = {
        "inflation": lambda s: s.inflation * 100,
        "output_gap": lambda s: s.output_gap * 100,
        "credit_spread": lambda s: s.credit_spread * 100,
        "default_rate": lambda s: s.default_rate * 100,
        "policy_rate": lambda s: s.policy_rate * 100,
        "bank_leverage": lambda s: s.bank_leverage,
    }
    labels = {
        "inflation": "Inflation (%)",
        "output_gap": "Output Gap (%)",
        "credit_spread": "Credit Spread (%)",
        "default_rate": "Default Rate (%)",
        "policy_rate": "Policy Rate (%)",
        "bank_leverage": "Bank Leverage (x)",
    }

    ncols = 3
    nrows = (len(variables) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
    fig.suptitle(title, fontsize=13)
    fig.patch.set_facecolor("white")
    axes_flat = axes.flatten() if nrows > 1 else [axes] if ncols == 1 else axes.flatten()

    intervention_period = baselines[0].intervention_period

    for ax_i, var in enumerate(variables):
        ax = axes_flat[ax_i]
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.3, linestyle="--")

        fn = getter.get(var, lambda s: getattr(s, var))
        horizon = len(baselines[0].states)
        periods = np.arange(horizon)

        for paths, color, name in [
            (baselines, "#01696f", baselines[0].policy_name),
            (alternatives, "#7a39bb", alternatives[0].policy_name),
        ]:
            matrix = np.array([[fn(s) for s in p.states] for p in paths])
            median = np.median(matrix, axis=0)
            p10 = np.percentile(matrix, 10, axis=0)
            p90 = np.percentile(matrix, 90, axis=0)

            ax.plot(periods, median, color=color, lw=2.0, label=f"{name} (median)")
            ax.fill_between(periods, p10, p90, color=color, alpha=0.15)

        ax.axvline(intervention_period, color="black", linestyle="--",
                   lw=1.2, alpha=0.7, label=f"Intervention (T={intervention_period})")
        ax.set_title(labels.get(var, var), fontsize=10)
        ax.set_xlabel("Period", fontsize=8)
        ax.legend(fontsize=7)

    # Hide unused axes
    for ax_i in range(len(variables), len(axes_flat)):
        axes_flat[ax_i].set_visible(False)

    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.close()


def compute_att(
    baselines: list[CounterfactualPath],
    alternatives: list[CounterfactualPath],
    variables: list[str] | None = None,
) -> pd.DataFrame:
    """
    Compute Average Treatment Effect on the Treated (ATT):
    E[Y(alternative) - Y(baseline)] post-intervention.

    Returns a tidy DataFrame with variable, ATT, std_err, t_stat, p_value.
    """
    from scipy import stats

    if variables is None:
        variables = ["inflation", "output_gap", "credit_spread",
                     "default_rate", "policy_rate", "bank_leverage"]

    getter = {
        "inflation": lambda s: s.inflation,
        "output_gap": lambda s: s.output_gap,
        "credit_spread": lambda s: s.credit_spread,
        "default_rate": lambda s: s.default_rate,
        "policy_rate": lambda s: s.policy_rate,
        "bank_leverage": lambda s: s.bank_leverage,
    }

    intervention = baselines[0].intervention_period
    rows = []

    for var in variables:
        fn = getter.get(var, lambda s: getattr(s, var))

        diffs = []
        for b, a in zip(baselines, alternatives):
            b_post = np.mean([fn(s) for s in b.states[intervention:]])
            a_post = np.mean([fn(s) for s in a.states[intervention:]])
            diffs.append(a_post - b_post)

        diffs = np.array(diffs)
        t_stat, p_val = stats.ttest_1samp(diffs, 0.0)

        rows.append({
            "variable": var,
            "ATT": round(float(np.mean(diffs)), 6),
            "std_err": round(float(np.std(diffs) / np.sqrt(len(diffs))), 6),
            "t_stat": round(float(t_stat), 3),
            "p_value": round(float(p_val), 4),
            "significant_95": p_val < 0.05,
            "n_runs": len(diffs),
        })

    return pd.DataFrame(rows)
