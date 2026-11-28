from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from econlab.core.parameters import ModelParameters
from econlab.simulation.runner import Trajectory


PALETTE = ["#01696f", "#964219", "#7a39bb", "#006494", "#a13544", "#da7101"]


def plot_single_episode(
    traj: Trajectory,
    title: str = "Taylor Rule — Single Episode",
    save_path: Path | None = None,
) -> None:
    states = traj.states
    periods = range(len(states))
    params = ModelParameters()

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle(title, fontsize=13)
    fig.patch.set_facecolor("white")

    def _ax(r, c):
        ax = axes[r][c]
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.3, linestyle="--")
        return ax

    ax = _ax(0, 0)
    ax.plot(periods, [s.inflation * 100 for s in states], color=PALETTE[0], lw=1.5, label="Inflation")
    ax.axhline(params.inflation_target * 100, color="#c0392b", linestyle="--", lw=1, label="Target (2%)")
    ax.set_title("Inflation (%)"); ax.set_xlabel("Period"); ax.legend(fontsize=7)

    ax = _ax(0, 1)
    ax.plot(periods, [s.output_gap * 100 for s in states], color=PALETTE[0], lw=1.5)
    ax.axhline(0, color="gray", linestyle="--", lw=1)
    ax.set_title("Output Gap (%)"); ax.set_xlabel("Period")

    ax = _ax(0, 2)
    ax.plot(periods, [s.policy_rate * 100 for s in states], color="#964219", lw=1.5)
    ax.set_title("Policy Rate (%)"); ax.set_xlabel("Period")

    ax = _ax(1, 0)
    ax.plot(periods, [s.credit_spread * 100 for s in states], color="#7a39bb", lw=1.5)
    ax.set_title("Credit Spread (%)"); ax.set_xlabel("Period")

    ax = _ax(1, 1)
    ax.plot(periods, [s.bank_leverage for s in states], color="#da7101", lw=1.5)
    ax.axhline(10.0, color="gray", linestyle="--", lw=1, label="Neutral (10x)")
    ax.set_title("Bank Leverage (x)"); ax.set_xlabel("Period"); ax.legend(fontsize=7)

    ax = _ax(1, 2)
    ax.plot(periods, [s.default_rate * 100 for s in states], color="#a13544", lw=1.5)
    ax.axhline(8.0, color="gray", linestyle="--", lw=1, label="Stress threshold (8%)")
    ax.set_title("Default Rate (%)"); ax.set_xlabel("Period"); ax.legend(fontsize=7)

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.close()


def plot_mc_bands(
    trajs_by_policy: dict[str, list[Trajectory]],
    variable: str = "inflation",
    save_path: Path | None = None,
) -> None:
    params = ModelParameters()
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle="--")

    getter = {
        "inflation": lambda s: s.inflation,
        "output_gap": lambda s: s.output_gap,
        "credit_spread": lambda s: s.credit_spread,
        "default_rate": lambda s: s.default_rate,
    }.get(variable, lambda s: getattr(s, variable))

    for i, (policy, trajs) in enumerate(trajs_by_policy.items()):
        color = PALETTE[i % len(PALETTE)]
        horizon = max(len(t.states) for t in trajs)
        matrix = np.full((len(trajs), horizon), np.nan)
        for j, t in enumerate(trajs):
            vals = [getter(s) for s in t.states]
            matrix[j, :len(vals)] = vals

        median = np.nanmedian(matrix, axis=0)
        p10 = np.nanpercentile(matrix, 10, axis=0)
        p90 = np.nanpercentile(matrix, 90, axis=0)
        periods = np.arange(horizon)

        ax.plot(periods, median, color=color, lw=2.0, label=f"{policy} (median)")
        ax.fill_between(periods, p10, p90, color=color, alpha=0.15,
                        label=f"{policy} (10-90th pct)")

    if variable == "inflation":
        ax.axhline(params.inflation_target, color="gray", linestyle="--", lw=1, label="Target")

    ax.set_xlabel("Period")
    ax.set_ylabel(variable.replace("_", " ").title())
    ax.set_title(f"{variable.replace('_',' ').title()}: Policy Comparison (Monte Carlo Bands)")
    ax.legend(fontsize=8)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.close()


def plot_reward_distribution(
    trajs_by_policy: dict[str, list[Trajectory]],
    save_path: Path | None = None,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle="--")

    policies = list(trajs_by_policy.keys())
    data = [[t.total_reward for t in trajs_by_policy[p]] for p in policies]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(policies))]

    bp = ax.boxplot(data, patch_artist=True, tick_labels=policies,
                    medianprops=dict(color="black", lw=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_title("Total Reward Distribution by Policy")
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.close()
