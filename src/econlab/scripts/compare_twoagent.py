from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from econlab.agents.bank_agent import HeuristicBankAgent
from econlab.core.parameters import ModelParameters
from econlab.envs.cb_env import CentralBankEnv
from econlab.envs.multiagent_env import TwoAgentMacroEnv
from econlab.policy.taylor import TaylorRule
from econlab.rl.sb3_train import load_model, model_policy_fn
from econlab.simulation.runner import Trajectory, run_taylor_episode

FIGURES_DIR = Path("results/figures/twoagent")
DATA_DIR    = Path("results/data")
MODELS_DIR  = Path("results/models")
PALETTE     = ["#01696f", "#964219", "#7a39bb", "#a13544"]


def run_singleagent_episode(model, params, horizon, seed, shock_mode="stochastic"):
    env = CentralBankEnv(params=params, horizon=horizon,
                         shock_mode=shock_mode, use_discrete=False)
    obs, _ = env.reset(seed=seed)
    policy_fn = model_policy_fn(model)
    traj = Trajectory(); traj.states.append(env.state)
    for _ in range(horizon):
        action = policy_fn(obs)
        obs, reward, _, truncated, _ = env.step(action)
        traj.actions.append(env.state.policy_rate)
        traj.rewards.append(reward)
        traj.states.append(env.state)
        if truncated: break
    return traj


def run_twoagent_episode(model, params, horizon, seed, shock_mode="stochastic"):
    bank = HeuristicBankAgent()
    env = TwoAgentMacroEnv(params=params, bank_agent=bank,
                            horizon=horizon, shock_mode=shock_mode)
    obs, _ = env.reset(seed=seed)
    policy_fn = model_policy_fn(model)
    traj = Trajectory(); traj.states.append(env.state)
    for _ in range(horizon):
        action = policy_fn(obs)
        obs, reward, _, truncated, _ = env.step(action)
        traj.actions.append(env.state.policy_rate)
        traj.rewards.append(reward)
        traj.states.append(env.state)
        if truncated: break
    return traj


def episode_stats(trajs, name):
    params = ModelParameters()
    rewards = [t.total_reward for t in trajs]
    inflations = [s.inflation for t in trajs for s in t.states]
    output_gaps = [s.output_gap for t in trajs for s in t.states]
    leverages = [s.bank_leverage for t in trajs for s in t.states]
    spreads = [s.credit_spread for t in trajs for s in t.states]
    return {
        "policy": name,
        "mean_reward": round(np.mean(rewards), 3),
        "std_reward": round(np.std(rewards), 3),
        "p5_reward": round(np.percentile(rewards, 5), 3),
        "inflation_rmse": round(np.sqrt(np.mean([(i - params.inflation_target)**2
                                                   for i in inflations])), 5),
        "output_gap_rmse": round(np.sqrt(np.mean([g**2 for g in output_gaps])), 5),
        "mean_leverage": round(np.mean(leverages), 3),
        "std_leverage": round(np.std(leverages), 3),
        "mean_spread": round(np.mean(spreads), 5),
        "crisis_frac": round(np.mean([1.0 if t.n_crisis_periods > 0 else 0.0
                                       for t in trajs]), 3),
    }


def plot_leverage_dynamics(trajs_by_policy, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Bank Leverage Dynamics by Policy Regime", fontsize=12)
    fig.patch.set_facecolor("white")
    for ax_i, (name, trajs) in enumerate(trajs_by_policy.items()):
        ax = axes[ax_i]
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.3, linestyle="--")
        color = PALETTE[ax_i]
        h = len(trajs[0].states)
        matrix = np.array([[s.bank_leverage for s in t.states] for t in trajs])
        median = np.median(matrix, axis=0)
        p10 = np.percentile(matrix, 10, axis=0)
        p90 = np.percentile(matrix, 90, axis=0)
        ax.plot(range(h), median, color=color, lw=2)
        ax.fill_between(range(h), p10, p90, color=color, alpha=0.2)
        ax.axhline(12.0, color="gray", linestyle="--", lw=1, label="Stress threshold (12x)")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Period")
        ax.set_ylabel("Bank Leverage (x)")
        ax.legend(fontsize=7)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_policy_rate_response(trajs_by_policy, save_path):
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle="--")
    for i, (name, trajs) in enumerate(trajs_by_policy.items()):
        color = PALETTE[i]
        h = len(trajs[0].states)
        matrix = np.array([[s.policy_rate * 100 for s in t.states] for t in trajs])
        median = np.median(matrix, axis=0)
        p25 = np.percentile(matrix, 25, axis=0)
        p75 = np.percentile(matrix, 75, axis=0)
        ax.plot(range(h), median, color=color, lw=2, label=f"{name} (median)")
        ax.fill_between(range(h), p25, p75, color=color, alpha=0.15)
    ax.set_title("Policy Rate Paths by Regime (median ± IQR)")
    ax.set_xlabel("Period"); ax.set_ylabel("Policy Rate (%)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-episodes", type=int, default=50)
    p.add_argument("--horizon", type=int, default=120)
    p.add_argument("--singleagent-run", type=str, default="sac_cb_stage2")
    p.add_argument("--twoagent-run", type=str, default="sac_twoagent_v1")
    p.add_argument("--shock-mode", type=str, default="stochastic")
    return p.parse_args()


def main():
    args = parse_args()
    params = ModelParameters()
    n, h = args.n_episodes, args.horizon

    print(f"\nThree-way comparison: {n} episodes, horizon={h}")
    print("-" * 60)

    sac1 = load_model(args.singleagent_run, algorithm="SAC")
    sac2 = load_model(args.twoagent_run, algorithm="SAC")

    print("Running Taylor Rule...")
    taylor_trajs = [run_taylor_episode(params=params, horizon=h, seed=i,
                                        shock_mode=args.shock_mode)
                    for i in range(n)]

    print("Running SAC (single-agent)...")
    sa_trajs = [run_singleagent_episode(sac1, params, h, i, args.shock_mode)
                for i in range(n)]

    print("Running SAC (two-agent, endogenous bank)...")
    ta_trajs = [run_twoagent_episode(sac2, params, h, i, args.shock_mode)
                for i in range(n)]

    trajs_by_policy = {
        "Taylor Rule": taylor_trajs,
        "SAC (single-agent)": sa_trajs,
        "SAC (two-agent)": ta_trajs,
    }

    rows = [episode_stats(t, name) for name, t in trajs_by_policy.items()]
    df = pd.DataFrame(rows).set_index("policy")

    print("\n" + "=" * 65)
    print("THREE-WAY POLICY COMPARISON")
    print("=" * 65)
    print(df.to_string())

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = FIGURES_DIR / "threeway_comparison.csv"
    df.to_csv(csv_path)
    print(f"\nSaved: {csv_path}")

    plot_leverage_dynamics(trajs_by_policy,
                           FIGURES_DIR / "leverage_dynamics.png")
    plot_policy_rate_response(trajs_by_policy,
                              FIGURES_DIR / "policy_rate_paths.png")

    print("\nTwo-agent comparison complete.")


if __name__ == "__main__":
    main()
