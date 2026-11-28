from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from econlab.core.parameters import ModelParameters
from econlab.rl.sb3_train import CONTINUOUS_ALGOS, load_model, model_policy_fn
from econlab.simulation.runner import (
    Trajectory,
    run_policy_episode,
    run_random_episode,
    run_taylor_episode,
)
from econlab.visualization.plots import (
    plot_mc_bands,
    plot_reward_distribution,
    plot_single_episode,
)

FIGURES_DIR = Path("results/figures")


def episode_stats(trajs: list[Trajectory], policy_name: str) -> dict:
    rewards = [t.total_reward for t in trajs]
    inflations = [s.inflation for t in trajs for s in t.states]
    output_gaps = [s.output_gap for t in trajs for s in t.states]
    params = ModelParameters()

    return {
        "policy": policy_name,
        "n_episodes": len(trajs),
        "mean_reward": round(float(np.mean(rewards)), 4),
        "std_reward": round(float(np.std(rewards)), 4),
        "p5_reward": round(float(np.percentile(rewards, 5)), 4),
        "p95_reward": round(float(np.percentile(rewards, 95)), 4),
        "inflation_rmse": round(
            float(np.sqrt(np.mean([(i - params.inflation_target)**2 for i in inflations]))), 5
        ),
        "output_gap_rmse": round(float(np.sqrt(np.mean([g**2 for g in output_gaps]))), 5),
        "mean_crisis_periods": round(float(np.mean([t.n_crisis_periods for t in trajs])), 2),
        "crisis_episode_frac": round(
            float(np.mean([1.0 if t.n_crisis_periods > 0 else 0.0 for t in trajs])), 2
        ),
        "peak_leverage": round(float(np.mean([t.peak_leverage for t in trajs])), 2),
        "peak_spread": round(float(np.mean([t.peak_spread for t in trajs])), 4),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--algo", type=str, default="SAC")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--shock-mode", type=str, default="stochastic")
    return parser.parse_args()


def main():
    args = parse_args()
    params = ModelParameters()
    n = args.n_episodes
    h = args.horizon
    shock_mode = args.shock_mode

    print(f"\nRunning Monte Carlo: {n} episodes, horizon={h}, shocks={shock_mode}")
    print("-" * 55)

    all_trajs: dict[str, list[Trajectory]] = {}

    print("Policy: Taylor Rule")
    all_trajs["Taylor Rule"] = [
        run_taylor_episode(params=params, horizon=h, seed=i, shock_mode=shock_mode)
        for i in range(n)
    ]

    print("Policy: Random")
    all_trajs["Random"] = [
        run_random_episode(params=params, horizon=h, seed=i, shock_mode=shock_mode)
        for i in range(n)
    ]

    if args.run_name:
        label = f"{args.algo} ({args.run_name})"
        print(f"Policy: {label}")
        model = load_model(args.run_name, algorithm=args.algo)
        policy_fn = model_policy_fn(model)
        continuous = args.algo in CONTINUOUS_ALGOS
        all_trajs[label] = [
            run_policy_episode(
                policy_fn=policy_fn, params=params, horizon=h,
                seed=i, shock_mode=shock_mode, continuous=continuous,
            )
            for i in range(n)
        ]

    rows = [episode_stats(trajs, name) for name, trajs in all_trajs.items()]
    df = pd.DataFrame(rows).set_index("policy")

    print("\n" + "=" * 55)
    print("POLICY COMPARISON TABLE")
    print("=" * 55)
    print(df.to_string())

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = FIGURES_DIR / "policy_comparison.csv"
    df.to_csv(csv_path)
    print(f"\nTable saved: {csv_path}")

    if args.plots:
        taylor_trajs = all_trajs["Taylor Rule"]
        plot_single_episode(taylor_trajs[0], save_path=FIGURES_DIR / "taylor_single_episode.png")

        for var in ["inflation", "output_gap"]:
            plot_mc_bands(
                trajs_by_policy=all_trajs,
                variable=var,
                save_path=FIGURES_DIR / f"mc_{var}_bands.png",
            )

        plot_reward_distribution(
            trajs_by_policy=all_trajs,
            save_path=FIGURES_DIR / "reward_distribution.png",
        )


if __name__ == "__main__":
    main()
