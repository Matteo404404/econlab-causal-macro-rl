from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from econlab.causal.counterfactual import (
    CounterfactualExperiment,
    compute_att,
    plot_counterfactual_paths,
    run_monte_carlo_counterfactual,
)
from econlab.core.parameters import ModelParameters
from econlab.model.shocks import ShockRealization, ShockType
from econlab.rl.sb3_train import CONTINUOUS_ALGOS, load_model, model_policy_fn

FIGURES_DIR = Path("results/figures/counterfactual")
DATA_DIR = Path("results/data")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run causal counterfactual experiments."
    )
    parser.add_argument("--run-name", type=str, default="sac_cb_stage2")
    parser.add_argument("--algo", type=str, default="SAC")
    parser.add_argument("--n-runs", type=int, default=200)
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--intervention-period", type=int, default=40)
    parser.add_argument("--crisis-period", type=int, default=30,
                        help="Period at which a financial shock is injected.")
    parser.add_argument("--no-crisis", action="store_true",
                        help="Run without a deterministic crisis shock.")
    return parser.parse_args()


def main():
    args = parse_args()
    params = ModelParameters()

    # Load alternative policy
    model = load_model(args.run_name, algorithm=args.algo)
    alt_fn = model_policy_fn(model)
    continuous = args.algo in CONTINUOUS_ALGOS

    # Build scenario shocks: financial stress shock at crisis_period
    if args.no_crisis:
        scenario_shocks = {}
        shock_mode = "none"
        experiment_title = f"Counterfactual: Policy Switch at T={args.intervention_period} (No Crisis)"
    else:
        scenario_shocks = {
            args.crisis_period: ShockRealization(
                shock_type=ShockType.FINANCIAL_STRESS,
                spread_add=0.06,
                default_add=0.06,
                leverage_add=4.0,
                output_add=-0.02,
            )
        }
        shock_mode = "scenario"
        experiment_title = (
            f"Counterfactual: Financial Crisis at T={args.crisis_period}, "
            f"Policy Switch at T={args.intervention_period}"
        )

    experiment_kwargs = dict(
        params=params,
        horizon=args.horizon,
        intervention_period=args.intervention_period,
        shock_mode=shock_mode,
        scenario_shocks=scenario_shocks,
    )

    print(f"\nRunning {args.n_runs} counterfactual experiments")
    print(f"  Crisis shock: period {args.crisis_period}" if not args.no_crisis else "  No crisis")
    print(f"  Policy switch: Taylor → {args.algo} at period {args.intervention_period}")
    print(f"  Horizon: {args.horizon}")
    print("-" * 55)

    baselines, alternatives = run_monte_carlo_counterfactual(
        experiment_kwargs=experiment_kwargs,
        alternative_policy_fn=alt_fn,
        n_runs=args.n_runs,
        baseline_name="Taylor Rule",
        alternative_name=args.algo,
        continuous_alt=continuous,
    )

    # ATT table
    att = compute_att(baselines, alternatives)
    print("\nAVERAGE TREATMENT EFFECT (ATT) — post-intervention")
    print("Switching from Taylor Rule to", args.algo, "at period", args.intervention_period)
    print("=" * 60)
    print(att.to_string(index=False))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    att_path = FIGURES_DIR / "att_table.csv"
    att.to_csv(att_path, index=False)
    print(f"\nATT table saved: {att_path}")

    # Plots
    plot_counterfactual_paths(
        baselines=baselines,
        alternatives=alternatives,
        title=experiment_title,
        save_path=FIGURES_DIR / "counterfactual_paths.png",
    )

    # Also save panel data for further analysis
    frames = []
    for b, a in zip(baselines[:50], alternatives[:50]):  # first 50 for storage
        frames.append(b.to_dataframe())
        frames.append(a.to_dataframe())
    panel = pd.concat(frames, ignore_index=True)
    panel_path = DATA_DIR / "counterfactual_panel.parquet"
    panel.to_parquet(panel_path, index=False)
    print(f"Panel data saved: {panel_path}")

    print("\nCounterfactual experiment complete.")


if __name__ == "__main__":
    main()
