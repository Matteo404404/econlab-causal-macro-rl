from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from econlab.agents.bank_agent import HeuristicBankAgent
from econlab.core.parameters import ModelParameters
from econlab.envs.cb_env import CentralBankEnv
from econlab.envs.multiagent_env import TwoAgentMacroEnv
from econlab.policy.taylor import TaylorRule
from econlab.rl.sb3_train import load_model, model_policy_fn
from econlab.simulation.runner import run_taylor_episode, Trajectory

FIGURES_DIR = Path("results/figures/misspecification")
DATA_DIR    = Path("results/data")
MODELS_DIR  = Path("results/models")
PALETTE     = ["#01696f", "#7a39bb", "#964219"]


def run_singleagent_episode(model, params, horizon, seed, shock_mode="stochastic"):
    env = CentralBankEnv(params=params, horizon=horizon,
                         shock_mode=shock_mode, use_discrete=False)
    obs, _ = env.reset(seed=seed)
    fn = model_policy_fn(model)
    traj = Trajectory(); traj.states.append(env.state)
    for _ in range(horizon):
        action = fn(obs)
        obs, reward, _, truncated, _ = env.step(action)
        traj.actions.append(env.state.policy_rate)
        traj.rewards.append(reward)
        traj.states.append(env.state)
        if truncated: break
    return traj


def run_twoagent_episode(model, params, horizon, seed, shock_mode="stochastic"):
    env = TwoAgentMacroEnv(params=params, bank_agent=HeuristicBankAgent(),
                            horizon=horizon, shock_mode=shock_mode)
    obs, _ = env.reset(seed=seed)
    fn = model_policy_fn(model)
    traj = Trajectory(); traj.states.append(env.state)
    for _ in range(horizon):
        action = fn(obs)
        obs, reward, _, truncated, _ = env.step(action)
        traj.actions.append(env.state.policy_rate)
        traj.rewards.append(reward)
        traj.states.append(env.state)
        if truncated: break
    return traj


def trajs_to_df(trajs: list[Trajectory]) -> pd.DataFrame:
    rows = []
    for ep, t in enumerate(trajs):
        for s in t.states:
            rows.append({
                "episode": ep,
                "inflation": s.inflation,
                "output_gap": s.output_gap,
                "policy_rate": s.policy_rate,
                "credit_spread": s.credit_spread,
                "bank_leverage": s.bank_leverage,
                "default_rate": s.default_rate,
            })
    return pd.DataFrame(rows)


def fit_ols_taylor(df: pd.DataFrame) -> dict:
    """
    Fit a Taylor rule by OLS:
      policy_rate = a + b1*inflation_gap + b2*output_gap + eps
    Returns estimated coefficients and true values.
    """
    params = ModelParameters()
    df = df.copy()
    df["inflation_gap"] = df["inflation"] - params.inflation_target

    X = np.column_stack([
        np.ones(len(df)),
        df["inflation_gap"].values,
        df["output_gap"].values,
    ])
    y = df["policy_rate"].values

    beta, residuals, rank, sv = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    n, k = len(y), 3
    sigma2 = np.sum((y - y_hat)**2) / (n - k)
    var_beta = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(var_beta))
    t_stats = beta / se
    p_vals = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n - k))
    r2 = 1 - np.sum((y - y_hat)**2) / np.sum((y - np.mean(y))**2)

    return {
        "intercept":      {"est": beta[0], "se": se[0], "t": t_stats[0], "p": p_vals[0]},
        "inflation_coef": {"est": beta[1], "se": se[1], "t": t_stats[1], "p": p_vals[1]},
        "output_coef":    {"est": beta[2], "se": se[2], "t": t_stats[2], "p": p_vals[2]},
        "r2": r2,
        "n": n,
    }


def fit_ols_financial_stress(df: pd.DataFrame) -> dict:
    """
    Augmented Taylor rule including financial stress:
      policy_rate = a + b1*inflation_gap + b2*output_gap
                  + b3*credit_spread + b4*bank_leverage + eps
    Tests whether econometrician recovers financial stability response.
    """
    params = ModelParameters()
    df = df.copy()
    df["inflation_gap"] = df["inflation"] - params.inflation_target

    X = np.column_stack([
        np.ones(len(df)),
        df["inflation_gap"].values,
        df["output_gap"].values,
        df["credit_spread"].values,
        df["bank_leverage"].values,
    ])
    y = df["policy_rate"].values

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    n, k = len(y), 5
    sigma2 = np.sum((y - y_hat)**2) / (n - k)
    var_beta = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(var_beta))
    t_stats = beta / se
    p_vals = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n - k))
    r2 = 1 - np.sum((y - y_hat)**2) / np.sum((y - np.mean(y))**2)

    return {
        "intercept":        {"est": beta[0], "se": se[0], "t": t_stats[0], "p": p_vals[0]},
        "inflation_coef":   {"est": beta[1], "se": se[1], "t": t_stats[1], "p": p_vals[1]},
        "output_coef":      {"est": beta[2], "se": se[2], "t": t_stats[2], "p": p_vals[2]},
        "credit_spread_coef": {"est": beta[3], "se": se[3], "t": t_stats[3], "p": p_vals[3]},
        "leverage_coef":    {"est": beta[4], "se": se[4], "t": t_stats[4], "p": p_vals[4]},
        "r2": r2,
        "n": n,
    }


def build_comparison_table(results: dict) -> pd.DataFrame:
    """
    Build the misspecification table:
    Columns: regime, coefficient, estimated, true/benchmark, bias, se, t, p
    """
    true_vals = {
        "inflation_coef": 1.5,   # standard Taylor coefficient
        "output_coef": 0.5,
        "credit_spread_coef": 0.0,  # Taylor rule ignores financial stress
        "leverage_coef": 0.0,
    }

    rows = []
    for regime, res in results.items():
        for coef_name, true_val in true_vals.items():
            if coef_name not in res:
                continue
            est = res[coef_name]["est"]
            se  = res[coef_name]["se"]
            t   = res[coef_name]["t"]
            p   = res[coef_name]["p"]
            bias = est - true_val
            rows.append({
                "regime": regime,
                "coefficient": coef_name,
                "true_value": true_val,
                "estimated": round(est, 4),
                "bias": round(bias, 4),
                "std_err": round(se, 5),
                "t_stat": round(t, 3),
                "p_value": round(p, 4),
                "r2": round(res["r2"], 4),
            })
    return pd.DataFrame(rows)


def plot_misspecification(df: pd.DataFrame, save_path: Path) -> None:
    coefs = ["inflation_coef", "output_coef", "credit_spread_coef", "leverage_coef"]
    coef_labels = {
        "inflation_coef": "Inflation Gap\nCoefficient",
        "output_coef": "Output Gap\nCoefficient",
        "credit_spread_coef": "Credit Spread\nCoefficient",
        "leverage_coef": "Bank Leverage\nCoefficient",
    }
    true_vals = {"inflation_coef": 1.5, "output_coef": 0.5,
                 "credit_spread_coef": 0.0, "leverage_coef": 0.0}
    regimes = df["regime"].unique()

    fig, axes = plt.subplots(1, len(coefs), figsize=(16, 6))
    fig.suptitle("Econometrician's Misspecification: Estimated vs True Taylor Coefficients\n"
                 "When True DGP is RL Policy", fontsize=11)
    fig.patch.set_facecolor("white")

    x = np.arange(len(regimes))
    width = 0.6

    for ax_i, coef in enumerate(coefs):
        ax = axes[ax_i]
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.3, linestyle="--", axis="y")

        sub = df[df["coefficient"] == coef].set_index("regime")
        ests = [sub.loc[r, "estimated"] if r in sub.index else np.nan for r in regimes]
        ses  = [sub.loc[r, "std_err"]   if r in sub.index else 0.0    for r in regimes]

        bars = ax.bar(x, ests, width, color=PALETTE[:len(regimes)],
                      alpha=0.75, yerr=ses, capsize=5, error_kw={"lw": 1.5})
        ax.axhline(true_vals[coef], color="black", linestyle="--",
                   lw=2, label=f"True value = {true_vals[coef]}")
        ax.set_title(coef_labels[coef], fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=15, ha="right", fontsize=7)
        ax.legend(fontsize=7)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-episodes", type=int, default=200)
    p.add_argument("--horizon", type=int, default=120)
    p.add_argument("--singleagent-run", type=str, default="sac_cb_stage2")
    p.add_argument("--twoagent-run", type=str, default="sac_twoagent_v1")
    p.add_argument("--shock-mode", type=str, default="stochastic")
    return p.parse_args()


def main():
    args = parse_args()
    params = ModelParameters()
    n, h = args.n_episodes, args.horizon

    print(f"\nMisspecification study: {n} episodes per regime, horizon={h}")
    print("-" * 65)

    sac1 = load_model(args.singleagent_run, algorithm="SAC")
    sac2 = load_model(args.twoagent_run, algorithm="SAC")

    print("Simulating Taylor Rule data...")
    tr_trajs = [run_taylor_episode(params=params, horizon=h, seed=i,
                                    shock_mode=args.shock_mode) for i in range(n)]

    print("Simulating SAC (single-agent) data...")
    sa_trajs = [run_singleagent_episode(sac1, params, h, i, args.shock_mode)
                for i in range(n)]

    print("Simulating SAC (two-agent) data...")
    ta_trajs = [run_twoagent_episode(sac2, params, h, i, args.shock_mode)
                for i in range(n)]

    datasets = {
        "Taylor Rule": trajs_to_df(tr_trajs),
        "SAC (single)": trajs_to_df(sa_trajs),
        "SAC (two-agent)": trajs_to_df(ta_trajs),
    }

    # Fit augmented Taylor rule on each dataset
    print("\nFitting augmented Taylor rule OLS on each regime...")
    results_aug = {}
    for name, df in datasets.items():
        res = fit_ols_financial_stress(df)
        results_aug[name] = res
        print(f"  {name}: R²={res['r2']:.4f} | "
              f"π_coef={res['inflation_coef']['est']:.4f} | "
              f"y_coef={res['output_coef']['est']:.4f} | "
              f"spread_coef={res['credit_spread_coef']['est']:.4f} | "
              f"lev_coef={res['leverage_coef']['est']:.4f}")

    table = build_comparison_table(results_aug)

    print("\n" + "=" * 75)
    print("MISSPECIFICATION TABLE — Estimated vs True Coefficients by Regime")
    print("True DGP: RL policy. Econometrician fits augmented Taylor rule OLS.")
    print("=" * 75)
    print(table.to_string(index=False))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = FIGURES_DIR / "misspecification_table.csv"
    table.to_csv(csv_path, index=False)
    print(f"\nTable saved: {csv_path}")

    plot_misspecification(table, FIGURES_DIR / "misspecification_coefficients.png")

    print("\nMisspecification study complete.")


if __name__ == "__main__":
    main()
