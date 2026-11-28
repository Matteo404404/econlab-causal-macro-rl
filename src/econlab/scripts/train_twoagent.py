from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from econlab.agents.bank_agent import HeuristicBankAgent
from econlab.core.parameters import ModelParameters
from econlab.envs.multiagent_env import TwoAgentMacroEnv
from econlab.rl.sb3_train import MODELS_DIR, StepLogger

FIGURES_DIR = Path("results/figures")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-run", type=str, default=None,
                        help="Optional: warm-start from existing model.")
    parser.add_argument("--run-name", type=str, default="sac_twoagent_v1")
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    params = ModelParameters()
    bank = HeuristicBankAgent()

    def make(seed):
        env = TwoAgentMacroEnv(params=params, bank_agent=bank,
                                horizon=120, shock_mode="stochastic")
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    train_env = make(seed=0)
    eval_env  = make(seed=9999)

    save_path = MODELS_DIR / args.run_name
    save_path.mkdir(parents=True, exist_ok=True)

    if args.base_run:
        print(f"Warm-starting from: {args.base_run}")
        model = SAC.load(
            str(MODELS_DIR / args.base_run / "best_model"),
            device=args.device,
        )
        model.set_env(train_env)
    else:
        model = SAC(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=3e-4,
            buffer_size=300_000,
            learning_starts=5_000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            ent_coef="auto",
            policy_kwargs=dict(net_arch=[256, 256, 128]),
            device=args.device,
            verbose=0,
        )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(save_path),
        log_path=str(save_path),
        eval_freq=10_000,
        n_eval_episodes=30,
        deterministic=True,
        verbose=1,
    )

    print(f"\nTraining two-agent SAC for {args.timesteps:,} steps")
    print(f"  Bank: HeuristicBankAgent (endogenous leverage + loan standards)")
    print(f"  CB:   SAC continuous policy rate")
    print(f"  run_name={args.run_name}")
    print("-" * 55)

    model.learn(
        total_timesteps=args.timesteps,
        callback=[eval_cb, StepLogger()],
        reset_num_timesteps=args.base_run is None,
        progress_bar=False,
    )

    final = save_path / "final_model"
    model.save(str(final))
    print(f"\nTwo-agent model saved: {final}")


if __name__ == "__main__":
    main()
