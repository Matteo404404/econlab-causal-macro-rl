from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from econlab.core.parameters import ModelParameters
from econlab.envs.cb_env import CentralBankEnv
from econlab.rl.sb3_train import MODELS_DIR, StepLogger


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-run", type=str, default="sac_cb_stage1")
    parser.add_argument("--run-name", type=str, default="sac_cb_stage2")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    params = ModelParameters()

    # Load the stage-1 best model
    base_path = MODELS_DIR / args.base_run / "best_model"
    print(f"Loading base model: {base_path}")
    model = SAC.load(str(base_path), device=args.device)

    # New envs WITH stochastic crisis shocks
    def make(seed):
        env = CentralBankEnv(params=params, horizon=120, shock_mode="stochastic")
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    train_env = make(seed=0)
    eval_env  = make(seed=9999)

    model.set_env(train_env)

    save_path = MODELS_DIR / args.run_name
    save_path.mkdir(parents=True, exist_ok=True)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(save_path),
        log_path=str(save_path),
        eval_freq=10_000,
        n_eval_episodes=30,
        deterministic=True,
        verbose=1,
    )

    print(f"\nFine-tuning SAC with stochastic shocks for {args.timesteps:,} steps")
    print(f"  base={args.base_run} → run_name={args.run_name}")
    print("-" * 55)

    model.learn(
        total_timesteps=args.timesteps,
        callback=[eval_cb, StepLogger()],
        reset_num_timesteps=False,
        progress_bar=False,
    )

    final = save_path / "final_model"
    model.save(str(final))
    print(f"\nFine-tuned model saved: {final}")


if __name__ == "__main__":
    main()
