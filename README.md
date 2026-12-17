# econlab-causal-macro-rl

A small macro-finance simulator in which a central bank sets the policy rate with Soft Actor-Critic (SAC). The learned policy is compared with a Taylor rule through Monte Carlo runs, paired counterfactuals and standard econometrics (VAR, local projections, OLS Taylor-rule fits).

![Pipeline from the simulated economy to SAC and Taylor-rule policies, three evaluations and the reported results](docs/diagram.png)
*How it works, as of 17 Dec 2026. Source: [docs/diagram.html](docs/diagram.html).*

## What is in it

- A stylized reduced-form model with nine state variables: inflation, output gap, unemployment, credit growth, credit spread, bank leverage, default rate, asset-price gap and policy rate. Each period adds Gaussian noise; in `stochastic` mode rare structured shocks (financial crisis, credit crunch, stagflation, demand, productivity) are also drawn.
- `CentralBankEnv`, a Gymnasium environment. The action is the policy rate (continuous for SAC/TD3, a 10-point grid for PPO/A2C/DQN). The reward is a quadratic loss on the inflation gap, output gap, excess credit spread and default rate, and rate changes.
- `TwoAgentMacroEnv`, the same economy with a rule-based bank (`HeuristicBankAgent`) that sets leverage and loan standards in response to spreads, defaults and asset prices.
- A Taylor rule baseline (1.5 on the inflation gap, 0.5 on the output gap).
- Scripts for training, policy comparison, counterfactual replay, econometrics and a misspecification study.

## Results

All numbers below come from the CSV files in `results/figures/`. With the checkpoints trained for this repository, each script reproduced its table exactly.

The SAC policy was trained in two stages: 200k steps without structured shocks (`sac_cb_stage1`), then 200k more with stochastic shocks (`sac_cb_stage2`). The two-agent policy (`sac_twoagent_v1`) was trained for 300k steps from scratch.

Policy comparison, 50 episodes of 120 periods with stochastic shocks (`results/figures/policy_comparison.csv`):

| Policy | Mean episode reward | Inflation RMSE | Output-gap RMSE |
|---|---|---|---|
| Taylor rule | -20.85 | 0.00572 | 0.01444 |
| SAC | -15.20 | 0.00507 | 0.01187 |
| Random | -132.46 | 0.01850 | 0.03134 |

Counterfactual (`results/figures/counterfactual/att_table.csv`): 200 paired runs share the same shocks. A financial-stress shock hits at period 30, and one path switches from the Taylor rule to SAC at period 40. Averaged over periods 40 to 120, the switch lowers the policy rate by 1.02 percentage points, the credit spread by 0.24 pp and the default rate by 0.05 pp. It raises the output gap by 0.62 pp and inflation by 0.45 pp.

Two-agent economy (`results/figures/twoagent/threeway_comparison.csv`): with the endogenous bank, the SAC policy's mean reward is -19.59, against -15.20 for single-agent SAC and -20.85 for the Taylor rule. The standard deviation of bank leverage falls to 0.211, from 0.554 and 0.555.

Misspecification (`results/figures/misspecification/misspecification_table.csv`): an OLS Taylor rule with spread and leverage terms is fitted to 200 simulated episodes from each regime. The inflation coefficient comes out at 1.17 on Taylor-rule data, 0.28 on single-agent SAC data and 0.22 on two-agent SAC data (R² 0.56, 0.52, 0.60).

The draft working paper in [`results/paper/working_paper.md`](results/paper/working_paper.md) gives the full argument, using the same tables and limits.

## Install

Python 3.11 or newer.

```bash
git clone https://github.com/Matteo404404/econlab-causal-macro-rl.git
cd econlab-causal-macro-rl
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

stable-baselines3 pulls in PyTorch. On a machine without a GPU, `pip install torch --index-url https://download.pytorch.org/whl/cpu` first avoids the CUDA wheels.

## Run

Tests and a quick check of the environment and the Taylor rule:

```bash
pytest -q
python -m econlab.scripts.smoke_test
```

The trained checkpoints are not in the repository (`results/models/` is ignored), so the result scripts need a training run first. Run everything from the repository root; outputs go to `results/`.

```bash
# training (hours on CPU; --device cpu if you have no GPU)
python -m econlab.scripts.train --algo SAC --timesteps 200000 --run-name sac_cb_stage1
python -m econlab.scripts.finetune_sac --base-run sac_cb_stage1 --run-name sac_cb_stage2 --timesteps 200000
python -m econlab.scripts.train_twoagent --run-name sac_twoagent_v1 --timesteps 300000

# analysis
python -m econlab.scripts.compare_policies --run-name sac_cb_stage2 --algo SAC --plots
python -m econlab.scripts.run_econometrics --run-name sac_cb_stage2 --algo SAC --plots
python -m econlab.scripts.run_counterfactual
python -m econlab.scripts.compare_twoagent
python -m econlab.scripts.run_misspecification
```

Without `--run-name`, `compare_policies` and `run_econometrics` run the Taylor rule and random baselines only.

## Layout

```
src/econlab/
  core/            parameters and state
  model/           transition equations and shock schedule
  envs/            CentralBankEnv, TwoAgentMacroEnv
  agents/          heuristic bank agent
  policy/          Taylor rule
  rl/              SB3 training and model loading
  simulation/      episode runner
  causal/          paired counterfactual experiments and ATT
  econometrics/    panel building, VAR, local projections, regime regressions
  visualization/   comparison plots
  scripts/         command-line entry points
results/figures/   tables and figures shown above
tests/
```

## Limits

- The model is a hand-parameterised linear system with clipping, not an estimated or micro-founded model. The results describe this simulator, not real economies.
- In the policy comparison, two-agent comparison and misspecification study, the Taylor rule's rate is snapped to the 10-point discrete grid (-1% to 10%), while SAC chooses the rate continuously. This handicaps the Taylor rule. The counterfactual uses the unsnapped rule.
- Each policy comes from one training seed.
- The counterfactual pairs share all shocks, so the paired differences are nearly deterministic. The very large t-statistics in `att_table.csv` reflect that design rather than strong evidence.
- In the misspecification table, "true value" and "bias" refer to the Taylor rule's coefficients (1.5 and 0.5), not to the SAC policy, which has no linear form.
- PPO, A2C and DQN are trained with `VecNormalize`, but its statistics are not saved, so `compare_policies` evaluates those models on unnormalised observations. Only SAC results are reported here.

## License

MIT. See [LICENSE](LICENSE).
