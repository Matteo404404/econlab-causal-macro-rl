import numpy as np

from econlab.causal.counterfactual import CounterfactualExperiment
from econlab.envs.cb_env import CentralBankEnv
from econlab.envs.multiagent_env import TwoAgentMacroEnv
from econlab.scripts import smoke_test
from econlab.simulation.runner import run_random_episode, run_taylor_episode


def test_env_reset_and_step():
    env = CentralBankEnv(horizon=5)
    obs, info = env.reset(seed=123)

    assert obs.shape == (9,)

    for _ in range(5):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

    assert truncated is True


def test_smoke_script_runs():
    smoke_test.main()


def test_runner_episodes_have_full_length():
    for run in (run_taylor_episode, run_random_episode):
        traj = run(horizon=10, seed=0)
        assert len(traj.states) == 11
        assert len(traj.rewards) == 10
        assert all(r <= 0.0 for r in traj.rewards)


def test_two_agent_env_step():
    env = TwoAgentMacroEnv(horizon=3)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (10,)
    for _ in range(3):
        obs, reward, _, truncated, info = env.step(env.action_space.sample())
    assert truncated is True
    assert 0.0 <= info["loan_tightening"] <= 1.0


def test_counterfactual_paths_match_before_intervention():
    exp = CounterfactualExperiment(horizon=20, intervention_period=8, shock_mode="none")
    baseline, alternative = exp.run(alternative_policy_fn=lambda obs: np.array([0.08]))
    for t in range(9):
        assert baseline.states[t] == alternative.states[t]
    assert baseline.states[9] != alternative.states[9]
